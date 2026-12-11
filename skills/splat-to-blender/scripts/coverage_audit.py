#!/usr/bin/env python3
"""Blender 5.2+ 3DGS-to-Mesh Surface Coverage Auditor (`coverage_audit.py`).

Queries every high-opacity 3DGS voxel in `splat.ply` against the combined world-space
`BVHTree` of all render-visible meshes in `<scene>.blend`, clusters unmodeled regions
(26-connected pure-Python voxel BFS, zero scipy/PIL/matplotlib deps inside Blender),
links each missing cluster to its sharpest in-frustum capture frames via `query_views`,
and renders a 2-panel Red/Green Residual Coverage PNG (Top-Down XY + Front XZ where
ANY uncovered voxel in a Z-column paints red so ceilings never mask missing furniture).

Usage:
  blender -b scene.blend -P scripts/coverage_audit.py -- \
    --splat data/splat.ply \
    --transforms brush_dataset/transforms.json \
    --out-map renders/coverage_residual.png \
    --report-json renders/coverage_report.json \
    --min-coverage 80.0 --strict
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import zlib
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ply_tomography as pt  # noqa: E402
import query_views as qv  # noqa: E402

_NEIGHBORS_26 = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
]


def _write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Zero-dependency pure-Python PNG writer for (H, W, 3) uint8 RGB arrays."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {arr.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw_rows = b"".join(b"\x00" + arr[row].tobytes() for row in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _draw_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: Tuple[int, int, int], width: int = 2) -> None:
    h, w, _ = img.shape
    x0, x1 = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
    y0, y1 = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
    if x1 < x0 or y1 < y0:
        return
    c = np.array(color, dtype=np.uint8)
    for t in range(width):
        yt, yb = min(h - 1, y0 + t), max(0, y1 - t)
        xl, xr = min(w - 1, x0 + t), max(0, x1 - t)
        img[yt, x0 : x1 + 1] = c
        img[yb, x0 : x1 + 1] = c
        img[y0 : y1 + 1, xl] = c
        img[y0 : y1 + 1, xr] = c


def _collect_visible_collections(root_col: bpy.types.Collection, visible: set[str]) -> None:
    if root_col.hide_render:
        return
    visible.add(root_col.name)
    for child in root_col.children:
        _collect_visible_collections(child, visible)


def _iter_render_visible_meshes(exclude_prefixes: Sequence[str]) -> List[bpy.types.Object]:
    """Return all MESH objects that are truly render-visible (checking BOTH object and
    parent collection `hide_render` flags so hidden reference splat collections cannot
    falsely inflate coverage).
    """
    vis_cols: set[str] = set()
    _collect_visible_collections(bpy.context.scene.collection, vis_cols)
    out: List[bpy.types.Object] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        if any(obj.name.startswith(pref) for pref in exclude_prefixes):
            continue
        if obj.users_collection and not any(c.name in vis_cols for c in obj.users_collection):
            continue
        out.append(obj)
    return out


def _build_combined_world_bvh(
    meshes: Sequence[bpy.types.Object],
) -> Tuple[Optional[BVHTree], Optional[Tuple[np.ndarray, np.ndarray]]]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    all_verts: List[Tuple[float, float, float]] = []
    all_polys: List[Tuple[int, ...]] = []
    bmin = np.array([math.inf, math.inf, math.inf], dtype=np.float64)
    bmax = np.array([-math.inf, -math.inf, -math.inf], dtype=np.float64)

    for obj in meshes:
        bm = bmesh.new()
        try:
            bm.from_object(obj, depsgraph)
            bm.transform(obj.matrix_world)
            bm.verts.ensure_lookup_table()
            base_idx = len(all_verts)
            for v in bm.verts:
                co = v.co
                all_verts.append((co.x, co.y, co.z))
                if co.x < bmin[0]:
                    bmin[0] = co.x
                if co.y < bmin[1]:
                    bmin[1] = co.y
                if co.z < bmin[2]:
                    bmin[2] = co.z
                if co.x > bmax[0]:
                    bmax[0] = co.x
                if co.y > bmax[1]:
                    bmax[1] = co.y
                if co.z > bmax[2]:
                    bmax[2] = co.z
            for f in bm.faces:
                if len(f.verts) >= 3:
                    all_polys.append(tuple(base_idx + v.index for v in f.verts))
        finally:
            bm.free()

    if not all_verts or not all_polys:
        return None, None
    return BVHTree.FromPolygons(all_verts, all_polys, all_triangles=False), (bmin, bmax)


def _voxelize_points(
    pts: np.ndarray,
    voxel_size: float,
    max_voxels: int = 160000,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deduplicate points onto a uniform 3D voxel grid so texture-dense surfaces do not
    bias coverage metrics. Automatically coarsens `voxel_size` if unique voxels exceed
    `max_voxels` to prevent memory blow-up on uncalibrated COLMAP scales.
    """
    eff_v = max(float(voxel_size), 1e-4)
    for _ in range(8):
        keys = np.floor(pts / eff_v).astype(np.int64)
        uniq_keys, inv = np.unique(keys, axis=0, return_inverse=True)
        if len(uniq_keys) <= max_voxels:
            # Compute exact mean point per voxel (or cell center)
            centers = (uniq_keys.astype(np.float64) + 0.5) * eff_v
            return uniq_keys, centers, eff_v
        scale_up = max(1.35, (len(uniq_keys) / float(max_voxels)) ** (1.0 / 3.0) * 1.1)
        eff_v *= scale_up
    uniq_keys = np.unique(np.floor(pts / eff_v).astype(np.int64), axis=0)
    return uniq_keys, (uniq_keys.astype(np.float64) + 0.5) * eff_v, eff_v


def _cluster_uncovered_voxels(
    uncovered_keys: np.ndarray,
    uncovered_centers: np.ndarray,
    min_cluster_voxels: int,
) -> List[Dict[str, Any]]:
    """Pure-Python 26-connected BFS clustering on integer voxel grid."""
    if len(uncovered_keys) == 0:
        return []

    coord_to_idx: Dict[Tuple[int, int, int], int] = {
        (int(k[0]), int(k[1]), int(k[2])): idx for idx, k in enumerate(uncovered_keys)
    }
    visited = set()
    clusters: List[Dict[str, Any]] = []

    for start_coord in coord_to_idx:
        if start_coord in visited:
            continue
        comp_indices: List[int] = []
        q = deque([start_coord])
        visited.add(start_coord)
        while q:
            cx, cy, cz = q.popleft()
            comp_indices.append(coord_to_idx[(cx, cy, cz)])
            for dx, dy, dz in _NEIGHBORS_26:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in coord_to_idx and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        if len(comp_indices) < min_cluster_voxels:
            continue
        pts = uncovered_centers[comp_indices]
        cmin = pts.min(axis=0)
        cmax = pts.max(axis=0)
        centroid = pts.mean(axis=0)
        # Pick the real uncovered voxel closest to centroid for robust query_views targeting
        nearest_idx = int(np.argmin(np.linalg.norm(pts - centroid[None, :], axis=1)))
        query_pt = pts[nearest_idx]
        clusters.append(
            {
                "voxel_count": int(len(comp_indices)),
                "bbox_min": [round(float(v), 4) for v in cmin.tolist()],
                "bbox_max": [round(float(v), 4) for v in cmax.tolist()],
                "bbox_size": [round(float(v), 4) for v in (cmax - cmin).tolist()],
                "center": [round(float(v), 4) for v in centroid.tolist()],
                "query_point": [round(float(v), 4) for v in query_pt.tolist()],
            }
        )

    clusters.sort(key=lambda c: c["voxel_count"], reverse=True)
    for rank, cl in enumerate(clusters, 1):
        cl["cluster_id"] = rank
    return clusters


def _point_in_frame_frustum(transforms_doc: dict, frame_idx: int, pt_xyz: Sequence[float]) -> bool:
    fr = transforms_doc["frames"][frame_idx]
    w = float(fr.get("w", transforms_doc["w"]))
    h = float(fr.get("h", transforms_doc["h"]))
    fl_x = float(fr.get("fl_x", transforms_doc["fl_x"]))
    fl_y = float(fr.get("fl_y", transforms_doc.get("fl_y", fl_x)))
    cx = float(fr.get("cx", transforms_doc.get("cx", w / 2.0)))
    cy = float(fr.get("cy", transforms_doc.get("cy", h / 2.0)))

    c2w = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
    w2c = np.linalg.inv(c2w)
    pc = w2c @ np.array([pt_xyz[0], pt_xyz[1], pt_xyz[2], 1.0], dtype=np.float64)
    if pc[2] >= -0.05:
        return False
    u = fl_x * (pc[0] / -pc[2]) + cx
    v = fl_y * (-pc[1] / -pc[2]) + cy
    return (0.04 * w <= u <= 0.96 * w) and (0.04 * h <= v <= 0.96 * h)


def _attach_query_views(
    clusters: List[Dict[str, Any]],
    transforms_path: Optional[Path],
    top_k: int = 3,
) -> None:
    if transforms_path is None or not transforms_path.is_file():
        return
    doc = json.loads(transforms_path.read_text(encoding="utf-8"))
    for cl in clusters:
        target = cl["query_point"]
        candidates = qv.find_nearest_views(transforms_path, target, top_k=max(top_k * 4, 12), min_view_cos=0.25)
        in_frustum = [c for c in candidates if _point_in_frame_frustum(doc, c["frame_index"], target)]
        chosen = (in_frustum if in_frustum else candidates)[:top_k]
        cl["suggested_views"] = [
            {
                "frame_index": int(v["frame_index"]),
                "file_path": v["file_path"],
                "resolved_path": v["resolved_path"],
                "distance_m": v["distance_m"],
                "angle_deg": v["angle_deg"],
                "in_frustum": bool(v in in_frustum),
            }
            for v in chosen
        ]


_PROTRUSION_SKIP_RE = re.compile(
    r"(exterior|sky|backdrop|glass|window|mirror|pane|rug|carpet|mat|curtain|drape)",
    re.IGNORECASE,
)


def _is_transparent_mesh(obj: bpy.types.Object) -> bool:
    for mat in obj.data.materials:
        if mat is None or not mat.use_nodes or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                tw = node.inputs.get("Transmission Weight")
                if tw is not None and float(tw.default_value) > 0.30:
                    return True
                al = node.inputs.get("Alpha")
                if al is not None and float(al.default_value) < 0.70:
                    return True
    return False


def _assembly_label(obj: bpy.types.Object) -> str:
    """Safe assembly grouping that never merges an entire zone root into one bucket."""
    p = obj.parent
    if p is not None and p.type == "EMPTY":
        p_base = p.name[:-5] if p.name.endswith("_Root") else p.name
        if obj.name.startswith(p_base + "_"):
            return p_base
        if p.parent is not None and not re.search(r"^(SCENE_ROOT|.*Zone.*_Root|Shell_Root|Kitchen_Root|Dining_Root|Seating_Root|MediaPC_Root|Bedroom.*_Root|Props_Root|Teacher_Root|Island_Root)$", p.name, re.IGNORECASE):
            return p_base
    if "_" in obj.name:
        return obj.name.split("_", 1)[0]
    return obj.name


def _sample_mesh_surface_points(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    eff_voxel: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic area-weighted triangulated barycentric surface sampling in world space."""
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        if len(mesh.polygons) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), 0.0
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.transform(bm, matrix=eval_obj.matrix_world, verts=bm.verts)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        verts = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float64)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces if len(f.verts) == 3], dtype=np.int32)
        bm.free()
    finally:
        eval_obj.to_mesh_clear()

    if len(tris) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), 0.0

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    valid = areas > 1e-8
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), 0.0

    v0, v1, v2 = v0[valid], v1[valid], v2[valid]
    areas = areas[valid]
    normals = cross[valid] / dbl_area[valid, None]
    total_area = float(areas.sum())

    n_samples = int(np.clip(round(total_area / max(eff_voxel * eff_voxel, 1e-6)), 16, 240))
    probs = areas / total_area
    chosen = rng.choice(len(areas), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    pts = w0[:, None] * v0[chosen] + w1[:, None] * v1[chosen] + w2[:, None] * v2[chosen]
    norms = normals[chosen]
    return pts, norms, total_area / float(n_samples)


def _build_camera_zbuffers(
    transforms_path: Path,
    centers: np.ndarray,
    max_cams: int = 24,
    grid_w: int = 128,
    grid_h: int = 96,
) -> List[Dict[str, Any]]:
    """Build fast vectorized 2D depth grids (Z-buffers) of 3DGS splat voxels for up to `max_cams` cameras."""
    doc = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = doc.get("frames", [])
    if not frames or len(centers) == 0:
        return []

    if len(frames) > max_cams:
        idxs = np.linspace(0, len(frames) - 1, max_cams).round().astype(int).tolist()
        sel_frames = [frames[i] for i in sorted(set(idxs))]
    else:
        sel_frames = list(frames)

    w_def = float(doc.get("w", 1280))
    h_def = float(doc.get("h", 720))
    fl_x_def = float(doc.get("fl_x", w_def * 0.85))
    fl_y_def = float(doc.get("fl_y", fl_x_def))
    cx_def = float(doc.get("cx", w_def * 0.5))
    cy_def = float(doc.get("cy", h_def * 0.5))

    zbufs: List[Dict[str, Any]] = []
    for fr in sel_frames:
        M = np.asarray(fr["transform_matrix"], dtype=np.float64)
        R_cw = M[:3, :3].T
        cam_pos = M[:3, 3]
        w = float(fr.get("w", w_def))
        h = float(fr.get("h", h_def))
        fl_x = float(fr.get("fl_x", fl_x_def))
        fl_y = float(fr.get("fl_y", fl_y_def))
        cx = float(fr.get("cx", cx_def))
        cy = float(fr.get("cy", cy_def))

        # NeRF / OpenGL camera convention: +X right, +Y up, -Z forward
        rel = centers - cam_pos[None, :]
        pc = rel @ R_cw.T
        depth = -pc[:, 2]
        in_front = depth > 0.05
        if not np.any(in_front):
            continue
        pc_f = pc[in_front]
        d_f = depth[in_front]
        u = fl_x * (pc_f[:, 0] / d_f) + cx
        v = cy - fl_y * (pc_f[:, 1] / d_f)
        in_img = (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        if not np.any(in_img):
            continue

        u_i = u[in_img]
        v_i = v[in_img]
        d_i = d_f[in_img]
        gx = np.clip((u_i * (grid_w / w)).astype(np.int32), 0, grid_w - 1)
        gy = np.clip((v_i * (grid_h / h)).astype(np.int32), 0, grid_h - 1)
        flat = gy * grid_w + gx

        # Vectorized anti-floater bin statistics: count, min1, min2 (2nd closest voxel ignores single floater!)
        order = np.argsort(flat, kind="mergesort")
        s_flat = flat[order]
        s_d = d_i[order]
        uniq, start_idx, counts = np.unique(s_flat, return_index=True, return_counts=True)

        cnt_grid = np.zeros((grid_h, grid_w), dtype=np.int32)
        z_front_grid = np.full((grid_h, grid_w), np.inf, dtype=np.float64)
        for u_bin, st, cnt in zip(uniq, start_idx, counts):
            by, bx = divmod(int(u_bin), grid_w)
            cnt_grid[by, bx] = int(cnt)
            vals = s_d[st : st + cnt]
            if cnt >= 4:
                z_front_grid[by, bx] = float(np.percentile(vals, 15))
            elif cnt >= 2:
                z_front_grid[by, bx] = float(np.partition(vals, 1)[1])
            else:
                z_front_grid[by, bx] = float(vals[0])

        zbufs.append(
            {
                "cam_pos": cam_pos,
                "R_cw": R_cw,
                "w": w,
                "h": h,
                "fl_x": fl_x,
                "fl_y": fl_y,
                "cx": cx,
                "cy": cy,
                "grid_w": grid_w,
                "grid_h": grid_h,
                "cnt_grid": cnt_grid,
                "z_front_grid": z_front_grid,
            }
        )
    return zbufs


def _audit_protrusion(
    meshes: Sequence[bpy.types.Object],
    bvh: BVHTree,
    centers: np.ndarray,
    transforms_path: Optional[Path],
    eff_voxel: float,
    dist_thresh: float,
    scene_diag: float,
    protrude_thresh_override: float = 0.0,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Bidirectional mesh->splat reverse precision and camera-ray free-space protrusion audit.

    Catches recessed cabinets/niches mistakenly modeled protruding into the room, oversized boxes,
    and phantom geometry sitting in front of true 3DGS surfaces along observed camera rays.
    """
    protrude_thresh = (
        float(protrude_thresh_override)
        if protrude_thresh_override > 0
        else max(1.5 * dist_thresh, 0.035 * scene_diag)
    )
    ray_margin = max(dist_thresh, 0.03 * scene_diag)
    max_behind = min(0.35 * scene_diag, max(6.0 * protrude_thresh, 1.5))

    if transforms_path is None or not transforms_path.is_file() or len(centers) == 0:
        return {
            "enabled": False,
            "reason": "transforms.json unavailable",
            "protrude_thresh": round(protrude_thresh, 5),
            "protruding_assembly_count": 0,
            "protruding_assemblies": [],
            "passed_protrusion_gate": True,
        }, np.empty((0, 3), dtype=np.float64)

    zbufs = _build_camera_zbuffers(transforms_path, centers, max_cams=24)
    if not zbufs:
        return {
            "enabled": False,
            "reason": "no valid camera Z-buffers",
            "protrude_thresh": round(protrude_thresh, 5),
            "protruding_assembly_count": 0,
            "protruding_assemblies": [],
            "passed_protrusion_gate": True,
        }, np.empty((0, 3), dtype=np.float64)

    min_cam_consensus = 2 if len(zbufs) >= 4 else 1
    self_hit_eps = max(1e-3, 0.25 * eff_voxel)
    min_protrude_area = (2.5 * eff_voxel) ** 2

    # Build C-speed Blender KDTree over voxelized solid splat centers
    kd = KDTree(len(centers))
    for i in range(len(centers)):
        kd.insert(Vector((float(centers[i, 0]), float(centers[i, 1]), float(centers[i, 2]))), i)
    kd.balance()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    rng = np.random.default_rng(42)

    # Aggregate per safe assembly label
    asm_stats: Dict[str, Dict[str, Any]] = {}
    magenta_pts: List[np.ndarray] = []

    for obj in meshes:
        if _PROTRUSION_SKIP_RE.search(obj.name) or _is_transparent_mesh(obj):
            continue
        pts, norms, pt_area = _sample_mesh_surface_points(obj, depsgraph, eff_voxel, rng)
        if len(pts) == 0:
            continue
        lbl = _assembly_label(obj)
        st = asm_stats.setdefault(
            lbl,
            {
                "assembly": lbl,
                "meshes": [],
                "observed_points": 0,
                "empty_points": 0,
                "protruding_points": 0,
                "observed_area": 0.0,
                "protruding_area": 0.0,
                "protrusion_depths": [],
            },
        )
        st["meshes"].append(obj.name)

        # Pre-filter nearest splat distance via KDTree
        d_m2s = np.empty(len(pts), dtype=np.float64)
        for i in range(len(pts)):
            _co, _idx, d = kd.find(Vector((float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2]))))
            d_m2s[i] = float(d) if d is not None else math.inf

        for i in range(len(pts)):
            p = pts[i]
            n = norms[i]
            is_empty = d_m2s[i] > protrude_thresh
            obs_cams = 0
            prot_votes = 0
            depths_i: List[float] = []

            for zb in zbufs:
                rel = p - zb["cam_pos"]
                dist = float(np.linalg.norm(rel))
                if dist < 0.08:
                    continue
                ray_dir = rel / dist
                # Only test surfaces facing the camera (ignore grazing/back faces)
                if float(np.dot(n, -ray_dir)) < 0.35:
                    continue
                pc = zb["R_cw"] @ rel
                z_p = -float(pc[2])
                if z_p <= 0.05:
                    continue
                u = zb["fl_x"] * (float(pc[0]) / z_p) + zb["cx"]
                v = zb["cy"] - zb["fl_y"] * (float(pc[1]) / z_p)
                if u < 0.03 * zb["w"] or u > 0.97 * zb["w"] or v < 0.03 * zb["h"] or v > 0.97 * zb["h"]:
                    continue

                # Check visibility (not occluded by another scene mesh in front of p)
                hit_loc, _hn, _hi, hit_dist = bvh.ray_cast(
                    Vector((float(zb["cam_pos"][0]), float(zb["cam_pos"][1]), float(zb["cam_pos"][2]))),
                    Vector((float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2]))),
                    dist,
                )
                if hit_loc is not None and hit_dist is not None and float(hit_dist) < dist - self_hit_eps:
                    continue

                obs_cams += 1
                if not is_empty:
                    # Confirmed observed & supported by nearby splat: no need to scan remaining cameras
                    break

                # O(1) 3x3 neighborhood lookup in camera Z-buffer for free-space violation
                gx = int(np.clip(u * (zb["grid_w"] / zb["w"]), 0, zb["grid_w"] - 1))
                gy = int(np.clip(v * (zb["grid_h"] / zb["h"]), 0, zb["grid_h"] - 1))
                y0, y1 = max(0, gy - 1), min(zb["grid_h"], gy + 2)
                x0, x1 = max(0, gx - 1), min(zb["grid_w"], gx + 2)
                sub_cnt = zb["cnt_grid"][y0:y1, x0:x1]
                sub_z = zb["z_front_grid"][y0:y1, x0:x1]
                valid_cells = sub_cnt > 0
                if not np.any(valid_cells):
                    continue
                # If ANY foreground splat sits at or in front of p + ray_margin, p is NOT protruding into free space
                if np.any(sub_z[valid_cells] <= z_p + ray_margin):
                    continue
                behind_mask = valid_cells & (sub_z > z_p + ray_margin) & (sub_z <= z_p + max_behind)
                if int(sub_cnt[behind_mask].sum()) >= 3:
                    prot_votes += 1
                    depths_i.append(float(np.min(sub_z[behind_mask]) - z_p))

            if obs_cams > 0:
                st["observed_points"] += 1
                st["observed_area"] += pt_area
                if is_empty:
                    st["empty_points"] += 1
                    if prot_votes >= min_cam_consensus:
                        st["protruding_points"] += 1
                        st["protruding_area"] += pt_area
                        st["protrusion_depths"].append(float(np.median(depths_i)))
                        magenta_pts.append(p)

    protruding_list: List[Dict[str, Any]] = []
    advisory_empty_list: List[Dict[str, Any]] = []
    for lbl, st in sorted(asm_stats.items()):
        obs = st["observed_points"]
        if obs == 0:
            continue
        p_ratio = st["protruding_points"] / float(obs)
        e_ratio = st["empty_points"] / float(obs)
        depths = st["protrusion_depths"]
        is_fail = (p_ratio >= 0.30) and (obs >= 12) and (st["protruding_area"] >= min_protrude_area)
        entry = {
            "assembly": lbl,
            "mesh_count": len(st["meshes"]),
            "observed_points": obs,
            "protruding_points": st["protruding_points"],
            "protruding_ratio": round(p_ratio, 3),
            "empty_ratio_advisory": round(e_ratio, 3),
            "protruding_area": round(float(st["protruding_area"]), 4),
            "median_protrusion_depth": round(float(np.median(depths)), 4) if depths else 0.0,
            "max_protrusion_depth": round(float(np.max(depths)), 4) if depths else 0.0,
            "status": "PROTRUDING_INTO_FREE_SPACE" if is_fail else "OK",
        }
        if is_fail:
            protruding_list.append(entry)
        elif e_ratio >= 0.45 and obs >= 12:
            advisory_empty_list.append(entry)

    protruding_list.sort(key=lambda r: (-r["protruding_ratio"], -r["median_protrusion_depth"]))
    mag_arr = np.vstack(magenta_pts) if magenta_pts else np.empty((0, 3), dtype=np.float64)
    return {
        "enabled": True,
        "cameras_used": len(zbufs),
        "min_cam_consensus": min_cam_consensus,
        "protrude_thresh": round(protrude_thresh, 5),
        "ray_margin": round(ray_margin, 5),
        "max_behind": round(max_behind, 4),
        "protruding_assembly_count": len(protruding_list),
        "passed_protrusion_gate": len(protruding_list) == 0,
        "protruding_assemblies": protruding_list,
        "empty_advisory_assemblies": advisory_empty_list[:10],
    }, mag_arr


def _render_residual_map(
    out_path: Path,
    centers: np.ndarray,
    covered: np.ndarray,
    clusters: Sequence[Dict[str, Any]],
    protruding_pts: Optional[np.ndarray] = None,
    panel_size: int = 560,
) -> None:
    """Render a 2-panel (Top-Down XY + Front XZ) Red/Green residual coverage PNG.

    Crucial invariant: green pixels are drawn FIRST, then red uncovered pixels are
    painted ON TOP so a covered ceiling/roof never hides missing furniture underneath.
    """
    if len(centers) == 0:
        _write_rgb_png(out_path, np.full((panel_size, panel_size * 2 + 12, 3), 18, dtype=np.uint8))
        return

    bmin = centers.min(axis=0)
    bmax = centers.max(axis=0)
    pad = 0.05 * np.maximum(bmax - bmin, 1e-3)
    lo = bmin - pad
    hi = bmax + pad

    def _project_panel(ax_u: int, ax_v: int) -> np.ndarray:
        img = np.full((panel_size, panel_size, 3), (16, 20, 28), dtype=np.uint8)
        span_u = max(float(hi[ax_u] - lo[ax_u]), 1e-4)
        span_v = max(float(hi[ax_v] - lo[ax_v]), 1e-4)
        scale = (panel_size - 24) / max(span_u, span_v)
        off_u = 12 + 0.5 * ((panel_size - 24) - span_u * scale)
        off_v = 12 + 0.5 * ((panel_size - 24) - span_v * scale)

        def to_px(u_arr: np.ndarray, v_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            px = np.clip(np.round(off_u + (u_arr - lo[ax_u]) * scale).astype(np.int32), 0, panel_size - 1)
            py = np.clip(np.round(panel_size - 1 - (off_v + (v_arr - lo[ax_v]) * scale)).astype(np.int32), 0, panel_size - 1)
            return px, py

        # 1) Paint covered voxels GREEN first
        if np.any(covered):
            gx, gy = to_px(centers[covered, ax_u], centers[covered, ax_v])
            img[gy, gx] = (46, 204, 113)

        # 2) Paint uncovered voxels RED on top (any uncovered voxel in column stays red!)
        uncov = ~covered
        if np.any(uncov):
            rx, ry = to_px(centers[uncov, ax_u], centers[uncov, ax_v])
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    img[np.clip(ry + dy, 0, panel_size - 1), np.clip(rx + dx, 0, panel_size - 1)] = (239, 68, 68)

        # 3) Paint protruding free-space mesh samples MAGENTA (217, 70, 239) on top!
        if protruding_pts is not None and len(protruding_pts) > 0:
            mx, my = to_px(protruding_pts[:, ax_u], protruding_pts[:, ax_v])
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    img[np.clip(my + dy, 0, panel_size - 1), np.clip(mx + dx, 0, panel_size - 1)] = (217, 70, 239)

        # 4) Draw yellow bounding boxes around top 12 unmodeled clusters
        for cl in clusters[:12]:
            cmin, cmax = cl["bbox_min"], cl["bbox_max"]
            ux0, vy0 = to_px(np.array([cmin[ax_u]]), np.array([cmax[ax_v]]))
            ux1, vy1 = to_px(np.array([cmax[ax_u]]), np.array([cmin[ax_v]]))
            _draw_rect(img, int(ux0[0]) - 2, int(vy0[0]) - 2, int(ux1[0]) + 2, int(vy1[0]) + 2, (250, 204, 21), width=2)

        return img

    p_xy = _project_panel(0, 1)
    p_xz = _project_panel(0, 2)
    divider = np.full((panel_size, 12, 3), (38, 48, 66), dtype=np.uint8)
    canvas = np.concatenate([p_xy, divider, p_xz], axis=1)
    _write_rgb_png(out_path, canvas)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Audit 3DGS-to-Blender surface coverage and cluster missing geometry.")
    parser.add_argument("--splat", type=Path, required=True, help="Path to Z-up 3DGS splat.ply")
    parser.add_argument("--transforms", type=Path, default=None, help="Optional transforms.json for automatic query_views linkage & parallax status")
    parser.add_argument("--up", choices=["Z", "Y"], default="Z")
    parser.add_argument("--min-opacity", type=float, default=0.40, help="Minimum Gaussian opacity to treat as solid surface")
    parser.add_argument("--max-scale-pct", type=float, default=95.0, help="Reject oversized background/floater splats above this scale percentile")
    parser.add_argument(
        "--bounds-mode",
        choices=["core_p02_p98", "scene_aabb_padded", "full"],
        default="core_p02_p98",
        help="Evaluation bounds: core_p02_p98 (catches unmodeled room halves while trimming sky), scene_aabb_padded, or full",
    )
    parser.add_argument("--roi-bbox", type=float, nargs=6, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    parser.add_argument("--roi-pad", type=float, default=0.5, help="Padding when --bounds-mode scene_aabb_padded")
    parser.add_argument("--voxel-size", type=float, default=0.0, help="Voxel grid size (0 = auto from scene diagonal / 110)")
    parser.add_argument("--dist-thresh", type=float, default=0.0, help="Max splat-to-mesh surface distance (0 = auto max(2.5*voxel, 0.025*diag))")
    parser.add_argument("--min-cluster-voxels", type=int, default=12, help="Minimum uncovered voxels to report a missing cluster")
    parser.add_argument("--max-cluster-voxels", type=int, default=120, help="Under --strict, fail if any single missing cluster >= this size")
    parser.add_argument("--min-coverage", type=float, default=80.0, help="Under --strict, fail if in-bounds coverage %% < this threshold")
    parser.add_argument("--exclude-prefix", default="Exterior_,Sky_,Backdrop_", help="Comma-separated mesh name prefixes excluded from coverage BVH")
    parser.add_argument("--out-map", type=Path, default=None, help="Output path for Red/Green 2-panel residual PNG")
    parser.add_argument("--report-json", type=Path, default=None, help="Output path for structured JSON coverage report")
    parser.add_argument("--no-low-parallax-advisory", action="store_true", help="Do not downgrade --strict when transforms.json reports degenerate_low_parallax")
    parser.add_argument(
        "--check-protrusion",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run reverse mesh->splat camera-ray free-space protrusion check (default: enabled)",
    )
    parser.add_argument("--protrude-thresh", type=float, default=0.0, help="Reverse mesh->splat distance threshold for protrusion check (0 = auto)")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if coverage, missing-cluster, or protrusion gate fails")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    exclude_prefixes = [s.strip() for s in args.exclude_prefix.split(",") if s.strip()]
    meshes = _iter_render_visible_meshes(exclude_prefixes)
    bvh, mesh_bounds = _build_combined_world_bvh(meshes)
    if bvh is None or mesh_bounds is None:
        print("[COVERAGE_AUDIT] ERROR: No render-visible mesh polygons found in .blend.")
        return 1

    arr = pt.load_binary_ply_memmap(args.splat.resolve())
    x, y, z = pt.extract_zup_coords(arr, args.up)
    pts_all = np.stack([x, y, z], axis=1).astype(np.float64)
    finite = np.isfinite(pts_all).all(axis=1)
    op = pt._sigmoid(np.asarray(arr["opacity"], dtype=np.float32))
    mask = finite & (op >= args.min_opacity)

    # Filter oversized sky/background/floater Gaussians by max scale percentile
    names = set(arr.dtype.names or ())
    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        max_sc = np.maximum.reduce(
            [
                np.exp(np.clip(np.asarray(arr["scale_0"], dtype=np.float32), -20, 10)),
                np.exp(np.clip(np.asarray(arr["scale_1"], dtype=np.float32), -20, 10)),
                np.exp(np.clip(np.asarray(arr["scale_2"], dtype=np.float32), -20, 10)),
            ]
        )
        if np.any(mask):
            sc_cap = float(np.percentile(max_sc[mask], args.max_scale_pct))
            mask = mask & (max_sc <= sc_cap)

    solid_pts = pts_all[mask]
    if len(solid_pts) < 10:
        print("[COVERAGE_AUDIT] ERROR: Too few solid splat points after opacity/scale filtering.")
        return 1

    # Compute robust diagonal from p05..p95 of solid splats
    p05 = np.percentile(solid_pts, 5, axis=0)
    p95 = np.percentile(solid_pts, 95, axis=0)
    scene_diag = max(float(np.linalg.norm(p95 - p05)), 1e-3)

    # Determine evaluation bounds (in-bounds ROI vs global)
    if args.roi_bbox is not None:
        bmin = np.array([args.roi_bbox[0], args.roi_bbox[2], args.roi_bbox[4]], dtype=np.float64)
        bmax = np.array([args.roi_bbox[1], args.roi_bbox[3], args.roi_bbox[5]], dtype=np.float64)
    elif args.bounds_mode == "scene_aabb_padded":
        bmin = mesh_bounds[0] - float(args.roi_pad)
        bmax = mesh_bounds[1] + float(args.roi_pad)
    elif args.bounds_mode == "core_p02_p98":
        bmin = np.percentile(solid_pts, 2, axis=0)
        bmax = np.percentile(solid_pts, 98, axis=0)
    else:
        bmin = solid_pts.min(axis=0)
        bmax = solid_pts.max(axis=0)

    voxel_size = args.voxel_size if args.voxel_size > 0 else scene_diag / 110.0
    uniq_keys, centers, eff_voxel = _voxelize_points(solid_pts, voxel_size)
    dist_thresh = args.dist_thresh if args.dist_thresh > 0 else max(2.5 * eff_voxel, 0.025 * scene_diag)

    # Query exact nearest surface distance against single combined world BVHTree
    dists = np.empty(len(centers), dtype=np.float64)
    for i in range(len(centers)):
        hit = bvh.find_nearest(Vector((float(centers[i, 0]), float(centers[i, 1]), float(centers[i, 2]))))
        dists[i] = float(hit[3]) if hit[0] is not None else math.inf

    in_bounds = np.all((centers >= bmin[None, :]) & (centers <= bmax[None, :]), axis=1)
    covered_all = dists <= dist_thresh
    global_cov_pct = 100.0 * float(np.sum(covered_all)) / max(len(centers), 1)

    ib_keys = uniq_keys[in_bounds]
    ib_centers = centers[in_bounds]
    ib_covered = covered_all[in_bounds]
    ib_dists = dists[in_bounds]
    in_bounds_cov_pct = 100.0 * float(np.sum(ib_covered)) / max(len(ib_centers), 1)

    uncov_mask = ~ib_covered
    clusters = _cluster_uncovered_voxels(ib_keys[uncov_mask], ib_centers[uncov_mask], args.min_cluster_voxels)
    total_ib = max(len(ib_centers), 1)
    for cl in clusters:
        cl["surface_fraction_pct"] = round(100.0 * cl["voxel_count"] / total_ib, 2)

    _attach_query_views(clusters, args.transforms.resolve() if args.transforms else None, top_k=3)

    # Reverse mesh->splat free-space protrusion check (catches recessed cabinets modeled as protruding!)
    if args.check_protrusion:
        protrusion_report, magenta_pts = _audit_protrusion(
            meshes=meshes,
            bvh=bvh,
            centers=centers,
            transforms_path=args.transforms.resolve() if args.transforms else None,
            eff_voxel=eff_voxel,
            dist_thresh=dist_thresh,
            scene_diag=scene_diag,
            protrude_thresh_override=args.protrude_thresh,
        )
    else:
        protrusion_report = {
            "enabled": False,
            "reason": "disabled via --no-check-protrusion",
            "protruding_assembly_count": 0,
            "protruding_assemblies": [],
            "passed_protrusion_gate": True,
        }
        magenta_pts = np.empty((0, 3), dtype=np.float64)

    if args.out_map is not None:
        _render_residual_map(args.out_map.resolve(), ib_centers, ib_covered, clusters, protruding_pts=magenta_pts)

    # Check parallax advisory status from transforms.json
    parallax_status = "unknown"
    advisory_only = False
    if args.transforms is not None and args.transforms.is_file():
        tdoc = json.loads(args.transforms.read_text(encoding="utf-8"))
        parallax_status = str(tdoc.get("parallax_health", {}).get("status", "unknown"))
        if parallax_status == "degenerate_low_parallax" and not args.no_low_parallax_advisory:
            advisory_only = True

    largest_cluster = clusters[0]["voxel_count"] if clusters else 0
    protrusion_failed = not bool(protrusion_report.get("passed_protrusion_gate", True))
    gate_failed = (in_bounds_cov_pct < args.min_coverage) or (largest_cluster >= args.max_cluster_voxels) or protrusion_failed
    strict_failed = bool(args.strict and gate_failed and not advisory_only)

    report = {
        "splat": str(args.splat.resolve()),
        "audited_meshes": len(meshes),
        "solid_splat_points": int(len(solid_pts)),
        "total_voxels": int(len(centers)),
        "in_bounds_voxels": int(len(ib_centers)),
        "voxel_size": round(float(eff_voxel), 5),
        "dist_thresh": round(float(dist_thresh), 5),
        "bounds_mode": args.bounds_mode,
        "parallax_status": parallax_status,
        "advisory_only": advisory_only,
        "in_bounds_coverage_pct": round(in_bounds_cov_pct, 2),
        "global_coverage_pct": round(global_cov_pct, 2),
        "median_surface_dist": round(float(np.median(ib_dists)), 5) if len(ib_dists) else 0.0,
        "p90_surface_dist": round(float(np.percentile(ib_dists, 90)), 5) if len(ib_dists) else 0.0,
        "unmodeled_cluster_count": len(clusters),
        "largest_cluster_voxels": int(largest_cluster),
        "protrusion_audit": protrusion_report,
        "passed_gate": not gate_failed,
        "out_map": str(args.out_map.resolve()) if args.out_map else None,
        "unmodeled_clusters": clusters[:20],
    }

    if args.report_json is not None:
        rp = args.report_json.resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        mode_tag = " [ADVISORY: low-parallax]" if advisory_only else ""
        n_prot = int(protrusion_report.get("protruding_assembly_count", 0))
        print(
            f"[COVERAGE_AUDIT]{mode_tag} meshes={len(meshes)} | "
            f"in_bounds={in_bounds_cov_pct:.1f}% (global={global_cov_pct:.1f}%) | "
            f"voxel={eff_voxel:.4f} thresh={dist_thresh:.4f} | "
            f"missing_clusters={len(clusters)} (largest={largest_cluster} vox) | "
            f"protruding_assemblies={n_prot}"
        )
        for cl in clusters[:10]:
            views = cl.get("suggested_views", [])
            v_str = f"frame={views[0]['frame_index']} ({views[0]['file_path']})" if views else "no-view"
            print(
                f"  #{cl['cluster_id']:2d} [{cl['voxel_count']:4d} vox / {cl['surface_fraction_pct']:4.1f}%] "
                f"center={cl['center']} size={cl['bbox_size']} -> {v_str}"
            )
        for pa in protrusion_report.get("protruding_assemblies", [])[:10]:
            print(
                f"  [PROTRUDING] {pa['assembly']:24s} | ratio={pa['protruding_ratio']:.2f} "
                f"({pa['protruding_points']}/{pa['observed_points']} pts) "
                f"med_depth={pa['median_protrusion_depth']:.3f} max_depth={pa['max_protrusion_depth']:.3f}"
            )

    return 1 if strict_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
