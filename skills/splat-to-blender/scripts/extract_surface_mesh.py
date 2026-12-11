#!/usr/bin/env python3
"""P2: 3DGS Surface Mesh Extraction & Per-Object Plane-Snap Alignment Solver.

Two complementary capabilities that tighten geometry to < 1 cm against the 3DGS
splat field (directly eliminating P0 texture double-edge ghosting):

  1. Surface Mesh Extraction (`--out-mesh surface_mesh.ply`):
     Filters high-opacity, compact Gaussians from `splat.ply`, splats weighted
     occupancy onto a smooth 3D voxel grid, runs `skimage.measure.marching_cubes`,
     transfers nearest-Gaussian RGB vertex colors via `cKDTree`, and writes a
     clean binary `.ply` reference surface mesh.

  2. Per-Object Plane-Snap Alignment (`--blend <scene.blend> --snap-json <out.json>`):
     Run inside Blender (`blender --background --python extract_surface_mesh.py -- ...`)
     OR pass `--boxes-json` in standalone Python. For each target mesh's world-space
     AABB faces (`-X, +X, -Y, +Y, -Z, +Z`), measures the robust median signed normal
     offset to dense high-opacity 3DGS surface points within a local corridor
     (`±search_margin`), producing exact millimeter-level plane-snap recommendations
     and (optionally) saving a plane-snapped `.blend` (`--apply-snap-out`).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ply_tomography import extract_zup_coords, load_binary_ply_memmap  # noqa: E402

SH_C0 = 0.28209479177387814


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def load_dense_surface_points(
    splat_ply: Path,
    up_axis: str = "Z",
    min_opacity: float = 0.45,
    max_scale_percentile: float = 92.0,
    clip_percentile: float = 99.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pts_xyz [N,3], opacity [N], rgb_u8 [N,3])` for solid surface Gaussians."""
    arr = load_binary_ply_memmap(splat_ply)
    x, y, z = extract_zup_coords(arr, up_axis=up_axis)
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    names = arr.dtype.names or ()

    valid = np.isfinite(pts).all(axis=1)
    if "opacity" in names:
        op = _sigmoid(arr["opacity"].astype(np.float32))
        valid &= op >= float(min_opacity)
    else:
        op = np.ones(len(pts), dtype=np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        smax = np.maximum(
            np.maximum(np.exp(arr["scale_0"].astype(np.float32)), np.exp(arr["scale_1"].astype(np.float32))),
            np.exp(arr["scale_2"].astype(np.float32)),
        )
        if np.any(valid):
            s_cap = float(np.percentile(smax[valid], max_scale_percentile))
            valid &= smax <= s_cap

    pts_f = pts[valid]
    op_f = op[valid]

    # Core spatial clip to discard distant background floaters
    if len(pts_f) > 50 and clip_percentile < 100.0:
        lo_p = (100.0 - clip_percentile) * 0.5
        hi_p = 100.0 - lo_p
        lo = np.percentile(pts_f, lo_p, axis=0)
        hi = np.percentile(pts_f, hi_p, axis=0)
        in_core = np.all((pts_f >= lo) & (pts_f <= hi), axis=1)
        if int(np.sum(in_core)) > 50:
            pts_f = pts_f[in_core]
            op_f = op_f[in_core]
            valid_idx = np.flatnonzero(valid)[in_core]
        else:
            valid_idx = np.flatnonzero(valid)
    else:
        valid_idx = np.flatnonzero(valid)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(names):
        dc0 = arr["f_dc_0"][valid_idx].astype(np.float32)
        dc1 = arr["f_dc_1"][valid_idx].astype(np.float32)
        dc2 = arr["f_dc_2"][valid_idx].astype(np.float32)
        rgb = np.clip(0.5 + SH_C0 * np.stack([dc0, dc1, dc2], axis=1), 0.0, 1.0)
        rgb_u8 = (rgb * 255.0).astype(np.uint8)
    elif {"red", "green", "blue"}.issubset(names):
        rgb_u8 = np.stack(
            [arr["red"][valid_idx], arr["green"][valid_idx], arr["blue"][valid_idx]],
            axis=1,
        ).astype(np.uint8)
    else:
        rgb_u8 = np.full((len(pts_f), 3), 185, dtype=np.uint8)

    return pts_f, op_f, rgb_u8


def write_binary_mesh_ply(
    out_path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    rgb_u8: np.ndarray,
) -> None:
    """Write a compact binary little-endian triangle mesh PLY with per-vertex RGB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    v_buf = np.empty(len(verts), dtype=v_dtype)
    v_buf["x"] = verts[:, 0].astype(np.float32)
    v_buf["y"] = verts[:, 1].astype(np.float32)
    v_buf["z"] = verts[:, 2].astype(np.float32)
    v_buf["red"] = rgb_u8[:, 0]
    v_buf["green"] = rgb_u8[:, 1]
    v_buf["blue"] = rgb_u8[:, 2]

    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_buf = np.empty(len(faces), dtype=f_dtype)
    f_buf["n"] = 3
    f_buf["i0"] = faces[:, 0].astype(np.int32)
    f_buf["i1"] = faces[:, 1].astype(np.int32)
    f_buf["i2"] = faces[:, 2].astype(np.int32)

    with open(out_path, "wb") as fh:
        fh.write(header)
        fh.write(v_buf.tobytes())
        fh.write(f_buf.tobytes())


def extract_marching_cubes_surface(
    pts: np.ndarray,
    opacity: np.ndarray,
    rgb_u8: np.ndarray,
    out_ply: Path,
    voxel_size: float = 0.03,
    sigma_voxels: float = 1.1,
    iso_quantile: float = 0.35,
    max_grid_dim: int = 240,
) -> Dict[str, Any]:
    """Build a Gaussian-smoothed 3D occupancy grid and extract a vertex-colored surface PLY."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    if len(pts) < 16:
        raise ValueError(f"Too few dense splat points ({len(pts)}) for surface extraction.")

    bmin = pts.min(axis=0) - 3.0 * voxel_size
    bmax = pts.max(axis=0) + 3.0 * voxel_size
    span = np.maximum(bmax - bmin, 1e-4)

    eff_voxel = max(float(voxel_size), float(np.max(span) / max_grid_dim))
    dims = np.ceil(span / eff_voxel).astype(np.int32) + 2
    dims = np.clip(dims, 8, max_grid_dim + 4)

    ijk = np.floor((pts - bmin) / eff_voxel).astype(np.int32)
    ijk = np.clip(ijk, 1, dims - 2)

    grid = np.zeros(tuple(int(d) for d in dims), dtype=np.float32)
    np.add.at(grid, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), opacity.astype(np.float32))

    # Clamp extreme density spikes before smoothing so walls and furniture share one iso-level
    nz = grid[grid > 0.0]
    cap = float(np.percentile(nz, 90)) if len(nz) else 1.0
    grid = np.minimum(grid, max(cap, 1e-4))
    smooth = gaussian_filter(grid, sigma=float(sigma_voxels))

    nz_s = smooth[smooth > 1e-5]
    if len(nz_s) < 8:
        raise RuntimeError("Smoothed 3DGS occupancy grid is empty.")
    iso = float(np.quantile(nz_s, np.clip(iso_quantile, 0.05, 0.90)))
    iso = max(iso, 1e-4)

    verts_ijk, faces, _normals, _vals = marching_cubes(smooth, level=iso)
    verts_world = bmin[None, :] + verts_ijk * eff_voxel

    tree = cKDTree(pts)
    _, nn_idx = tree.query(verts_world, k=1, workers=-1)
    v_rgb = rgb_u8[nn_idx]

    write_binary_mesh_ply(out_ply, verts_world, faces, v_rgb)
    return {
        "out_mesh": str(out_ply.resolve()),
        "input_points": int(len(pts)),
        "grid_dims": [int(d) for d in dims],
        "voxel_size": round(eff_voxel, 5),
        "iso_level": round(iso, 5),
        "vertices": int(len(verts_world)),
        "faces": int(len(faces)),
    }


def compute_object_plane_snaps(
    pts: np.ndarray,
    boxes: List[Dict[str, Any]],
    search_margin: float = 0.12,
    inset_frac: float = 0.10,
    min_face_pts: int = 25,
    max_shift: float = 0.10,
) -> List[Dict[str, Any]]:
    """Measure exact signed normal offsets from each object's 6 AABB faces to dense 3DGS points.

    For each face (e.g. `+X` face at `x = xmax`), selects 3DGS points whose tangential
    coords lie strictly inside the inset face footprint and whose normal coord lies in
    `[face - search_margin, face + search_margin]`. The robust median signed offset
    tells us how far the 3DGS surface actually sits from the modeled face!
    """
    results: List[Dict[str, Any]] = []
    for box in boxes:
        name = str(box["name"])
        bmin = np.asarray(box["min"], dtype=np.float32)
        bmax = np.asarray(box["max"], dtype=np.float32)
        size = np.maximum(bmax - bmin, 1e-4)

        # Quick coarse box cull before per-face checks
        coarse = np.all((pts >= bmin - search_margin) & (pts <= bmax + search_margin), axis=1)
        local = pts[coarse]

        face_deltas: Dict[str, Optional[float]] = {}
        face_counts: Dict[str, int] = {}

        for axis, axis_name in ((0, "x"), (1, "y"), (2, "z")):
            t1, t2 = (axis + 1) % 3, (axis + 2) % 3
            pad1 = size[t1] * inset_frac
            pad2 = size[t2] * inset_frac
            in_tan = (
                (local[:, t1] >= bmin[t1] + pad1)
                & (local[:, t1] <= bmax[t1] - pad1)
                & (local[:, t2] >= bmin[t2] + pad2)
                & (local[:, t2] <= bmax[t2] - pad2)
            )
            sub = local[in_tan]
            for side, f_val in (("min", float(bmin[axis])), ("max", float(bmax[axis]))):
                key = f"{axis_name}_{side}"
                if len(sub) == 0:
                    face_deltas[key] = None
                    face_counts[key] = 0
                    continue
                d = sub[:, axis] - f_val
                near = d[np.abs(d) <= search_margin]
                face_counts[key] = int(len(near))
                if len(near) >= min_face_pts:
                    face_deltas[key] = round(float(np.median(near)), 4)
                else:
                    face_deltas[key] = None

        # Combine opposite face deltas into a recommended rigid shift (prefer highest-support face)
        rec_shift = [0.0, 0.0, 0.0]
        for axis, axis_name in ((0, "x"), (1, "y"), (2, "z")):
            d_min = face_deltas[f"{axis_name}_min"]
            d_max = face_deltas[f"{axis_name}_max"]
            c_min = face_counts[f"{axis_name}_min"]
            c_max = face_counts[f"{axis_name}_max"]
            if d_min is not None and d_max is not None:
                # If both faces shifted in the same direction, average weighted by support;
                # if they shifted oppositely (pure thickness diff), use stronger-observed exposed face
                if d_min * d_max >= 0.0:
                    raw_s = (d_min * c_min + d_max * c_max) / max(c_min + c_max, 1)
                else:
                    raw_s = d_max if c_max >= c_min else d_min
            elif d_max is not None:
                raw_s = d_max
            elif d_min is not None:
                raw_s = d_min
            else:
                raw_s = 0.0
            rec_shift[axis] = round(float(np.clip(raw_s, -max_shift, max_shift)), 4)

        results.append({
            "name": name,
            "size": [round(float(v), 4) for v in size],
            "face_deltas": face_deltas,
            "face_counts": face_counts,
            "recommended_shift": rec_shift,
            "shift_norm_xy": round(float(np.hypot(rec_shift[0], rec_shift[1])), 4),
        })

    results.sort(key=lambda r: r["shift_norm_xy"], reverse=True)
    return results


def _extract_blend_boxes(
    blend_path: Path,
    include_pattern: Optional[str] = None,
    skip_pattern: str = r"^(Exterior_|Sky_|Backdrop_|Floor|Ceiling|Wall_)",
) -> Tuple[List[Dict[str, Any]], Any]:
    import bpy
    from mathutils import Vector

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    bpy.context.view_layer.update()
    inc_re = re.compile(include_pattern) if include_pattern else None
    skip_re = re.compile(skip_pattern) if skip_pattern else None

    boxes: List[Dict[str, Any]] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or obj.hide_viewport:
            continue
        if inc_re and not inc_re.search(obj.name):
            continue
        if not inc_re and skip_re and skip_re.search(obj.name):
            continue
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        xs = [c.x for c in corners]
        ys = [c.y for c in corners]
        zs = [c.z for c in corners]
        boxes.append({
            "name": obj.name,
            "min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
        })
    return boxes, bpy


def _parse_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="P2: Extract 3DGS Marching-Cubes reference surface PLY and solve per-object plane-snap offsets."
    )
    parser.add_argument("--splat", type=Path, required=True, help="3DGS binary splat.ply")
    parser.add_argument("--up", default="Z", choices=["Z", "Y"])
    parser.add_argument("--min-opacity", type=float, default=0.45)
    parser.add_argument("--out-mesh", type=Path, default=None, help="Output watertight surface mesh .ply")
    parser.add_argument("--voxel-size", type=float, default=0.03)
    parser.add_argument("--sigma-voxels", type=float, default=1.1)
    parser.add_argument("--iso-quantile", type=float, default=0.35)
    parser.add_argument("--blend", type=Path, default=None, help="Blender .blend file for per-object plane-snap audit")
    parser.add_argument("--boxes-json", type=Path, default=None, help="Standalone JSON list of {name, min, max} boxes")
    parser.add_argument("--include-pattern", type=str, default=None)
    parser.add_argument("--skip-pattern", type=str, default=r"^(Exterior_|Sky_|Backdrop_|Floor|Ceiling|Wall_)")
    parser.add_argument("--search-margin", type=float, default=0.12)
    parser.add_argument("--min-face-pts", type=int, default=25)
    parser.add_argument("--max-shift", type=float, default=0.10)
    parser.add_argument("--snap-json", type=Path, default=None, help="Write per-object plane-snap report JSON")
    parser.add_argument("--apply-snap-out", type=Path, default=None, help="Save plane-snapped .blend (requires --blend)")
    parser.add_argument("--snap-z", action="store_true", help="Also apply Z shift when saving --apply-snap-out (default: XY only)")
    parser.add_argument("--min-apply-shift", type=float, default=0.015, help="Only apply XY snap when shift >= threshold")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv if argv is not None else _parse_argv())

    pts, op, rgb_u8 = load_dense_surface_points(
        args.splat.expanduser().resolve(),
        up_axis=args.up,
        min_opacity=args.min_opacity,
    )
    summary: Dict[str, Any] = {
        "splat": str(args.splat.expanduser().resolve()),
        "dense_surface_points": int(len(pts)),
    }

    if args.out_mesh is not None:
        summary["surface_mesh"] = extract_marching_cubes_surface(
            pts=pts,
            opacity=op,
            rgb_u8=rgb_u8,
            out_ply=args.out_mesh.expanduser().resolve(),
            voxel_size=args.voxel_size,
            sigma_voxels=args.sigma_voxels,
            iso_quantile=args.iso_quantile,
        )

    snaps: List[Dict[str, Any]] = []
    bpy_mod = None
    if args.blend is not None:
        boxes, bpy_mod = _extract_blend_boxes(
            args.blend.expanduser().resolve(),
            include_pattern=args.include_pattern,
            skip_pattern=args.skip_pattern,
        )
        snaps = compute_object_plane_snaps(
            pts=pts,
            boxes=boxes,
            search_margin=args.search_margin,
            min_face_pts=args.min_face_pts,
            max_shift=args.max_shift,
        )
    elif args.boxes_json is not None:
        boxes = json.loads(args.boxes_json.read_text(encoding="utf-8"))
        snaps = compute_object_plane_snaps(
            pts=pts,
            boxes=boxes,
            search_margin=args.search_margin,
            min_face_pts=args.min_face_pts,
            max_shift=args.max_shift,
        )

    if snaps:
        summary["plane_snap_count"] = len(snaps)
        summary["top_misaligned"] = snaps[:10]
        if args.snap_json is not None:
            args.snap_json.parent.mkdir(parents=True, exist_ok=True)
            args.snap_json.write_text(json.dumps(snaps, indent=2) + "\n", encoding="utf-8")
            summary["snap_json"] = str(args.snap_json.resolve())

        if args.apply_snap_out is not None and bpy_mod is not None:
            applied = 0
            for item in snaps:
                dx, dy, dz = item["recommended_shift"]
                if np.hypot(dx, dy) < float(args.min_apply_shift) and not (args.snap_z and abs(dz) >= float(args.min_apply_shift)):
                    continue
                obj = bpy_mod.data.objects.get(item["name"])
                if obj is None:
                    continue
                obj.location.x += float(dx)
                obj.location.y += float(dy)
                if args.snap_z:
                    obj.location.z += float(dz)
                applied += 1
            out_b = args.apply_snap_out.expanduser().resolve()
            out_b.parent.mkdir(parents=True, exist_ok=True)
            bpy_mod.ops.wm.save_as_mainfile(filepath=str(out_b))
            summary["applied_snaps"] = applied
            summary["snapped_blend"] = str(out_b)

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        if "surface_mesh" in summary:
            sm = summary["surface_mesh"]
            print(f"[P2-MESH] {sm['out_mesh']} | verts={sm['vertices']} faces={sm['faces']} voxel={sm['voxel_size']}")
        if snaps:
            print(f"[P2-SNAP] audited={len(snaps)} objects; top-5 XY offsets:")
            for item in snaps[:5]:
                print(f"  - {item['name']}: shift={item['recommended_shift']} (xy={item['shift_norm_xy']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
