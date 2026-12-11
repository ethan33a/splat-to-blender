#!/usr/bin/env python3
"""Blender 5.2+ Deterministic Physical Support, Gravity & Static Equilibrium Auditor (`physics_audit.py`).

Checks every render-visible furniture assembly and prop in `<scene>.blend` against
first-principles static-equilibrium laws under gravity (-Z):
  1. Grounding / Anti-Levitation: casts micro-penetration-safe downward (-Z) rays
     from area-uniform bottom-face samples onto cached per-object world BVHTrees.
     Flags floating/ungrounded objects (`FLOATING_NO_SUPPORT`, `FLOATING_GAP`).
  2. Static Equilibrium / Center-of-Mass Over Support Polygon: computes exact
     signed-tetrahedron 3D Center of Mass (fallback: area-weighted) and signed 2D
     distance to the support contact convex hull (handling 1-pt, 2-pt, and >=3-pt
     polygons), plus flat-base overhang fraction and horizontal bracing raycheck
     for leaning cushions/pillows. Flags tipping/overhanging props
     (`TIPPING_COM_OUTSIDE_SUPPORT`, `OVERHANG_UNSTABLE`).
  3. Wall-Mounted & Ceiling-Hung Fixture Verification: checks horizontal +-X/+-Y
     wall attachment for TVs/ACs/mirrors/chalkboards/shelves and upward +Z ceiling
     attachment for pendant lamps/beams.
  4. Smart Rigid-Assembly Grouping: groups via explicit non-zone-root parent Empty
     first, then spatially connected same-prefix siblings (never merging standalone
     props like Bowl/Carafe/Bottle/Book/Cushion), with internal connectivity check.

Usage:
  blender -b scene.blend -P scripts/physics_audit.py -- \
    --report-json renders/physics_report.json --strict
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

_SHELL_PATTERNS = re.compile(
    r"(^|_)(floor|ceiling|wall|roof|awning|hearth|exterior|sky|backdrop|hallway|window|curtain|"
    r"door|threshold|parapet|railing|railglass|dado|sill|counter_granite|counter_base|"
    r"backcabinet|kitchen_floor|kitchen_wall|kitchen_ceiling|terrace_post|"
    r"northwindow|rug|mullion|pier)",
    re.IGNORECASE,
)

_WALL_MOUNT_PATTERNS = re.compile(
    r"(^|_)(ac_unit|wall_tv|flatscreen|mirror|sconce|chalkboard|alphabet|numberboard|"
    r"corkboard|map|paper|clock|mantel|alcoveshelf|southalcoveshelf|artframe|"
    r"botanicalframe|blind|headboard|recessed|displaycabinet|builtin|niche|frame)(_|$|[0-9])",
    re.IGNORECASE,
)

_CEILING_HUNG_PATTERNS = re.compile(
    r"(^|_)(pendantlamp|chandelier|ceiling_beam|hanginglamp)(_|$|[0-9])",
    re.IGNORECASE,
)

_STANDALONE_PROP_PATTERNS = re.compile(
    r"(bowl|carafe|bottle|tumbler|cup|mug|jar|candle|onion|orange|apple|lemon|"
    r"fruit|book(?!shelf|case)|pillow|cushion|pot|saucer|laptop|tablet(?!op)|keyboard(?!desk|cart|stand)|carton|"
    r"mitt|tray|rollingpin|lid|platter|toy|paper|gamestack|bonsai)",
    re.IGNORECASE,
)

_ZONE_ROOT_RE = re.compile(r"^(SCENE_ROOT|.*_Root)$")


def _collect_visible_collections(root_col: bpy.types.Collection, visible: Set[str]) -> None:
    if root_col.hide_render:
        return
    visible.add(root_col.name)
    for child in root_col.children:
        _collect_visible_collections(child, visible)


def _iter_visible_meshes() -> List[bpy.types.Object]:
    vis_cols: Set[str] = set()
    _collect_visible_collections(bpy.context.scene.collection, vis_cols)
    out: List[bpy.types.Object] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        if obj.users_collection and not any(c.name in vis_cols for c in obj.users_collection):
            continue
        out.append(obj)
    return out


class _MeshCache:
    """Evaluated world-space geometry, BVHTree, AABB, and triangulated data for one mesh."""

    __slots__ = ("obj", "name", "col_name", "bvh", "bmin", "bmax", "verts", "tris")

    def __init__(self, obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> None:
        self.obj = obj
        self.name = obj.name
        self.col_name = obj.users_collection[0].name if obj.users_collection else "Scene"
        bm = bmesh.new()
        try:
            bm.from_object(obj, depsgraph)
            bm.transform(obj.matrix_world)
            bmesh.ops.triangulate(bm, faces=bm.faces)
            bm.verts.ensure_lookup_table()
            self.verts = np.array([(v.co.x, v.co.y, v.co.z) for v in bm.verts], dtype=np.float64)
            self.tris = np.array([[v.index for v in f.verts] for f in bm.faces if len(f.verts) == 3], dtype=np.int32)
            self.bvh = BVHTree.FromBMesh(bm)
        finally:
            bm.free()

        if len(self.verts) > 0:
            self.bmin = self.verts.min(axis=0)
            self.bmax = self.verts.max(axis=0)
        else:
            self.bmin = np.zeros(3, dtype=np.float64)
            self.bmax = np.zeros(3, dtype=np.float64)


def _aabb_gap(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    d = np.maximum(0.0, np.maximum(a_min - b_max, b_min - a_max))
    return float(np.linalg.norm(d))


def _is_zone_or_scene_root(obj: bpy.types.Object) -> bool:
    if obj.name == "SCENE_ROOT":
        return True
    # Zone roots are direct children of SCENE_ROOT (or scene) with type EMPTY and end in _Root
    if obj.type == "EMPTY" and (obj.parent is None or obj.parent.name == "SCENE_ROOT"):
        return True
    return False


def _find_assembly_empty(obj: bpy.types.Object) -> Optional[bpy.types.Object]:
    """Return the nearest non-zone-root ancestor Empty (e.g., CoffeeTable_Root, GrandPiano_Root)."""
    cur = obj.parent
    while cur is not None:
        if cur.type == "EMPTY" and not _is_zone_or_scene_root(cur):
            return cur
        cur = cur.parent
    return None


def _group_assemblies(caches: Sequence[_MeshCache], connect_tol: float) -> List[Tuple[str, List[_MeshCache]]]:
    """Group meshes into physical rigid assemblies without merging distinct standalone props."""
    by_empty: Dict[str, List[_MeshCache]] = {}
    ungrouped: List[_MeshCache] = []

    assemblies: List[Tuple[str, List[_MeshCache]]] = []

    for mc in caches:
        # Standalone props MUST always be audited independently even if parented to a table/shelf Empty
        if _STANDALONE_PROP_PATTERNS.search(mc.name) or (
            _SHELL_PATTERNS.search(mc.name) and not _WALL_MOUNT_PATTERNS.search(mc.name)
        ):
            assemblies.append((mc.name, [mc]))
            continue
        anc = _find_assembly_empty(mc.obj)
        if anc is not None:
            key = anc.name[:-5] if anc.name.endswith("_Root") else anc.name
            by_empty.setdefault(key, []).append(mc)
        else:
            ungrouped.append(mc)

    for k, items in sorted(by_empty.items()):
        assemblies.append((k, items))

    # For direct children of zone roots: for multi-part furniture sharing (collection, prefix),
    # merge ONLY spatially connected components!
    by_col_prefix: Dict[Tuple[str, str], List[_MeshCache]] = {}
    for mc in ungrouped:
        pref = mc.name.split("_", 1)[0] if "_" in mc.name else mc.name
        by_col_prefix.setdefault((mc.col_name, pref), []).append(mc)

    for (_col, pref), items in sorted(by_col_prefix.items()):
        if len(items) == 1:
            assemblies.append((items[0].name, items))
            continue
        # Connected components by world AABB proximity <= connect_tol
        visited = [False] * len(items)
        comps: List[List[_MeshCache]] = []
        for i in range(len(items)):
            if visited[i]:
                continue
            comp = []
            q = deque([i])
            visited[i] = True
            while q:
                u = q.popleft()
                comp.append(items[u])
                for v in range(len(items)):
                    if not visited[v] and _aabb_gap(items[u].bmin, items[u].bmax, items[v].bmin, items[v].bmax) <= connect_tol:
                        visited[v] = True
                        q.append(v)
            comps.append(comp)
        if len(comps) == 1:
            assemblies.append((pref, comps[0]))
        else:
            for ci, comp in enumerate(comps, 1):
                lbl = comp[0].name if len(comp) == 1 else f"{pref}#{ci}"
                assemblies.append((lbl, comp))

    return assemblies


def _classify_assembly(name: str, items: Sequence[_MeshCache]) -> str:
    """Classify an assembly as 'shell', 'ceiling_hung', 'wall_mounted', or 'resting'."""
    all_names = [name] + [m.name for m in items]
    if any(_CEILING_HUNG_PATTERNS.search(nm) for nm in all_names):
        return "ceiling_hung"
    if any(_WALL_MOUNT_PATTERNS.search(nm) for nm in all_names):
        return "wall_mounted"
    if all(_SHELL_PATTERNS.search(nm) for nm in all_names) or _SHELL_PATTERNS.search(name):
        return "shell"
    return "resting"


def _detect_gravity_basis(caches: Sequence[_MeshCache]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect the room's true gravity up-axis from the dominant floor mesh normal (handles both
    leveled scenes and tilted COLMAP frames) and return an orthonormal basis (u_axis, v_axis, up_vec).
    """
    up_accum = np.zeros(3, dtype=np.float64)
    for c in caches:
        if not re.search(r"floor", c.name, re.IGNORECASE) or len(c.tris) == 0:
            continue
        v0 = c.verts[c.tris[:, 0]]
        v1 = c.verts[c.tris[:, 1]]
        v2 = c.verts[c.tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        valid = areas > 1e-8
        if not np.any(valid):
            continue
        norms = cross[valid] / (2.0 * areas[valid, None])
        up_mask = norms[:, 2] > 0.65
        if np.any(up_mask):
            up_accum += (norms[up_mask] * areas[valid][up_mask, None]).sum(axis=0)

    nrm = float(np.linalg.norm(up_accum))
    if nrm > 1e-6:
        up_vec = up_accum / nrm
        if up_vec[2] < 0.70:
            up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(up_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = ref - np.dot(ref, up_vec) * up_vec
    u_axis /= float(np.linalg.norm(u_axis))
    v_axis = np.cross(up_vec, u_axis)
    v_axis /= float(np.linalg.norm(v_axis))
    return u_axis, v_axis, up_vec


def _find_nearest_other_mesh(
    pts: np.ndarray,
    max_dist: float,
    others: Sequence[_MeshCache],
) -> Optional[Tuple[float, np.ndarray, str]]:
    """Rotation-invariant exact 3D surface proximity check using cached world BVH trees."""
    if len(pts) == 0:
        return None
    pmin = pts.min(axis=0) - max_dist
    pmax = pts.max(axis=0) + max_dist
    best_dist = max_dist + 1e-9
    best_hit: Optional[Tuple[float, np.ndarray, str]] = None

    for o in others:
        if np.any(o.bmax < pmin) or np.any(o.bmin > pmax):
            continue
        for pt in pts:
            loc, _norm, _idx, dist = o.bvh.find_nearest(Vector((float(pt[0]), float(pt[1]), float(pt[2]))), best_dist)
            if loc is not None and dist is not None and float(dist) <= max_dist and float(dist) < best_dist:
                best_dist = float(dist)
                best_hit = (best_dist, np.array([loc.x, loc.y, loc.z], dtype=np.float64), o.name)
    return best_hit


def _compute_assembly_com(items: Sequence[_MeshCache]) -> np.ndarray:
    """Exact signed-tetrahedron volume-weighted 3D Center of Mass (relative to AABB center),
    gracefully falling back to triangle-area-weighted centroid for open thin shells.
    """
    bmin = np.min([m.bmin for m in items], axis=0)
    bmax = np.max([m.bmax for m in items], axis=0)
    ref = 0.5 * (bmin + bmax)

    vol_sum = 0.0
    vol_com = np.zeros(3, dtype=np.float64)
    area_sum = 0.0
    area_com = np.zeros(3, dtype=np.float64)

    for m in items:
        if len(m.tris) == 0:
            continue
        v0 = m.verts[m.tris[:, 0]] - ref
        v1 = m.verts[m.tris[:, 1]] - ref
        v2 = m.verts[m.tris[:, 2]] - ref
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        tri_ctrs = (v0 + v1 + v2) / 3.0
        a_tot = float(areas.sum())
        area_sum += a_tot
        area_com += (tri_ctrs * areas[:, None]).sum(axis=0)

        # Signed tetrahedron volumes relative to `ref`: V_i = dot(v0, cross(v1, v2)) / 6
        tet_vols = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
        tet_ctrs = (v0 + v1 + v2) * 0.25
        v_tot = float(tet_vols.sum())
        vol_sum += v_tot
        vol_com += (tet_ctrs * tet_vols[:, None]).sum(axis=0)

    if abs(vol_sum) > 1e-8:
        com = ref + vol_com / vol_sum
        # Guard against inverted/open meshes pushing signed-volume CoM outside AABB
        if np.all((com >= bmin - 1e-3) & (com <= bmax + 1e-3)):
            return com
    if area_sum > 1e-8:
        return ref + area_com / area_sum
    return ref


def _sample_bottom_footprint(
    items: Sequence[_MeshCache],
    up_vec: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    h_min: float,
    foot_band: float,
    max_samples: int = 120,
) -> Tuple[np.ndarray, bool]:
    """Area-uniform sampling on downward-facing bottom triangles (within `h_min + foot_band` along
    `up_vec`) plus bottom-band vertices. Also returns `is_flat_compact_base` (True for solid bowls,
    bottles, boxes, books whose bottom footprint is mostly filled vs 4-legged open tables).
    """
    pts: List[np.ndarray] = []
    down_tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    rng = np.random.default_rng(42)

    all_u: List[np.ndarray] = []
    all_v: List[np.ndarray] = []

    for m in items:
        if len(m.verts) > 0:
            all_u.append(m.verts @ u_axis)
            all_v.append(m.verts @ v_axis)
        if len(m.tris) == 0:
            continue
        v0 = m.verts[m.tris[:, 0]]
        v1 = m.verts[m.tris[:, 1]]
        v2 = m.verts[m.tris[:, 2]]
        tri_min_h = np.minimum(np.minimum(v0 @ up_vec, v1 @ up_vec), v2 @ up_vec)
        normals = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(normals, axis=1)
        valid = areas > 1e-9
        n_up = np.zeros_like(areas)
        n_up[valid] = (normals[valid] @ up_vec) / (2.0 * areas[valid])
        sel = valid & (tri_min_h <= h_min + foot_band) & (n_up <= -0.45)
        for idx in np.where(sel)[0]:
            down_tris.append((v0[idx], v1[idx], v2[idx], float(areas[idx])))

        # Include bottom-band vertices for crisp leg/rim corners
        vh = m.verts @ up_vec
        bv = m.verts[vh <= h_min + foot_band]
        if len(bv) > 0:
            if len(bv) > 40:
                bv = bv[rng.choice(len(bv), 40, replace=False)]
            pts.append(bv)

    total_down_area = sum(t[3] for t in down_tris)
    if down_tris and total_down_area > 1e-9:
        n_area_samples = max(24, min(max_samples, 96))
        probs = np.array([t[3] / total_down_area for t in down_tris], dtype=np.float64)
        chosen = rng.choice(len(down_tris), size=n_area_samples, p=probs)
        r1 = np.sqrt(rng.random(n_area_samples))
        r2 = rng.random(n_area_samples)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        sampled = np.empty((n_area_samples, 3), dtype=np.float64)
        for i, tid in enumerate(chosen):
            a, b, c, _ = down_tris[int(tid)]
            sampled[i] = w0[i] * a + w1[i] * b + w2[i] * c
        pts.append(sampled)

    if not pts:
        # Fallback: lowest 16 vertices across the assembly along up_vec
        all_v_pts = np.vstack([m.verts for m in items if len(m.verts) > 0])
        order = np.argsort(all_v_pts @ up_vec)[: min(16, len(all_v_pts))]
        arr = all_v_pts[order]
    else:
        arr = np.vstack(pts)

    # Check if bottom contact area fills a substantial fraction of the projected tangent AABB
    if all_u:
        u_cat = np.concatenate(all_u)
        v_cat = np.concatenate(all_v)
        aabb_uv_area = max(float((u_cat.max() - u_cat.min()) * (v_cat.max() - v_cat.min())), 1e-6)
    else:
        aabb_uv_area = 1e-6
    is_flat_compact_base = (total_down_area / aabb_uv_area) >= 0.28 and len(items) <= 2
    return arr, is_flat_compact_base


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull (pure NumPy, handles 1/2/collinear points)."""
    pts = np.unique(np.round(points, 6), axis=0)
    if len(pts) <= 2:
        return pts

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], dtype=np.float64)
    return hull if len(hull) > 0 else pts[:1]


def _dist_to_hull_2d(pt: np.ndarray, hull: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return `(signed_distance, closest_point)` where `<= 0` means strictly inside hull,
    `> 0` means Euclidean distance outside hull (handles 1-pt, 2-pt segment, >=3-pt polygon).
    """
    n = len(hull)
    if n == 0:
        return math.inf, pt.copy()
    if n == 1:
        return float(np.linalg.norm(pt - hull[0])), hull[0].copy()

    def _closest_on_seg(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, np.ndarray]:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            return float(np.linalg.norm(p - a)), a.copy()
        t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
        cp = a + t * ab
        return float(np.linalg.norm(p - cp)), cp

    if n == 2:
        return _closest_on_seg(pt, hull[0], hull[1])

    # For CCW polygon: inside iff cross(edge, pt - a) >= -1e-9 for all edges
    inside = True
    best_d = math.inf
    best_cp = hull[0].copy()
    for i in range(n):
        a = hull[i]
        b = hull[(i + 1) % n]
        ab = b - a
        ap = pt - a
        if ab[0] * ap[1] - ab[1] * ap[0] < -1e-9:
            inside = False
        d, cp = _closest_on_seg(pt, a, b)
        if d < best_d:
            best_d, best_cp = d, cp
    return (-best_d if inside else best_d), best_cp


def _raycast_other_meshes(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: float,
    other_caches: Sequence[_MeshCache],
) -> Optional[Tuple[float, np.ndarray, np.ndarray, str]]:
    """Cast a ray against cached per-object world BVHTrees with AABB broad-phase culling."""
    o_vec = Vector((float(origin[0]), float(origin[1]), float(origin[2])))
    d_vec = Vector((float(direction[0]), float(direction[1]), float(direction[2])))
    p_end = origin + direction * max_dist
    r_min = np.minimum(origin, p_end) - 0.01
    r_max = np.maximum(origin, p_end) + 0.01

    best: Optional[Tuple[float, np.ndarray, np.ndarray, str]] = None
    best_dist = max_dist
    for mc in other_caches:
        if np.any(mc.bmax < r_min) or np.any(mc.bmin > r_max):
            continue
        loc, norm, _idx, dist = mc.bvh.ray_cast(o_vec, d_vec, best_dist)
        if loc is not None and dist is not None and dist < best_dist:
            best_dist = float(dist)
            best = (
                best_dist,
                np.array([loc.x, loc.y, loc.z], dtype=np.float64),
                np.array([norm.x, norm.y, norm.z], dtype=np.float64),
                mc.name,
            )
    return best


def audit_current_scene(
    scene_scale: Optional[float] = None,
    max_gap_m: float = 0.045,
    max_penetration_m: float = 0.030,
    com_tol_m: float = 0.055,
    wall_gap_m: float = 0.085,
    min_flat_support_ratio: float = 0.50,
    strict: bool = False,
) -> Dict[str, Any]:
    """Run full static-equilibrium physics audit on the currently loaded Blender scene."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = _iter_visible_meshes()
    caches = [_MeshCache(obj, depsgraph) for obj in meshes]

    # Auto-detect true room gravity up-axis from floor normal (handles both leveled and tilted SfM frames)
    u_axis, v_axis, up_vec = _detect_gravity_basis(caches)

    # Auto-estimate scene_scale (Blender units per meter) from non-exterior room height / 2.6m
    if scene_scale is None or scene_scale <= 0.0:
        inner = [c for c in caches if not re.search(r"exterior|sky|backdrop", c.name, re.IGNORECASE)]
        if inner:
            all_h = np.concatenate([c.verts @ up_vec for c in inner if len(c.verts) > 0])
            h_room = max(float(all_h.max() - all_h.min()), 0.4) if len(all_h) > 0 else 2.6
            eff_scale = h_room / 2.6
        else:
            eff_scale = 1.0
    else:
        eff_scale = float(scene_scale)

    max_gap = max_gap_m * eff_scale
    max_pen = max_penetration_m * eff_scale
    com_tol = com_tol_m * eff_scale
    wall_gap = wall_gap_m * eff_scale
    connect_tol = 0.05 * eff_scale

    assemblies = _group_assemblies(caches, connect_tol=connect_tol)
    results: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    rng_attach = np.random.default_rng(7)

    for aname, items in assemblies:
        role = _classify_assembly(aname, items)
        if role == "shell":
            continue

        item_set = {m.name for m in items}
        others = [c for c in caches if c.name not in item_set]
        bmin = np.min([m.bmin for m in items], axis=0)
        bmax = np.max([m.bmax for m in items], axis=0)
        all_verts = np.vstack([m.verts for m in items if len(m.verts) > 0])
        vh = all_verts @ up_vec
        h_min = float(vh.min())
        h_max = float(vh.max())
        body_h = max(h_max - h_min, 1e-4)
        ctr = 0.5 * (bmin + bmax)

        # --- Ceiling-hung fixture check (+up_vec ray OR top-vertex 3D proximity) ---
        if role == "ceiling_hung":
            up_hit = _raycast_other_meshes(
                ctr + (h_max - float(ctr @ up_vec) - min(max_pen, 0.3 * body_h)) * up_vec,
                up_vec,
                max_gap + min(max_pen, 0.3 * body_h) + 0.12 * eff_scale,
                others,
            )
            attached_by = up_hit[3] if up_hit is not None else None
            if attached_by is None:
                top_verts = all_verts[vh >= h_max - max(0.05 * eff_scale, 0.15 * body_h)]
                if len(top_verts) > 24:
                    top_verts = top_verts[rng_attach.choice(len(top_verts), 24, replace=False)]
                near = _find_nearest_other_mesh(top_verts, max_gap + 0.12 * eff_scale, others)
                if near is not None:
                    attached_by = near[2]
            ok = attached_by is not None
            rec = {
                "assembly": aname,
                "role": role,
                "object_count": len(items),
                "status": "PASS_CEILING_HUNG" if ok else "FAIL_FLOATING_CEILING_FIXTURE",
                "supported_by": attached_by,
            }
            results.append(rec)
            if not ok:
                violations.append(rec)
            continue

        # --- Wall-mounted fixture check (rotation-invariant 3D BVH surface proximity) ---
        if role == "wall_mounted":
            sample_pts = all_verts
            if len(sample_pts) > 36:
                sample_pts = sample_pts[rng_attach.choice(len(sample_pts), 36, replace=False)]
            sample_pts = np.vstack([sample_pts, ctr[None, :]])
            near = _find_nearest_other_mesh(sample_pts, wall_gap, others)
            attached_by = near[2] if near is not None else None
            ok = attached_by is not None
            rec = {
                "assembly": aname,
                "role": role,
                "object_count": len(items),
                "status": "PASS_WALL_MOUNTED" if ok else "FAIL_FLOATING_WALL_FIXTURE",
                "supported_by": attached_by,
            }
            results.append(rec)
            if not ok:
                violations.append(rec)
            continue

        # --- Standard gravity-resting furniture or prop (-up_vec grounding + CoM over support hull) ---
        foot_band = max(0.015 * eff_scale, min(0.06 * eff_scale, 0.035 * body_h))
        samples, is_flat_base = _sample_bottom_footprint(items, up_vec, u_axis, v_axis, h_min, foot_band)
        com = _compute_assembly_com(items)
        lift = min(max_pen, 0.35 * body_h)
        max_ray = lift + max_gap + 5.0 * eff_scale

        supported_pts: List[np.ndarray] = []
        supporters: Dict[str, int] = {}
        min_gap = math.inf

        for sp in samples:
            start = sp + lift * up_vec
            hit = _raycast_other_meshes(start, -up_vec, max_ray, others)
            if hit is None:
                continue
            dist, hloc, hnorm, hname = hit
            gap = float((sp - hloc) @ up_vec)
            if float(hnorm @ up_vec) >= 0.65:
                if gap < min_gap:
                    min_gap = gap
                if -max_pen <= gap <= max_gap:
                    supported_pts.append(hloc)
                    supporters[hname] = supporters.get(hname, 0) + 1

        support_ratio = len(supported_pts) / float(max(len(samples), 1))
        top_supporter = max(supporters.items(), key=lambda kv: kv[1])[0] if supporters else None

        status = "PASS_STABLE"
        com_dist_hull: Optional[float] = None
        if not supported_pts:
            status = "FAIL_FLOATING_NO_SUPPORT" if math.isinf(min_gap) else "FAIL_FLOATING_GAP"
        else:
            sup_uv = np.array([[float(p @ u_axis), float(p @ v_axis)] for p in supported_pts], dtype=np.float64)
            com_uv = np.array([float(com @ u_axis), float(com @ v_axis)], dtype=np.float64)
            hull = _convex_hull_2d(sup_uv)
            com_dist_hull, closest_cp = _dist_to_hull_2d(com_uv, hull)
            if is_flat_base and support_ratio < min_flat_support_ratio and com_dist_hull > -0.015 * eff_scale:
                status = "FAIL_OVERHANG_UNSTABLE"
            elif com_dist_hull > com_tol:
                # Check if leaning/braced against a wall, headboard, or sofa backrest in tipping direction
                tip_uv = com_uv - closest_cp
                tn = float(np.linalg.norm(tip_uv))
                braced = False
                if tn > 1e-6:
                    tip_dir = (tip_uv[0] * u_axis + tip_uv[1] * v_axis) / tn
                    # Cast horizontal bracing ray from center-of-mass toward tipping direction
                    half_ext = float(np.abs(tip_dir) @ (0.5 * (bmax - bmin)))
                    brace_hit = _raycast_other_meshes(com, tip_dir, half_ext + wall_gap, others)
                    if brace_hit is not None and float(np.dot(tip_dir, -brace_hit[2])) > 0.40:
                        braced = True
                status = "PASS_BRACED" if braced else "FAIL_TIPPING_COM_OUTSIDE_SUPPORT"

        rec = {
            "assembly": aname,
            "role": role,
            "object_count": len(items),
            "status": status,
            "supported_by": top_supporter,
            "min_gap": None if math.isinf(min_gap) else round(float(min_gap), 5),
            "supported_ratio": round(float(support_ratio), 3),
            "is_flat_base": bool(is_flat_base),
            "com_xyz": [round(float(v), 4) for v in com.tolist()],
            "com_outside_hull_dist": None if com_dist_hull is None else round(float(com_dist_hull), 5),
        }
        results.append(rec)
        if status.startswith("FAIL_"):
            violations.append(rec)

    report = {
        "audited_meshes": len(meshes),
        "audited_assemblies": len(results),
        "scene_scale_u_per_m": round(float(eff_scale), 4),
        "gravity_up_xyz": [round(float(x), 5) for x in up_vec.tolist()],
        "tolerances": {
            "max_gap": round(float(max_gap), 5),
            "max_penetration": round(float(max_pen), 5),
            "com_tol": round(float(com_tol), 5),
            "wall_gap": round(float(wall_gap), 5),
        },
        "violation_count": len(violations),
        "passed_gate": len(violations) == 0,
        "violations": violations,
        "assemblies": results,
    }
    return report


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Audit physical gravity grounding and static CoM stability in Blender 5.2+.")
    parser.add_argument("--scene-scale", type=float, default=None, help="Blender units per meter (auto-estimated from room height / 2.6m if omitted)")
    parser.add_argument("--max-gap-m", type=float, default=0.045, help="Maximum allowed vertical air gap in meters (default 0.045 m)")
    parser.add_argument("--com-tol-m", type=float, default=0.055, help="Center-of-mass tolerance outside support hull in meters (default 0.055 m)")
    parser.add_argument("--min-flat-support", type=float, default=0.50, help="Min supported bottom area ratio for flat-base props (default 0.50)")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional output JSON report path")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any physical violation is found")
    parser.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    report = audit_current_scene(
        scene_scale=args.scene_scale,
        max_gap_m=args.max_gap_m,
        com_tol_m=args.com_tol_m,
        min_flat_support_ratio=args.min_flat_support,
        strict=args.strict,
    )

    if args.report_json is not None:
        rp = args.report_json.resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[PHYSICS_AUDIT] meshes={report['audited_meshes']} assemblies={report['audited_assemblies']} "
            f"(scale={report['scene_scale_u_per_m']:.3f} u/m, max_gap={report['tolerances']['max_gap']:.4f}) -> "
            f"{report['violation_count']} violations"
        )
        for v in report["violations"]:
            print(
                f"  [FAIL] {v['assembly']:24s} | {v['status']} | "
                f"gap={v.get('min_gap')} sup_ratio={v.get('supported_ratio')} "
                f"com_out={v.get('com_outside_hull_dist')} by={v.get('supported_by')}"
            )

    return 1 if (args.strict and not report["passed_gate"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
