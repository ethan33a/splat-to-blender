#!/usr/bin/env python3
"""Pure-`bmesh` & Pure-NumPy UV Unwrapping, Rasterization, Delighting & Inpainting Utilities
for `project_textures.py` (zero external dependencies inside Blender 5.2+).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

import bmesh
import bpy
import numpy as np

_TOPO_MODIFIERS = {"MIRROR", "ARRAY", "SOLIDIFY", "BOOLEAN", "SCREW", "SKIN"}

# 256-entry exact sRGB -> Linear LUT
_SRGB_U8 = np.arange(256, dtype=np.float32) / 255.0
SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8 <= 0.04045,
    _SRGB_U8 / 12.92,
    ((_SRGB_U8 + 0.055) / 1.055) ** 2.4,
).astype(np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    c = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def unwrap_object_world_uv(obj: bpy.types.Object, tex_res: int, uv_name: str = "BakedPhotoUV") -> float:
    """Headless-safe pure-bmesh 6-axis normal-bucket + connected-component world-scale UV unwrapper.
    Applies topology-duplicating modifiers if present; keeps Bevel/Subsurf live!
    """
    if obj.data.users > 1:
        obj.data = obj.data.copy()

    if any(m.type in _TOPO_MODIFIERS for m in obj.modifiers):
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        new_mesh = bpy.data.meshes.new_from_object(eval_obj)
        old_mesh = obj.data
        obj.modifiers.clear()
        obj.data = new_mesh
        if old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)

    mw = obj.matrix_world
    rot_m = mw.to_3x3()

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)

    n_faces = len(bm.faces)
    if n_faces == 0:
        bm.free()
        return 0.0

    f_norms = np.empty((n_faces, 3), dtype=np.float64)
    f_buckets = np.empty(n_faces, dtype=np.int32)
    total_area = 0.0
    for fi, f in enumerate(bm.faces):
        nw = (rot_m @ f.normal).normalized()
        f_norms[fi] = (nw.x, nw.y, nw.z)
        ax = int(np.argmax(np.abs(f_norms[fi])))
        f_buckets[fi] = ax * 2 + (0 if f_norms[fi, ax] >= 0.0 else 1)
        verts_w = [mw @ v.co for v in f.verts]
        if len(verts_w) >= 3:
            v0 = verts_w[0]
            for k in range(1, len(verts_w) - 1):
                total_area += 0.5 * ((verts_w[k] - v0).cross(verts_w[k + 1] - v0)).length

    visited = [False] * n_faces
    islands: List[Dict[str, Any]] = []
    for fi in range(n_faces):
        if visited[fi]:
            continue
        bkt = int(f_buckets[fi])
        comp: List[int] = []
        q = deque([fi])
        visited[fi] = True
        n_sum = np.zeros(3, dtype=np.float64)
        while q:
            u = q.popleft()
            comp.append(u)
            n_sum += f_norms[u]
            for edge in bm.faces[u].edges:
                for nb in edge.link_faces:
                    ni = nb.index
                    if not visited[ni] and int(f_buckets[ni]) == bkt:
                        visited[ni] = True
                        q.append(ni)

        n_avg = n_sum / max(float(np.linalg.norm(n_sum)), 1e-8)
        ref = np.array([0.0, 0.0, 1.0]) if abs(n_avg[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        t_ax = np.cross(ref, n_avg)
        t_ax /= max(float(np.linalg.norm(t_ax)), 1e-8)
        b_ax = np.cross(n_avg, t_ax)
        b_ax /= max(float(np.linalg.norm(b_ax)), 1e-8)

        pts_uv: Dict[int, Tuple[float, float]] = {}
        u_lo, u_hi = math.inf, -math.inf
        v_lo, v_hi = math.inf, -math.inf
        for u_idx in comp:
            for loop in bm.faces[u_idx].loops:
                vi = loop.vert.index
                if vi not in pts_uv:
                    pw = mw @ loop.vert.co
                    p_arr = np.array([pw.x, pw.y, pw.z], dtype=np.float64)
                    uu = float(np.dot(p_arr, t_ax))
                    vv = float(np.dot(p_arr, b_ax))
                    pts_uv[vi] = (uu, vv)
                    u_lo, u_hi = min(u_lo, uu), max(u_hi, uu)
                    v_lo, v_hi = min(v_lo, vv), max(v_hi, vv)

        islands.append(
            {
                "faces": comp,
                "pts_uv": pts_uv,
                "u_lo": u_lo,
                "v_lo": v_lo,
                "w": max(u_hi - u_lo, 1e-4),
                "h": max(v_hi - v_lo, 1e-4),
            }
        )

    islands.sort(key=lambda isl: (-isl["h"], -isl["w"]))
    pad = max(6, int(round(0.015 * tex_res))) / float(tex_res)

    def _try_pack(scale: float) -> Optional[List[Tuple[float, float]]]:
        x_cur, y_cur, row_h = pad, pad, 0.0
        placed: List[Tuple[float, float]] = []
        for isl in islands:
            sw, sh = isl["w"] * scale, isl["h"] * scale
            if sw + 2.0 * pad > 1.0 or sh + 2.0 * pad > 1.0:
                return None
            if x_cur + sw + pad > 1.0:
                x_cur = pad
                y_cur += row_h + pad
                row_h = 0.0
            if y_cur + sh + pad > 1.0:
                return None
            placed.append((x_cur, y_cur))
            x_cur += sw + pad
            row_h = max(row_h, sh)
        return placed

    max_dim = max(max(isl["w"], isl["h"]) for isl in islands)
    hi_s, lo_s = (1.0 - 2.0 * pad) / max(max_dim, 1e-4), 1e-5
    best_s, best_placed = lo_s, _try_pack(lo_s)
    for _ in range(14):
        mid = 0.5 * (lo_s + hi_s)
        res = _try_pack(mid)
        if res is not None:
            best_s, best_placed, lo_s = mid, res, mid
        else:
            hi_s = mid

    if best_placed is None:
        g = max(1, int(math.ceil(math.sqrt(len(islands)))))
        cell = 1.0 / g
        for idx, isl in enumerate(islands):
            gx, gy = idx % g, idx // g
            sc = min((cell - pad) / isl["w"], (cell - pad) / isl["h"])
            ox, oy = gx * cell + pad * 0.5, gy * cell + pad * 0.5
            for fi in isl["faces"]:
                for loop in bm.faces[fi].loops:
                    uu, vv = isl["pts_uv"][loop.vert.index]
                    loop[uv_layer].uv = (ox + (uu - isl["u_lo"]) * sc, oy + (vv - isl["v_lo"]) * sc)
    else:
        for isl, (ox, oy) in zip(islands, best_placed):
            for fi in isl["faces"]:
                for loop in bm.faces[fi].loops:
                    uu, vv = isl["pts_uv"][loop.vert.index]
                    loop[uv_layer].uv = (ox + (uu - isl["u_lo"]) * best_s, oy + (vv - isl["v_lo"]) * best_s)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return total_area


def rasterize_uv_to_world(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    tex_res: int,
    uv_name: str = "BakedPhotoUV",
    bake_slots: Optional[Set[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Rasterize evaluated mesh triangles into (tex_res, tex_res) world positions, world normals & valid mask."""
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    pos_grid = np.zeros((tex_res, tex_res, 3), dtype=np.float32)
    nrm_grid = np.zeros((tex_res, tex_res, 3), dtype=np.float32)
    valid_grid = np.zeros((tex_res, tex_res), dtype=bool)
    has_boundary = False

    try:
        if mesh.uv_layers.get(uv_name) is None or len(mesh.polygons) == 0:
            return pos_grid, nrm_grid, valid_grid, False
        bm = bmesh.new()
        bm.from_mesh(mesh)
        has_boundary = any(e.is_boundary for e in bm.edges)
        bmesh.ops.transform(bm, matrix=eval_obj.matrix_world, verts=bm.verts)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.faces.ensure_lookup_table()
        bm_uv = bm.loops.layers.uv.get(uv_name)
        if bm_uv is None:
            bm.free()
            return pos_grid, nrm_grid, valid_grid, has_boundary

        for f in bm.faces:
            if len(f.verts) != 3 or (bake_slots is not None and f.material_index not in bake_slots):
                continue
            l0, l1, l2 = f.loops[0], f.loops[1], f.loops[2]
            u0, v0 = l0[bm_uv].uv.x * tex_res, l0[bm_uv].uv.y * tex_res
            u1, v1 = l1[bm_uv].uv.x * tex_res, l1[bm_uv].uv.y * tex_res
            u2, v2 = l2[bm_uv].uv.x * tex_res, l2[bm_uv].uv.y * tex_res

            x_min, x_max = max(0, int(math.floor(min(u0, u1, u2)))), min(tex_res - 1, int(math.ceil(max(u0, u1, u2))))
            y_min, y_max = max(0, int(math.floor(min(v0, v1, v2)))), min(tex_res - 1, int(math.ceil(max(v0, v1, v2))))
            if x_min > x_max or y_min > y_max:
                continue
            denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
            if abs(denom) < 1e-8:
                continue
            inv_d = 1.0 / denom
            px = (np.arange(x_min, x_max + 1, dtype=np.float32) + 0.5)[None, :]
            py = (np.arange(y_min, y_max + 1, dtype=np.float32) + 0.5)[:, None]
            w0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) * inv_d
            w1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) * inv_d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue

            p0 = np.array([l0.vert.co.x, l0.vert.co.y, l0.vert.co.z], dtype=np.float32)
            p1 = np.array([l1.vert.co.x, l1.vert.co.y, l1.vert.co.z], dtype=np.float32)
            p2 = np.array([l2.vert.co.x, l2.vert.co.y, l2.vert.co.z], dtype=np.float32)
            fn = np.array([f.normal.x, f.normal.y, f.normal.z], dtype=np.float32)
            fn_len = float(np.linalg.norm(fn))
            if fn_len > 1e-8:
                fn /= fn_len

            iy, ix = np.where(inside)
            pos_grid[y_min + iy, x_min + ix] = (
                w0[iy, ix][:, None] * p0 + w1[iy, ix][:, None] * p1 + w2[iy, ix][:, None] * p2
            )
            nrm_grid[y_min + iy, x_min + ix] = fn
            valid_grid[y_min + iy, x_min + ix] = True
        bm.free()
    finally:
        eval_obj.to_mesh_clear()

    return pos_grid, nrm_grid, valid_grid, has_boundary


def pull_push_inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Multi-scale pure-NumPy Pull-Push pyramid to seamlessly fill arbitrary-sized unobserved holes."""
    if np.all(mask) or not np.any(mask):
        return rgb
    pyr_c: List[np.ndarray] = [rgb.copy()]
    pyr_w: List[np.ndarray] = [mask.astype(np.float32)]

    while pyr_c[-1].shape[0] > 2 and pyr_c[-1].shape[1] > 2:
        c, w = pyr_c[-1], pyr_w[-1]
        h, ww = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        c2 = c[:h, :ww].reshape(h // 2, 2, ww // 2, 2, 3)
        w2 = w[:h, :ww].reshape(h // 2, 2, ww // 2, 2)
        wsum = w2.sum(axis=(1, 3))
        csum = (c2 * w2[:, :, :, :, None]).sum(axis=(1, 3))
        valid = wsum > 1e-6
        c_next = np.zeros_like(csum)
        c_next[valid] = csum[valid] / wsum[valid, None]
        pyr_c.append(c_next)
        pyr_w.append(np.clip(wsum * 0.25, 0.0, 1.0))

    for lvl in range(len(pyr_c) - 2, -1, -1):
        coarse, fine, wf = pyr_c[lvl + 1], pyr_c[lvl], pyr_w[lvl]
        up = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
        fh, fw = fine.shape[0], fine.shape[1]
        up_crop = np.empty_like(fine)
        uh, uw = min(fh, up.shape[0]), min(fw, up.shape[1])
        up_crop[:uh, :uw] = up[:uh, :uw]
        if uh < fh:
            up_crop[uh:, :uw] = up[uh - 1 : uh, :uw]
        if uw < fw:
            up_crop[:, uw:] = up_crop[:, uw - 1 : uw]
        miss = wf < 1e-5
        fine[miss] = up_crop[miss]
        pyr_c[lvl] = fine
    return pyr_c[0]


def dilate_gutter(rgb: np.ndarray, valid: np.ndarray, steps: int = 10) -> np.ndarray:
    """Pure neighbor-copy dilation into UV gutter (zero seam dark lines)."""
    out, v = rgb.copy(), valid.copy()
    for _ in range(steps):
        if np.all(v):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(v.shape, dtype=np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            sv = np.roll(v, (dy, dx), axis=(0, 1))
            sc = np.roll(out, (dy, dx), axis=(0, 1))
            if dy == 1:
                sv[0, :] = False
            elif dy == -1:
                sv[-1, :] = False
            if dx == 1:
                sv[:, 0] = False
            elif dx == -1:
                sv[:, -1] = False
            acc[sv] += sc[sv]
            cnt[sv] += 1.0
        fill = (~v) & (cnt > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        v[fill] = True
    return out


def soft_delight_linear(rgb_lin: np.ndarray, obs_mask: np.ndarray, orig_lin: np.ndarray, gamma: float = 0.60) -> np.ndarray:
    """Chroma-preserving soft intrinsic delighting so Cycles lighting never double-crushes shadows."""
    if not np.any(obs_mask):
        return rgb_lin
    out = rgb_lin.copy()
    lum = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
    y50 = max(float(np.median(lum[obs_mask])), 1e-3)
    y_orig = float(0.2126 * orig_lin[0] + 0.7152 * orig_lin[1] + 0.0722 * orig_lin[2])
    y_target = float(np.clip(0.70 * (y50 ** 0.75) + 0.30 * y_orig, 0.05, 0.78))
    ratio = np.clip(lum / y50, 0.02, 8.0)
    y_new = np.clip(y_target * (ratio ** gamma), 0.03, 0.85)
    scale = y_new / np.maximum(lum, 1e-4)
    return np.clip(out * scale[:, :, None], 0.0, 0.90)
