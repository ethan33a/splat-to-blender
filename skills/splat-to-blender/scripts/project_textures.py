#!/usr/bin/env python3
"""Blender 5.2+ Multi-View Camera-Projected UV Texture Baker (`project_textures.py`).

Projects registered real capture photos (`transforms.json`) onto modular, independently
editable Blender 5.2 meshes with zero external dependencies (uses `uv_bake_utils.py`).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import uv_bake_utils as ubu  # noqa: E402

_DEFAULT_SKIP_RE = r"(Exterior_|Sky_|Backdrop_|Ceiling_|Wall_TV|FlatScreen|DoorFrame|Handle|PendantLamp|Chandelier)"


def _collect_visible_collections(root_col: bpy.types.Collection, visible: Set[str]) -> None:
    if root_col.hide_render:
        return
    visible.add(root_col.name)
    for child in root_col.children:
        _collect_visible_collections(child, visible)


def _iter_render_visible_meshes() -> List[bpy.types.Object]:
    vis_cols: Set[str] = set()
    _collect_visible_collections(bpy.context.scene.collection, vis_cols)
    out: List[bpy.types.Object] = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        if re.search(r"^(Exterior|Sky|Backdrop)_", obj.name, re.IGNORECASE):
            continue
        if obj.users_collection and not any(c.name in vis_cols for c in obj.users_collection):
            continue
        out.append(obj)
    return out


def _material_slot_classification(mat: Optional[bpy.types.Material]) -> Tuple[str, np.ndarray]:
    """Return ('bake'|'transparent'|'mirror'|'metal'|'emissive', orig_linear_rgb)."""
    orig = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return "bake", orig
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return "bake", orig
    bc = bsdf.inputs.get("Base Color")
    if bc is not None:
        orig = np.array(bc.default_value[:3], dtype=np.float32)
    tw = bsdf.inputs.get("Transmission Weight")
    if tw is not None and float(tw.default_value) > 0.30:
        return "transparent", orig
    al = bsdf.inputs.get("Alpha")
    if al is not None and float(al.default_value) < 0.70:
        return "transparent", orig
    em = bsdf.inputs.get("Emission Strength")
    if em is not None and float(em.default_value) > 0.85:
        return "emissive", orig
    met = bsdf.inputs.get("Metallic")
    rgh = bsdf.inputs.get("Roughness")
    if met is not None and rgh is not None:
        m_val, r_val = float(met.default_value), float(rgh.default_value)
        if m_val > 0.85 and r_val < 0.10:
            return "mirror", orig
        # Keep glossy/brushed bare stainless steel & chrome pure metallic (no muddy baked reflections!)
        if m_val > 0.75 and r_val < 0.35:
            return "metal", orig
    return "bake", orig


def _is_obj_transparent(obj: bpy.types.Object) -> bool:
    if not obj.data.materials:
        return False
    return all(_material_slot_classification(m)[0] == "transparent" for m in obj.data.materials)


def _laplacian_sharpness(rgb_u8: np.ndarray) -> float:
    sub = rgb_u8[::4, ::4].astype(np.float32)
    lum = 0.2126 * sub[:, :, 0] + 0.7152 * sub[:, :, 1] + 0.0722 * sub[:, :, 2]
    if lum.shape[0] < 4 or lum.shape[1] < 4:
        return 1.0
    lap = lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:] - 4.0 * lum[1:-1, 1:-1]
    return float(np.var(lap))


def _load_cameras_and_images(transforms_path: Path, max_views: int = 40) -> List[Dict[str, Any]]:
    doc = json.loads(transforms_path.read_text(encoding="utf-8"))
    frames = doc.get("frames", [])
    if not frames:
        return []
    base_dir = transforms_path.parent
    w_def, h_def = float(doc.get("w", 1280)), float(doc.get("h", 720))
    fl_x_def = float(doc.get("fl_x", w_def * 0.85))
    fl_y_def = float(doc.get("fl_y", fl_x_def))
    cx_def, cy_def = float(doc.get("cx", w_def * 0.5)), float(doc.get("cy", h_def * 0.5))
    k1_def, k2_def = float(doc.get("k1", 0.0)), float(doc.get("k2", 0.0))

    bins = np.array_split(np.arange(len(frames)), max_views) if len(frames) > max_views else [np.array([i]) for i in range(len(frames))]
    cams: List[Dict[str, Any]] = []
    for b_idxs in bins:
        best_cam, best_sharp = None, -1.0
        cand_list = [int(b_idxs[len(b_idxs) // 2])] + ([int(b_idxs[0])] if len(b_idxs) >= 3 else [])
        for ci in cand_list:
            fr = frames[ci]
            img_path = (base_dir / fr["file_path"]).resolve()
            if not img_path.is_file():
                continue
            b_img = bpy.data.images.load(str(img_path), check_existing=False)
            try:
                iw, ih = int(b_img.size[0]), int(b_img.size[1])
                if iw < 16 or ih < 16:
                    continue
                buf = np.empty(iw * ih * 4, dtype=np.float32)
                b_img.pixels.foreach_get(buf)
                rgb_u8 = np.clip(np.round(buf.reshape(ih, iw, 4)[::-1, :, :3] * 255.0), 0, 255).astype(np.uint8)
            finally:
                bpy.data.images.remove(b_img, do_unlink=True)

            sharp = _laplacian_sharpness(rgb_u8)
            if sharp > best_sharp:
                best_sharp = sharp
                M = np.asarray(fr["transform_matrix"], dtype=np.float64)
                sx = iw / max(float(fr.get("w", w_def)), 1.0)
                sy = ih / max(float(fr.get("h", h_def)), 1.0)
                best_cam = {
                    "frame_index": ci,
                    "file_path": fr["file_path"],
                    "cam_pos": M[:3, 3].copy(),
                    "R_cw": M[:3, :3].T.copy(),
                    "R_wc": M[:3, :3].copy(),
                    "w": iw,
                    "h": ih,
                    "fl_x": float(fr.get("fl_x", fl_x_def)) * sx,
                    "fl_y": float(fr.get("fl_y", fl_y_def)) * sy,
                    "cx": float(fr.get("cx", cx_def)) * sx,
                    "cy": float(fr.get("cy", cy_def)) * sy,
                    "k1": float(fr.get("k1", k1_def)),
                    "k2": float(fr.get("k2", k2_def)),
                    "rgb_u8": rgb_u8,
                    "sharpness": sharp,
                }
        if best_cam is not None:
            cams.append(best_cam)

    if cams:
        med_sh = max(float(np.median([c["sharpness"] for c in cams])), 1e-3)
        for c in cams:
            c["sharp_weight"] = float(np.clip(math.sqrt(c["sharpness"] / med_sh), 0.5, 1.6))
    return cams


def _build_occlusion_bvh(meshes: Sequence[bpy.types.Object], depsgraph: bpy.types.Depsgraph) -> Tuple[Optional[BVHTree], np.ndarray]:
    all_verts: List[Tuple[float, float, float]] = []
    all_polys: List[Tuple[int, ...]] = []
    poly_to_obj: List[int] = []
    v_offset = 0

    for obj_id, obj in enumerate(meshes):
        if _is_obj_transparent(obj):
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            if len(mesh.polygons) == 0:
                continue
            mw = eval_obj.matrix_world
            for v in mesh.vertices:
                co = mw @ v.co
                all_verts.append((co.x, co.y, co.z))
            for poly in mesh.polygons:
                if obj.data.materials and poly.material_index < len(obj.data.materials):
                    if _material_slot_classification(obj.data.materials[poly.material_index])[0] == "transparent":
                        continue
                all_polys.append(tuple(v_offset + vi for vi in poly.vertices))
                poly_to_obj.append(obj_id)
            v_offset += len(mesh.vertices)
        finally:
            eval_obj.to_mesh_clear()

    if not all_polys:
        return None, np.empty(0, dtype=np.int32)
    return BVHTree.FromPolygons(all_verts, all_polys), np.array(poly_to_obj, dtype=np.int32)


def _build_camera_gbuffers(cams: List[Dict[str, Any]], bvh: BVHTree, poly_to_obj: np.ndarray, zbuf_w: int = 480) -> None:
    ray_cast = bvh.ray_cast
    for cam in cams:
        iw, ih = cam["w"], cam["h"]
        gw = min(int(zbuf_w), iw)
        gh = max(16, int(round(ih * (gw / float(iw)))))
        sx, sy = gw / float(iw), gh / float(ih)
        fl_x, fl_y = cam["fl_x"] * sx, cam["fl_y"] * sy
        cx, cy = cam["cx"] * sx, cam["cy"] * sy

        us = (np.arange(gw, dtype=np.float64) + 0.5 - cx) / fl_x
        vs = (cy - (np.arange(gh, dtype=np.float64) + 0.5)) / fl_y
        dirs_c = np.stack(
            [np.broadcast_to(us[None, :], (gh, gw)), np.broadcast_to(vs[:, None], (gh, gw)), np.full((gh, gw), -1.0)],
            axis=-1,
        ).reshape(-1, 3)
        dirs_w = dirs_c @ cam["R_wc"].T
        dirs_w /= np.maximum(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-9)

        origin = Vector((float(cam["cam_pos"][0]), float(cam["cam_pos"][1]), float(cam["cam_pos"][2])))
        gb_z = np.full(gw * gh, np.inf, dtype=np.float32)
        gb_obj = np.full(gw * gh, -1, dtype=np.int32)
        for idx in range(gw * gh):
            d = dirs_w[idx]
            loc, _n, pid, dist = ray_cast(origin, Vector((float(d[0]), float(d[1]), float(d[2]))))
            if loc is not None and pid is not None and dist is not None:
                gb_z[idx] = float(dist)
                gb_obj[idx] = int(poly_to_obj[pid])

        gb_z = gb_z.reshape(gh, gw)
        gb_obj = gb_obj.reshape(gh, gw)
        z_safe = np.where(np.isfinite(gb_z), gb_z, 1e6)

        sil = np.zeros((gh, gw), dtype=bool)
        for dy_s, dx_s in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            oz = np.roll(z_safe, (dy_s, dx_s), axis=(0, 1))
            oo = np.roll(gb_obj, (dy_s, dx_s), axis=(0, 1))
            z_min = np.minimum(z_safe, oz)
            diff_obj = (gb_obj != oo) & ((gb_obj >= 0) | (oo >= 0))
            jump = (z_min < 1e5) & (np.abs(z_safe - oz) > np.maximum(0.08, 0.05 * z_min))
            sil |= diff_obj & jump

        sil_w = np.ones((gh, gw), dtype=np.float32)
        band = sil.copy()
        sil_w[band] = 0.02
        for step_w in (0.12, 0.45):
            grown = band.copy()
            grown[1:, :] |= band[:-1, :]
            grown[:-1, :] |= band[1:, :]
            grown[:, 1:] |= band[:, :-1]
            grown[:, :-1] |= band[:, 1:]
            sil_w[grown & (~band)] = step_w
            band = grown

        cam["gb_w"], cam["gb_h"] = gw, gh
        cam["gb_z"], cam["gb_obj"], cam["gb_sil_w"] = gb_z, gb_obj, sil_w
        cam["present_objs"] = set(int(x) for x in np.unique(gb_obj) if x >= 0)


def _project_object_texture(
    obj_id: int,
    pos_grid: np.ndarray,
    nrm_grid: np.ndarray,
    valid_grid: np.ndarray,
    has_boundary: bool,
    cams: List[Dict[str, Any]],
    bvh: BVHTree,
    orig_lin: np.ndarray,
    delight_gamma: float,
) -> Tuple[np.ndarray, float, float]:
    tex_res = valid_grid.shape[0]
    vy, vx = np.where(valid_grid)
    n_valid = len(vy)
    cand_cams = [c for c in cams if obj_id in c["present_objs"]]
    if n_valid == 0 or not cand_cams:
        return np.zeros((tex_res, tex_res, 3), dtype=np.float32), 0.0, 0.0

    P = pos_grid[vy, vx].astype(np.float64)
    N = nrm_grid[vy, vx].astype(np.float64)
    is_thin = float(np.min(P.max(axis=0) - P.min(axis=0))) < 0.05

    def _run_proj(two_sided: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_c = len(cand_cams)
        obs_c = np.zeros((n_valid, n_c, 3), dtype=np.float32)
        obs_w = np.zeros((n_valid, n_c), dtype=np.float32)
        ray_cast = bvh.ray_cast

        for ci, cam in enumerate(cand_cams):
            cam_pos = cam["cam_pos"]
            rel = P - cam_pos[None, :]
            dist = np.linalg.norm(rel, axis=1)
            ok = dist > 0.08
            if not np.any(ok):
                continue
            cos_t = -np.einsum("ij,ij->i", N[ok], rel[ok] / dist[ok, None])
            if two_sided:
                cos_t = np.abs(cos_t)
            ang_ok = cos_t >= 0.22
            if not np.any(ang_ok):
                continue

            sub_idx = np.where(ok)[0][ang_ok]
            rel_s, dist_s, cos_s = rel[sub_idx], dist[sub_idx], cos_t[ang_ok]
            pc = rel_s @ cam["R_cw"].T
            depth = -pc[:, 2]
            in_front = depth > 0.05
            if not np.any(in_front):
                continue
            sub_idx, pc, depth, dist_s, cos_s = sub_idx[in_front], pc[in_front], depth[in_front], dist_s[in_front], cos_s[in_front]

            xn, yn = pc[:, 0] / depth, -pc[:, 1] / depth
            if cam["k1"] != 0.0 or cam["k2"] != 0.0:
                r2 = xn * xn + yn * yn
                rad = 1.0 + cam["k1"] * r2 + cam["k2"] * (r2 * r2)
                xn, yn = xn * rad, yn * rad
            u, v = cam["fl_x"] * xn + cam["cx"], cam["fl_y"] * yn + cam["cy"]
            iw, ih = cam["w"], cam["h"]
            in_img = (u >= 2.0) & (u < iw - 2.0) & (v >= 2.0) & (v < ih - 2.0)
            if not np.any(in_img):
                continue
            sub_idx, u, v, dist_s, cos_s = sub_idx[in_img], u[in_img], v[in_img], dist_s[in_img], cos_s[in_img]

            gw, gh = cam["gb_w"], cam["gb_h"]
            gx0 = np.clip(np.floor(u * (gw / float(iw))).astype(np.int32), 0, gw - 1)
            gy0 = np.clip(np.floor(v * (gh / float(ih))).astype(np.int32), 0, gh - 1)
            gx1, gy1 = np.clip(gx0 + 1, 0, gw - 1), np.clip(gy0 + 1, 0, gh - 1)
            gb_z, gb_obj = cam["gb_z"], cam["gb_obj"]
            z_tol = np.maximum(0.035, 0.03 * dist_s)

            vis = np.zeros(len(sub_idx), dtype=bool)
            ambig = np.zeros(len(sub_idx), dtype=bool)
            for oy, ox in ((gy0, gx0), (gy0, gx1), (gy1, gx0), (gy1, gx1)):
                oid, zz = gb_obj[oy, ox], gb_z[oy, ox]
                vis |= (oid == obj_id) & (np.abs(dist_s - zz) <= z_tol)
                if is_thin:
                    ambig |= (oid != obj_id) & (zz >= dist_s - z_tol)

            if is_thin:
                fb_i = np.where((~vis) & ambig)[0]
                if len(fb_i) > 2500:
                    fb_i = fb_i[:: max(1, len(fb_i) // 2500)]
                orig_v = Vector((float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])))
                for k in fb_i:
                    d_k = float(dist_s[k])
                    rd = (P[sub_idx[k]] - cam_pos) / d_k
                    hloc, _hn, _hp, hd = ray_cast(orig_v, Vector((float(rd[0]), float(rd[1]), float(rd[2]))), d_k)
                    if hloc is None or hd is None or float(hd) >= d_k - 0.02:
                        vis[k] = True

            if not np.any(vis):
                continue
            sub_idx, u, v, dist_s, cos_s = sub_idx[vis], u[vis], v[vis], dist_s[vis], cos_s[vis]
            sil_s = cam["gb_sil_w"][gy0[vis], gx0[vis]]

            ui0, vi0 = np.clip(np.floor(u).astype(np.int32), 0, iw - 2), np.clip(np.floor(v).astype(np.int32), 0, ih - 2)
            fu, fv = (u - ui0).astype(np.float32)[:, None], (v - vi0).astype(np.float32)[:, None]
            im = cam["rgb_u8"]
            lut = ubu.SRGB_TO_LIN_LUT
            col_lin = (
                (1.0 - fu) * (1.0 - fv) * lut[im[vi0, ui0]]
                + fu * (1.0 - fv) * lut[im[vi0, ui0 + 1]]
                + (1.0 - fu) * fv * lut[im[vi0 + 1, ui0]]
                + fu * fv * lut[im[vi0 + 1, ui0 + 1]]
            )

            border_w = np.clip(
                np.minimum(np.minimum(u / float(iw), 1.0 - u / float(iw)), np.minimum(v / float(ih), 1.0 - v / float(ih))) / 0.08,
                0.05,
                1.0,
            )
            obs_c[sub_idx, ci] = col_lin
            obs_w[sub_idx, ci] = ((cos_s ** 3.0) * border_w * sil_s * cam["sharp_weight"] / ((dist_s + 0.35) ** 1.5)).astype(np.float32)

        return obs_c, obs_w, (obs_w > 0.0).sum(axis=1)

    obs_c, obs_w, view_cnt = _run_proj(False)
    if has_boundary and (float(np.count_nonzero(view_cnt)) / float(n_valid)) < 0.05:
        obs_c, obs_w, view_cnt = _run_proj(True)

    obs_frac = float(np.count_nonzero(view_cnt > 0)) / float(n_valid)
    if obs_frac < 0.01:
        return np.zeros((tex_res, tex_res, 3), dtype=np.float32), obs_frac, 0.0

    # Pass 1: AE gain alignment
    w_sum1 = obs_w.sum(axis=1)
    safe_any = w_sum1 > 1e-8
    c_p1 = np.zeros((n_valid, 3), dtype=np.float32)
    c_p1[safe_any] = (obs_c[safe_any] * obs_w[safe_any, :, None]).sum(axis=1) / w_sum1[safe_any, None]
    y_cons = 0.2126 * c_p1[:, 0] + 0.7152 * c_p1[:, 1] + 0.0722 * c_p1[:, 2]

    gains = np.ones(len(cand_cams), dtype=np.float32)
    for ci in range(len(cand_cams)):
        m_ci = (obs_w[:, ci] > 0.0) & (view_cnt >= 2)
        if int(np.count_nonzero(m_ci)) >= 25:
            yc = 0.2126 * obs_c[m_ci, ci, 0] + 0.7152 * obs_c[m_ci, ci, 1] + 0.0722 * obs_c[m_ci, ci, 2]
            gains[ci] = float(np.clip(np.median(y_cons[m_ci] / np.maximum(yc, 0.02)), 0.75, 1.35))
    obs_c = np.clip(obs_c * gains[None, :, None], 0.0, 1.5)

    # Pass 2: Consensus MAD outlier rejection + Top-3 sharpened blend
    top_k = min(len(cand_cams), 7)
    row_idx = np.arange(n_valid)[:, None]
    order = np.argsort(-obs_w, axis=1)
    top_w, top_c = obs_w[row_idx, order[:, :top_k]], obs_c[row_idx, order[:, :top_k]]

    has3 = view_cnt >= 3
    if np.any(has3):
        sub_c, sub_w = top_c[has3], top_w[has3]
        vm = sub_w > 0.0
        c_med = np.nanmedian(np.where(vm[:, :, None], sub_c, np.nan), axis=1)
        cdist = np.linalg.norm(sub_c - c_med[:, None, :], axis=2)
        mad_thr = np.maximum(0.12, 2.5 * np.nanmedian(np.where(vm, cdist, np.nan), axis=1))
        keep = vm & (cdist <= mad_thr[:, None])
        none_kept = ~np.any(keep, axis=1)
        if np.any(none_kept):
            keep[none_kept, 0] = True
        top_w[has3] = np.where(keep, sub_w, 0.0)

    top3_ord = np.argsort(-top_w, axis=1)[:, : min(3, top_k)]
    t3_w, t3_c = top_w[row_idx, top3_ord], top_c[row_idx, top3_ord]
    sharp_w = np.where(t3_w > 0.0, t3_w ** 2.5, 0.0).astype(np.float32)
    sw_sum = sharp_w.sum(axis=1)
    final_obs = sw_sum > 1e-12

    blended = np.zeros((n_valid, 3), dtype=np.float32)
    blended[final_obs] = (t3_c[final_obs] * sharp_w[final_obs, :, None]).sum(axis=1) / sw_sum[final_obs, None]

    tex_lin = np.broadcast_to(orig_lin[None, None, :], (tex_res, tex_res, 3)).copy()
    obs_grid = np.zeros((tex_res, tex_res), dtype=bool)
    tex_lin[vy[final_obs], vx[final_obs]] = blended[final_obs]
    obs_grid[vy[final_obs], vx[final_obs]] = True

    tex_lin = ubu.soft_delight_linear(tex_lin, obs_grid, orig_lin, gamma=delight_gamma)
    inpainted = ubu.pull_push_inpaint(tex_lin, obs_grid)
    unseen_int = valid_grid & (~obs_grid)
    if np.any(unseen_int):
        dist_steps = np.full((tex_res, tex_res), 24.0, dtype=np.float32)
        frontier = obs_grid.copy()
        dist_steps[frontier] = 0.0
        for s in range(1, 24):
            grown = frontier.copy()
            grown[1:, :] |= frontier[:-1, :]
            grown[:-1, :] |= frontier[1:, :]
            grown[:, 1:] |= frontier[:, :-1]
            grown[:, :-1] |= frontier[:, 1:]
            ring = grown & (~frontier)
            if not np.any(ring):
                break
            dist_steps[ring] = float(s)
            frontier = grown
        alpha = np.exp(-dist_steps / 16.0)[:, :, None]
        tex_lin[unseen_int] = alpha[unseen_int] * inpainted[unseen_int] + (1.0 - alpha[unseen_int]) * orig_lin[None, :]

    tex_lin = ubu.dilate_gutter(tex_lin, valid_grid, steps=10)
    mean_views = float(view_cnt[final_obs].mean()) if np.any(final_obs) else 0.0
    return ubu.linear_to_srgb(tex_lin), obs_frac, mean_views


def _wire_baked_texture_material(obj: bpy.types.Object, srgb_img: np.ndarray, uv_name: str, bake_slots: Set[int], emission_lift: float) -> None:
    h, w, _ = srgb_img.shape
    img_name = f"BakedPhoto_{obj.name}"
    old_img = bpy.data.images.get(img_name)
    if old_img is not None:
        bpy.data.images.remove(old_img, do_unlink=True)

    b_img = bpy.data.images.new(name=img_name, width=w, height=h, alpha=False, float_buffer=False)
    b_img.colorspace_settings.name = "sRGB"
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(srgb_img, 0.0, 1.0)
    b_img.pixels.foreach_set(rgba.ravel())
    b_img.file_format = "PNG"
    b_img.pack()

    if not obj.data.materials:
        mat = bpy.data.materials.new(name=f"BakedMat_{obj.name}")
        mat.use_nodes = True
        obj.data.materials.append(mat)
        bake_slots = {0}

    for slot_idx in sorted(bake_slots):
        orig_mat = obj.data.materials[slot_idx] or bpy.data.materials.new(name=f"BakedMat_{obj.name}_{slot_idx}")
        mat = orig_mat.copy() if orig_mat.users > 1 else orig_mat
        mat.name = f"BakedMat_{obj.name}_{slot_idx}"
        obj.data.materials[slot_idx] = mat
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            nt.nodes.clear()
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

        for stale in ("BakedUVNode", "BakedTexNode", "BakedLightPath", "BakedEmitMul"):
            old_n = nt.nodes.get(stale)
            if old_n is not None:
                nt.nodes.remove(old_n)

        uv_n = nt.nodes.new("ShaderNodeUVMap")
        uv_n.name, uv_n.uv_map = "BakedUVNode", uv_name
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.name, tex_n.image, tex_n.extension = "BakedTexNode", b_img, "EXTEND"
        nt.links.new(uv_n.outputs["UV"], tex_n.inputs["Vector"])
        nt.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])

        spec = bsdf.inputs.get("Specular IOR Level")
        met = bsdf.inputs.get("Metallic")
        if spec is not None and (met is None or float(met.default_value) < 0.5):
            spec.default_value = min(float(spec.default_value), 0.42)

        if emission_lift > 0.0 and "Emission Color" in bsdf.inputs and "Emission Strength" in bsdf.inputs:
            lp_n = nt.nodes.new("ShaderNodeLightPath")
            lp_n.name = "BakedLightPath"
            mul_n = nt.nodes.new("ShaderNodeMath")
            mul_n.name, mul_n.operation = "BakedEmitMul", "MULTIPLY"
            mul_n.inputs[1].default_value = float(emission_lift)
            nt.links.new(lp_n.outputs["Is Camera Ray"], mul_n.inputs[0])
            nt.links.new(tex_n.outputs["Color"], bsdf.inputs["Emission Color"])
            nt.links.new(mul_n.outputs["Value"], bsdf.inputs["Emission Strength"])


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Multi-view camera-projected UV texture baker for Blender 5.2+.")
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-views", type=int, default=40)
    parser.add_argument("--max-res", type=int, default=1024)
    parser.add_argument("--zbuf-width", type=int, default=480)
    parser.add_argument("--emission-lift", type=float, default=0.10)
    parser.add_argument("--delight-gamma", type=float, default=0.60)
    parser.add_argument("--skip-pattern", default=_DEFAULT_SKIP_RE, help="Regex of object names kept as clean PBR (skip photo projection)")
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.time()
    skip_re = re.compile(args.skip_pattern, re.IGNORECASE) if args.skip_pattern else None
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    meshes = _iter_render_visible_meshes()
    cams = _load_cameras_and_images(args.transforms.resolve(), max_views=args.max_views)
    if not meshes or not cams:
        print(f"[PROJECT_TEXTURES] ERROR: meshes={len(meshes)}, cams={len(cams)}")
        return 1

    bvh, poly_to_obj = _build_occlusion_bvh(meshes, depsgraph)
    if bvh is None:
        print("[PROJECT_TEXTURES] ERROR: Empty occlusion BVH.")
        return 1

    _build_camera_gbuffers(cams, bvh, poly_to_obj, zbuf_w=args.zbuf_width)
    print(f"[PROJECT_TEXTURES] Loaded {len(cams)} sharp views & built G-Buffers in {time.time()-t0:.2f}s (meshes={len(meshes)})")

    z_vals = [p.z for o in meshes for p in (o.matrix_world @ Vector(c) for c in o.bound_box)]
    scale_u_m = max((max(z_vals) - min(z_vals)) / 2.7 if z_vals else 1.0, 0.25)

    baked_records: List[Dict[str, Any]] = []
    skipped_count = 0

    for obj_id, obj in enumerate(meshes):
        if skip_re is not None and skip_re.search(obj.name):
            skipped_count += 1
            continue
        if not obj.data.materials:
            bake_slots, orig_lin = {0}, np.array([0.5, 0.5, 0.5], dtype=np.float32)
        else:
            bake_slots, orig_cols = set(), []
            for si, m in enumerate(obj.data.materials):
                kind, ocol = _material_slot_classification(m)
                if kind == "bake":
                    bake_slots.add(si)
                    orig_cols.append(ocol)
            if not bake_slots:
                skipped_count += 1
                continue
            orig_lin = np.mean(orig_cols, axis=0).astype(np.float32)

        if not any(obj_id in c["present_objs"] for c in cams):
            skipped_count += 1
            continue

        bb = np.array([[*(obj.matrix_world @ Vector(c))] for c in obj.bound_box], dtype=np.float64)
        ext_m = (bb.max(axis=0) - bb.min(axis=0)) / scale_u_m
        approx_area_m2 = float(2.0 * (ext_m[0] * ext_m[1] + ext_m[1] * ext_m[2] + ext_m[0] * ext_m[2]))
        tex_res = min(256 if approx_area_m2 < 0.35 else (512 if approx_area_m2 < 4.0 else 1024), args.max_res)

        ubu.unwrap_object_world_uv(obj, tex_res=tex_res, uv_name="BakedPhotoUV")
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        pos_grid, nrm_grid, valid_grid, has_boundary = ubu.rasterize_uv_to_world(
            obj, depsgraph, tex_res=tex_res, uv_name="BakedPhotoUV", bake_slots=bake_slots if obj.data.materials else None
        )
        srgb_img, obs_frac, mean_views = _project_object_texture(
            obj_id=obj_id, pos_grid=pos_grid, nrm_grid=nrm_grid, valid_grid=valid_grid,
            has_boundary=has_boundary, cams=cams, bvh=bvh, orig_lin=orig_lin, delight_gamma=args.delight_gamma,
        )
        if obs_frac < 0.01:
            skipped_count += 1
            continue

        _wire_baked_texture_material(obj, srgb_img, "BakedPhotoUV", bake_slots, emission_lift=args.emission_lift)
        baked_records.append({"object": obj.name, "tex_res": tex_res, "observed_pct": round(100.0 * obs_frac, 1), "mean_views": round(mean_views, 2)})

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    elapsed = time.time() - t0
    report = {
        "out_blend": str(out_path), "cameras_used": len(cams), "meshes_total": len(meshes),
        "meshes_baked": len(baked_records), "meshes_skipped": skipped_count,
        "elapsed_sec": round(elapsed, 2), "records": baked_records,
    }
    if args.report_json is not None:
        rp = args.report_json.resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"[PROJECT_TEXTURES] Baked {len(baked_records)}/{len(meshes)} meshes (skipped={skipped_count}, cams={len(cams)}) in {elapsed:.2f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
