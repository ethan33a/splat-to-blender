#!/usr/bin/env python3
"""Render an exact matched-camera view from a Blender `.blend` file using a pose
and pinhole intrinsics from Nerfstudio `transforms.json` (unified Blender Z-up).

Optionally dumps per-object/per-Hero-group projected 2D ROIs (`--dump-rois`) with:
  - Camera-space near-plane clipping across all 12 world-AABB edges (no behind-camera blow-up)
  - Proper top-left image coordinates (`v = (1 - ndc.y) * h`)
  - Background shell filtering (>75% frame area or shell prefixes)
  - Multi-ray `scene.ray_cast` occlusion detection so occluded objects don't trigger false QA fails

Usage:
  blender -b scene.blend -P scripts/render_matched_view.py -- \
    --transforms brush_dataset/transforms.json \
    --frame-index 0 \
    --output renders/matched_0000.png \
    --dump-rois renders/rois_0000.json \
    --samples 24
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Vector

_AABB_EDGES = [
    (0, 1), (1, 3), (3, 2), (2, 0),
    (4, 5), (5, 7), (7, 6), (6, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

_DEFAULT_SHELL_PREFIXES = ("Floor_", "Ceiling_", "Wall_", "Exterior_", "Sky_", "Backdrop_", "Hallway_")


def apply_matched_camera(scene: bpy.types.Scene, transforms_doc: dict, frame_index: int) -> bpy.types.Object:
    frames = transforms_doc.get("frames", [])
    if frame_index < 0 or frame_index >= len(frames):
        raise IndexError(f"frame_index {frame_index} out of range (0..{len(frames) - 1})")

    fr = frames[frame_index]
    w = int(fr.get("w", transforms_doc["w"]))
    h = int(fr.get("h", transforms_doc["h"]))
    fl_x = float(fr.get("fl_x", transforms_doc["fl_x"]))
    fl_y = float(fr.get("fl_y", transforms_doc.get("fl_y", fl_x)))
    cx = float(fr.get("cx", transforms_doc.get("cx", w / 2.0)))
    cy = float(fr.get("cy", transforms_doc.get("cy", h / 2.0)))

    cam_data = bpy.data.cameras.new(name=f"MatchedCam_{frame_index:04d}")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = cam_data.sensor_width * (fl_x / float(w))
    cam_data.shift_x = -(cx - (w / 2.0)) / float(w)
    cam_data.shift_y = (cy - (h / 2.0)) / float(w)
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0

    cam_obj = bpy.data.objects.new(name=f"MatchedCam_{frame_index:04d}", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.matrix_world = Matrix(fr["transform_matrix"])

    scene.camera = cam_obj
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = fl_x / max(fl_y, 1e-6)
    return cam_obj


def _collect_visible_collections(root_col: bpy.types.Collection, visible: set[str]) -> None:
    if root_col.hide_render:
        return
    visible.add(root_col.name)
    for child in root_col.children:
        _collect_visible_collections(child, visible)


def _world_aabb_corners(bmin: Vector, bmax: Vector) -> List[Vector]:
    return [
        Vector((x, y, z))
        for x in (bmin.x, bmax.x)
        for y in (bmin.y, bmax.y)
        for z in (bmin.z, bmax.z)
    ]


def _project_aabb_clipped(
    bmin: Vector,
    bmax: Vector,
    c2w: Matrix,
    w: int,
    h: int,
    fl_x: float,
    fl_y: float,
    cx: float,
    cy: float,
    z_near: float = 0.05,
) -> Optional[Tuple[int, int, int, int]]:
    """Project a world-space AABB into top-left pixel coordinates `[u0, v0, u1, v1]`
    by clipping all 12 AABB edges against camera-space near plane `z_cam <= -z_near`.
    """
    w2c = c2w.inverted()
    cam_corners = [w2c @ c for c in _world_aabb_corners(bmin, bmax)]

    clipped_pts: List[Vector] = []
    # Include all corners strictly in front of near plane (OpenGL camera: -Z is forward)
    for p in cam_corners:
        if p.z <= -z_near:
            clipped_pts.append(p)

    # Clip edges straddling the near plane `z = -z_near`
    for i0, i1 in _AABB_EDGES:
        p0, p1 = cam_corners[i0], cam_corners[i1]
        in0 = p0.z <= -z_near
        in1 = p1.z <= -z_near
        if in0 != in1:
            t = (-z_near - p0.z) / (p1.z - p0.z)
            clipped_pts.append(p0.lerp(p1, t))

    if not clipped_pts:
        return None

    us: List[float] = []
    vs: List[float] = []
    for p in clipped_pts:
        depth = max(-p.z, z_near)
        u = fl_x * (p.x / depth) + cx
        v = fl_y * (-p.y / depth) + cy
        us.append(u)
        vs.append(v)

    u0 = max(0, min(w - 1, int(round(min(us)))))
    v0 = max(0, min(h - 1, int(round(min(vs)))))
    u1 = max(0, min(w - 1, int(round(max(us)))))
    v1 = max(0, min(h - 1, int(round(max(vs)))))
    if u1 <= u0 or v1 <= v0:
        return None
    return (u0, v0, u1, v1)


def _is_group_occluded(
    scene: bpy.types.Scene,
    depsgraph: bpy.types.Depsgraph,
    cam_pos: Vector,
    group_objs: Sequence[bpy.types.Object],
    bmin: Vector,
    bmax: Vector,
) -> bool:
    """Cast 5 rays from camera toward the group's center and face midpoints; if none hit
    any member of the group (or stop cleanly inside its AABB), flag as occluded.
    """
    member_names = {o.name for o in group_objs}
    ctr = 0.5 * (bmin + bmax)
    ext = 0.25 * (bmax - bmin)
    targets = [
        ctr,
        Vector((ctr.x - ext.x, ctr.y, ctr.z)),
        Vector((ctr.x + ext.x, ctr.y, ctr.z)),
        Vector((ctr.x, ctr.y - ext.y, ctr.z + ext.z)),
        Vector((ctr.x, ctr.y + ext.y, ctr.z - ext.z)),
    ]
    for tgt in targets:
        vec = tgt - cam_pos
        dist = vec.length
        if dist < 1e-4:
            return False
        hit, loc, _norm, _idx, hit_obj, _mat = scene.ray_cast(depsgraph, cam_pos, vec / dist, distance=dist + 0.05)
        if not hit:
            return False
        if hit_obj is not None and hit_obj.name in member_names:
            return False
        # Also allow hit within the group's own world AABB
        if (
            bmin.x - 0.02 <= loc.x <= bmax.x + 0.02
            and bmin.y - 0.02 <= loc.y <= bmax.y + 0.02
            and bmin.z - 0.02 <= loc.z <= bmax.z + 0.02
        ):
            return False
    return True


def dump_projected_rois(
    scene: bpy.types.Scene,
    transforms_doc: dict,
    frame_index: int,
    out_path: Path,
    group_mode: str = "prefix",
    shell_prefixes: Sequence[str] = _DEFAULT_SHELL_PREFIXES,
    min_roi_px: int = 24,
    max_area_frac: float = 0.75,
) -> Dict[str, Any]:
    fr = transforms_doc["frames"][frame_index]
    w = int(fr.get("w", transforms_doc["w"]))
    h = int(fr.get("h", transforms_doc["h"]))
    fl_x = float(fr.get("fl_x", transforms_doc["fl_x"]))
    fl_y = float(fr.get("fl_y", transforms_doc.get("fl_y", fl_x)))
    cx = float(fr.get("cx", transforms_doc.get("cx", w / 2.0)))
    cy = float(fr.get("cy", transforms_doc.get("cy", h / 2.0)))
    c2w = Matrix(fr["transform_matrix"])
    cam_pos = c2w.to_translation()

    vis_cols: set[str] = set()
    _collect_visible_collections(scene.collection, vis_cols)
    depsgraph = bpy.context.evaluated_depsgraph_get()

    groups: Dict[str, List[bpy.types.Object]] = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        if obj.users_collection and not any(c.name in vis_cols for c in obj.users_collection):
            continue
        if any(obj.name.startswith(pref) for pref in shell_prefixes):
            continue
        if group_mode == "prefix" and "_" in obj.name:
            gname = obj.name.split("_", 1)[0]
        else:
            gname = obj.name
        groups.setdefault(gname, []).append(obj)

    rois: Dict[str, Dict[str, Any]] = {}
    for gname, objs in sorted(groups.items()):
        corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
        bmin = Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners)))
        bmax = Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners)))
        px_box = _project_aabb_clipped(bmin, bmax, c2w, w, h, fl_x, fl_y, cx, cy)
        if px_box is None:
            continue
        rw = px_box[2] - px_box[0]
        rh = px_box[3] - px_box[1]
        if rw < min_roi_px or rh < min_roi_px:
            continue
        area_frac = (rw * rh) / float(max(w * h, 1))
        if area_frac > max_area_frac:
            continue
        occluded = _is_group_occluded(scene, depsgraph, cam_pos, objs, bmin, bmax)
        rois[gname] = {
            "pixel_bbox": list(px_box),
            "world_bbox": [
                [round(float(bmin.x), 4), round(float(bmin.y), 4), round(float(bmin.z), 4)],
                [round(float(bmax.x), 4), round(float(bmax.y), 4), round(float(bmax.z), 4)],
            ],
            "area_frac": round(area_frac, 4),
            "object_count": len(objs),
            "occluded": occluded,
        }

    payload = {
        "frame_index": frame_index,
        "file_path": fr.get("file_path", ""),
        "image_size": [w, h],
        "group_mode": group_mode,
        "rois": rois,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render matched-camera view from transforms.json.")
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path (omit with --skip-render if only dumping ROIs)")
    parser.add_argument("--dump-rois", type=Path, default=None, help="Optional JSON path to dump projected per-object/group 2D ROIs")
    parser.add_argument("--roi-group-mode", choices=["prefix", "object"], default="prefix")
    parser.add_argument("--skip-render", action="store_true", help="Skip rendering and only dump ROIs")
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--engine", default=None, choices=["CYCLES", "BLENDER_EEVEE", "BLENDER_WORKBENCH"])
    args = parser.parse_args(argv)

    scene = bpy.context.scene
    doc = json.loads(args.transforms.resolve().read_text(encoding="utf-8"))
    apply_matched_camera(scene, doc, args.frame_index)

    if args.dump_rois is not None:
        info = dump_projected_rois(scene, doc, args.frame_index, args.dump_rois.resolve(), group_mode=args.roi_group_mode)
        vis_cnt = sum(1 for r in info["rois"].values() if not r["occluded"])
        print(f"[MATCHED_ROIS] frame={args.frame_index} -> {args.dump_rois} ({vis_cnt} visible / {len(info['rois'])} total)")

    if not args.skip_render:
        if args.output is None:
            parser.error("--output is required unless --skip-render is passed.")
        if args.engine:
            scene.render.engine = args.engine
        if scene.render.engine == "CYCLES":
            scene.cycles.samples = int(args.samples)
            scene.cycles.use_denoising = True

        out_path = args.output.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_path)
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(write_still=True)
        print(f"[MATCHED_RENDER] frame={args.frame_index} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
