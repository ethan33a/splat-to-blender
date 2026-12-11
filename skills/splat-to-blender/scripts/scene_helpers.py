"""Clean-room Blender 5.2+ helpers and structural primitives for modular splat-to-blender modeling.

Provides:
  - Collection & zone-frame hierarchy management
  - AgX PBR / Glass material constructors
  - Cycles Metal/GPU/CPU setup
  - Pure-bmesh structural primitives (scale=(1,1,1) baked, zero bpy.ops, Blender 5.2 smooth+bevel):
      * make_beveled_panel
      * make_framed_table
      * make_hollow_vessel
      * make_tiered_shelf
      * make_rounded_cushion
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def load_scene_config(config_path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(config_path).read_text(encoding="utf-8"))


def get_or_create_collection(name: str, parent: Optional[bpy.types.Collection] = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        target_parent = parent or bpy.context.scene.collection
        target_parent.children.link(col)
    return col


def link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    col.objects.link(obj)


def get_zone_matrix(cfg: Dict[str, Any], frame_name: str = "room") -> Matrix:
    frames = cfg.get("coordinate_system", {}).get("zone_frames", {})
    info = frames.get(frame_name, {"origin": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0})
    origin = Vector(info.get("origin", [0.0, 0.0, 0.0]))
    rot = Euler(
        (
            math.radians(float(info.get("roll_deg", 0.0))),
            math.radians(float(info.get("pitch_deg", 0.0))),
            math.radians(float(info.get("yaw_deg", 0.0))),
        ),
        "XYZ",
    ).to_matrix().to_4x4()
    return Matrix.Translation(origin) @ rot


def make_zone_root(
    name: str,
    col: bpy.types.Collection,
    cfg: Dict[str, Any],
    frame_name: str = "room",
    parent: Optional[bpy.types.Object] = None,
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.matrix_local = get_zone_matrix(cfg, frame_name)
    if parent is not None:
        empty.parent = parent
    link_to_collection(empty, col)
    return empty


def make_pbr_material(
    name: str,
    base_color: Sequence[float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    coat: float = 0.0,
    specular: float = 0.5,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    rgba = (float(base_color[0]), float(base_color[1]), float(base_color[2]), 1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    return mat


def make_glass_material(
    name: str,
    ior: float = 1.49,
    roughness: float = 0.03,
    tint: Sequence[float] = (0.94, 0.96, 0.97),
) -> bpy.types.Material:
    mat = make_pbr_material(name, base_color=tint, roughness=roughness, metallic=0.0)
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["IOR"].default_value = float(ior)
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.95
    return mat


# ---------------------------------------------------------------------------
# Pure-bmesh Structural Primitives (Blender 5.2+ safe, scale=(1,1,1), no bpy.ops)
# ---------------------------------------------------------------------------

def _finalize_bmesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    location: Sequence[float],
    rot_deg: Sequence[float],
    parent: Optional[bpy.types.Object],
    col: bpy.types.Collection,
    mat: Optional[bpy.types.Material],
    smooth: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector((float(location[0]), float(location[1]), float(location[2])))
    obj.rotation_euler = Euler(
        (math.radians(float(rot_deg[0])), math.radians(float(rot_deg[1])), math.radians(float(rot_deg[2]))),
        "XYZ",
    )
    obj.scale = (1.0, 1.0, 1.0)
    if parent is not None:
        obj.parent = parent
    if mat is not None:
        obj.data.materials.append(mat)
    link_to_collection(obj, col)
    return obj


def make_beveled_panel(
    name: str,
    center: Sequence[float],
    size: Sequence[float],
    bevel_width: float = 0.0,
    segments: int = 3,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat: Optional[bpy.types.Material] = None,
    rot_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a chamfered/beveled panel with dimensions baked into vertices (scale=(1,1,1))."""
    sx, sy, sz = max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4)
    min_dim = min(sx, sy, sz)
    eff_bevel = float(bevel_width) if bevel_width > 0 else min_dim * 0.08
    eff_bevel = min(eff_bevel, min_dim * 0.42)

    bm = bmesh.new()
    mat_scale = Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat_scale)
    target_col = col or bpy.context.scene.collection
    obj = _finalize_bmesh_object(name, bm, center, rot_deg, parent, target_col, mat, smooth=False)

    if eff_bevel > 1e-5 and segments >= 1:
        mod = obj.modifiers.new(name="Bevel", type="BEVEL")
        mod.width = eff_bevel
        mod.segments = int(segments)
        mod.limit_method = "ANGLE"
        mod.harden_normals = False
    return obj


def make_rounded_cushion(
    name: str,
    center: Sequence[float],
    size: Sequence[float],
    bevel_width: float = 0.0,
    segments: int = 4,
    subdiv: int = 1,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat: Optional[bpy.types.Material] = None,
    rot_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a plush rounded sofa/recliner cushion or throw pillow (smooth-shaded + beveled)."""
    sx, sy, sz = max(float(size[0]), 1e-4), max(float(size[1]), 1e-4), max(float(size[2]), 1e-4)
    min_dim = min(sx, sy, sz)
    eff_bevel = float(bevel_width) if bevel_width > 0 else min_dim * 0.24
    eff_bevel = min(eff_bevel, min_dim * 0.45)

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    target_col = col or bpy.context.scene.collection
    obj = _finalize_bmesh_object(name, bm, center, rot_deg, parent, target_col, mat, smooth=True)

    bev = obj.modifiers.new(name="Bevel", type="BEVEL")
    bev.width = eff_bevel
    bev.segments = max(2, int(segments))
    bev.harden_normals = False

    if subdiv > 0:
        sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        sub.levels = int(subdiv)
        sub.render_levels = int(subdiv)
    return obj


def make_hollow_vessel(
    name: str,
    center_xy: Sequence[float],
    z_bottom: float,
    r_bottom: float,
    r_top: float,
    height: float,
    wall_thickness: float = 0.0,
    segments: int = 36,
    smooth: bool = True,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a closed manifold hollow bowl, cup, planter, or carafe with real wall thickness
    and flat bottom resting cleanly at `z_bottom` (zero bpy.ops, wall thickness safely clamped).
    """
    rb = max(float(r_bottom), 1e-4)
    rt = max(float(r_top), 1e-4)
    h = max(float(height), 1e-4)
    r_min = min(rb, rt)
    t = float(wall_thickness) if wall_thickness > 0 else max(r_min * 0.08, 1e-3)
    t = min(t, 0.45 * r_min)
    base_t = min(t, 0.35 * h)
    n = max(12, int(segments))

    # Build a closed revolved profile directly in bmesh:
    # outer bottom -> outer rim -> inner rim -> inner bottom (plus bottom & inner caps)
    profile = [
        (rb, 0.0),
        (rt, h),
        (max(rt - t, 1e-4), h),
        (max(rb - t, 1e-4), base_t),
    ]
    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    for r_val, z_val in profile:
        ring = []
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            ring.append(bm.verts.new((r_val * math.cos(ang), r_val * math.sin(ang), z_val)))
        rings.append(ring)

    # Side walls & rim lip
    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))

    # Outer bottom cap & inner cavity bottom cap
    v_bot_center = bm.verts.new((0.0, 0.0, 0.0))
    v_in_center = bm.verts.new((0.0, 0.0, base_t))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((rings[0][j], rings[0][i], v_bot_center))
        bm.faces.new((rings[-1][i], rings[-1][j], v_in_center))

    target_col = col or bpy.context.scene.collection
    obj = _finalize_bmesh_object(
        name, bm, (center_xy[0], center_xy[1], z_bottom), (0.0, 0.0, 0.0), parent, target_col, mat, smooth=smooth
    )
    if smooth:
        es = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
        es.use_edge_angle = True
        es.split_angle = math.radians(38.0)
    return obj


def make_framed_table(
    name_prefix: str,
    center_xy: Sequence[float],
    z_bottom: float,
    width: float,
    depth: float,
    height: float,
    top_thickness: float = 0.0,
    leg_size: float = 0.0,
    apron_height: float = 0.0,
    lower_stretcher_z: Optional[float] = None,
    top_mat: Optional[bpy.types.Material] = None,
    frame_mat: Optional[bpy.types.Material] = None,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    rot_z_deg: float = 0.0,
) -> List[bpy.types.Object]:
    """Create a complete framed table with beveled tabletop, 4 legs, upper apron rails,
    and optional lower perimeter stretcher frame resting cleanly at `z_bottom`.
    """
    w = max(float(width), 1e-3)
    d = max(float(depth), 1e-3)
    h = max(float(height), 1e-3)
    t_top = float(top_thickness) if top_thickness > 0 else max(h * 0.05, 0.02)
    ls = float(leg_size) if leg_size > 0 else max(min(w, d) * 0.055, 0.02)
    ah = float(apron_height) if apron_height > 0 else max(ls * 1.15, 0.02)
    target_col = col or bpy.context.scene.collection

    # Local anchor at (center_xy[0], center_xy[1], z_bottom) so rot_z_deg rotates entire table cleanly
    anchor = bpy.data.objects.new(f"{name_prefix}_Root", None)
    anchor.location = Vector((float(center_xy[0]), float(center_xy[1]), float(z_bottom)))
    anchor.rotation_euler = (0.0, 0.0, math.radians(float(rot_z_deg)))
    if parent is not None:
        anchor.parent = parent
    link_to_collection(anchor, target_col)

    created: List[bpy.types.Object] = [anchor]
    # 1. Beveled tabletop
    created.append(
        make_beveled_panel(
            f"{name_prefix}_Top",
            (0.0, 0.0, h - t_top / 2.0),
            (w, d, t_top),
            bevel_width=t_top * 0.14,
            segments=3,
            parent=anchor,
            col=target_col,
            mat=top_mat,
        )
    )
    # 2. Four corner legs
    leg_h = max(h - t_top, 1e-3)
    inset_x = max(w / 2.0 - ls * 0.85, ls)
    inset_y = max(d / 2.0 - ls * 0.85, ls)
    for idx, (lx, ly) in enumerate(((-inset_x, -inset_y), (inset_x, -inset_y), (-inset_x, inset_y), (inset_x, inset_y)), 1):
        created.append(
            make_beveled_panel(
                f"{name_prefix}_Leg{idx}",
                (lx, ly, leg_h / 2.0),
                (ls, ls, leg_h),
                bevel_width=ls * 0.12,
                segments=2,
                parent=anchor,
                col=target_col,
                mat=frame_mat,
            )
        )
    # 3. Upper perimeter apron rails (just beneath tabletop)
    apron_z = max(leg_h - ah / 2.0, ah / 2.0)
    span_x = max(2.0 * inset_x - ls, 1e-3)
    span_y = max(2.0 * inset_y - ls, 1e-3)
    rail_t = max(ls * 0.65, 1e-3)
    for tag, pos, sz in [
        ("ApronFront", (0.0, -inset_y, apron_z), (span_x, rail_t, ah)),
        ("ApronBack", (0.0, inset_y, apron_z), (span_x, rail_t, ah)),
        ("ApronLeft", (-inset_x, 0.0, apron_z), (rail_t, span_y, ah)),
        ("ApronRight", (inset_x, 0.0, apron_z), (rail_t, span_y, ah)),
    ]:
        created.append(
            make_beveled_panel(
                f"{name_prefix}_{tag}", pos, sz, bevel_width=rail_t * 0.12, segments=2,
                parent=anchor, col=target_col, mat=frame_mat,
            )
        )
    # 4. Optional lower perimeter stretcher frame (classic steel/wood framed coffee table)
    if lower_stretcher_z is not None:
        sz_bar = max(ls * 0.72, 1e-3)
        st_z = max(float(lower_stretcher_z), sz_bar / 2.0 + 0.002)
        for tag, pos, sz in [
            ("StretcherFront", (0.0, -inset_y, st_z), (span_x, sz_bar, sz_bar)),
            ("StretcherBack", (0.0, inset_y, st_z), (span_x, sz_bar, sz_bar)),
            ("StretcherLeft", (-inset_x, 0.0, st_z), (sz_bar, span_y, sz_bar)),
            ("StretcherRight", (inset_x, 0.0, st_z), (sz_bar, span_y, sz_bar)),
        ]:
            created.append(
                make_beveled_panel(
                    f"{name_prefix}_{tag}", pos, sz, bevel_width=sz_bar * 0.12, segments=2,
                    parent=anchor, col=target_col, mat=frame_mat,
                )
            )
    return created


def make_tiered_shelf(
    name_prefix: str,
    center_xy: Sequence[float],
    z_bottom: float,
    width: float,
    depth: float,
    height: float,
    shelf_zs: Sequence[float],
    post_size: float = 0.0,
    shelf_thickness: float = 0.0,
    has_back_panel: bool = False,
    divider_xs: Sequence[float] = (),
    shelf_mat: Optional[bpy.types.Material] = None,
    frame_mat: Optional[bpy.types.Material] = None,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    rot_z_deg: float = 0.0,
) -> List[bpy.types.Object]:
    """Create a multi-tier glass/wood media console, TV rack, or bookcase with corner posts,
    horizontal shelves at exact relative heights `shelf_zs`, optional back panel and dividers.
    """
    w = max(float(width), 1e-3)
    d = max(float(depth), 1e-3)
    h = max(float(height), 1e-3)
    ps = float(post_size) if post_size > 0 else max(min(w, d) * 0.06, 0.025)
    st = float(shelf_thickness) if shelf_thickness > 0 else max(h * 0.03, 0.02)
    target_col = col or bpy.context.scene.collection

    anchor = bpy.data.objects.new(f"{name_prefix}_Root", None)
    anchor.location = Vector((float(center_xy[0]), float(center_xy[1]), float(z_bottom)))
    anchor.rotation_euler = (0.0, 0.0, math.radians(float(rot_z_deg)))
    if parent is not None:
        anchor.parent = parent
    link_to_collection(anchor, target_col)

    created: List[bpy.types.Object] = [anchor]
    inset_x = max(w / 2.0 - ps * 0.65, ps)
    inset_y = max(d / 2.0 - ps * 0.65, ps)

    # Corner vertical posts (or full side panels if back panel is present like a bookcase)
    if has_back_panel:
        for tag, lx in (("SideLeft", -w / 2.0 + ps / 2.0), ("SideRight", w / 2.0 - ps / 2.0)):
            created.append(
                make_beveled_panel(
                    f"{name_prefix}_{tag}", (lx, 0.0, h / 2.0), (ps, d, h),
                    bevel_width=ps * 0.12, segments=2, parent=anchor, col=target_col, mat=frame_mat,
                )
            )
        back_t = max(ps * 0.45, 0.015)
        created.append(
            make_beveled_panel(
                f"{name_prefix}_BackPanel", (0.0, d / 2.0 - back_t / 2.0, h / 2.0), (max(w - 2 * ps, 1e-3), back_t, h),
                bevel_width=back_t * 0.1, segments=1, parent=anchor, col=target_col, mat=frame_mat,
            )
        )
    else:
        for idx, (lx, ly) in enumerate(((-inset_x, -inset_y), (inset_x, -inset_y), (-inset_x, inset_y), (inset_x, inset_y)), 1):
            created.append(
                make_beveled_panel(
                    f"{name_prefix}_Post{idx}", (lx, ly, h / 2.0), (ps, ps, h),
                    bevel_width=ps * 0.14, segments=2, parent=anchor, col=target_col, mat=frame_mat,
                )
            )

    # Horizontal shelves at exact relative heights
    inner_w = max(w - (2 * ps + 0.004 if has_back_panel else 0.0), 1e-3)
    inner_d = max(d - (ps * 0.55 if has_back_panel else 0.0), 1e-3)
    shelf_y = -ps * 0.25 if has_back_panel else 0.0
    for idx, sz_rel in enumerate(shelf_zs, 1):
        created.append(
            make_beveled_panel(
                f"{name_prefix}_Shelf{idx}",
                (0.0, shelf_y, float(sz_rel)),
                (inner_w, inner_d, st),
                bevel_width=st * 0.15,
                segments=2,
                parent=anchor,
                col=target_col,
                mat=shelf_mat,
            )
        )

    # Optional vertical dividers
    for idx, dx in enumerate(divider_xs, 1):
        created.append(
            make_beveled_panel(
                f"{name_prefix}_Divider{idx}",
                (float(dx), shelf_y, h / 2.0),
                (max(ps * 0.8, 0.02), max(inner_d - 0.01, 1e-3), max(h - 2 * st, 1e-3)),
                bevel_width=ps * 0.1,
                segments=2,
                parent=anchor,
                col=target_col,
                mat=frame_mat,
            )
        )
    return created


def make_recessed_cabinet(
    name_prefix: str,
    wall_face_xy: Sequence[float],
    z_bottom: float,
    width: float,
    recess_depth: float,
    height: float,
    shelf_zs: Sequence[float] = (),
    facing_axis: str = "-Y",
    rot_z_deg: Optional[float] = None,
    panel_thickness: float = 0.0,
    shelf_thickness: float = 0.0,
    trim_width: float = 0.0,
    trim_depth: float = 0.0,
    wall_clearance: float = 0.003,
    center_mullion: bool = False,
    frame_mat: Optional[bpy.types.Material] = None,
    shelf_mat: Optional[bpy.types.Material] = None,
    back_mat: Optional[bpy.types.Material] = None,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
) -> List[bpy.types.Object]:
    """Create a flush wall-recessed cabinet/niche extending strictly BEHIND the wall plane
    (never protruding into the room) with zero wall-pier overlap and zero internal Z-fighting.

    Local frame convention before `facing_axis`/`rot_z_deg`:
      - `y = 0` is the flush interior wall face (`-Y` points into the room)
      - `y in [0, +recess_depth]` recedes strictly INTO the wall cavity
      - `z in [0, height]` rises upward from `z_bottom`
    """
    axis_to_yaw = {"-Y": 0.0, "+X": 90.0, "+Y": 180.0, "-X": -90.0}
    yaw = float(rot_z_deg) if rot_z_deg is not None else axis_to_yaw.get(facing_axis.upper(), 0.0)

    clr = max(float(wall_clearance), 0.0)
    outer_w = max(float(width) - 2.0 * clr, 0.02)
    outer_h = max(float(height) - 2.0 * clr, 0.02)
    depth = max(float(recess_depth), 0.04)

    pt = float(panel_thickness) if panel_thickness > 0 else max(min(outer_w, depth) * 0.04, 0.018)
    st = float(shelf_thickness) if shelf_thickness > 0 else max(pt * 0.85, 0.015)
    tw = float(trim_width) if trim_width > 0 else max(pt * 1.15, 0.024)
    td = float(trim_depth) if trim_depth > 0 else max(pt * 0.9, 0.025)
    td = min(td, depth * 0.25)
    back_t = max(min(pt, depth * 0.15), 0.012)

    target_col = col or bpy.context.scene.collection
    anchor = bpy.data.objects.new(f"{name_prefix}_Root", None)
    anchor.location = Vector((float(wall_face_xy[0]), float(wall_face_xy[1]), float(z_bottom) + clr))
    anchor.rotation_euler = (0.0, 0.0, math.radians(yaw))
    if parent is not None:
        anchor.parent = parent
    link_to_collection(anchor, target_col)

    created: List[bpy.types.Object] = [anchor]
    carcass_mat = shelf_mat or frame_mat
    inner_w = max(outer_w - 2.0 * pt, 0.01)
    inner_h = max(outer_h - 2.0 * pt, 0.01)
    cavity_y0 = td + 0.002
    cavity_d = max(depth - cavity_y0, 0.01)

    # 1. Recessed carcass box (top & bottom full width; left & right side cheeks clamped between them)
    for tag, pos, sz in [
        ("Bottom", (0.0, cavity_y0 + cavity_d / 2.0, pt / 2.0), (outer_w, cavity_d, pt)),
        ("Top", (0.0, cavity_y0 + cavity_d / 2.0, outer_h - pt / 2.0), (outer_w, cavity_d, pt)),
        ("SideLeft", (-outer_w / 2.0 + pt / 2.0, cavity_y0 + cavity_d / 2.0, outer_h / 2.0), (pt, cavity_d, max(inner_h - 0.002, 0.005))),
        ("SideRight", (outer_w / 2.0 - pt / 2.0, cavity_y0 + cavity_d / 2.0, outer_h / 2.0), (pt, cavity_d, max(inner_h - 0.002, 0.005))),
    ]:
        created.append(
            make_beveled_panel(
                f"{name_prefix}_{tag}",
                pos,
                sz,
                bevel_width=min(pt * 0.08, 0.005),
                segments=1,
                parent=anchor,
                col=target_col,
                mat=carcass_mat,
            )
        )

    # 2. Recessed rear backing panel (supports backlit emission material directly without Z-fighting)
    created.append(
        make_beveled_panel(
            f"{name_prefix}_BackPanel",
            (0.0, depth - back_t / 2.0, outer_h / 2.0),
            (max(inner_w - 0.002, 0.005), back_t, max(inner_h - 0.002, 0.005)),
            bevel_width=0.0,
            segments=1,
            parent=anchor,
            col=target_col,
            mat=back_mat or carcass_mat,
        )
    )

    # 3. Flush perimeter reveal frame (strictly inside outer_w x outer_h, front face flush at y = 0.0)
    trim_h_inner = max(outer_h - 2.0 * tw - 0.002, 0.005)
    for tag, pos, sz in [
        ("TrimBottom", (0.0, td / 2.0, tw / 2.0), (outer_w, td, tw)),
        ("TrimTop", (0.0, td / 2.0, outer_h - tw / 2.0), (outer_w, td, tw)),
        ("TrimLeft", (-outer_w / 2.0 + tw / 2.0, td / 2.0, outer_h / 2.0), (tw, td, trim_h_inner)),
        ("TrimRight", (outer_w / 2.0 - tw / 2.0, td / 2.0, outer_h / 2.0), (tw, td, trim_h_inner)),
    ]:
        created.append(
            make_beveled_panel(
                f"{name_prefix}_{tag}",
                pos,
                sz,
                bevel_width=min(tw * 0.1, 0.004),
                segments=1,
                parent=anchor,
                col=target_col,
                mat=frame_mat,
            )
        )

    # 4. Optional flush vertical center mullion at y in [0, td]
    if center_mullion:
        created.append(
            make_beveled_panel(
                f"{name_prefix}_CenterMullion",
                (0.0, td / 2.0, outer_h / 2.0),
                (tw, td, trim_h_inner),
                bevel_width=min(tw * 0.08, 0.004),
                segments=1,
                parent=anchor,
                col=target_col,
                mat=frame_mat,
            )
        )

    # 5. Recessed horizontal shelves strictly inside cavity behind flush reveal frame
    shelf_y0 = max(td + 0.004, 0.015)
    shelf_y1 = max(depth - back_t - 0.004, shelf_y0 + 0.01)
    shelf_d = shelf_y1 - shelf_y0
    shelf_yc = 0.5 * (shelf_y0 + shelf_y1)
    z_lo_clamp = pt + st / 2.0 + 0.005
    z_hi_clamp = max(outer_h - pt - st / 2.0 - 0.005, z_lo_clamp)
    for idx, sz_rel in enumerate(shelf_zs, 1):
        sz_clamped = max(z_lo_clamp, min(float(sz_rel), z_hi_clamp))
        created.append(
            make_beveled_panel(
                f"{name_prefix}_Shelf{idx}",
                (0.0, shelf_yc, sz_clamped),
                (max(inner_w - 0.004, 0.005), shelf_d, st),
                bevel_width=min(st * 0.1, 0.004),
                segments=1,
                parent=anchor,
                col=target_col,
                mat=shelf_mat or carcass_mat,
            )
        )

    return created


def configure_cycles(scene: bpy.types.Scene, cfg: Dict[str, Any], samples: Optional[int] = None) -> str:
    rcfg = cfg.get("render", {})
    scene.render.engine = rcfg.get("engine", "CYCLES")

    device_label = "CPU"
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = int(samples or rcfg.get("samples_preview", 16))
        scene.cycles.use_denoising = True
        bounces = rcfg.get("bounces", {})
        scene.cycles.max_bounces = int(bounces.get("max", 6))
        scene.cycles.diffuse_bounces = int(bounces.get("diffuse", 4))
        scene.cycles.glossy_bounces = int(bounces.get("glossy", 3))
        scene.cycles.transmission_bounces = int(bounces.get("transmission", 6))
        scene.cycles.transparent_max_bounces = int(bounces.get("transparent_max", 8))

        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("METAL", "OPTIX", "CUDA", "HIP"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    gpu_devs = [d for d in prefs.devices if d.type == backend]
                    if gpu_devs:
                        for d in prefs.devices:
                            d.use = d.type == backend
                        scene.cycles.device = "GPU"
                        device_label = backend
                        break
                except Exception:
                    continue
        except Exception:
            scene.cycles.device = "CPU"

    res = rcfg.get("resolution", [1080, 1080])
    scene.render.resolution_x = int(res[0])
    scene.render.resolution_y = int(res[1])
    scene.render.resolution_percentage = 100

    cm = rcfg.get("color_management", {})
    try:
        scene.view_settings.view_transform = cm.get("view_transform", "AgX")
        look = cm.get("look")
        if look:
            scene.view_settings.look = look
        scene.view_settings.exposure = float(cm.get("exposure", 0.0))
    except Exception:
        pass
    return device_label


def import_glb_in_bbox(
    name: str,
    glb_path: str | Path,
    target_size: Tuple[float, float, float],
    bottom_center: Tuple[float, float, float],
    rot_z_deg: float = 0.0,
    uniform_scale: bool = True,
    mat: Optional[Any] = None,
    collection: Optional[Any] = None,
    parent: Optional[Any] = None,
    roughness: float = 0.58,
    decimate_ratio: Optional[float] = None,
) -> Any:
    """Import an organic/hero .glb asset, normalize it strictly to target_size with
    bottom-center anchored at `bottom_center` (baked unit scale), and wire vertex colors."""
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    glb = Path(glb_path).expanduser().resolve()
    if not glb.is_file():
        raise FileNotFoundError(f"GLB asset not found: {glb}")

    before_objs = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    mesh_objs = [o for o in new_objs if o.type == "MESH" and o.data is not None]
    if not mesh_objs:
        for o in new_objs:
            bpy.data.objects.remove(o, do_unlink=True)
        raise RuntimeError(f"Imported GLB contained no mesh objects: {glb}")

    bpy.context.view_layer.update()

    # Bake each imported mesh's world matrix directly into its vertices and clear parenting
    for m_obj in mesh_objs:
        world_m = m_obj.matrix_world.copy()
        m_obj.parent = None
        m_obj.matrix_world = Matrix.Identity(4)
        m_obj.data.transform(world_m)

    # Remove non-mesh helper nodes (Empties, Cameras, Armatures)
    for o in new_objs:
        if o not in mesh_objs:
            bpy.data.objects.remove(o, do_unlink=True)

    # Join multiple sub-meshes into one clean editable object
    primary = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m_obj in mesh_objs:
            m_obj.select_set(True)
        bpy.context.view_layer.objects.active = primary
        bpy.ops.object.join()

    primary.name = name
    if primary.data is not None:
        primary.data.name = f"{name}_Mesh"

    # Optional decimation to keep Cycles & BVH snappy on dense Marching-Cubes meshes
    if decimate_ratio is not None and 0.02 <= float(decimate_ratio) < 0.99:
        mod = primary.modifiers.new(name="DecimateHero", type="DECIMATE")
        mod.ratio = float(decimate_ratio)
        bpy.ops.object.select_all(action="DESELECT")
        primary.select_set(True)
        bpy.context.view_layer.objects.active = primary
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Normalize vertices: bottom-center -> (0,0,0), fit inside target_size, bake unit scale
    verts = primary.data.vertices
    if not verts:
        raise RuntimeError(f"Imported GLB mesh has 0 vertices: {glb}")
    xs = [v.co.x for v in verts]
    ys = [v.co.y for v in verts]
    zs = [v.co.z for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cur_dx = max(max_x - min_x, 1e-6)
    cur_dy = max(max_y - min_y, 1e-6)
    cur_dz = max(max_z - min_z, 1e-6)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    tx, ty, tz = [max(float(v), 1e-4) for v in target_size]
    if uniform_scale:
        s = min(tx / cur_dx, ty / cur_dy, tz / cur_dz)
        sx = sy = sz = s
    else:
        sx, sy, sz = tx / cur_dx, ty / cur_dy, tz / cur_dz

    bm = bmesh.new()
    bm.from_mesh(primary.data)
    for v in bm.verts:
        v.co = Vector((
            (v.co.x - cx) * sx,
            (v.co.y - cy) * sy,
            (v.co.z - min_z) * sz,
        ))
    bm.normal_update()
    bm.to_mesh(primary.data)
    bm.free()
    primary.data.update()

    # Smooth shading for organic assets
    for poly in primary.data.polygons:
        poly.use_smooth = True

    primary.location = tuple(float(v) for v in bottom_center)
    primary.rotation_mode = "XYZ"
    primary.rotation_euler = (0.0, 0.0, math.radians(float(rot_z_deg)))
    primary.scale = (1.0, 1.0, 1.0)

    # Wire material: explicit override OR auto vertex-color Principled BSDF
    if mat is not None:
        primary.data.materials.clear()
        primary.data.materials.append(mat)
    else:
        has_tex_mat = any(
            m is not None
            and m.use_nodes
            and any(n.type == "TEX_IMAGE" for n in m.node_tree.nodes)
            for m in primary.data.materials
        )
        if not has_tex_mat:
            color_attr_name = None
            if hasattr(primary.data, "color_attributes") and len(primary.data.color_attributes) > 0:
                color_attr_name = primary.data.color_attributes[0].name
            auto_mat = bpy.data.materials.new(name=f"Mat_{name}_GLB")
            auto_mat.use_nodes = True
            nt = auto_mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                if "Roughness" in bsdf.inputs:
                    bsdf.inputs["Roughness"].default_value = float(roughness)
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.25
                if color_attr_name:
                    attr_node = nt.nodes.new("ShaderNodeVertexColor")
                    attr_node.layer_name = color_attr_name
                    nt.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
            primary.data.materials.clear()
            primary.data.materials.append(auto_mat)

    if collection is not None:
        for old_col in list(primary.users_collection):
            old_col.objects.unlink(primary)
        collection.objects.link(primary)

    if parent is not None:
        primary.parent = parent

    bpy.context.view_layer.update()
    return primary


def make_recessed_sink_countertop(
    name_prefix: str,
    center: Sequence[float],
    size: Sequence[float],
    sink_center_xy: Sequence[float],
    sink_size_xy: Sequence[float],
    sink_depth: float = 0.28,
    wall_thickness: float = 0.025,
    counter_mat: Optional[Any] = None,
    sink_mat: Optional[Any] = None,
    parent: Optional[Any] = None,
    col: Optional[Any] = None,
    bevel_width: float = 0.014,
) -> List[Any]:
    """Create a seamless monolithic countertop with a TRUE single-mesh cutout hole (ZERO internal
    butt-joint cracks on the front edge!) and a 5-wall recessed hollow stainless sink basin.
    """
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    scx, scy = float(sink_center_xy[0]), float(sink_center_xy[1])
    sw, sd = float(sink_size_xy[0]), float(sink_size_xy[1])
    sdepth = max(float(sink_depth), sz + 0.05)
    wt = max(float(wall_thickness), 0.01)

    x0, x1 = cx - sx * 0.5, cx + sx * 0.5
    y0, y1 = cy - sy * 0.5, cy + sy * 0.5
    hx0 = max(x0 + 0.04, scx - sw * 0.5)
    hx1 = min(x1 - 0.04, scx + sw * 0.5)
    hy0 = max(y0 + 0.04, scy - sd * 0.5)
    hy1 = min(y1 - 0.04, scy + sd * 0.5)
    z_bot, z_top = cz - sz * 0.5, cz + sz * 0.5

    # Build ONE monolithic seamless ring slab in bmesh (4 corner-mitred quads top/bottom + outer/inner rims)
    bm = bmesh.new()
    outer_xy = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inner_xy = [(hx0, hy0), (hx1, hy0), (hx1, hy1), (hx0, hy1)]
    ob = [bm.verts.new((px - cx, py - cy, z_bot - cz)) for px, py in outer_xy]
    ot = [bm.verts.new((px - cx, py - cy, z_top - cz)) for px, py in outer_xy]
    ib = [bm.verts.new((px - cx, py - cy, z_bot - cz)) for px, py in inner_xy]
    it = [bm.verts.new((px - cx, py - cy, z_top - cz)) for px, py in inner_xy]
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((ob[i], ob[j], ot[j], ot[i]))  # outer side
        bm.faces.new((it[i], it[j], ib[j], ib[i]))  # inner cutout wall
        bm.faces.new((ot[i], ot[j], it[j], it[i]))  # seamless top face
        bm.faces.new((ib[i], ib[j], ob[j], ob[i]))  # bottom face

    target_col = col or bpy.context.scene.collection
    slab = _finalize_bmesh_object(
        f"{name_prefix}_Slab", bm, (cx, cy, cz), (0.0, 0.0, 0.0), parent, target_col, counter_mat, smooth=False
    )
    if bevel_width > 1e-4:
        mod = slab.modifiers.new(name="Bevel", type="BEVEL")
        mod.width = min(float(bevel_width), sz * 0.35)
        mod.segments = 2
        mod.limit_method = "ANGLE"

    objs: List[Any] = [slab]

    # 5-wall recessed hollow sink basin tucked cleanly inside cutout (clearance 0.004 from slab)
    eps = 0.004
    bx0, bx1 = hx0 + eps, hx1 - eps
    by0, by1 = hy0 + eps, hy1 - eps
    bw, bd = max(bx1 - bx0, 0.06), max(by1 - by0, 0.06)
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
    bz_mid = z_top - sdepth * 0.5

    objs.append(make_beveled_panel(
        f"{name_prefix}_SinkFloor", (bcx, bcy, z_top - sdepth + wt * 0.5), (bw, bd, wt),
        bevel_width=0.004, segments=1, parent=parent, col=col, mat=sink_mat,
    ))
    objs.append(make_beveled_panel(
        f"{name_prefix}_SinkWallW", (bx0 + wt * 0.5, bcy, bz_mid), (wt, bd - 2 * wt, sdepth),
        bevel_width=0.003, segments=1, parent=parent, col=col, mat=sink_mat,
    ))
    objs.append(make_beveled_panel(
        f"{name_prefix}_SinkWallE", (bx1 - wt * 0.5, bcy, bz_mid), (wt, bd - 2 * wt, sdepth),
        bevel_width=0.003, segments=1, parent=parent, col=col, mat=sink_mat,
    ))
    objs.append(make_beveled_panel(
        f"{name_prefix}_SinkWallS", (bcx, by0 + wt * 0.5, bz_mid), (bw, wt, sdepth),
        bevel_width=0.003, segments=1, parent=parent, col=col, mat=sink_mat,
    ))
    objs.append(make_beveled_panel(
        f"{name_prefix}_SinkWallN", (bcx, by1 - wt * 0.5, bz_mid), (bw, wt, sdepth),
        bevel_width=0.003, segments=1, parent=parent, col=col, mat=sink_mat,
    ))
    return objs


# Re-export procedural material & curved fixture helpers for ergonomic single-import usage
from material_and_fixture_helpers import (  # noqa: E402, F401
    make_curved_faucet,
    make_gingham_material,
    make_pegboard_material,
    make_striped_rug_material,
    make_tile_material,
    make_tube_along_points,
    make_wood_plank_material,
)
