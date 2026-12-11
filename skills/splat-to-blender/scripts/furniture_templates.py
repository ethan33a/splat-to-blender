"""Parametric Hero Furniture Template Library (`furniture_templates.py`, pure bmesh, Blender 5.2+).

Eliminates ad-hoc boxy improvisation on iconic complex furniture by providing reusable,
dimension-parameterized, 100% editable Blender templates anchored at `(bottom_center, rot_z_deg)`:

  - `make_baby_grand_piano(...)`: True S-curved rim & lid, white/black 88-key octave clusters,
    angled music desk with sheet music, 3 tapered legs + brass casters, twin-post brass pedal lyre.
  - `make_c_side_table(...)`: True 2-leg C-shaped cantilever sofa side table (legs strictly on the
    open side, thin bottom U-frame slides beside/under sofa -> zero sofa-leg interference).
  - `make_front_load_washer(...)`: Beveled body, recessed black-glass porthole, brushed chrome ring,
    inner drum, rotary selector dial, LED strip, detergent seam & energy sticker.
  - `make_multi_seat_sofa(...)`: Recessed plinth, framed base, N rounded seat cushions, pitched
    back cushions, and sculpted armrests parented under one clean `<name>_Root`.
  - `make_modern_toilet(...)`: Smooth rounded porcelain pedestal/bowl, contoured oval seat/lid,
    curved slim dual-flush cistern tank & chrome flush button.
  - `make_slanted_range_hood(...)`: Slanted/stepped dark-steel canopy, front fascia lip, dark
    underside baffle grille, and recessed warm LED lamp.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Vector

import scene_helpers as sh


def _make_root(
    name: str,
    bottom_center: Sequence[float],
    rot_z_deg: float,
    parent: Optional[bpy.types.Object],
    col: Optional[bpy.types.Collection],
) -> bpy.types.Object:
    root = bpy.data.objects.new(f"{name}_Root", None)
    root.location = (float(bottom_center[0]), float(bottom_center[1]), float(bottom_center[2]))
    root.rotation_mode = "XYZ"
    root.rotation_euler = (0.0, 0.0, math.radians(float(rot_z_deg)))
    if parent is not None:
        root.parent = parent
    sh.link_to_collection(root, col or bpy.context.scene.collection)
    return root


def _extrude_polygon_2d(
    name: str,
    pts_2d: Sequence[Tuple[float, float]],
    z_bot: float,
    z_top: float,
    parent: bpy.types.Object,
    col: bpy.types.Collection,
    mat: Optional[bpy.types.Material],
    bevel_width: float = 0.015,
    smooth_sides: bool = True,
) -> bpy.types.Object:
    """Extrude a clean 2D CCW contour `(x, y)` into a solid manifold 3D prism with smooth curved rim."""
    bm = bmesh.new()
    bot_v = [bm.verts.new((float(x), float(y), float(z_bot))) for x, y in pts_2d]
    top_v = [bm.verts.new((float(x), float(y), float(z_top))) for x, y in pts_2d]
    n = len(pts_2d)
    for i in range(n):
        j = (i + 1) % n
        f = bm.faces.new((bot_v[i], bot_v[j], top_v[j], top_v[i]))
        f.smooth = smooth_sides
    bm.faces.new(list(reversed(bot_v)))
    bm.faces.new(top_v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    if mat is not None:
        obj.data.materials.append(mat)
    sh.link_to_collection(obj, col)

    if bevel_width > 1e-4:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = min(float(bevel_width), abs(z_top - z_bot) * 0.35)
        bev.segments = 2
        bev.limit_method = "ANGLE"
    if smooth_sides:
        es = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
        es.use_edge_angle = True
        es.split_angle = math.radians(40.0)
    return obj


def make_baby_grand_piano(
    name: str,
    bottom_center: Sequence[float],
    width: float = 2.85,
    depth: float = 3.20,
    height: float = 2.00,
    rot_z_deg: float = 0.0,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat_body: Optional[bpy.types.Material] = None,
    mat_keys: Optional[bpy.types.Material] = None,
    mat_brass: Optional[bpy.types.Material] = None,
    mat_score: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a realistic S-curved Baby Grand Piano with keyboard octaves, music desk, legs & pedal lyre.

    Local orientation: keyboard faces `-Y`, straight bass spine runs along `-X` (`x = -width/2`),
    classic treble S-curve sweeps along `+X` toward the rounded tail at `+Y`.
    """
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    m_body = mat_body or sh.make_pbr_material(f"{name}_GlossBlack", (0.014, 0.014, 0.018), roughness=0.06, coat=0.92)
    m_keys = mat_keys or sh.make_pbr_material(f"{name}_IvoryKeys", (0.90, 0.89, 0.85), roughness=0.22)
    m_brass = mat_brass or sh.make_pbr_material(f"{name}_Brass", (0.78, 0.60, 0.22), roughness=0.20, metallic=0.95)
    m_score = mat_score or sh.make_pbr_material(f"{name}_SheetMusic", (0.90, 0.88, 0.82), roughness=0.76)

    w = float(width)
    d = float(depth)
    h = float(height)
    # Normalized S-curve grand piano rim contour in local (x/w, y/d) around center:
    # Bass spine on left (-0.50), rounded tail at top (+0.52), treble S-curve sweep on right (+0.50 -> +0.20 -> -0.05)
    norm_contour = [
        (-0.50, -0.34),  # front-left cheek corner
        (0.50, -0.34),   # front-right cheek corner
        (0.50, -0.08),   # right side straight behind cheek
        (0.46, 0.02),    # start of S-curve inward bend
        (0.36, 0.11),
        (0.24, 0.18),    # waist concavity
        (0.16, 0.27),
        (0.12, 0.36),    # tail sweep
        (0.06, 0.45),
        (-0.04, 0.51),   # rounded tail apex
        (-0.18, 0.53),
        (-0.33, 0.50),
        (-0.44, 0.43),
        (-0.49, 0.32),
        (-0.50, 0.16),   # straight bass spine back to front-left
    ]
    rim_pts = [(u * w, v * d) for u, v in norm_contour]
    lid_pts = [(u * w * 1.018, v * d * 1.015) for u, v in norm_contour]

    z_rim_bot = h * 0.66
    z_rim_top = h * 0.96
    _extrude_polygon_2d(f"{name}_Rim", rim_pts, z_rim_bot, z_rim_top, root, target_col, m_body, bevel_width=0.02, smooth_sides=True)
    _extrude_polygon_2d(f"{name}_Lid", lid_pts, z_rim_top + 0.005, h, root, target_col, m_body, bevel_width=0.015, smooth_sides=True)

    # Keybed protruding forward along -Y + side cheek blocks + fallboard
    kb_y = -0.34 * d - 0.13 * d
    sh.make_beveled_panel(f"{name}_Keybed", (0.0, kb_y, z_rim_bot + 0.02), (w * 0.98, d * 0.25, h * 0.07), bevel_width=0.015, segments=2, parent=root, col=target_col, mat=m_body)
    for sx in (-0.465, 0.465):
        sh.make_beveled_panel(f"{name}_Cheek_{sx:+.2f}", (sx * w, kb_y + 0.02 * d, z_rim_bot + 0.10), (w * 0.065, d * 0.22, h * 0.13), bevel_width=0.012, segments=2, parent=root, col=target_col, mat=m_body)
    # White ivory keyboard bed + grouped black sharp keys (7 octave groups of 2+3!)
    key_span = w * 0.84
    sh.make_beveled_panel(f"{name}_WhiteKeys", (0.0, kb_y - 0.01 * d, z_rim_bot + 0.072), (key_span, d * 0.16, h * 0.032), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=m_keys)
    n_oct = 7
    oct_w = key_span / n_oct
    for oi in range(n_oct):
        ox0 = -0.5 * key_span + oi * oct_w
        for frac in (0.14, 0.29, 0.56, 0.71, 0.86):
            kx = ox0 + frac * oct_w
            sh.make_beveled_panel(
                f"{name}_Sharp_{oi}_{int(frac*100)}",
                (kx, kb_y + 0.028 * d, z_rim_bot + 0.098),
                (oct_w * 0.075, d * 0.095, h * 0.026),
                bevel_width=0.002, segments=1, parent=root, col=target_col, mat=m_body,
            )
    # Gold logo badge on fallboard + angled music desk & open two-page sheet music
    sh.make_beveled_panel(f"{name}_Logo", (0.0, -0.34 * d - 0.012, z_rim_bot + 0.22), (w * 0.12, 0.015, h * 0.032), bevel_width=0.0, parent=root, col=target_col, mat=m_brass)
    sh.make_beveled_panel(f"{name}_MusicDesk", (0.0, -0.24 * d, h + 0.15 * h), (w * 0.54, 0.04, h * 0.28), bevel_width=0.01, segments=2, parent=root, col=target_col, mat=m_body, rot_deg=(-18, 0, 0))
    sh.make_beveled_panel(f"{name}_ScoreL", (-w * 0.10, -0.255 * d, h + 0.16 * h), (w * 0.18, 0.02, h * 0.30), bevel_width=0.004, segments=1, parent=root, col=target_col, mat=m_score, rot_deg=(-18, 0, 4))
    sh.make_beveled_panel(f"{name}_ScoreR", (w * 0.10, -0.255 * d, h + 0.16 * h), (w * 0.18, 0.02, h * 0.30), bevel_width=0.004, segments=1, parent=root, col=target_col, mat=m_score, rot_deg=(-18, 0, -4))

    # 3 tapered legs with brass casters
    leg_h = z_rim_bot - 0.06
    for idx, (lx, ly) in enumerate(((-0.40 * w, -0.24 * d), (0.40 * w, -0.24 * d), (-0.22 * w, 0.42 * d)), 1):
        sh.make_hollow_vessel(
            f"{name}_Leg{idx}", (lx, ly), 0.06,
            r_bottom=w * 0.022, r_top=w * 0.038, height=leg_h,
            wall_thickness=w * 0.020, segments=20, smooth=True, parent=root, col=target_col, mat=m_body,
        )
        sh.make_hollow_vessel(
            f"{name}_Caster{idx}", (lx, ly), 0.0,
            r_bottom=w * 0.024, r_top=w * 0.024, height=0.065,
            wall_thickness=w * 0.020, segments=16, smooth=True, parent=root, col=target_col, mat=m_brass,
        )

    # Twin-post pedal lyre + pedal box + 3 polished brass pedals
    lyre_y = -0.18 * d
    for sx in (-0.065 * w, 0.065 * w):
        sh.make_beveled_panel(f"{name}_LyrePost_{sx:+.2f}", (sx, lyre_y, z_rim_bot * 0.56), (0.055, 0.055, z_rim_bot * 0.80), bevel_width=0.01, segments=1, parent=root, col=target_col, mat=m_body)
    sh.make_beveled_panel(f"{name}_PedalBox", (0.0, lyre_y, 0.14), (w * 0.17, d * 0.07, 0.13), bevel_width=0.015, segments=2, parent=root, col=target_col, mat=m_body)
    for px in (-0.042 * w, 0.0, 0.042 * w):
        sh.make_beveled_panel(f"{name}_Pedal_{px:+.2f}", (px, lyre_y - d * 0.045, 0.13), (w * 0.024, d * 0.06, 0.025), bevel_width=0.004, segments=1, parent=root, col=target_col, mat=m_brass)
    return root


def make_c_side_table(
    name: str,
    bottom_center: Sequence[float],
    width: float = 1.00,
    depth: float = 0.86,
    height: float = 1.35,
    leg_side: str = "-X",
    rot_z_deg: float = 0.0,
    top_thickness: float = 0.055,
    tube_size: float = 0.048,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    top_mat: Optional[bpy.types.Material] = None,
    frame_mat: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a true 2-leg C-shaped cantilever sofa side table (ZERO legs on the sofa side!).

    `leg_side`: `"-X"` puts the 2 upright legs on the `-X` edge so the `+X` side is 100% open
    to cantilever over/beside a sofa without leg interference (supports `"-X"`, `"+X"`, `"-Y"`, `"+Y"`).
    """
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    w, d, h = float(width), float(depth), float(height)
    tt = float(top_thickness)
    ts = float(tube_size)
    hx, hy = 0.5 * w - ts * 0.6, 0.5 * d - ts * 0.6

    # Beveled tabletop
    sh.make_beveled_panel(f"{name}_Top", (0.0, 0.0, h - tt * 0.5), (w, d, tt), bevel_width=0.012, segments=2, parent=root, col=target_col, mat=top_mat)

    # Top perimeter steel support frame right below tabletop
    z_top_rail = h - tt - ts * 0.5
    sh.make_beveled_panel(f"{name}_TopRailS", (0.0, -hy, z_top_rail), (w - ts * 0.4, ts, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
    sh.make_beveled_panel(f"{name}_TopRailN", (0.0, hy, z_top_rail), (w - ts * 0.4, ts, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
    sh.make_beveled_panel(f"{name}_TopRailW", (-hx, 0.0, z_top_rail), (ts, d - ts * 2.0, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
    sh.make_beveled_panel(f"{name}_TopRailE", (hx, 0.0, z_top_rail), (ts, d - ts * 2.0, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)

    # ONLY 2 upright legs on `leg_side` + open C-shaped bottom U-rail (no upright legs on opposite side!)
    leg_h = h - tt - ts * 2.0
    z_leg = ts + leg_h * 0.5
    z_bot = ts * 0.5
    if leg_side in ("-X", "+X"):
        lx = -hx if leg_side == "-X" else hx
        # 2 vertical legs on `leg_side`
        sh.make_beveled_panel(f"{name}_LegS", (lx, -hy, z_leg), (ts, ts, leg_h), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_LegN", (lx, hy, z_leg), (ts, ts, leg_h), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        # Bottom U-base: spine on `leg_side` + two horizontal bottom runners extending ~72% toward open side (stopping cleanly short of sofa frame!)
        run_len = w * 0.70
        run_cx = (lx + run_len * 0.5 - ts * 0.5) if leg_side == "-X" else (lx - run_len * 0.5 + ts * 0.5)
        sh.make_beveled_panel(f"{name}_BotSpine", (lx, 0.0, z_bot), (ts, d - ts * 0.4, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_BotRunnerS", (run_cx, -hy, z_bot), (run_len, ts, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_BotRunnerN", (run_cx, hy, z_bot), (run_len, ts, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
    else:
        ly = -hy if leg_side == "-Y" else hy
        sh.make_beveled_panel(f"{name}_LegW", (-hx, ly, z_leg), (ts, ts, leg_h), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_LegE", (hx, ly, z_leg), (ts, ts, leg_h), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        run_len = d * 0.70
        run_cy = (ly + run_len * 0.5 - ts * 0.5) if leg_side == "-Y" else (ly - run_len * 0.5 + ts * 0.5)
        sh.make_beveled_panel(f"{name}_BotSpine", (0.0, ly, z_bot), (w - ts * 0.4, ts, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_BotRunnerW", (-hx, run_cy, z_bot), (ts, run_len, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
        sh.make_beveled_panel(f"{name}_BotRunnerE", (hx, run_cy, z_bot), (ts, run_len, ts), bevel_width=0.006, segments=1, parent=root, col=target_col, mat=frame_mat)
    return root


def make_front_load_washer(
    name: str,
    bottom_center: Sequence[float],
    width: float = 1.34,
    depth: float = 1.34,
    height: float = 2.32,
    rot_z_deg: float = 0.0,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat_body: Optional[bpy.types.Material] = None,
    mat_door: Optional[bpy.types.Material] = None,
    mat_chrome: Optional[bpy.types.Material] = None,
    mat_label: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a realistic front-load washing machine facing local `-Y`."""
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    m_body = mat_body or sh.make_pbr_material(f"{name}_White", (0.93, 0.93, 0.93), roughness=0.28, coat=0.25)
    m_door = mat_door or sh.make_pbr_material(f"{name}_DarkDoor", (0.035, 0.038, 0.045), roughness=0.12, coat=0.75)
    m_chrome = mat_chrome or sh.make_pbr_material(f"{name}_Chrome", (0.78, 0.80, 0.82), roughness=0.18, metallic=0.94)
    m_drum = sh.make_pbr_material(f"{name}_InnerDrum", (0.28, 0.30, 0.32), roughness=0.35, metallic=0.85)
    m_lbl = mat_label or sh.make_pbr_material(f"{name}_EnergyLabel", (0.14, 0.42, 0.84), roughness=0.45)

    w, d, h = float(width), float(depth), float(height)
    front_y = -0.5 * d

    # Main beveled white cabinet
    sh.make_beveled_panel(f"{name}_Body", (0.0, 0.0, h * 0.5), (w, d, h), bevel_width=0.025, segments=2, parent=root, col=target_col, mat=m_body)
    # Recessed drum glass backplate + brushed chrome bezel + black outer porthole ring
    r_port = min(w, h) * 0.38
    z_port = h * 0.46
    drum = sh.make_hollow_vessel(f"{name}_DrumGlass", (0.0, 0.0), 0.0, r_bottom=r_port * 0.78, r_top=r_port * 0.78, height=0.04, wall_thickness=r_port * 0.75, segments=48, smooth=True, parent=root, col=target_col, mat=m_drum)
    drum.location = (0.0, front_y - 0.01, z_port)
    drum.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    ring = sh.make_hollow_vessel(f"{name}_Porthole", (0.0, 0.0), 0.0, r_bottom=r_port, r_top=r_port * 0.96, height=0.09, wall_thickness=r_port * 0.26, segments=48, smooth=True, parent=root, col=target_col, mat=m_door)
    ring.location = (0.0, front_y - 0.015, z_port)
    ring.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    bezel = sh.make_hollow_vessel(f"{name}_ChromeRing", (0.0, 0.0), 0.0, r_bottom=r_port * 0.76, r_top=r_port * 0.76, height=0.08, wall_thickness=r_port * 0.06, segments=48, smooth=True, parent=root, col=target_col, mat=m_chrome)
    bezel.location = (0.0, front_y - 0.025, z_port)
    bezel.rotation_euler = (math.pi / 2.0, 0.0, 0.0)

    # Central rotary program dial + LED display + detergent drawer seam + energy label
    dial = sh.make_hollow_vessel(f"{name}_Dial", (0.0, 0.0), 0.0, r_bottom=w * 0.085, r_top=w * 0.075, height=0.055, wall_thickness=w * 0.04, segments=32, smooth=True, parent=root, col=target_col, mat=m_door)
    dial.location = (0.0, front_y - 0.005, h * 0.87)
    dial.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    sh.make_beveled_panel(f"{name}_Display", (w * 0.21, front_y - 0.01, h * 0.87), (w * 0.24, 0.025, h * 0.045), bevel_width=0.005, segments=1, parent=root, col=target_col, mat=m_door)
    sh.make_beveled_panel(f"{name}_EnergyLabel", (w * 0.37, front_y - 0.008, h * 0.74), (w * 0.12, 0.012, h * 0.12), bevel_width=0.0, parent=root, col=target_col, mat=m_lbl)
    return root


def make_modern_toilet(
    name: str,
    bottom_center: Sequence[float],
    width: float = 0.76,
    depth: float = 1.24,
    height: float = 1.82,
    rot_z_deg: float = 0.0,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat_ceramic: Optional[bpy.types.Material] = None,
    mat_chrome: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a smooth rounded porcelain toilet facing local `-Y` (tank at `+Y`, bowl at `-Y`)."""
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    m_cer = mat_ceramic or sh.make_pbr_material(f"{name}_Porcelain", (0.95, 0.95, 0.95), roughness=0.14, coat=0.60)
    m_chr = mat_chrome or sh.make_pbr_material(f"{name}_FlushChrome", (0.82, 0.83, 0.85), roughness=0.18, metallic=0.95)

    w, d, h = float(width), float(depth), float(height)
    # Curved slim rear cistern tank
    sh.make_beveled_panel(f"{name}_Tank", (0.0, d * 0.32, h * 0.50), (w * 0.96, d * 0.34, h * 1.00), bevel_width=0.08, segments=3, parent=root, col=target_col, mat=m_cer)
    sh.make_beveled_panel(f"{name}_FlushButton", (0.0, d * 0.32, h + 0.01), (w * 0.22, d * 0.08, 0.025), bevel_width=0.006, segments=2, parent=root, col=target_col, mat=m_chr)
    # Smooth tapered oval pedestal & bowl
    sh.make_hollow_vessel(
        f"{name}_Bowl", (0.0, -d * 0.08), 0.0,
        r_bottom=w * 0.40, r_top=w * 0.48, height=h * 0.45,
        wall_thickness=w * 0.14, segments=36, smooth=True, parent=root, col=target_col, mat=m_cer,
    )
    sh.make_rounded_cushion(f"{name}_SeatLid", (0.0, -d * 0.12, h * 0.47), (w * 0.96, d * 0.72, h * 0.065), bevel_width=0.04, segments=3, subdiv=1, parent=root, col=target_col, mat=m_cer)
    return root


def make_multi_seat_sofa(
    name: str,
    bottom_center: Sequence[float],
    width: float = 3.80,
    depth: float = 1.65,
    height: float = 1.55,
    seats: int = 3,
    rot_z_deg: float = 0.0,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat_fabric: Optional[bpy.types.Material] = None,
    mat_leg: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a realistic multi-seat upholstered sofa facing local `-Y`."""
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    m_fab = mat_fabric or sh.make_pbr_material(f"{name}_Fabric", (0.14, 0.15, 0.17), roughness=0.90)
    m_leg = mat_leg or sh.make_pbr_material(f"{name}_LegWood", (0.14, 0.09, 0.06), roughness=0.52)

    w, d, h = float(width), float(depth), float(height)
    n_seats = max(1, int(seats))
    leg_h = h * 0.10
    base_h = h * 0.24
    seat_h = h * 0.20
    arm_w = min(w * 0.12, 0.34)
    inner_w = max(0.2, w - 2.0 * arm_w)

    # 4 recessed wooden legs
    for idx, (lx, ly) in enumerate(
        ((-0.44 * w, -0.38 * d), (0.44 * w, -0.38 * d), (-0.44 * w, 0.38 * d), (0.44 * w, 0.38 * d)),
        1,
    ):
        sh.make_hollow_vessel(
            f"{name}_Leg{idx}", (lx, ly), 0.0,
            r_bottom=0.032, r_top=0.044, height=leg_h + 0.02,
            wall_thickness=0.030, segments=14, smooth=True, parent=root, col=target_col, mat=m_leg,
        )

    # Framed upholstered base & outer back shell
    sh.make_beveled_panel(
        f"{name}_BaseFrame", (0.0, 0.0, leg_h + base_h * 0.5), (w, d, base_h),
        bevel_width=0.04, segments=2, parent=root, col=target_col, mat=m_fab,
    )
    back_t = d * 0.20
    sh.make_beveled_panel(
        f"{name}_BackFrame", (0.0, 0.5 * d - 0.5 * back_t, leg_h + base_h + (h - leg_h - base_h) * 0.45),
        (w, back_t, (h - leg_h - base_h) * 0.90), bevel_width=0.05, segments=2, parent=root, col=target_col, mat=m_fab,
    )

    # Left & right rounded armrests
    arm_h = h * 0.54
    for side, sx in (("L", -0.5 * w + 0.5 * arm_w), ("R", 0.5 * w - 0.5 * arm_w)):
        sh.make_rounded_cushion(
            f"{name}_Arm{side}", (sx, -0.02 * d, leg_h + base_h * 0.4 + arm_h * 0.5),
            (arm_w, d * 0.96, arm_h), bevel_width=0.06, segments=3, subdiv=1, parent=root, col=target_col, mat=m_fab,
        )

    # N individual rounded seat cushions + pitched back cushions
    cush_w = (inner_w - 0.02 * (n_seats - 1)) / n_seats
    seat_d = d - back_t - 0.02
    z_seat = leg_h + base_h + seat_h * 0.5
    back_cush_h = h - (leg_h + base_h + seat_h) + 0.04
    for i in range(n_seats):
        cx = -0.5 * inner_w + (i + 0.5) * (inner_w / n_seats)
        sh.make_rounded_cushion(
            f"{name}_SeatCushion{i + 1}", (cx, -0.5 * back_t + 0.02, z_seat),
            (cush_w, seat_d, seat_h), bevel_width=0.06, segments=3, subdiv=1, parent=root, col=target_col, mat=m_fab,
        )
        sh.make_rounded_cushion(
            f"{name}_BackCushion{i + 1}", (cx, 0.5 * d - back_t - d * 0.11, leg_h + base_h + seat_h + back_cush_h * 0.46),
            (cush_w * 0.98, d * 0.22, back_cush_h), bevel_width=0.07, segments=3, subdiv=1,
            parent=root, col=target_col, mat=m_fab, rot_deg=(12.0, 0.0, 0.0),
        )
    return root


def make_slanted_range_hood(
    name: str,
    bottom_center: Sequence[float],
    width: float = 1.60,
    depth: float = 0.72,
    height: float = 0.92,
    rot_z_deg: float = 0.0,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat_body: Optional[bpy.types.Material] = None,
    mat_grille: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a slanted dark-steel range hood facing local `-Y` with underside grille & warm LED."""
    target_col = col or bpy.context.scene.collection
    root = _make_root(name, bottom_center, rot_z_deg, parent, target_col)

    m_body = mat_body or sh.make_pbr_material(f"{name}_DarkSteel", (0.055, 0.058, 0.064), roughness=0.22, metallic=0.65)
    m_gr = mat_grille or sh.make_pbr_material(f"{name}_BaffleGrille", (0.025, 0.027, 0.030), roughness=0.42, metallic=0.72)
    m_led = sh.make_pbr_material(f"{name}_WarmLED", (1.0, 0.96, 0.84), roughness=0.10)
    bsdf_led = next((n for n in m_led.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf_led is not None:
        bsdf_led.inputs["Emission Color"].default_value = (1.0, 0.96, 0.84, 1.0)
        bsdf_led.inputs["Emission Strength"].default_value = 4.5

    w, d, h = float(width), float(depth), float(height)
    # Upper chimney flue box + angled front canopy fascia + underside intake baffle grille & LED strip
    sh.make_beveled_panel(
        f"{name}_Chimney", (0.0, d * 0.18, h * 0.68), (w * 0.46, d * 0.56, h * 0.64),
        bevel_width=0.015, segments=2, parent=root, col=target_col, mat=m_body,
    )
    sh.make_beveled_panel(
        f"{name}_Canopy", (0.0, -d * 0.02, h * 0.28), (w, d * 0.96, h * 0.36),
        bevel_width=0.018, segments=2, parent=root, col=target_col, mat=m_body, rot_deg=(24.0, 0.0, 0.0),
    )
    sh.make_beveled_panel(
        f"{name}_Grille", (0.0, -d * 0.04, h * 0.08), (w * 0.82, d * 0.58, 0.035),
        bevel_width=0.004, segments=1, parent=root, col=target_col, mat=m_gr,
    )
    sh.make_beveled_panel(
        f"{name}_LED", (0.0, -d * 0.36, h * 0.11), (w * 0.58, 0.045, 0.022),
        bevel_width=0.0, parent=root, col=target_col, mat=m_led,
    )
    return root
