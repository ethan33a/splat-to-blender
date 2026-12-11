"""Procedural zero-ghosting architectural materials & curved fixture primitives for Blender 5.2+.

Provides crisp, 100% camera-projection-free procedural materials (glossy subway/floor tiles,
wood floorboards, pegboards, striped geometric rugs, gingham fabric) and smooth curved
plumbing/fixture tubes (gooseneck faucets, shower hoses) so rooms read faithfully at any angle
without baked photo ghosting.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def _ensure_principled(name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    return mat, nt, bsdf


def make_tile_material(
    name: str,
    tile_rgb: Tuple[float, float, float],
    grout_rgb: Tuple[float, float, float] = (0.88, 0.89, 0.88),
    brick_width: float = 0.55,
    row_height: float = 0.28,
    mortar_size: float = 0.018,
    offset: float = 0.0,
    scale: float = 2.6,
    roughness: float = 0.18,
    coat: float = 0.45,
    bump_strength: float = 0.12,
    axis_plane: str = "AUTO",
) -> bpy.types.Material:
    """Crisp procedural ceramic/subway/floor tile shader using 3D Object/Generated Brick texture."""
    mat, nt, bsdf = _ensure_principled(name)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat)

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    if axis_plane == "YZ":
        mapping.inputs["Rotation"].default_value = (0.0, math.pi / 2.0, 0.0)
    elif axis_plane == "XZ":
        mapping.inputs["Rotation"].default_value = (math.pi / 2.0, 0.0, 0.0)
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = float(offset)
    brick.inputs["Color1"].default_value = (*tile_rgb, 1.0)
    # Subtle per-tile tonal variation for organic ceramic look
    t2 = tuple(min(1.0, max(0.0, c * 0.94 + 0.02)) for c in tile_rgb)
    brick.inputs["Color2"].default_value = (*t2, 1.0)
    brick.inputs["Mortar"].default_value = (*grout_rgb, 1.0)
    brick.inputs["Scale"].default_value = float(scale)
    brick.inputs["Mortar Size"].default_value = float(mortar_size)
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Brick Width"].default_value = float(brick_width)
    brick.inputs["Row Height"].default_value = float(row_height)
    nt.links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    if bump_strength > 0.0:
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = float(bump_strength)
        bump.inputs["Distance"].default_value = 0.005
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_wood_plank_material(
    name: str,
    wood_rgb: Tuple[float, float, float] = (0.64, 0.42, 0.18),
    seam_rgb: Tuple[float, float, float] = (0.24, 0.14, 0.06),
    plank_length: float = 2.6,
    plank_width: float = 0.28,
    scale: float = 1.6,
    roughness: float = 0.36,
    coat: float = 0.25,
    rotate_z_deg: float = 0.0,
) -> bpy.types.Material:
    """Procedural wood floorboard planks with subtle plank-to-plank shade variation & fine grain."""
    mat, nt, bsdf = _ensure_principled(name)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(rotate_z_deg)))
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Color1"].default_value = (*wood_rgb, 1.0)
    w2 = tuple(min(1.0, max(0.0, c * 0.86)) for c in wood_rgb)
    brick.inputs["Color2"].default_value = (*w2, 1.0)
    brick.inputs["Mortar"].default_value = (*seam_rgb, 1.0)
    brick.inputs["Scale"].default_value = float(scale)
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.02
    brick.inputs["Brick Width"].default_value = float(plank_length)
    brick.inputs["Row Height"].default_value = float(plank_width)
    nt.links.new(mp.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_pegboard_material(
    name: str,
    wood_rgb: Tuple[float, float, float] = (0.78, 0.65, 0.45),
    hole_rgb: Tuple[float, float, float] = (0.14, 0.11, 0.08),
    scale: float = 18.0,
    roughness: float = 0.54,
) -> bpy.types.Material:
    """Birch pegboard with crisp regular grid of recessed peg holes."""
    mat, nt, bsdf = _ensure_principled(name)
    bsdf.inputs["Roughness"].default_value = float(roughness)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (math.pi / 2.0, 0.0, 0.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = float(scale)
    vor.inputs["Randomness"].default_value = 0.0  # exact regular grid!
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.11
    ramp.color_ramp.elements[0].color = (*hole_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 0.16
    ramp.color_ramp.elements[1].color = (*wood_rgb, 1.0)
    nt.links.new(vor.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_striped_rug_material(
    name: str,
    color1: Tuple[float, float, float] = (0.18, 0.19, 0.20),
    color2: Tuple[float, float, float] = (0.82, 0.81, 0.78),
    scale: float = 14.0,
    roughness: float = 0.92,
    axis: str = "X",
) -> bpy.types.Material:
    """Crisp woven striped geometric rug material."""
    mat, nt, bsdf = _ensure_principled(name)
    bsdf.inputs["Roughness"].default_value = float(roughness)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = axis
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = float(scale)
    wave.inputs["Distortion"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*color1, 1.0)
    ramp.color_ramp.elements[1].position = 0.45
    ramp.color_ramp.elements[1].color = (*color2, 1.0)
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_gingham_material(
    name: str,
    dark_rgb: Tuple[float, float, float] = (0.10, 0.11, 0.12),
    light_rgb: Tuple[float, float, float] = (0.90, 0.90, 0.88),
    scale: float = 28.0,
    roughness: float = 0.90,
) -> bpy.types.Material:
    """Classic black-and-white checkered gingham fabric material."""
    mat, nt, bsdf = _ensure_principled(name)
    bsdf.inputs["Roughness"].default_value = float(roughness)

    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Color1"].default_value = (*dark_rgb, 1.0)
    chk.inputs["Color2"].default_value = (*light_rgb, 1.0)
    chk.inputs["Scale"].default_value = float(scale)
    nt.links.new(tc.outputs["Object"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_tube_along_points(
    name: str,
    points: Sequence[Sequence[float]],
    radius: float = 0.025,
    sides: int = 16,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a smooth closed cylindrical mesh tube swept cleanly along a 3D polyline."""
    pts = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in points]
    if len(pts) < 2:
        raise ValueError("Need at least 2 points for make_tube_along_points")

    bm = bmesh.new()
    rings: List[List[bmesh.types.BMVert]] = []
    n_s = max(8, int(sides))
    r = max(float(radius), 1e-4)

    prev_n = None
    for idx, p in enumerate(pts):
        if idx == 0:
            t = (pts[1] - pts[0]).normalized()
        elif idx == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[idx + 1] - pts[idx - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0.0, 0.0, 1.0))

        if prev_n is None:
            ref = Vector((1.0, 0.0, 0.0)) if abs(t.x) < 0.8 else Vector((0.0, 1.0, 0.0))
            u = t.cross(ref).normalized()
        else:
            # Parallel transport frame to prevent twisting
            u = (prev_n - t * prev_n.dot(t))
            u = u.normalized() if u.length > 1e-5 else t.cross(Vector((0.0, 0.0, 1.0))).normalized()
        v = t.cross(u).normalized()
        prev_n = u

        ring = []
        for s in range(n_s):
            ang = 2.0 * math.pi * s / n_s
            pos = p + (u * math.cos(ang) + v * math.sin(ang)) * r
            ring.append(bm.verts.new(pos))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n_s):
            sn = (s + 1) % n_s
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    # Cap start and end cleanly
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    if parent is not None:
        obj.parent = parent
    if mat is not None:
        obj.data.materials.append(mat)
    target_col = col or bpy.context.scene.collection
    if obj.name not in target_col.objects:
        target_col.objects.link(obj)
    return obj


def make_curved_faucet(
    name: str,
    base_xy: Sequence[float],
    z_bottom: float,
    height: float = 0.62,
    reach: float = 0.36,
    facing_deg: float = 0.0,
    radius: float = 0.026,
    parent: Optional[bpy.types.Object] = None,
    col: Optional[bpy.types.Collection] = None,
    mat: Optional[bpy.types.Material] = None,
) -> bpy.types.Object:
    """Create a sleek smooth curved gooseneck kitchen/bath faucet pointing along `facing_deg` (+X=0, +Y=90)."""
    bx, by = float(base_xy[0]), float(base_xy[1])
    zb = float(z_bottom)
    h = max(float(height), 0.15)
    rch = max(float(reach), 0.08)
    ang = math.radians(float(facing_deg))
    dx, dy = math.cos(ang), math.sin(ang)

    arch_r = rch * 0.5
    stem_top = zb + max(h - arch_r, h * 0.45)

    pts: List[Tuple[float, float, float]] = [
        (bx, by, zb),
        (bx, by, zb + (stem_top - zb) * 0.5),
        (bx, by, stem_top),
    ]
    # Semicircular gooseneck arch curving smoothly forward and down
    n_arc = 10
    for k in range(1, n_arc + 1):
        theta = math.pi * (k / n_arc)  # 0 -> pi
        fwd = arch_r * (1.0 - math.cos(theta))
        up = arch_r * math.sin(theta)
        pts.append((bx + dx * fwd, by + dy * fwd, stem_top + up))
    # Short vertical nozzle tip
    pts.append((bx + dx * rch, by + dy * rch, stem_top - arch_r * 0.38))

    return make_tube_along_points(name, pts, radius=radius, sides=16, parent=parent, col=col, mat=mat)
