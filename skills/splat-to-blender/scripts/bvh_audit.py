#!/usr/bin/env python3
"""Clean-room whole-scene Blender BVHTree collision & interference auditor.

Audits world-space mesh interference using evaluated `BVHTree` (accounting for
modifiers, parenting, and zone_frames):
  - Default `--mode cross-assembly`: flags interference between ANY two distinct
    furniture/prop assemblies — EVEN inside the same collection (e.g., `CoffeeTable`
    colliding with `Sofa` inside `02_Seating`), while exempting sub-parts of the same
    assembly, parent-child resting stacks, and same-collection architectural shell joins.
  - Legacy `--mode cross-collection`: flags only overlaps across distinct collections.

Usage:
  blender -b scene.blend -P scripts/bvh_audit.py -- --min-overlap 5 --strict
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Optional

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ZONE_ROOT_RE = re.compile(r"(^Scene_Root$|_Zone_Root$|^(Shell|Seating|Kitchen|BedroomBath|NorthZone|MediaPC|Dining|Props|Room)_Root$)")
SHELL_PREFIX_RE = re.compile(r"^(Wall_|Floor_|Ceiling_|Baseboard_|DoorFrame_|Window_|Curtain_|Rug_|Hearth_|Door_|Wardrobe_)")


def _world_aabb(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (
        Vector((min(p.x for p in corners), min(p.y for p in corners), min(p.z for p in corners))),
        Vector((max(p.x for p in corners), max(p.y for p in corners), max(p.z for p in corners))),
    )


def _aabb_intersects(a: tuple[Vector, Vector], b: tuple[Vector, Vector], pad: float = 0.002) -> bool:
    return (
        a[0].x <= b[1].x + pad
        and a[1].x >= b[0].x - pad
        and a[0].y <= b[1].y + pad
        and a[1].y >= b[0].y - pad
        and a[0].z <= b[1].z + pad
        and a[1].z >= b[0].z - pad
    )


def _world_bvh(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> BVHTree:
    bm = bmesh.new()
    try:
        bm.from_object(obj, depsgraph)
        bm.transform(obj.matrix_world)
        return BVHTree.FromBMesh(bm)
    finally:
        bm.free()


def _assembly_key(obj: bpy.types.Object) -> str:
    """Resolve logical furniture/prop assembly ID from non-zone parent root or semantic name prefix."""
    cur: Optional[bpy.types.Object] = obj
    found_root: Optional[str] = None
    while cur is not None:
        parent = cur.parent
        # Stop at top-level Scene root (`parent.parent is None` when empty) or explicit Zone roots
        if parent is not None and not ZONE_ROOT_RE.search(parent.name):
            if parent.type == "EMPTY" and parent.parent is None:
                break
            found_root = parent.name
            cur = parent
        else:
            break
    if found_root:
        return found_root.removesuffix("_Root")
    return obj.name.split("_", 1)[0]


def _is_parent_descendant(a: bpy.types.Object, b: bpy.types.Object) -> bool:
    cur = a.parent
    while cur is not None:
        if cur == b:
            return True
        cur = cur.parent
    cur = b.parent
    while cur is not None:
        if cur == a:
            return True
        cur = cur.parent
    return False


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Audit world-space cross-assembly / cross-collection mesh interference with BVHTree.")
    parser.add_argument("--min-overlap", type=int, default=5, help="Minimum intersecting face pairs to flag")
    parser.add_argument("--mode", default="cross-assembly", choices=["cross-assembly", "cross-collection"])
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any overlap >= min-overlap is found")
    parser.add_argument("--out-json", default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render or len(obj.data.polygons) == 0:
            continue
        col_name = obj.users_collection[0].name if obj.users_collection else "Scene"
        asm = _assembly_key(obj)
        is_shell = bool(SHELL_PREFIX_RE.search(obj.name))
        meshes.append((obj, obj.name, col_name, asm, is_shell, _world_aabb(obj), _world_bvh(obj, depsgraph)))

    overlaps = []
    for i in range(len(meshes)):
        oa, name_a, col_a, asm_a, sh_a, aabb_a, bvh_a = meshes[i]
        for j in range(i + 1, len(meshes)):
            ob, name_b, col_b, asm_b, sh_b, aabb_b, bvh_b = meshes[j]
            if not _aabb_intersects(aabb_a, aabb_b):
                continue
            if args.mode == "cross-collection":
                if col_a == col_b:
                    continue
            else:
                # Skip explicit parent-child hierarchies everywhere
                if _is_parent_descendant(oa, ob):
                    continue
                # Same-collection: skip parts of the same furniture assembly or structural shell joins
                if col_a == col_b and (asm_a == asm_b or (sh_a and sh_b)):
                    continue
            pairs = bvh_a.overlap(bvh_b)
            if len(pairs) >= args.min_overlap:
                scope = "intra-col" if col_a == col_b else "cross-col"
                overlaps.append((len(pairs), scope, col_a, name_a, col_b, name_b))

    overlaps.sort(reverse=True)
    print(
        f"[BVH_AUDIT] Audited {len(meshes)} meshes ({args.mode}) -> {len(overlaps)} overlaps "
        f"(>= {args.min_overlap} face pairs)"
    )
    for count, scope, ca, na, cb, nb in overlaps[:40]:
        print(f"  [{count:4d} faces | {scope}] {ca}/{na} <-> {cb}/{nb}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "audited_meshes": len(meshes),
                    "min_overlap": args.min_overlap,
                    "overlap_pairs": len(overlaps),
                    "overlaps": [
                        {"faces": c, "scope": sc, "col_a": ca, "a": na, "col_b": cb, "b": nb}
                        for c, sc, ca, na, cb, nb in overlaps
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.strict and overlaps:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
