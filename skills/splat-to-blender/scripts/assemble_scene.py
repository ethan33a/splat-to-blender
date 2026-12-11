#!/usr/bin/env python3
"""Clean-room modular Blender scene assembler driven by `scene_config.json`.

Loads every Python module under `paths.parts_dir` (alphabetical, ignoring `_*.py`)
that exposes `build(root, cfg)`, configures Cycles + AgX, packs resources, and
saves `paths.output_blend`.

Usage:
  blender -b -P scripts/assemble_scene.py -- --config /path/to/scene_config.json
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import bpy

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import scene_helpers


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Assemble modular parts/*.py into a packed Blender scene.")
    parser.add_argument("--config", type=Path, required=True, help="Path to scene_config.json")
    args = parser.parse_args(argv)

    cfg_path = args.config.resolve()
    cfg = scene_helpers.load_scene_config(cfg_path)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    root = bpy.data.objects.new("SCENE_ROOT", None)
    bpy.context.scene.collection.objects.link(root)
    yaw_deg = float(cfg.get("coordinate_system", {}).get("room_yaw_deg", 0.0))
    root.rotation_euler = (0.0, 0.0, math.radians(yaw_deg))

    parts_path = Path(cfg["paths"]["parts_dir"])
    if not parts_path.is_absolute():
        parts_path = (cfg_path.parent / parts_path).resolve()

    built_modules = []
    if parts_path.is_dir():
        for mod_file in sorted(parts_path.glob("*.py")):
            if mod_file.name.startswith("_"):
                continue
            spec = importlib.util.spec_from_file_location(mod_file.stem, mod_file)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "build"):
                print(f"[ASSEMBLE] Building {mod_file.name}...")
                mod.build(root, cfg)
                built_modules.append(mod_file.name)

    device = scene_helpers.configure_cycles(bpy.context.scene, cfg)
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    out_blend = Path(cfg["paths"]["output_blend"])
    if not out_blend.is_absolute():
        out_blend = (cfg_path.parent / out_blend).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[ASSEMBLE] Built {len(built_modules)} modules ({device}) -> {out_blend} ({len(bpy.data.objects)} objects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
