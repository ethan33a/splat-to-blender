# AGENTS.md — Agent Operating Instructions for `splat-to-blender`

This repository provides the **`splat-to-blender`** Agent Skill for turning real-world videos or photo sets into **100% editable, interference-free, physically grounded Blender 5.2+ Cycles/AgX 3D scenes** using dual-source evidence (3D Gaussian Splatting + undistorted original capture frames).

## First Step for Any AI Agent
1. Read `skills/splat-to-blender/SKILL.md` in full before executing any 3D reconstruction or Blender modeling task.
2. Run the environment preflight check (machine-readable JSON):
   ```bash
   python3 skills/splat-to-blender/scripts/doctor.py --json
   ```
   - If Python packages are missing, run `./scripts/setup.sh` (creates a local `.venv` cleanly).
   - If `brush` or `blender` is missing, follow the exact `next_actions` returned by `doctor.py --json`.
3. **Never write user scene outputs inside this skill repository.** Always write user reconstructions (`.blend`, `.ply`, `brush_dataset/`, `parts/`, `renders/`) into an external workspace directory specified by the user (e.g., `./my_scene` outside this repo, or a user-chosen output folder).

## Core Architectural Invariants
- **Geometry-first, zero projection ghosting**: Build clean, accurately dimensioned, independently editable meshes with procedural PBR (`scene_helpers.py`, `material_and_fixture_helpers.py`) and parametric furniture templates (`furniture_templates.py`). Never enable experimental P0 camera-projection baking unless the user explicitly asks for it.
- **Use parametric templates for iconic furniture**: Always call `furniture_templates.py` (`make_baby_grand_piano`, `make_c_side_table`, `make_front_load_washer`, `make_multi_seat_sofa`, `make_modern_toilet`, `make_slanted_range_hood`) instead of improvising boxy shapes.
- **Mandatory 5-Gate Strict QA**: Never declare a reconstruction finished until the `.blend` passes:
  1. `coverage_audit.py --strict` (missing objects + protruding meshes vs 3DGS)
  2. `bvh_audit.py --mode cross-assembly --min-overlap 5 --strict` (whole-scene cross-assembly & intra-collection interference = `0`)
  3. `physics_audit.py --strict` (gravity grounding & static stability = `0` violations)
  4. `edge_compare.py` (4-quadrant & per-object 2D ROI 1-px edge alignment)
  5. `timeline_audit.py` (full-timeline first/last/gap keyframe visual comparison inspected by the agent)
