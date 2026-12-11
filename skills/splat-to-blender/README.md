# `splat-to-blender` (v1.9) — Dual-Source 3DGS + Video to Editable Blender Agent Skill

A self-contained, zero-hardcoded-path Agent Skill for turning real-world video or photo captures into **clean, 100% editable, interference-free, physically grounded Blender 5.2+ Cycles/AgX 3D scenes** by combining:
- **3D Gaussian Splatting (`.ply`)** via `pycolmap` + `ArthurBrussee/brush` (metric 3D ruler, floor leveling, surface extraction, coverage & protrusion auditing), and
- **Undistorted Original Capture Frames (`transforms.json`)** (razor-sharp close-up anatomy, artefact rejection, matched-camera 1-px edge alignment, and full-timeline visual verification).

Drop this folder directly into **Antigravity, Claude Code, Codex, Cursor, or OpenCode** skills directories — or install the parent repository via `npx skills add` / Claude Code Plugin Marketplace.

---

## 1. Prerequisites & 3-Step Setup

1. **Blender 5.2+ LTS** (macOS / Linux / Windows) and **`ffmpeg`** on `PATH`.
2. **Python 3.11+ virtual environment** with `pycolmap` and scientific/imaging libraries:
   ```bash
   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python -r requirements.txt
   ```
3. **Brush (`brush-cli`)** — cross-platform Metal / Vulkan / CUDA 3DGS trainer ([ArthurBrussee/brush](https://github.com/ArthurBrussee/brush), Apache-2.0):
   ```bash
   cargo build --release -p brush-cli
   # Add `brush-cli` (or `brush`) to PATH / ~/.cargo/bin, or export BRUSH_BIN=/path/to/brush-cli
   ```
4. **Verify installation (human or agent JSON mode)**:
   ```bash
   .venv/bin/python scripts/doctor.py --json
   ```

---

## 2. Quickstart CLI Flow

```bash
# 1. Video -> pycolmap (PINHOLE undistorted, Z-up RANSAC floor-leveled) -> Brush Mip-Splatting -> scene_config.json
.venv/bin/python scripts/run_splat_pipeline.py \
  --video capture.mp4 \
  --output-dir ./my_scene \
  --total-train-iters 30000

# 2. Measure 3DGS bounds, horizontal Z-slabs & optional Marching-Cubes surface planes
.venv/bin/python scripts/ply_tomography.py stats ./my_scene/data/splat.ply --up Z --json
.venv/bin/python scripts/ply_tomography.py slab ./my_scene/data/splat.ply --z-min 0.70 --z-max 0.85 --up Z --out ./my_scene/renders/slab.png

# 3. Query sharpest front-facing original frames for a 3D target point
.venv/bin/python scripts/query_views.py \
  --transforms ./my_scene/brush_dataset/transforms.json \
  --target 0.0 0.0 0.75 --top-k 5

# 4. Assemble modular parts/*.py -> Blender scene & run 5-Gate Strict QA
blender -b -P scripts/assemble_scene.py -- --config ./my_scene/scene_config.json
blender -b ./my_scene/scene/my_scene.blend -P scripts/bvh_audit.py -- --mode cross-assembly --min-overlap 5 --strict
blender -b ./my_scene/scene/my_scene.blend -P scripts/physics_audit.py -- --strict
blender -b ./my_scene/scene/my_scene.blend -P scripts/coverage_audit.py -- \
  --ply ./my_scene/data/splat.ply --out-dir ./my_scene/renders/coverage --strict
blender -b ./my_scene/scene/my_scene.blend -P scripts/timeline_audit.py -- \
  --transforms ./my_scene/brush_dataset/transforms.json --num-frames 8 --out ./my_scene/renders/timeline_audit.jpg
```

---

## 3. Package Layout

- `SKILL.md` — Agent operating manual, 5-Gate Strict QA protocol & anti-shortcut rules
- `references/dual-source-protocol.md` — Capture guidelines, artefact rejection, lighting & QA protocol
- `scripts/doctor.py` — Cross-platform preflight check (`--json` with `next_actions` for agents)
- `scripts/run_splat_pipeline.py` — End-to-end SfM + RANSAC floor-leveling + parallax/fragmentation guard + Brush Mip-Splatting CLI
- `scripts/query_views.py` — Nearest front-facing original capture frame ranker
- `scripts/ply_tomography.py` — Memory-mapped `.ply` bounds, Gaussian stats & Z-slab slicer
- `scripts/extract_surface_mesh.py` — Optional Mip-Splatting Marching Cubes surface extractor & 6-face plane-snap solver
- `scripts/generate_hero_asset.py` — Optional local Apple Silicon MPS / CUDA TripoSR organic hero `.glb` generator
- `scripts/furniture_templates.py` — Parametric hero furniture template library (`make_baby_grand_piano`, `make_c_side_table`, `make_front_load_washer`, `make_multi_seat_sofa`, `make_modern_toilet`, `make_slanted_range_hood`)
- `scripts/scene_helpers.py` & `scripts/material_and_fixture_helpers.py` — Pure-`bmesh` structural primitives (`make_recessed_sink_countertop`, `make_recessed_cabinet`, `make_hollow_vessel`, `make_curved_faucet`, procedural tile/wood/pegboard/rug/gingham PBR shaders, `import_glb_in_bbox`)
- `scripts/assemble_scene.py` — Modular Blender 5.2+ Cycles/AgX scene assembler
- `scripts/bvh_audit.py` — Whole-scene cross-assembly & intra-collection BVHTree interference auditor
- `scripts/physics_audit.py` — Gravity grounding, floor contact & center-of-mass static stability auditor
- `scripts/coverage_audit.py` — Bidirectional 3DGS missing-object & mesh protrusion residual auditor
- `scripts/render_matched_view.py` & `scripts/edge_compare.py` — Matched-camera renderer & 4-quadrant / ROI 1-px edge alignment comparator
- `scripts/timeline_audit.py` — Full-timeline keyframe visual comparison contact sheet generator
- `scripts/project_textures.py` & `scripts/uv_bake_utils.py` — Opt-in experimental multi-view UV projection (off by default to guarantee zero projection ghosting)
