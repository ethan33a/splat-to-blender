# `splat-to-blender` — Turn Real Videos & 3D Gaussian Splats into Editable Blender Scenes (Agent Skill)

<p align="center">
  <strong>English</strong> | <a href="./README_CN.md">中文文档</a>
</p>

> **Built for AI Coding Agents (Antigravity · Claude Code · Codex · Cursor · OpenCode).**  
> Give your agent a handheld smartphone `.mp4` or multi-view photos → it reconstructs a **metric 3D Gaussian Splat (`pycolmap` + `Brush`)**, cross-checks crisp original frames, builds **100% independently editable Blender 5.2+ Cycles/AgX geometry** using parametric furniture templates & procedural PBR (**zero camera-projection ghosting**), and verifies every asset through **5 deterministic strict QA gates**.

![All 4 Camera-Locked Side-by-Side Demos](./assets/demos/all_4_demos_overview.jpg)

---

## 4 Camera-Locked Side-by-Side Showcase Demos

> **Left**: Original Real Capture / Handheld MP4 &nbsp;|&nbsp; **Right**: 100% Editable Blender 5.2 Model (Exact Synced Camera Trajectory)  
> All 4 previews below **autoplay & loop inline** (full-color animated WebP, 1–2 MB each) — click any preview to open its full-resolution H.264 MP4.

| Demo 1 — Mip-NeRF 360 `room` (Full Living Room) | Demo 2 — Mip-NeRF 360 `counter` (Dense Tabletop) |
| :---: | :---: |
| [![Demo 1 Autoplay Preview](./assets/demos/demo_01_preview.webp)](./assets/demos/demo_01_mipnerf360_room.mp4) | [![Demo 2 Autoplay Preview](./assets/demos/demo_02_preview.webp)](./assets/demos/demo_02_mipnerf360_counter.mp4) |
| **Parametric S-curved Baby Grand Piano** (7-octave keys & pedal lyre), **2-leg C-shaped cantilever coffee table** (zero sofa collision), open bookshelves, pine plank floor · `293 meshes` · **`0` cross-assembly BVH · `0` physics** · [Full HD MP4 (4.0 MB)](./assets/demos/demo_01_mipnerf360_room.mp4) | **Dual-source artefact rejection**: 64-seg smooth `EdgeSplit` hollow stainless bowls & clean countertop geometry (no shiny-reflection blobs) · `40 meshes` · **`98.7%` 3DGS coverage · `0` BVH · `0` physics** · [Full HD MP4 (3.8 MB)](./assets/demos/demo_02_mipnerf360_counter.mp4) |

| Demo 3 — Handheld MP4 Loft Studio (Single Smartphone Walk-Through) | Demo 4 — Handheld MP4 3-Room 2BR + Foyer (Multi-Room Walk-Through) |
| :---: | :---: |
| [![Demo 3 Autoplay Preview](./assets/demos/demo_03_preview.webp)](./assets/demos/demo_03_loft_studio_mp4.mp4) | [![Demo 4 Autoplay Preview](./assets/demos/demo_04_preview.webp)](./assets/demos/demo_04_compact_2br_mp4.mp4) |
| **Seamless monolithic recessed sink**, pinpoint dual 86 wall outlets, **front-load washer template**, flush recessed backlit cabinet, oak plank & gingham shaders · `156 meshes` · **`0` protruding · `0` BVH · `0` physics** · [Full HD MP4 (5.0 MB)](./assets/demos/demo_03_loft_studio_mp4.mp4) | **3 rooms + entryway foyer** from 1 handheld MP4: east-headboard bedroom + south sliding window bay, glossy mint subway-tile bath (**modern toilet template**, frosted glass door, pleated curtain, curved shower hose), kitchenette + pegboard · `166 meshes` · **`0` BVH · `0` physics** · [Full HD MP4 (2.0 MB)](./assets/demos/demo_04_compact_2br_mp4.mp4) |

---

## Install for Your AI Agent (30 Seconds)

This repository follows the open **Agent Skills specification** (`skills/splat-to-blender/SKILL.md`) and ships native discovery manifests for every major agent platform:

### Option A — Universal Agent Skills CLI (Antigravity, Claude Code, Codex, Cursor, OpenCode)
```bash
npx skills add ethan33a/splat-to-blender
```

### Option B — Claude Code Plugin Marketplace
```text
/plugin marketplace add ethan33a/splat-to-blender
/plugin install splat-to-blender
```

### Option C — Clone & One-Command Setup + Skill Installer
```bash
git clone https://github.com/ethan33a/splat-to-blender.git
cd splat-to-blender

# 1. Create local .venv with pycolmap + scientific deps & run preflight check
./scripts/setup.sh

# 2. Install skill into your agent (claude | codex | antigravity | cursor | all)
./scripts/install_skill.sh --agent all
```

### Prerequisites
- **Blender 5.2+ LTS** (`blender` on `PATH`, or macOS `/Applications/Blender.app`, or set `BLENDER_BIN`)
- **`ffmpeg` & `ffprobe`** on `PATH`
- **Python 3.11+** (`./scripts/setup.sh` installs `pycolmap`, `numpy`, `scipy`, `Pillow`, `matplotlib`)
- **[`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush)** (`brush-cli`, Apache-2.0) — cross-platform Metal / Vulkan / CUDA 3DGS trainer:
  ```bash
  git clone https://github.com/ArthurBrussee/brush.git && cd brush
  cargo build --release -p brush-cli
  # Put target/release/brush-cli on PATH (or ~/.cargo/bin) or export BRUSH_BIN=/path/to/brush-cli
  ```

Verify everything in one agent-friendly JSON call:
```bash
.venv/bin/python skills/splat-to-blender/scripts/doctor.py --json
```

---

## Copy-Paste Prompt ("Tell Your Agent")

Once installed, simply prompt your AI agent:

> Use the `splat-to-blender` skill to reconstruct `./my_room_tour.mp4` into an editable Blender 5.2 scene in `./output/my_room`. Run `doctor.py --json` first, build clean modular `parts/*.py` using `furniture_templates.py` and `scene_helpers.py` (zero projection ghosting), and do not finish until all 5 strict QA gates (`coverage_audit`, `bvh_audit --mode cross-assembly`, `physics_audit`, `edge_compare`, `timeline_audit`) pass.

---

## How the Dual-Source Architecture Works

Why neither **video-only** nor **3DGS-only** is enough:
- **Video-only** lacks metric 3D measurements — agents guess room depth, cabinet recession, and furniture clearances, causing floating props and colliding legs.
- **3DGS-only** bakes specular reflections, glass glare, and shadows into blurry floating blobs — and produces static point clouds you cannot easily edit, re-light, or swap furniture in.
- **`splat-to-blender` uses BOTH**: 3DGS `.ply` is the **metric ruler & residual auditor**; undistorted original frames (`transforms.json`) are the **sharp visual oracle**; Blender `bmesh` + parametric templates produce **100% independently editable meshes**.

```mermaid
flowchart LR
  V["Capture Video / Photos"] --> S["run_splat_pipeline.py\npycolmap PINHOLE + RANSAC Leveling\n+ Parallax & Fragmentation Guard"]
  S --> B["Brush 3DGS (Mip-Splatting)\ndata/splat.ply + transforms.json"]
  B --> M["Phase 2: Measurement & Anatomy\nply_tomography.py + query_views.py\n+ inventory.json"]
  M --> G["Phase 3: Editable Blender Assembly\nscene_helpers.py + furniture_templates.py\n+ optional TripoSR GLB"]
  G --> Q["Phase 4: 5-Gate Strict QA\ncoverage_audit + bvh_audit (cross-assembly)\n+ physics_audit + edge_compare + timeline_audit"]
  Q -->|Pass| Out["Clean Editable .blend\n(Zero Ghosting · 0 Interference · 0 Float)"]
  Q -->|Fail| G
```

---

## Parametric Furniture Templates & 5-Gate Strict QA

### 1. Reusable Parametric Furniture Templates (`furniture_templates.py`)
Prevents agents from improvising iconic complex furniture out of crude boxes:
- `make_baby_grand_piano(...)` — True 15-point S-curved rim & lid, 7-octave white/black keys, angled music desk + open score, 3 tapered legs + brass casters, twin-post pedal lyre + 3 brass pedals
- `make_c_side_table(...)` — True 2-leg C-shaped cantilever sofa side table (zero legs on the sofa side)
- `make_front_load_washer(...)` — Beveled body, recessed glass porthole, brushed chrome bezel, rotary dial, display strip & energy label
- `make_multi_seat_sofa(...)` — Recessed legs, framed base, N rounded seat & pitched back cushions, sculpted armrests
- `make_modern_toilet(...)` — Floor-skirted ceramic cistern, smooth rounded bowl, oval seat/lid & chrome flush button
- `make_slanted_range_hood(...)` — Chimney flue, slanted canopy, dark intake baffle grille & warm recessed LED

### 2. Architectural Helpers (`scene_helpers.py` & `material_and_fixture_helpers.py`)
- `make_recessed_sink_countertop(...)` — Single seamless monolithic cutout slab + recessed stainless/ceramic basin (zero front-edge seam cracks)
- `make_recessed_cabinet(...)` — Flush wall-recessed shelving/display niches (eliminates protruding cabinet bugs)
- `make_curved_faucet(...)` & `make_tube_along_points(...)` — Smooth gooseneck faucets & curved shower hoses
- Procedural PBR shaders: `make_tile_material`, `make_wood_plank_material`, `make_pegboard_material`, `make_striped_rug_material`, `make_gingham_material`

### 3. Mandatory 5-Gate Strict QA
| Gate | Script | What It Catches |
| :--- | :--- | :--- |
| **Gate 1 — 3DGS Bidirectional Coverage** | `coverage_audit.py --strict` | Unmodeled furniture clusters (3DGS → mesh) **and** falsely protruding meshes (mesh → 3DGS) |
| **Gate 2 — Whole-Scene Cross-Assembly Interference** | `bvh_audit.py --mode cross-assembly --strict` | World-space `BVHTree` penetration between **any two distinct furniture/prop assemblies**, including inside the **same** collection (e.g., coffee table legs penetrating a sofa) |
| **Gate 3 — Gravity & Static Stability** | `physics_audit.py --strict` | Floating objects, unsupported overhangs, and center-of-mass tipping outside support polygons |
| **Gate 4 — 4-Quadrant & Per-Object 1-px Edge Alignment** | `render_matched_view.py` + `edge_compare.py` | 1-px Sobel+NMS contour drift across 360° viewpoints and individual hero ROIs |
| **Gate 5 — Full-Timeline Visual Audit** | `timeline_audit.py` | End-to-end contact sheet covering frame `0`, `N-1`, and SfM gap boundaries so no room, corridor, or orientation error escapes |

---

## Repository Layout

```text
.
├── AGENTS.md / CLAUDE.md              # Universal agent bootstrap rules
├── .claude-plugin/                    # Claude Code native plugin & marketplace manifests
├── .cursor/rules/                     # Cursor auto-routing rule
├── skills/splat-to-blender/           # Self-contained Agent Skill (SKILL.md + 17 scripts)
├── scripts/
│   ├── setup.sh                       # One-command .venv setup & doctor check
│   └── install_skill.sh               # Install skill to Claude/Codex/Antigravity/Cursor
├── assets/demos/                      # 4 camera-locked side-by-side MP4s, posters & overview
└── tests/test_skill_package.py        # Portable unit + Blender integration tests
```

## Running Tests
```bash
.venv/bin/python -m pytest
```

## License & Attributions
Released under the [MIT License](./LICENSE). Built to interoperate with [`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush) (Apache-2.0), `pycolmap` (BSD-3-Clause), and optional [`TripoSR`](https://github.com/VAST-AI-Research/TripoSR) (MIT). Demo 1 & Demo 2 captures are from the public **Mip-NeRF 360** benchmark (`room` & `counter`, Barron et al., CVPR 2022).
