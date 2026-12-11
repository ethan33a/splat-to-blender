---
name: splat-to-blender
description: >-
  Self-contained dual-source (Original Video/Photo Frames + 3D Gaussian Splatting)
  workflow for reconstructing complete, high-craft, editable, collision-free
  Blender 5.2+ Cycles/AgX 3D scenes using pycolmap, ArthurBrussee/brush, parametric
  furniture templates (furniture_templates.py), seamless recessed fixtures
  (scene_helpers.py), and mandatory 5-Gate Strict QA: Parallax & SfM Health Check,
  Asset Inventory (inventory.json), Per-Hero Close-Up Anatomy (query_views),
  3DGS Surface Coverage & Protrusion Audit (coverage_audit --strict),
  Whole-Scene Cross-Assembly Interference Audit (bvh_audit --mode cross-assembly --strict),
  Physical Gravity & Stability Audit (physics_audit --strict),
  4-Quadrant & ROI 1-px Edge Alignment (edge_compare --strict), and
  Full-Timeline Keyframe Visual Audit (timeline_audit.py).
license: MIT
compatibility: macOS, Linux, Windows (Blender 5.2+, Python 3.11+, ffmpeg, Brush 3DGS)
---

# Splat-to-Blender: Dual-Source 3DGS + Video Modeling Skill

Convert overlapping video or photo captures into a **Blender Z-up 3D Gaussian Splat** (via `pycolmap` + `Brush`) and then reconstruct **complete, high-craft, editable, collision-free Blender Cycles/AgX models** using two complementary evidence sources:
- **3DGS `.ply` (Geometry Ruler & Coverage Auditor)**: metric footprints, heights, orientations, occluded slices (`ply_tomography.py`), and missing-object surface residual detection (`coverage_audit.py`).
- **Undistorted Original Frames + `transforms.json` (Detail Oracle)**: razor-sharp close-up anatomy (`query_views.py`), 4-quadrant viewpoint checks, and per-object 2D ROI 1-px edge alignment (`render_matched_view.py` + `edge_compare.py`).

All helper scripts live inside `<SKILL_DIR>/scripts/` (where `<SKILL_DIR>` is the directory containing this `SKILL.md`).

---

## Coordinate & Hygiene Invariants

1. **Single Unified World Frame (Blender Z-Up, RANSAC Floor-Leveled)**: `run_splat_pipeline.py` undistorts cameras to `PINHOLE`, transforms sparse points and camera poses into **Blender Z-up world coordinates** with **OpenGL/Blender camera local axes** (`+X right, +Y up, -Z forward`), and applies rigid `SE(3)` gravity-leveling (`--level-mode ransac_floor`, guarded by `dot(n, mean_cam_up) >= 0.80` with automatic fallback to `camera_up`; override via `--level-mode camera_up` or `--no-auto-level`). Never apply a second OpenCV-to-Blender rotation.
2. **Parallax Health Gate (No Blind Trust in Degenerate Pans)**: `run_splat_pipeline.py` computes `parallax_health` (`baseline_to_depth_ratio`, `p90_triangulation_angle_deg`, `azimuth_span_deg`). If `status == "degenerate_low_parallax"` (`B/D < 0.15` or `p90_tri < 7°`), pure COLMAP triangulation depth is unreliable — recapture with real lateral translation/orbit (or run VGGT feed-forward geometry prior), and note that `coverage_audit.py` automatically downgrades to advisory mode so you never deform true geometry onto depth-collapsed splats.
3. **Clean Brush Dataset Isolation**: `<SCENE_DIR>/brush_dataset/` MUST contain ONLY `images/`, `transforms.json`, and `init.ply`. Never place `sparse/` or exported `splat.ply` inside `brush_dataset/`.
4. **Never Model Directly from Blurry Novel Splat Views or Bare Cubes**: Every Hero asset MUST be dissected from its sharpest `query_views.py` original photo and built with `scene_helpers` structural primitives (bare default cubes / solid cylinders are prohibited for Hero furniture & vessels).

---

## Step 0: Preflight Environment Check

```bash
python3 <SKILL_DIR>/scripts/doctor.py
```

Optional environment overrides: `SPLAT_SFM_PYTHON`, `BRUSH_BIN`, `BLENDER_BIN`.

---

## Phase 1: Capture → Undistorted Z-Up Dataset → 3DGS (`Brush`) + Parallax Health

```bash
python3 <SKILL_DIR>/scripts/run_splat_pipeline.py \
  --video <CAPTURE_VIDEO.mp4> \
  --output-dir <SCENE_DIR> \
  --max-frames 120 \
  --total-train-iters 30000
```

Pass `--strict-parallax` to abort before Brush training if camera parallax is degenerate (`B/D < 0.15` or `p90_tri < 7°`). Check `transforms.json["parallax_health"]` before proceeding.

---

## Phase 2 (MANDATORY GATE): 4-Quadrant Asset Inventory (`inventory.json`) & Hero Close-Up Anatomy

**DO NOT write a single `parts/*.py` file until all three sub-steps below are completed:**

1. **Select 360° 4-Quadrant Survey Frames**:
   ```bash
   python3 <SKILL_DIR>/scripts/edge_compare.py \
     --select-quadrants --transforms <SCENE_DIR>/brush_dataset/transforms.json --json
   ```
   Open and visually inspect **every selected quadrant frame** alongside `ply_tomography.py` slabs (`stats --json`, `slab --json`) so zero corners of the room (e.g., pianos, bookshelves, side desks, plants, secondary speakers) are overlooked.

2. **Anchor Metric Scale (`unit_scale_m`) & Write `<SCENE_DIR>/inventory.json`**:
   Calibrate `coordinate_system.unit_scale_m` in `scene_config.json` from a known architectural datum (standard doorway height `2.05 m`, countertop `0.90 m`, or ceiling `2.70–2.90 m`). Then write `<SCENE_DIR>/inventory.json` enumerating **every** architectural shell element, Hero furniture item, and secondary prop across all quadrants:
   ```json
   {
     "unit_scale_m": 0.50,
     "quadrant_frames": [0, 14, 30, 46],
     "assets": [
       {
         "id": "CoffeeTable",
         "tier": "hero",
         "collection": "02_Seating",
         "bbox_local_min": [1.11, -0.85, 0.0],
         "bbox_local_max": [2.11, 0.04, 1.38],
         "size_m": [0.50, 0.45, 0.69],
         "closeup_frame": 0,
         "anatomy_notes": "Walnut beveled top, 4 slim black steel legs, upper apron + lower perimeter stretcher frame"
       }
     ],
     "rejected_artefacts": [
       {"type": "specular_reflection", "region": "granite counter lower-left", "verified_frame": 0}
     ]
   }
   ```
   Verify every Hero asset's `size_m` passes physical human-scale sanity (e.g., desk height `0.72–0.78 m`, chair seat `0.42–0.48 m`, bed width `1.5–2.0 m`).
   For **every wall-adjacent cabinet, shelf, niche, or alcove**, explicitly record `"mount_type": "recessed" | "flush" | "protruding" | "freestanding"`, plus `"wall_plane_coord"` and `"front_surface_coord"` measured directly from the `ply_tomography.py` horizontal slab so a recessed wall niche is never mistakenly built protruding into the room.

3. **Per-Hero Close-Up Anatomy via `query_views.py`**:
   For **every `tier == "hero"` asset** in `inventory.json`, run:
   ```bash
   python3 <SKILL_DIR>/scripts/query_views.py \
     --transforms <SCENE_DIR>/brush_dataset/transforms.json \
     --target <CX> <CY> <CZ> --top-k 3 --json
   ```
   Inspect the #1 sharp close-up frame and record its exact structural breakdown (`anatomy_notes`: shelf count, glass vs wood tiers, lower stretchers, hollow rims, cushions, bevels, legs) BEFORE coding.

---

## Phase 3: High-Craft Modular Modeling (`parts/*.py` + `scene_helpers` Primitives)

1. Partition the scene into clean non-overlapping zone modules (`01_room_shell.py`, `02_...`, `03_...`, `04_lighting.py`) exposing `def build(root, cfg):`.
2. **Hero Structural Primitives Rule (No Bare Cubes / Solid Cylinders)**:
   Import `scene_helpers` (pure-`bmesh`, `scale=(1,1,1)` baked, Blender 5.2+ smooth/bevel safe) and use:
   - `scene_helpers.make_beveled_panel(...)` — chamfered wood/glass/metal slabs, tabletops, frames, panels
   - `scene_helpers.make_framed_table(...)` — beveled tabletop + 4 legs + upper apron + optional lower perimeter stretcher frame
   - `scene_helpers.make_hollow_vessel(...)` — smooth manifold hollow bowls, cups, carafes, planters with real wall thickness
   - `scene_helpers.make_tiered_shelf(...)` — freestanding multi-tier glass TV consoles, racks, and bookcases with posts/side-panels, shelves at exact Z levels, dividers & back panels
   - `scene_helpers.make_recessed_cabinet(...)` — **wall-recessed niches, alcoves, and built-in backlit display cabinets** anchored flush at `wall_face_xy` and extending strictly *behind* the wall plane by `recess_depth` (with `wall_clearance` preventing BVH wall-pier overlaps; always cut a real wall opening with left/right piers & header instead of overlapping a solid wall)
   - `scene_helpers.make_recessed_sink_countertop(...)` — **true seamless monolithic cutout countertop + 5-wall recessed hollow sink basin** (never slap a flat grey slab on top of a solid countertop to fake a sink!)
   - `scene_helpers.make_rounded_cushion(...)` — smooth-shaded beveled/subdivided plush seats, backrests, pillows
   - **Parametric Hero Furniture Templates (`import furniture_templates as ft`)** — NEVER improvise iconic complex furniture from crude cubes! Reuse the built-in parametric templates:
     - `ft.make_baby_grand_piano(...)` — true S-curved rim & lid, 7-octave white/black keys, music desk & open score, 3 legs + brass casters, twin-post brass pedal lyre
     - `ft.make_c_side_table(...)` — true 2-leg C-shaped cantilever sofa side table (legs ONLY on open side, zero sofa-leg interference!)
     - `ft.make_front_load_washer(...)` — recessed dark-glass porthole, chrome bezel, inner drum, circular program dial & energy label
     - `ft.make_modern_toilet(...)` — smooth curved porcelain bowl/pedestal, rounded oval seat/lid, slim cistern tank & chrome dual-flush button
   - **Procedural Zero-Ghosting Architectural Shaders (`scene_helpers`)**: `make_tile_material` (glossy subway/floor tiles), `make_wood_plank_material`, `make_pegboard_material`, `make_striped_rug_material`, `make_gingham_material`, `make_curved_faucet`, `make_tube_along_points`.
3. Assemble into a packed Blender 5.2+ Cycles/AgX `.blend`:
   ```bash
   blender -b -P <SKILL_DIR>/scripts/assemble_scene.py -- --config <SCENE_DIR>/scene_config.json
   ```

### Architectural Fidelity & Anti-Shortcut Rules (Mandatory Checklist Before QA)
Never take visual shortcuts that violate real room structure or fixture anatomy. Verify EVERY item against sharp reference frames (`query_views.py` + `timeline_audit.py`):
1. **Recessed Sinks MUST Have True Cutouts (水槽必须真开槽)**: NEVER slap a flat grey/metal plate on top of a solid countertop to fake a sink. Always use `scene_helpers.make_recessed_sink_countertop(...)` (4 surrounding countertop slabs + 5-wall recessed hollow basin) and lower/clear the base cabinet interior beneath the basin (keeping a full-height front fascia apron) so the sink drops into real empty depth with `0` BVH overlap.
2. **Wall Outlets, Switches & Panels MUST Match Frame Locations (墙面插座/开关/电箱精准对齐)**: Inspect backsplash, bedside, and foyer end walls in close-up frames (`query_views.py`) and model **every visible single/dual 86 wall outlet (including raised splash covers), switch, intercom screen, and upper/lower electrical access box** at its exact count, `(X/Y, Z)` height, and flush wall plane—never omit prominent dual outlets or guess outlet height.
3. **Built-In Cabinets, Niches & Wardrobes MUST Be Flush-Recessed (嵌入式柜体齐墙内凹)**: Cut a real opening in the wall shell and use `make_recessed_cabinet(...)` so built-in display cabinets, fridge alcoves, and full-height wall wardrobes sit flush with the room wall (verified by `coverage_audit.py` reverse free-space protrusion check).
4. **Never Replace Soft/Transparent Fixtures With Solid Slabs (软装/玻璃门/窗框严禁退化为实心硬板)**:
   - **Shower curtains**: model a thin ceiling/wall curtain rod + soft multi-fold pleated vertical curtain (gathered open to one side if open in capture)—NEVER a thick rigid solid drywall slab.
   - **Glass doors & shower doors**: model slender metal frames + translucent/frosted glass panes + pull handles.
   - **Windows & transoms**: model real dark aluminum outer frames + vertical/horizontal mullions—NEVER a blank glowing white rectangle.
   - **Range hoods & upper cabinets**: carve the hood niche between/below upper cabinets and match the slanted/stepped hood canopy rather than a flat white box.
   - **Round vessels & bowls**: use `make_hollow_vessel(..., smooth=True)` (built-in 38° `EdgeSplit`) or high-segment smooth shading so metallic bowls, vases, and produce have zero facet stripes.
5. **Never Cap Open Corridors/Foyers With Fake Dead-End Walls (严禁凭空砌死墙截断玄关/走廊)**: Always inspect the first frame, last frame, and every SfM gap boundary via `timeline_audit.py` PLUS full-extent 3DGS tomography (`ply_tomography.py`). If 3DGS points or end frames show a continuing foyer/corridor/entry door/adjacent room, extend the floor, ceiling, and corridor walls accurately—even when `coverage_audit` runs in advisory mode. Keep interior partition doorway walls at realistic thickness (`~15–30 cm`, not `1 m+` thick blocks that occlude adjacent rooms), and extend countertops/cabinets cleanly into end walls so they never float or terminate mid-frame.
6. **Organic Props & Zero Projection Ghosting**: Use P1 `generate_hero_asset.py` + `import_glb_in_bbox(...)` (or multi-part geometry) for organic hero items (bouquets, plants, fruit baskets, plush toys, hanging hats/scarves) instead of colored blocks; keep default clean zero-ghosting PBR shading instead of raw P0 camera projection.

---

## Phase 4 (MANDATORY 4-GATE STRICT QA): Coverage + BVH + Physics + 4-Quadrant ROI Edge QA

**Never declare a scene (or any edited layout variant) finished until ALL FOUR deterministic gates pass:**

### Gate 1 — Bidirectional 3DGS Coverage & Protrusion Audit (`coverage_audit.py --strict`)
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/coverage_audit.py -- \
  --splat <SCENE_DIR>/data/splat.ply \
  --transforms <SCENE_DIR>/brush_dataset/transforms.json \
  --out-map <SCENE_DIR>/renders/coverage_residual.png \
  --report-json <SCENE_DIR>/renders/coverage_report.json \
  --min-coverage 80.0 --max-cluster-voxels 120 --strict
```
- **Forward Recall (`splat -> mesh`)**: Inspect `coverage_residual.png` (Green = covered, Red = unmodeled clusters with yellow BBoxes — any missing voxel in a Z-column stays red so ceilings never hide omitted furniture).
- **Reverse Free-Space Protrusion (`mesh -> splat`, enabled by default)**: Projects 3DGS splats into registered camera depth buffers and flags any assembly protruding into empty air in front of true 3DGS surfaces (`PROTRUDING_INTO_FREE_SPACE`, painted **Magenta** on `coverage_residual.png`) — deterministically catching recessed cabinets mistakenly built protruding into the room or oversized proxy boxes!
- For every flagged unmodeled cluster or protruding assembly, fix `parts/*.py` (e.g., switch protruding cabinets to `make_recessed_cabinet`) and re-run until `--strict` passes! *(If `transforms.json` flagged `degenerate_low_parallax`, both recall and protrusion run in advisory mode automatically.)*

### Gate 2 — World-Space BVH Whole-Scene Cross-Assembly Interference Audit (`bvh_audit.py --strict`)
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/bvh_audit.py -- --min-overlap 5 --strict
```
Audits interference between **every distinct furniture/prop assembly even within the same collection** (e.g., catching a coffee table leg penetrating a sofa inside `02_Seating`!) as well as cross-collection overlaps. Must report `0 overlaps`.

### Gate 3 — 4-Quadrant & Per-Object 2D ROI 1-px Edge Alignment (`render_matched_view.py` + `edge_compare.py --strict`)
For **every** quadrant frame returned by `edge_compare.py --select-quadrants`:
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/render_matched_view.py -- \
  --transforms <SCENE_DIR>/brush_dataset/transforms.json \
  --frame-index <IDX> \
  --output <SCENE_DIR>/renders/matched_<IDX>.png \
  --dump-rois <SCENE_DIR>/renders/rois_<IDX>.json \
  --samples 24

python3 <SKILL_DIR>/scripts/edge_compare.py \
  --transforms <SCENE_DIR>/brush_dataset/transforms.json \
  --frame-index <IDX> \
  --roi-bboxes <SCENE_DIR>/renders/rois_<IDX>.json \
  <SCENE_DIR>/renders/matched_<IDX>.png \
  <SCENE_DIR>/renders/edge_compare_<IDX>.png \
  --min-roi-match 15.0 --max-roi-median 18.0 --strict --json
```
### Gate 4 — Physical Gravity, Support & Static-Stability Audit (`physics_audit.py --strict`)
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/physics_audit.py -- \
  --report-json <SCENE_DIR>/renders/physics_report.json --strict
```
- Verifies every resting furniture assembly & tabletop prop is physically grounded (`min_gap <= max_gap`), has its exact 3D Center of Mass over its 2D support contact convex hull (or is horizontally braced against a backrest/wall), and that flat-bottom props (bowls, bottles, books) do not overhang off table edges (`supported_ratio >= 0.50`).
- Verifies wall-mounted fixtures touch a vertical wall and ceiling-hung fixtures attach to a ceiling/beam.
- **Post-Edit Rule**: Whenever moving furniture (e.g., editability demos), parent tabletop props to their supporting furniture root (or move top-level roots only, never double-translating parent + children) and re-run `physics_audit.py --strict` on the edited scene!

### Gate 5 — Full-Timeline Visual Side-by-Side Contact Sheet (`timeline_audit.py`)
Never rely solely on 4-quadrant camera sampling (which misses hallway ends, entryways, doorways, sinks, and wall outlets!). Always render a full-timeline `Real | Blender` contact sheet spanning index `0`, index `N-1`, and all SfM gap boundaries, and inspect EVERY pair visually before final video render:
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/timeline_audit.py -- \
  --transforms <SCENE_DIR>/brush_dataset/transforms.json \
  --out <SCENE_DIR>/renders/timeline_audit.jpg \
  --num-frames 8 --panel-width 420 --samples 10
```

---

## Phase 5 (Geometry-First Precision & Zero-Ghosting Realism Stack)

**Core Engineering Priority**: **Exact room architecture, dimensions, and object shapes come first; projection ghosting is strictly unacceptable.** Therefore the default production pipeline uses **clean procedural PBR materials + P2 sub-centimeter plane-snap + P1 sculpted organic `.glb` hero shapes** (with **zero raw camera-projection ghosting**):

### P2 (Default, Mandatory for Tight Structural Fit) — Mip-Splatting 3DGS + Surface Mesh & Per-Object Plane-Snap (`extract_surface_mesh.py`)
- Train Brush with alias-free Mip-Splatting (`run_splat_pipeline.py --render-mode mip`, default).
- Extract a watertight vertex-colored 3DGS reference mesh (`--out-mesh`) and solve exact millimeter-level 6-face normal plane-snap offsets (`dx, dy, dz`) for every cabinet, appliance, wall pier, and furniture assembly against high-opacity 3DGS faces (`snap_report.json`). Fix any major structural face drifting `> 3 cm` directly in `parts/*.py`, then re-run the 4 strict QA gates!
```bash
blender -b <SCENE_DIR>/scene/<SCENE_NAME>.blend \
  -P <SKILL_DIR>/scripts/extract_surface_mesh.py -- \
  --splat <SCENE_DIR>/data/splat.ply \
  --snap-json <SCENE_DIR>/renders/snap_report.json
```

### P1 (Recommended for Organic Hero Shapes) — Local Image-to-3D `.glb` Assets (`generate_hero_asset.py` + `scene_helpers.import_glb_in_bbox`)
- For organic/sculpted props (bouquets, potted plants, fruit baskets, ceramics, plush toys), crop the sharpest registered view (`query_views.py`) and generate a local vertex-colored `.glb` via TripoSR (MPS/CUDA/CPU, with automatic `skimage` marching-cubes shim):
```bash
SPLAT_IMG23D_PYTHON=<IMG23D_PYTHON> TRIPOSR_DIR=<TRIPOSR_DIR> \
python3 <SKILL_DIR>/scripts/generate_hero_asset.py \
  --image <SCENE_DIR>/brush_dataset/images/<FRAME>.jpg \
  --crop <X0> <Y0> <X1> <Y1> \
  --out <SCENE_DIR>/assets/<PROP>.glb
```
- Load inside `parts/*.py` via `scene_helpers.import_glb_in_bbox(name, glb_path, target_size, bottom_center, rot_z_deg=..., decimate_ratio=0.35)` — automatically normalizes bottom-center grounding, forces `rotation_mode = "XYZ"`, bakes `scale=(1,1,1)`, wires vertex colors, and passes `bvh_audit --strict` + `physics_audit --strict`.

### P0 (Strictly Optional / Experimental — OFF by Default) — Multi-View Camera-Projected UV Baking (`project_textures.py`)
- **Warning**: Projecting raw 2D photographs onto 3D meshes (`project_textures.py`) will inevitably introduce **double-edge / occlusion projection ghosting** wherever geometry differs by even 2–3 cm or sits behind foreground occluders (chair legs, washer dials, faucets, range hoods).
- **Do NOT apply `project_textures.py` by default.** Keep clean, ghost-free procedural PBR shading (plus P2 plane-snap geometry + P1 sculpted `.glb` shapes) for all standard architectural/editable deliveries. Only invoke `project_textures.py` if a user explicitly requests photo-projected UV textures on flat planar surfaces and accepts potential occlusion bleed.




