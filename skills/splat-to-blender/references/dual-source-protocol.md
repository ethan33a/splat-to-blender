# Dual-Source 3DGS + Video Modeling Field Protocol (v2 Hard Gates)

Operational checklist for reconstructing complete, high-craft, collision-free Blender 5.2+ Cycles/AgX scenes from real-world captures.

---

## 1. Capture Guidelines & Parallax Health Gate (Phase 1)

- **Lock exposure & white balance** before recording so wall tones stay consistent across angles.
- **Physical lateral translation / orbit is mandatory**: pure tripod pans or forward-only dollies produce `baseline_to_depth_ratio < 0.15` (`p90_triangulation_angle < 7°`), causing severe 3D depth compression even when `pycolmap` registers 100% of frames. Target `B/D >= 0.30` and `p90_tri >= 15°`.
- **Check `transforms.json["parallax_health"]`**:
  - `healthy`: proceed with full strict 3DGS coverage + metric modeling.
  - `marginal`: calibrate `unit_scale_m` early and enforce strict multi-view ROI edge checks.
  - `degenerate_low_parallax`: recapture with wider baseline OR switch to feed-forward VGGT prior; `coverage_audit.py` automatically drops to advisory mode to avoid deforming geometry onto collapsed depths.

---

## 2. Asset Inventory & Per-Hero Close-Up Anatomy (Phase 2)

1. **4-Quadrant Visual Sweep (`edge_compare.py --select-quadrants`)**:
   - Inspect all 4 azimuth quadrants before authoring geometry. Never model only the first frame's corner while omitting furniture behind the camera.
2. **Metric Scale Calibration (`unit_scale_m`)**:
   - Measure a known architectural datum (ceiling, door frame, tabletop) in PLY coordinates and write `coordinate_system.unit_scale_m` into `scene_config.json`.
   - Every entry in `inventory.json` MUST include `size_m` alongside `bbox_local_min/max` so impossible proportions are caught before writing a single line of Blender code.
3. **Hero Close-Up Dissection (`query_views.py`)**:
   - Query the sharpest front-facing capture frame for every Hero asset (`tier == "hero"`).
   - Count shelves, legs, stretchers, beveled rails, hollow wall thickness, cushions, and material splits directly from the undistorted original photo.
4. **Explicit Artefact Rejection**:
   - Record rejected cast shadows, glossy specular reflections, and oversized floater Gaussians in `inventory.json["rejected_artefacts"]`.

---

## 3. High-Craft Structural Modeling (Phase 3)

- **Zero Bare Cubes / Solid Cylinders for Hero Assets**: use `scene_helpers` pure-`bmesh` structural primitives (`make_beveled_panel`, `make_framed_table`, `make_hollow_vessel`, `make_tiered_shelf`, `make_rounded_cushion`). All primitives bake dimensions into vertices (`scale=(1,1,1)`), avoid headless-unsafe `bpy.ops`, and apply smooth shading + bevels cleanly in Blender 5.2+.
- **Clean Zone Collections**: one zone per file under `parts/` with explicit positive contact clearances (`+0.002..+0.005`) above rugs/floors/tabletops.
- **Physical AgX Materials**: cap diffuse albedo `<= 0.85`, keep darks `>= 0.02`, scale Cycles light energy proportionally to $H^2$ (room ceiling height squared).

---

## 4. Mandatory 4-Gate Strict QA (Phase 4)

1. **3DGS Surface Coverage Audit (`coverage_audit.py --strict`)**:
   - Queries every solid high-opacity splat voxel against the combined world-space BVHTree of all render-visible meshes (ignoring hidden collections).
   - Inspect `coverage_residual.png` (Green = modeled, Red = unmodeled; any uncovered Z-voxel paints red so roofs never hide missing furniture) and resolve every flagged missing cluster using its auto-linked `suggested_views`.
2. **BVH Collision Audit (`bvh_audit.py --strict`)**:
   - Must report `0 cross-collection overlaps`.
3. **Physical Gravity & Static-Stability Audit (`physics_audit.py --strict`)**:
   - Must report `0 physical violations` (zero floating furniture/props, zero half-overhanging tipping bowls/bottles off tabletops, verified wall/ceiling attachment for fixtures). Must also be re-run after any layout edit.
4. **4-Quadrant & Per-Object 2D ROI 1-px Edge Alignment (`render_matched_view.py --dump-rois` + `edge_compare.py --roi-bboxes --strict`)**:
   - Run across all 4 quadrant frames returned by `--select-quadrants`.
   - Inspect per-object `match_pct` and `model_to_ref_med_px` (separating Blender-to-photo error from photo wood-grain/texture clutter) and verify zero visible Hero ROIs fail the strict gate.
