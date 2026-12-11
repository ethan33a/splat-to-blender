#!/usr/bin/env python3
"""Self-contained Video/Frames -> pycolmap (PINHOLE, Z-up) -> Brush 3DGS -> scene_config.json CLI.

Portable across machines with zero hardcoded repo paths:
  - Uses `BRUSH_BIN` env var or `brush`/`brush-cli` on PATH.
  - Uses `SPLAT_SFM_PYTHON` env var or current interpreter (must have `pycolmap`).
  - Enforces clean Brush VFS isolation (`brush_dataset/` holds ONLY images/, transforms.json, init.ply).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _cv_point_to_blender(p: List[float]) -> List[float]:
    return [float(p[0]), float(p[2]), float(-p[1])]


def _cv_c2w_to_blender_opengl_c2w(r_w2c: np.ndarray, t_w2c: np.ndarray) -> List[List[float]]:
    r_c2w = r_w2c.T
    c_cv = -(r_c2w @ t_w2c)
    pos = _cv_point_to_blender(c_cv.tolist())
    # T_world @ R_c2w @ T_cam (both det=+1)
    t_world = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
    t_cam = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    r_gl = t_world @ r_c2w @ t_cam
    return [
        [float(r_gl[0, 0]), float(r_gl[0, 1]), float(r_gl[0, 2]), pos[0]],
        [float(r_gl[1, 0]), float(r_gl[1, 1]), float(r_gl[1, 2]), pos[1]],
        [float(r_gl[2, 0]), float(r_gl[2, 1]), float(r_gl[2, 2]), pos[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def compute_parallax_health(
    camera_positions: List[List[float]] | np.ndarray,
    sparse_points: List[List[float]] | np.ndarray,
) -> dict[str, Any]:
    """Compute baseline-to-depth ratio, pairwise viewing triangulation angle, and circular azimuth span."""
    cams = np.asarray(camera_positions, dtype=np.float64).reshape(-1, 3)
    pts = np.asarray(sparse_points, dtype=np.float64).reshape(-1, 3)
    if len(cams) < 2 or len(pts) < 5:
        return {
            "num_cameras": int(len(cams)),
            "baseline_p95": 0.0,
            "max_baseline": 0.0,
            "median_depth": 0.0,
            "baseline_to_depth_ratio": 0.0,
            "p90_triangulation_angle_deg": 0.0,
            "max_triangulation_angle_deg": 0.0,
            "azimuth_span_deg": 0.0,
            "status": "degenerate_low_parallax",
            "recommendation": "Insufficient cameras or sparse 3D points for metric parallax.",
        }

    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 5:
        pts = cams.copy()
    lo, hi = np.percentile(pts, [10, 90], axis=0)
    core_m = np.all((pts >= lo) & (pts <= hi), axis=1)
    core_pts = pts[core_m] if np.sum(core_m) >= 5 else pts
    scene_center = np.median(core_pts, axis=0)

    diffs = cams[:, None, :] - cams[None, :, :]
    pair_dists = np.linalg.norm(diffs, axis=-1)
    triu = pair_dists[np.triu_indices(len(cams), k=1)]
    baseline_p95 = float(np.percentile(triu, 95)) if len(triu) else 0.0
    max_baseline = float(np.max(triu)) if len(triu) else 0.0

    cam_center = np.median(cams, axis=0)
    med_depth = float(np.median(np.linalg.norm(core_pts - cam_center, axis=1)))
    bd_ratio = baseline_p95 / max(med_depth, 1e-6)

    rays = scene_center[None, :] - cams
    rnorms = np.linalg.norm(rays, axis=1, keepdims=True)
    vr = rnorms[:, 0] > 1e-6
    if np.sum(vr) >= 2:
        ur = rays[vr] / rnorms[vr]
        cm = np.clip(ur @ ur.T, -1.0, 1.0)
        ang = np.degrees(np.arccos(cm[np.triu_indices(len(ur), k=1)]))
        p90_tri_deg = float(np.percentile(ang, 90))
        max_tri_deg = float(np.max(ang))
    else:
        p90_tri_deg, max_tri_deg = 0.0, 0.0

    xy = cams[:, :2] - scene_center[:2]
    vxy = np.linalg.norm(xy, axis=1) > 1e-6
    if np.sum(vxy) >= 2:
        az = np.sort((np.degrees(np.arctan2(xy[vxy, 1], xy[vxy, 0])) + 360.0) % 360.0)
        gaps = np.diff(np.r_[az, az[0] + 360.0])
        az_span_deg = float(max(0.0, 360.0 - float(np.max(gaps))))
    else:
        az_span_deg = 0.0

    if bd_ratio < 0.15 or p90_tri_deg < 7.0:
        status = "degenerate_low_parallax"
        rec = (
            "Narrow-baseline pan or forward-dolly detected (high depth uncertainty). "
            "Recapture with lateral translation/orbit (target B/D >= 0.30, tri >= 15 deg) "
            "or use feed-forward VGGT prior and treat 3DGS coverage as advisory."
        )
    elif bd_ratio < 0.30 or p90_tri_deg < 12.0:
        status = "marginal"
        rec = "Moderate parallax. Anchor `unit_scale_m` to a known architectural datum and verify via ROI edge QA."
    else:
        status = "healthy"
        rec = "Strong multi-view parallax suitable for strict 3DGS coverage & metric modeling."

    return {
        "num_cameras": int(len(cams)),
        "baseline_p95": round(baseline_p95, 4),
        "max_baseline": round(max_baseline, 4),
        "median_depth": round(med_depth, 4),
        "baseline_to_depth_ratio": round(bd_ratio, 4),
        "p90_triangulation_angle_deg": round(p90_tri_deg, 2),
        "max_triangulation_angle_deg": round(max_tri_deg, 2),
        "azimuth_span_deg": round(az_span_deg, 2),
        "status": status,
        "recommendation": rec,
    }


def _write_ascii_ply(filepath: Path, points: List[List[float]], colors: List[List[int]]) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    lines = [header]
    for p, c in zip(points, colors):
        lines.append(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
    filepath.write_text("".join(lines), encoding="utf-8")


def extract_frames(video_path: Path, output_dir: Path, fps: Optional[float], max_frames: int) -> List[Path]:
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("frame_*"):
        if old.is_file():
            old.unlink()

    eff_fps = fps
    if eff_fps is None:
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            pr = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video_path)],
                capture_output=True,
                text=True,
            )
            if pr.returncode == 0:
                try:
                    dur = float(pr.stdout.strip())
                    if dur > 0:
                        eff_fps = max_frames / dur
                except ValueError:
                    pass
    if eff_fps is None or eff_fps <= 0:
        eff_fps = 2.0

    cmd = [
        ffmpeg,
        "-y",
        "-i", str(video_path),
        "-vf", f"fps={eff_fps:.6f}",
        "-vframes", str(max_frames),
        "-q:v", "2",
        str(output_dir / "frame_%04d.jpg"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-500:]}")
    frames = sorted(p for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(frames) < 3:
        raise RuntimeError(f"Extracted only {len(frames)} frames; need at least 3.")
    return frames[:max_frames]


def _rotation_align_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return minimal proper SO(3) rotation matrix (det=+1) rotating unit vector `a` onto `b`."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64)
    va, vb = va / na, vb / nb
    dot = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(va[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(va, ortho)
        axis /= np.linalg.norm(axis)
        # 180 deg rotation around `axis`
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(va, vb)
    s = float(np.linalg.norm(v))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / (s * s))


def _fit_ransac_floor_plane(
    pts_finite: np.ndarray,
    z_init: np.ndarray,
    seed: int = 42,
    iterations: int = 300,
    min_cos_to_up: float = 0.80,
) -> Tuple[np.ndarray, float, dict[str, Any]]:
    proj_z = pts_finite @ z_init
    z_p02, z_p05, z_p22, z_p95 = [float(v) for v in np.percentile(proj_z, [2.0, 5.0, 22.0, 95.0])]
    z_span = max(z_p95 - z_p05, 1e-3)
    floor_cand = pts_finite[(proj_z >= z_p02) & (proj_z <= z_p22)]

    fallback = {
        "effective_mode": "camera_up_fallback",
        "floor_candidates": int(len(floor_cand)),
        "floor_inliers": 0,
        "tilt_correction_deg": 0.0,
    }
    if len(floor_cand) < 50:
        fallback["fallback_reason"] = "insufficient_floor_candidates"
        return z_init, z_p02, fallback

    tol = max(0.015, 0.02 * z_span)
    rng = np.random.default_rng(seed)
    best_n = None
    best_d = 0.0
    best_count = 0
    n_cand = len(floor_cand)

    for _ in range(iterations):
        idx = rng.choice(n_cand, size=3, replace=False)
        p0, p1, p2 = floor_cand[idx[0]], floor_cand[idx[1]], floor_cand[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(n))
        if nn < 1e-7:
            continue
        n = n / nn
        if float(np.dot(n, z_init)) < 0.0:
            n = -n
        if float(np.dot(n, z_init)) < min_cos_to_up:
            continue
        d = -float(np.dot(n, p0))
        cnt = int((np.abs(floor_cand @ n + d) < tol).sum())
        if cnt > best_count:
            best_count = cnt
            best_n = n
            best_d = d

    min_req = max(30, int(0.15 * n_cand))
    if best_n is None or best_count < min_req:
        fallback["floor_inliers"] = best_count
        fallback["fallback_reason"] = "insufficient_ransac_inliers"
        return z_init, z_p02, fallback

    inliers = floor_cand[np.abs(floor_cand @ best_n + best_d) < tol]
    _, svals, vt = np.linalg.svd(inliers - np.mean(inliers, axis=0), full_matrices=False)
    if len(svals) < 3 or float(svals[1]) <= 1e-6:
        fallback["floor_inliers"] = int(len(inliers))
        fallback["fallback_reason"] = "degenerate_collinear_inliers"
        return z_init, z_p02, fallback

    z_ref = vt[-1]
    z_ref /= float(np.linalg.norm(z_ref))
    if float(np.dot(z_ref, z_init)) < 0.0:
        z_ref = -z_ref
    cos_ref = float(np.clip(np.dot(z_ref, z_init), -1.0, 1.0))
    if cos_ref < min_cos_to_up:
        fallback["floor_inliers"] = int(len(inliers))
        fallback["fallback_reason"] = "refined_normal_exceeded_angle_guard"
        return z_init, z_p02, fallback

    floor_offset = float(np.median(inliers @ z_ref))
    return (
        z_ref,
        floor_offset,
        {
            "effective_mode": "ransac_floor",
            "floor_candidates": int(n_cand),
            "floor_inliers": int(len(inliers)),
            "inlier_tolerance": round(tol, 5),
            "tilt_correction_deg": round(math.degrees(math.acos(cos_ref)), 3),
        },
    )


def level_blender_scene(
    frames_out: List[dict[str, Any]],
    points: List[List[float]],
    mode: str = "ransac_floor",
    seed: int = 42,
) -> tuple[List[dict[str, Any]], List[List[float]], dict[str, Any]]:
    """
    Apply a single rigid SE(3) gravity-leveling transform to all cameras and 3D points:
      - `ransac_floor` (default): fits dominant floor plane via seeded RANSAC + SVD in the
        lower height band [p02, p22] guarded by dot(n, mean_cam_up) >= 0.80, then aligns
        floor normal -> +Z, floor median -> Z=0, and XY median -> (0, 0).
      - `camera_up`: rotates mean camera +Y -> +Z and shifts p02 Z -> 0.
      - `none`: identity pass-through.
    """
    if mode not in ("ransac_floor", "camera_up", "none"):
        raise ValueError(f"Unsupported level_mode '{mode}'. Expected 'ransac_floor', 'camera_up', or 'none'.")
    if mode == "none" or not frames_out:
        return (
            [dict(f) for f in frames_out],
            [list(p) for p in points],
            {"requested_mode": mode, "effective_mode": "none", "tilt_correction_deg": 0.0},
        )

    ups = np.array([np.asarray(f["transform_matrix"], dtype=np.float64)[:3, 1] for f in frames_out])
    mean_up = np.mean(ups, axis=0)
    up_norm = float(np.linalg.norm(mean_up))
    z_init = (mean_up / up_norm) if up_norm >= 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    pts_arr = np.asarray(points, dtype=np.float64).reshape(-1, 3) if points else np.zeros((0, 3), dtype=np.float64)
    finite_mask = np.all(np.isfinite(pts_arr), axis=1) if len(pts_arr) else np.zeros((0,), dtype=bool)
    pts_finite = pts_arr[finite_mask]

    if mode == "ransac_floor" and len(pts_finite) >= 50:
        z_axis, floor_offset, meta = _fit_ransac_floor_plane(pts_finite, z_init, seed=seed)
    else:
        z_axis = z_init
        floor_offset = float(np.percentile(pts_finite @ z_axis, 2.0)) if len(pts_finite) >= 10 else 0.0
        meta = {
            "effective_mode": "camera_up",
            "floor_candidates": int(len(pts_finite)),
            "floor_inliers": 0,
            "tilt_correction_deg": 0.0,
        }
    meta["requested_mode"] = mode

    r_level = _rotation_align_a_to_b(z_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    pts_rot = (pts_arr @ r_level.T) if len(pts_arr) else pts_arr
    pts_rot_finite = pts_rot[finite_mask] if len(pts_rot) else pts_rot

    if len(pts_rot_finite) >= 10:
        cx = float(np.median(pts_rot_finite[:, 0]))
        cy = float(np.median(pts_rot_finite[:, 1]))
        shift = np.array([-cx, -cy, -floor_offset], dtype=np.float64)
    else:
        shift = np.zeros(3, dtype=np.float64)

    t_se3 = np.eye(4, dtype=np.float64)
    t_se3[:3, :3] = r_level
    t_se3[:3, 3] = shift

    leveled_frames = []
    for f in frames_out:
        c2w = np.asarray(f["transform_matrix"], dtype=np.float64).reshape(4, 4)
        nf = dict(f)
        nf["transform_matrix"] = (t_se3 @ c2w).tolist()
        leveled_frames.append(nf)

    leveled_pts = (pts_rot + shift).tolist() if len(pts_rot) else []
    return leveled_frames, leveled_pts, meta


def auto_level_blender_scene(
    frames_out: List[dict[str, Any]],
    points: List[List[float]],
    mode: str = "ransac_floor",
) -> tuple[List[dict[str, Any]], List[List[float]]]:
    """Backwards-compatible 2-tuple wrapper around `level_blender_scene`."""
    leveled_frames, leveled_pts, _ = level_blender_scene(frames_out, points, mode=mode)
    return leveled_frames, leveled_pts


def run_pycolmap_sfm(
    images_dir: Path,
    colmap_work_dir: Path,
    brush_dataset_dir: Path,
    matcher: str = "auto",
    camera_model: str = "SIMPLE_RADIAL",
    min_registered_ratio: float = 0.5,
    sequential_overlap: int = 15,
    auto_level: bool = True,
    level_mode: Optional[str] = None,
) -> dict[str, Any]:
    import pycolmap

    input_images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if len(input_images) < 3:
        raise ValueError(f"Need at least 3 images in {images_dir}, found {len(input_images)}.")

    for d in (colmap_work_dir, brush_dataset_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    db_path = colmap_work_dir / "database.db"
    sparse_root = colmap_work_dir / "sparse"
    undist_root = colmap_work_dir / "undistorted"
    sparse_root.mkdir(parents=True, exist_ok=True)

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = camera_model
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(images_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
    )

    chosen = ("exhaustive" if len(input_images) <= 80 else "sequential") if matcher == "auto" else matcher
    if chosen == "exhaustive":
        pycolmap.match_exhaustive(database_path=str(db_path))
    elif chosen == "sequential":
        popts = pycolmap.SequentialPairingOptions()
        popts.overlap = sequential_overlap
        popts.quadratic_overlap = True
        pycolmap.match_sequential(database_path=str(db_path), pairing_options=popts)
    else:
        raise ValueError(f"Unsupported matcher: {matcher}")

    recs = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(images_dir),
        output_path=str(sparse_root),
    )
    if not recs:
        raise RuntimeError("pycolmap incremental_mapping produced no valid reconstruction.")

    best_idx, best_rec = max(recs.items(), key=lambda kv: len(kv[1].images))
    best_dir = sparse_root / str(best_idx)
    if not best_dir.exists():
        best_dir.mkdir(parents=True, exist_ok=True)
        best_rec.write(str(best_dir))

    reg_ratio = len(best_rec.images) / max(len(input_images), 1)
    if len(best_rec.images) < 3 or reg_ratio < min_registered_ratio:
        raise RuntimeError(
            f"pycolmap registered only {len(best_rec.images)}/{len(input_images)} frames "
            f"({reg_ratio:.1%} < {min_registered_ratio:.0%}). Check capture overlap or texture."
        )

    pycolmap.undistort_images(
        output_path=str(undist_root),
        input_path=str(best_dir),
        image_path=str(images_dir),
        output_type="COLMAP",
    )

    rec = pycolmap.Reconstruction(str(undist_root / "sparse"))
    out_images = brush_dataset_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)

    frames_out: List[dict[str, Any]] = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        src = undist_root / "images" / img.name
        if not src.is_file():
            continue
        dst = out_images / Path(img.name).name
        shutil.copy2(src, dst)

        cam = rec.cameras[img.camera_id]
        pose = img.cam_from_world()
        c2w = _cv_c2w_to_blender_opengl_c2w(pose.rotation.matrix(), pose.translation)
        frames_out.append(
            {
                "file_path": f"images/{dst.name}",
                "w": int(cam.width),
                "h": int(cam.height),
                "fl_x": float(cam.focal_length_x),
                "fl_y": float(cam.focal_length_y),
                "cx": float(cam.principal_point_x),
                "cy": float(cam.principal_point_y),
                "camera_model": "OPENCV",
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
                "transform_matrix": c2w,
            }
        )

    if len(frames_out) < 3:
        raise RuntimeError(f"Undistortion yielded only {len(frames_out)} valid frames.")

    pts = [_cv_point_to_blender(pt.xyz.tolist()) for pt in rec.points3D.values()]
    cols = [[int(c) for c in pt.color.tolist()] for pt in rec.points3D.values()]
    resolved_level_mode = level_mode if level_mode is not None else ("ransac_floor" if auto_level else "none")
    frames_out, pts, leveling_meta = level_blender_scene(frames_out, pts, mode=resolved_level_mode)
    init_ply = brush_dataset_dir / "init.ply"
    _write_ascii_ply(init_ply, pts, cols)

    parallax_meta = compute_parallax_health(
        [[f["transform_matrix"][0][3], f["transform_matrix"][1][3], f["transform_matrix"][2][3]] for f in frames_out],
        pts,
    )

    f0 = frames_out[0]
    tj_path = brush_dataset_dir / "transforms.json"
    tj_path.write_text(
        json.dumps(
            {
                "camera_model": "OPENCV",
                "w": f0["w"],
                "h": f0["h"],
                "fl_x": f0["fl_x"],
                "fl_y": f0["fl_y"],
                "cx": f0["cx"],
                "cy": f0["cy"],
                "k1": 0.0,
                "k2": 0.0,
                "p1": 0.0,
                "p2": 0.0,
                "ply_file_path": "init.ply",
                "world_up_axis": "Z",
                "coordinate_convention": "blender_z_up_opengl_camera",
                "leveling": leveling_meta,
                "parallax_health": parallax_meta,
                "frames": frames_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    reg_names = {Path(f["file_path"]).name for f in frames_out}
    unreg_runs: List[List[str]] = []
    cur_run: List[str] = []
    for p in input_images:
        if p.name not in reg_names:
            cur_run.append(p.name)
        elif cur_run:
            unreg_runs.append(cur_run)
            cur_run = []
    if cur_run:
        unreg_runs.append(cur_run)
    unreg_segments = [
        {"start": r[0], "end": r[-1], "count": len(r)}
        for r in unreg_runs
        if len(r) >= 3
    ]
    reg_ratio = round(len(frames_out) / max(len(input_images), 1), 4)
    if reg_ratio < 0.70 or len(reconstructions) > 1:
        print(
            f"[WARNING] SfM fragmentation/truncation detected: registered {len(frames_out)}/{len(input_images)} "
            f"({reg_ratio*100:.1f}%), submodels={len(reconstructions)}, dropped_segments={unreg_segments}. "
            "Consider higher capture FPS (5-6 fps) or VGGT dense pose prior for blank-wall corridors.",
            file=sys.stderr,
        )

    return {
        "num_input_frames": len(input_images),
        "num_registered_frames": len(frames_out),
        "registered_ratio": reg_ratio,
        "num_submodels": len(reconstructions),
        "unregistered_segments": unreg_segments,
        "num_sparse_points": len(pts),
        "brush_dataset_dir": str(brush_dataset_dir),
        "transforms_json": str(tj_path),
        "init_ply": str(init_ply),
        "images_dir": str(out_images),
        "leveling": leveling_meta,
        "parallax_health": parallax_meta,
    }


def find_brush_bin(override: Optional[Path] = None) -> Path:
    for cand in [override, os.environ.get("BRUSH_BIN")]:
        if cand and Path(cand).is_file():
            return Path(cand).resolve()
    for name in ("brush", "brush-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    raise FileNotFoundError("Brush binary not found. Set BRUSH_BIN or add `brush`/`brush-cli` to PATH.")


def run_brush(
    dataset_dir: Path,
    export_dir: Path,
    total_train_iters: int,
    max_resolution: int,
    sh_degree: int,
    brush_bin: Optional[Path],
    log_path: Path,
    render_mode: str = "default",
) -> Path:
    ds = dataset_dir.resolve()
    exp = export_dir.resolve()
    if exp == ds or ds in exp.parents:
        raise ValueError(f"Export dir ({exp}) must be strictly outside brush_dataset ({ds}).")
    if (ds / "sparse").exists():
        raise ValueError(f"brush_dataset ({ds}) must not contain sparse/.")

    b_bin = find_brush_bin(brush_bin)
    exp.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(b_bin),
        str(ds),
        "--total-train-iters", str(total_train_iters),
        "--max-resolution", str(max_resolution),
        "--sh-degree", str(sh_degree),
        "--export-path", str(exp),
        "--export-name", "splat.ply",
    ]
    if render_mode and render_mode != "default":
        cmd.extend(["--render-mode", str(render_mode)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"$ {' '.join(cmd)}\n\n{proc.stdout}\n\n{proc.stderr}\n", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Brush training failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
    out_ply = exp / "splat.ply"
    if not out_ply.is_file() or out_ply.stat().st_size == 0:
        raise RuntimeError(f"Brush exited 0 but {out_ply} is missing or empty.")
    return out_ply


def write_scene_config(scene_root: Path, scene_name: str, sfm: dict[str, Any], splat_ply: Path) -> Path:
    for sub in ("parts", "textures", "scene", "renders"):
        (scene_root / sub).mkdir(parents=True, exist_ok=True)
    cfg = {
        "scene_name": scene_name,
        "paths": {
            "splat_ply": str(splat_ply.resolve()),
            "sparse_points_ply": sfm["init_ply"],
            "transforms_json": sfm["transforms_json"],
            "images_dir": sfm["images_dir"],
            "parts_dir": str((scene_root / "parts").resolve()),
            "textures_dir": str((scene_root / "textures").resolve()),
            "output_blend": str((scene_root / "scene" / f"{scene_name}.blend").resolve()),
            "renders_dir": str((scene_root / "renders").resolve()),
        },
        "coordinate_system": {
            "ply_up_axis": "Z",
            "unit_scale_m": None,
            "room_yaw_deg": 0.0,
            "support_datums_z": {"floor": 0.0, "ceiling": 2.6},
            "zone_frames": {
                "room": {"origin": [0.0, 0.0, 0.0], "yaw_deg": 0.0, "roll_deg": 0.0, "pitch_deg": 0.0}
            },
        },
        "parallax_health": sfm.get("parallax_health", {}),
        "render": {
            "engine": "CYCLES",
            "device": "AUTO",
            "samples_preview": 16,
            "samples_hero": 64,
            "resolution": [1080, 1080],
            "bounces": {"max": 6, "diffuse": 4, "glossy": 3, "transmission": 6, "transparent_max": 8},
            "color_management": {"view_transform": "AgX", "look": "AgX - Medium High Contrast", "exposure": 0.0},
        },
    }
    cfg_path = scene_root / "scene_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Self-contained Video/Frames -> pycolmap (Z-up PINHOLE) -> Brush 3DGS -> scene_config.json."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--frames-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-name", type=str, default=None)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--matcher", default="auto", choices=["auto", "exhaustive", "sequential"])
    parser.add_argument("--camera-model", default="SIMPLE_RADIAL")
    parser.add_argument("--min-registered-ratio", type=float, default=0.5)
    parser.add_argument("--total-train-iters", type=int, default=30000)
    parser.add_argument("--max-resolution", type=int, default=1600)
    parser.add_argument("--sh-degree", type=int, default=3, choices=[0, 1, 2, 3])
    parser.add_argument(
        "--render-mode",
        default="mip",
        choices=["default", "mip"],
        help="Brush 3DGS render/filter mode (default: mip for alias-free Mip-Splatting)",
    )
    parser.add_argument(
        "--level-mode",
        default="ransac_floor",
        choices=["ransac_floor", "camera_up", "none"],
        help="SE(3) gravity leveling mode (default: ransac_floor)",
    )
    parser.add_argument("--no-auto-level", action="store_true", help="Alias for --level-mode none")
    parser.add_argument("--strict-parallax", action="store_true", help="Abort before Brush training if parallax_health is degenerate_low_parallax")
    parser.add_argument("--skip-brush", action="store_true")
    parser.add_argument("--brush-bin", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    # Honor SPLAT_SFM_PYTHON automatically if set and different from current interpreter
    env_py = os.environ.get("SPLAT_SFM_PYTHON")
    if env_py and os.environ.get("_SPLAT_REEXECED") != "1":
        target_py = os.path.abspath(os.path.expanduser(env_py))
        if os.path.isfile(target_py) and os.path.abspath(sys.executable) != target_py:
            child_env = dict(os.environ)
            child_env["_SPLAT_REEXECED"] = "1"
            reexec_argv = argv if argv is not None else sys.argv[1:]
            proc = subprocess.run([target_py, os.path.abspath(__file__), *reexec_argv], env=child_env)
            return proc.returncode

    scene_root = args.output_dir.expanduser().resolve()
    scene_root.mkdir(parents=True, exist_ok=True)
    scene_name = args.scene_name or (args.video.stem if args.video else args.frames_dir.name)

    images_src = (
        (scene_root / "raw_frames")
        if args.video is not None
        else args.frames_dir.expanduser().resolve()
    )
    if args.video is not None:
        extract_frames(args.video, images_src, args.fps, args.max_frames)

    eff_level_mode = "none" if args.no_auto_level else args.level_mode
    sfm = run_pycolmap_sfm(
        images_dir=images_src,
        colmap_work_dir=scene_root / "colmap_raw",
        brush_dataset_dir=scene_root / "brush_dataset",
        matcher=args.matcher,
        camera_model=args.camera_model,
        min_registered_ratio=args.min_registered_ratio,
        level_mode=eff_level_mode,
    )

    ph = sfm.get("parallax_health", {})
    if ph.get("status") == "degenerate_low_parallax":
        print(
            f"[WARNING] Degenerate low-parallax capture detected "
            f"(B/D={ph.get('baseline_to_depth_ratio')}, p90_tri={ph.get('p90_triangulation_angle_deg')} deg): "
            f"{ph.get('recommendation')}",
            file=sys.stderr,
        )
        if args.strict_parallax:
            return 2

    splat_ply = scene_root / "data" / "splat.ply"
    trained_ply: Optional[Path] = None
    if not args.skip_brush:
        trained_ply = run_brush(
            dataset_dir=Path(sfm["brush_dataset_dir"]),
            export_dir=scene_root / "data",
            total_train_iters=args.total_train_iters,
            max_resolution=args.max_resolution,
            sh_degree=args.sh_degree,
            brush_bin=args.brush_bin,
            log_path=scene_root / "logs" / "brush_train.log",
            render_mode=args.render_mode,
        )

    cfg_path = write_scene_config(scene_root, scene_name, sfm, trained_ply or splat_ply)
    payload = {
        "scene_name": scene_name,
        "scene_root": str(scene_root),
        "sfm": sfm,
        "splat_ply": str(trained_ply) if trained_ply else None,
        "scene_config_json": str(cfg_path),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"[OK] Scene '{scene_name}' ready under {scene_root}")
        print(f"     SfM: {sfm['num_registered_frames']}/{sfm['num_input_frames']} frames, {sfm['num_sparse_points']} sparse pts (Z-up)")
        if trained_ply:
            print(f"     3DGS PLY: {trained_ply}")
        print(f"     Config: {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
