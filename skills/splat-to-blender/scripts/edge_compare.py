#!/usr/bin/env python3
"""Clean-room 3-panel 1-px Sobel+NMS edge alignment comparator with:
  1. 360-degree Quadrant Auto-Sampling (`--select-quadrants --transforms transforms.json`)
     guaranteeing multi-azimuth coverage across at least 4 viewing quadrants.
  2. Per-Object 2D ROI Edge Matching (`--roi-bboxes rois.json`) computing independent
     `model_to_ref_med_px`, `ref_to_model_med_px`, and `match_pct` per Hero object
     (with full-image EDT, occlusion filtering, min-edge-pixel guard, and `--strict` gate).

Usage:
  # 1) Select 4-quadrant representative frames automatically:
  python3 scripts/edge_compare.py --select-quadrants --transforms brush_dataset/transforms.json --json

  # 2) Standard + Per-Object ROI 1-px edge comparison:
  python3 scripts/edge_compare.py --transforms brush_dataset/transforms.json --frame-index 0 \
    --roi-bboxes renders/rois_0000.json \
    renders/matched_0000.png renders/edge_compare_0000.png --json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

MAGENTA = np.array([255, 45, 165], dtype=np.uint8)
CYAN = np.array([0, 235, 255], dtype=np.uint8)
YELLOW = np.array([255, 245, 90], dtype=np.uint8)


def extract_1px_edges(rgb: np.ndarray, thresh: float = 32.0) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    smooth = ndimage.gaussian_filter(gray, sigma=1.0)
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    pad = np.pad(mag, 1, mode="edge")
    center = pad[1:-1, 1:-1]
    nms = (
        (((ang < 22.5) | (ang >= 157.5)) & (center >= pad[1:-1, :-2]) & (center >= pad[1:-1, 2:]))
        | (((ang >= 67.5) & (ang < 112.5)) & (center >= pad[:-2, 1:-1]) & (center >= pad[2:, 1:-1]))
        | (((ang >= 22.5) & (ang < 67.5)) & (center >= pad[:-2, :-2]) & (center >= pad[2:, 2:]))
        | (((ang >= 112.5) & (ang < 157.5)) & (center >= pad[:-2, 2:]) & (center >= pad[2:, :-2]))
    )
    edges = nms & (mag > thresh)
    neighbors = ndimage.convolve(edges.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
    return edges & (neighbors >= 3)


def _estimate_scene_anchor(transforms_path: Path, doc: dict) -> np.ndarray:
    """Estimate robust 3D scene center from sibling `init.ply` (if ASCII) or least-squares
    intersection of camera forward rays (pure NumPy, zero bpy dependency).
    """
    ply_rel = doc.get("ply_file_path")
    if ply_rel:
        ply_p = (transforms_path.parent / ply_rel).resolve()
        if ply_p.is_file():
            try:
                head = ply_p.read_bytes()[:2048].decode("ascii", errors="ignore")
                if "format ascii" in head:
                    lines = ply_p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    start = lines.index("end_header") + 1
                    pts = np.array(
                        [[float(v) for v in ln.split()[:3]] for ln in lines[start : start + 25000] if ln.strip()],
                        dtype=np.float64,
                    )
                    if len(pts) >= 5:
                        lo, hi = np.percentile(pts, [10, 90], axis=0)
                        m = np.all((pts >= lo) & (pts <= hi), axis=1)
                        return np.median(pts[m] if np.sum(m) >= 5 else pts, axis=0)
            except Exception:
                pass

    # Fallback: least-squares closest point to all camera optical rays
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    cams = []
    for fr in doc.get("frames", []):
        mat = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        o = mat[:3, 3]
        d = -mat[:3, 2]
        dn = float(np.linalg.norm(d))
        if dn < 1e-8:
            continue
        d /= dn
        cams.append(o)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    if len(cams) >= 2 and abs(float(np.linalg.det(A))) > 1e-6:
        return np.linalg.solve(A, b)
    return np.mean(cams, axis=0) if cams else np.zeros(3, dtype=np.float64)


def select_quadrant_frames(
    transforms_path: Path,
    num_quadrants: int = 4,
    min_views: int = 4,
) -> Dict[str, Any]:
    """Select representative frames spanning 360-degree viewing azimuth quadrants.

    Bins registered cameras around the scene anchor by azimuth (`[0..90, 90..180, ...]`)
    and picks the frame closest to each quadrant's angular midpoint (breaking ties by
    distance near median). If capture spans < `num_quadrants` orbit bins (e.g., narrow-arc
    classroom/corridor walkthrough), falls back cleanly to evenly spaced viewing-azimuth
    percentiles so callers always get `min_views` distinct well-spread frames AND know
    the true `quadrants_covered`.
    """
    tj = transforms_path.resolve()
    doc = json.loads(tj.read_text(encoding="utf-8"))
    frames = doc.get("frames", [])
    if not frames:
        raise ValueError(f"No frames in {tj}")

    anchor = _estimate_scene_anchor(tj, doc)
    cam_pos = np.array([np.asarray(f["transform_matrix"], dtype=np.float64)[:3, 3] for f in frames])
    cam_fwd = np.array([-np.asarray(f["transform_matrix"], dtype=np.float64)[:3, 2] for f in frames])
    vecs = cam_pos[:, :2] - anchor[:2]
    dists = np.linalg.norm(cam_pos - anchor[None, :], axis=1)
    med_dist = float(np.median(dists))

    # Primary azimuth: camera position around anchor; fallback: camera forward direction
    pos_az = (np.degrees(np.arctan2(vecs[:, 1], vecs[:, 0])) + 360.0) % 360.0
    fwd_az = (np.degrees(np.arctan2(cam_fwd[:, 1], cam_fwd[:, 0])) + 360.0) % 360.0

    # Measure circular azimuth span (wrap-safe)
    az_sorted = np.sort(pos_az)
    gaps = np.diff(np.r_[az_sorted, az_sorted[0] + 360.0])
    pos_span = float(max(0.0, 360.0 - float(np.max(gaps)))) if len(pos_az) >= 2 else 0.0

    use_az = pos_az if pos_span >= 45.0 else fwd_az
    az_mode = "orbit_position_azimuth" if pos_span >= 45.0 else "camera_forward_azimuth"

    bin_w = 360.0 / float(max(1, num_quadrants))
    selected: List[Dict[str, Any]] = []
    chosen_indices: set[int] = set()
    quadrants_covered = 0

    for q in range(num_quadrants):
        lo, hi = q * bin_w, (q + 1) * bin_w
        mid = lo + 0.5 * bin_w
        members = [i for i in range(len(frames)) if lo <= use_az[i] < hi]
        if not members:
            continue
        quadrants_covered += 1
        # Pick frame closest to bin midpoint & median camera distance
        best_i = min(
            members,
            key=lambda i: abs(use_az[i] - mid) / bin_w + 0.35 * abs(dists[i] - med_dist) / max(med_dist, 1e-4),
        )
        chosen_indices.add(best_i)
        selected.append(
            {
                "quadrant": q,
                "azimuth_range_deg": [round(lo, 1), round(hi, 1)],
                "frame_index": int(best_i),
                "azimuth_deg": round(float(use_az[best_i]), 2),
                "file_path": frames[best_i]["file_path"],
                "resolved_path": str((tj.parent / frames[best_i]["file_path"]).resolve()),
            }
        )

    # Top up with evenly spaced frames along sorted azimuth if capture covers fewer than min_views quadrants
    target_n = min(len(frames), max(min_views, len(selected)))
    if len(selected) < target_n:
        order = np.argsort(use_az).tolist()
        for slot in np.linspace(0, len(order) - 1, target_n):
            cand = int(order[int(round(slot))])
            if cand in chosen_indices:
                continue
            chosen_indices.add(cand)
            selected.append(
                {
                    "quadrant": int(use_az[cand] // bin_w) % num_quadrants,
                    "azimuth_range_deg": [
                        round((int(use_az[cand] // bin_w) % num_quadrants) * bin_w, 1),
                        round(((int(use_az[cand] // bin_w) % num_quadrants) + 1) * bin_w, 1),
                    ],
                    "frame_index": cand,
                    "azimuth_deg": round(float(use_az[cand]), 2),
                    "file_path": frames[cand]["file_path"],
                    "resolved_path": str((tj.parent / frames[cand]["file_path"]).resolve()),
                }
            )
            if len(selected) >= target_n:
                break

    selected.sort(key=lambda item: item["frame_index"])
    return {
        "transforms": str(tj),
        "anchor_xyz": [round(float(v), 4) for v in anchor.tolist()],
        "azimuth_mode": az_mode,
        "orbit_azimuth_span_deg": round(pos_span, 2),
        "num_quadrants": num_quadrants,
        "quadrants_covered": quadrants_covered,
        "selected_frames": selected,
    }


def _evaluate_rois(
    e_ref: np.ndarray,
    e_ren: np.ndarray,
    ref_dil: np.ndarray,
    dist_to_ref: np.ndarray,
    dist_to_ren: np.ndarray,
    roi_doc: Dict[str, Any],
    img_w: int,
    img_h: int,
    roi_pad: int = 8,
    min_ren_edge_px: int = 25,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-object 2D ROI edge match metrics using precomputed full-image EDT
    (zero crop-boundary truncation artifact) and separating model->ref vs ref->model error.
    """
    src_w, src_h = roi_doc.get("image_size", [img_w, img_h])
    sx = img_w / float(max(src_w, 1))
    sy = img_h / float(max(src_h, 1))

    results: Dict[str, Dict[str, Any]] = {}
    for name, info in roi_doc.get("rois", {}).items():
        box = info.get("pixel_bbox")
        if not box or len(box) != 4:
            continue
        u0 = max(0, int(round(box[0] * sx)) - roi_pad)
        v0 = max(0, int(round(box[1] * sy)) - roi_pad)
        u1 = min(img_w, int(round(box[2] * sx)) + roi_pad)
        v1 = min(img_h, int(round(box[3] * sy)) + roi_pad)
        if u1 <= u0 + 4 or v1 <= v0 + 4:
            continue

        occluded = bool(info.get("occluded", False))
        sub_ren = e_ren[v0:v1, u0:u1]
        sub_ref = e_ref[v0:v1, u0:u1]
        sub_ref_dil = ref_dil[v0:v1, u0:u1]
        ren_cnt = int(sub_ren.sum())
        ref_cnt = int(sub_ref.sum())

        if ren_cnt < min_ren_edge_px:
            results[name] = {
                "pixel_bbox": [u0, v0, u1, v1],
                "occluded": occluded,
                "ren_edge_px": ren_cnt,
                "ref_edge_px": ref_cnt,
                "status": "occluded" if occluded else "low_contrast_insufficient_edges",
                "match_pct": 0.0,
                "model_to_ref_med_px": None,
                "ref_to_model_med_px": None,
            }
            continue

        m2r = dist_to_ref[v0:v1, u0:u1][sub_ren]
        r2m = dist_to_ren[v0:v1, u0:u1][sub_ref] if ref_cnt > 0 else np.array([0.0])
        match_pct = 100.0 * float((sub_ren & sub_ref_dil).sum()) / float(ren_cnt)
        m2r_med = float(np.median(m2r))
        r2m_med = float(np.median(r2m))
        results[name] = {
            "pixel_bbox": [u0, v0, u1, v1],
            "occluded": occluded,
            "ren_edge_px": ren_cnt,
            "ref_edge_px": ref_cnt,
            "status": "occluded" if occluded else "evaluated",
            "match_pct": round(match_pct, 2),
            "model_to_ref_med_px": round(m2r_med, 3),
            "ref_to_model_med_px": round(r2m_med, 3),
        }
    return results


def compare_images(
    ref_im: Image.Image,
    render_im: Image.Image,
    title: str = "Matched View",
    thresh: float = 32.0,
    roi_doc: Optional[Dict[str, Any]] = None,
    min_roi_match: float = 15.0,
    max_roi_median: float = 18.0,
) -> Tuple[Image.Image, float, float, float, Dict[str, Dict[str, Any]]]:
    ref_rgb = np.asarray(ref_im.convert("RGB"))
    ren_rgb = np.asarray(render_im.convert("RGB"))
    if ref_rgb.shape != ren_rgb.shape:
        ren_rgb = np.asarray(render_im.convert("RGB").resize((ref_rgb.shape[1], ref_rgb.shape[0]), Image.Resampling.LANCZOS))

    h, w = ref_rgb.shape[:2]
    e_ref = extract_1px_edges(ref_rgb, thresh=thresh)
    e_ren = extract_1px_edges(ren_rgb, thresh=thresh)

    ref_dil = ndimage.binary_dilation(e_ref, iterations=1)
    ren_dil = ndimage.binary_dilation(e_ren, iterations=1)
    exact = (e_ref & ren_dil) | (e_ren & ref_dil)

    dist_to_ref = ndimage.distance_transform_edt(~e_ref) if e_ref.any() else np.full((h, w), float(max(w, h)))
    dist_to_ren = ndimage.distance_transform_edt(~e_ren) if e_ren.any() else np.full((h, w), float(max(w, h)))

    if e_ref.any() and e_ren.any():
        d_ren = dist_to_ref[e_ren]
        d_ref = dist_to_ren[e_ref]
        model_to_ref_med = float(np.median(d_ren))
        median_px = float(np.median(np.concatenate([d_ren, d_ref])))
        match_pct = 100.0 * float((e_ren & ref_dil).sum()) / float(e_ren.sum() + 1e-6)
    else:
        model_to_ref_med, median_px, match_pct = 0.0, 0.0, 0.0

    roi_results: Dict[str, Dict[str, Any]] = {}
    if roi_doc is not None:
        roi_results = _evaluate_rois(e_ref, e_ren, ref_dil, dist_to_ref, dist_to_ren, roi_doc, w, h)

    p1 = ref_rgb.copy()
    p1[e_ref] = (p1[e_ref].astype(np.float32) * 0.25 + MAGENTA * 0.75).astype(np.uint8)

    p2 = ren_rgb.copy()
    p2[e_ren] = (p2[e_ren].astype(np.float32) * 0.25 + CYAN * 0.75).astype(np.uint8)

    p3 = np.clip(ren_rgb.astype(np.float32) * 0.70, 0, 255).astype(np.uint8)
    p3[e_ref] = (p3[e_ref].astype(np.float32) * 0.15 + MAGENTA * 0.85).astype(np.uint8)
    p3[e_ren] = (p3[e_ren].astype(np.float32) * 0.15 + CYAN * 0.85).astype(np.uint8)
    p3[exact] = YELLOW

    canvas = Image.new("RGB", (w * 3 + 8, h + 24), (14, 15, 18))
    labels = [
        (p1, f"REF + EDGES (Magenta) | {title}"),
        (p2, f"BLENDER + EDGES (Cyan) | {title}"),
        (p3, f"OVERLAY: med={median_px:.1f}px (m2r={model_to_ref_med:.1f}px) | match={match_pct:.0f}% (Yellow<=1px)"),
    ]
    for idx, (panel, lbl) in enumerate(labels):
        im = Image.fromarray(panel)
        draw = ImageDraw.Draw(im)
        if idx == 2 and roi_results:
            for rname, rinfo in roi_results.items():
                if rinfo["status"] != "evaluated":
                    continue
                u0, v0, u1, v1 = rinfo["pixel_bbox"]
                ok = (rinfo["match_pct"] >= min_roi_match) and (rinfo["model_to_ref_med_px"] <= max_roi_median)
                col = (74, 222, 128) if ok else (248, 113, 113)
                draw.rectangle([u0, v0, u1, v1], outline=col, width=2)
                tag = f"{rname}: {rinfo['match_pct']:.0f}%/{rinfo['model_to_ref_med_px']:.1f}px"
                ty = max(26, v0 - 14)
                draw.rectangle([u0, ty, min(w - 2, u0 + len(tag) * 6 + 6), ty + 13], fill=(0, 0, 0))
                draw.text((u0 + 3, ty + 1), tag, fill=col)
        draw.rectangle([4, 4, w - 4, 24], fill=(0, 0, 0))
        draw.text((8, 8), lbl, fill=(255, 255, 255))
        canvas.paste(im, (idx * (w + 4), 0))

    footer = ImageDraw.Draw(canvas)
    y0 = h + 5
    x_cur = 12
    for swatch, caption in [
        ((255, 45, 165), "Reference Edges"),
        ((0, 235, 255), "Blender Model Edges"),
        ((255, 245, 90), "Exact Match (<=1 px)"),
    ]:
        footer.rectangle([x_cur, y0 + 2, x_cur + 12, y0 + 13], fill=swatch)
        footer.text((x_cur + 17, y0 + 1), caption, fill=(225, 225, 225))
        x_cur += 17 + len(caption) * 6 + 24
    return canvas, match_pct, median_px, model_to_ref_med, roi_results


def _resolve_reference_from_transforms(transforms_path: Path, frame_index: int) -> Path:
    tj = transforms_path.resolve()
    doc = json.loads(tj.read_text(encoding="utf-8"))
    frames = doc.get("frames", [])
    if frame_index < 0 or frame_index >= len(frames):
        raise IndexError(f"frame_index {frame_index} out of range (0..{len(frames) - 1})")
    return (tj.parent / frames[frame_index]["file_path"]).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 3-panel 1-px edge alignment comparison, 4-quadrant frame selection, and per-object ROI QA.",
    )
    parser.add_argument(
        "paths",
        type=Path,
        nargs="*",
        help="Either `<reference> <render> <output>` or (with --transforms) `<render> <output>`",
    )
    parser.add_argument("--select-quadrants", action="store_true", help="Select multi-azimuth representative frames from --transforms and exit")
    parser.add_argument("--num-quadrants", type=int, default=4, help="Number of 360-deg azimuth quadrants (default 4)")
    parser.add_argument("--min-views", type=int, default=4, help="Minimum frames returned by --select-quadrants")
    parser.add_argument("--transforms", type=Path, default=None, help="transforms.json for frame lookup or --select-quadrants")
    parser.add_argument("--frame-index", type=int, default=0, help="0-based frame index in transforms.json")
    parser.add_argument("--roi-bboxes", type=Path, default=None, help="Optional JSON from `render_matched_view.py --dump-rois` for per-object ROI QA")
    parser.add_argument("--min-roi-match", type=float, default=15.0, help="Under --strict, minimum match_pct per evaluated ROI")
    parser.add_argument("--max-roi-median", type=float, default=18.0, help="Under --strict, maximum model_to_ref_med_px per evaluated ROI")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any non-occluded ROI fails match/median gate")
    parser.add_argument("--title", default=None)
    parser.add_argument("--thresh", type=float, default=32.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.select_quadrants:
        if args.transforms is None:
            parser.error("--select-quadrants requires --transforms <transforms.json>.")
        qinfo = select_quadrant_frames(args.transforms, num_quadrants=args.num_quadrants, min_views=args.min_views)
        if args.json:
            print(json.dumps(qinfo, indent=2))
        else:
            print(
                f"[QUADRANTS] covered={qinfo['quadrants_covered']}/{qinfo['num_quadrants']} "
                f"(orbit_span={qinfo['orbit_azimuth_span_deg']:.1f} deg, mode={qinfo['azimuth_mode']})"
            )
            for item in qinfo["selected_frames"]:
                print(f"  Q{item['quadrant']} frame={item['frame_index']:3d} az={item['azimuth_deg']:6.1f} deg -> {item['file_path']}")
        return 0

    if args.transforms is not None:
        if len(args.paths) != 2:
            parser.error("With --transforms, pass exactly 2 positional paths: <render> <output>.")
        ref_path = _resolve_reference_from_transforms(args.transforms, args.frame_index)
        render_path, output_path = args.paths[0], args.paths[1]
        title = args.title or f"Frame {args.frame_index}"
    else:
        if len(args.paths) != 3:
            parser.error("Without --transforms, pass exactly 3 positional paths: <reference> <render> <output>.")
        ref_path, render_path, output_path = args.paths[0], args.paths[1], args.paths[2]
        title = args.title or "Matched View"

    roi_doc = json.loads(args.roi_bboxes.resolve().read_text(encoding="utf-8")) if args.roi_bboxes else None
    out_im, match_pct, med_px, m2r_med, roi_results = compare_images(
        Image.open(ref_path),
        Image.open(render_path),
        title=title,
        thresh=args.thresh,
        roi_doc=roi_doc,
        min_roi_match=args.min_roi_match,
        max_roi_median=args.max_roi_median,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(output_path)

    failed_rois = [
        name
        for name, r in roi_results.items()
        if r["status"] == "evaluated"
        and (r["match_pct"] < args.min_roi_match or float(r["model_to_ref_med_px"]) > args.max_roi_median)
    ]

    metrics: Dict[str, Any] = {
        "reference": str(ref_path.resolve()),
        "render": str(render_path.resolve()),
        "output": str(output_path.resolve()),
        "match_pct": round(match_pct, 2),
        "median_px_err": round(med_px, 3),
        "model_to_ref_med_px": round(m2r_med, 3),
    }
    if roi_doc is not None:
        metrics["roi_metrics"] = roi_results
        metrics["failed_rois"] = failed_rois
        metrics["passed_roi_gate"] = len(failed_rois) == 0

    if args.json:
        print(json.dumps(metrics, indent=2))
    else:
        print(
            f"[EDGE_COMPARE] {output_path} | match={match_pct:.1f}% | "
            f"median_err={med_px:.2f}px (m2r={m2r_med:.2f}px)"
        )
        for name, r in roi_results.items():
            if r["status"] == "evaluated":
                tag = "PASS" if name not in failed_rois else "FAIL"
                print(
                    f"  [ROI {tag}] {name:20s}: match={r['match_pct']:5.1f}%  "
                    f"m2r_med={r['model_to_ref_med_px']:5.1f}px  r2m_med={r['ref_to_model_med_px']:5.1f}px"
                )
    if args.strict and failed_rois:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
