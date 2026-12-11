#!/usr/bin/env python3
"""Full-Timeline Side-by-Side Visual Audit (`timeline_audit.py`).

Uniformly samples `N` registered keyframes across the ENTIRE trajectory of `transforms.json`
(ALWAYS including the first frame, last frame, and gap-boundary frames!), renders fast
low-sample Blender views using exact registered camera intrinsics & poses, and stitches a
single `Real Capture | Blender Model` multi-row contact sheet (`timeline_audit.jpg`) so
agents never miss hallway ends, entryways, doorways, sinks, outlets, or corner turns.

Usage:
  blender -b <scene.blend> -P timeline_audit.py -- \
    --transforms <brush_dataset/transforms.json> \
    --out <renders/timeline_audit.jpg> \
    --num-frames 8 --panel-width 480 --samples 10
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import List


def _frame_num(file_path: str) -> int:
    m = re.search(r"(\d+)(?=\.[^.]+$)", file_path)
    return int(m.group(1)) if m else 0


def select_timeline_indices(frames: List[dict], num_frames: int = 8) -> List[int]:
    """Pick evenly spaced indices strictly including index 0, index N-1, and SfM gap boundaries."""
    n = len(frames)
    if n == 0:
        return []
    if n <= num_frames:
        return list(range(n))

    picked = {0, n - 1}
    # Include both sides of any large frame-number jump (SfM gap boundary)
    nums = [_frame_num(f["file_path"]) for f in frames]
    for i in range(n - 1):
        if nums[i + 1] - nums[i] > 3:
            picked.add(i)
            picked.add(i + 1)

    # Fill evenly to reach at least num_frames
    step = (n - 1) / max(num_frames - 1, 1)
    for k in range(num_frames):
        picked.add(int(round(k * step)))

    indices = sorted(picked)
    # Trim excess evenly while preserving 0 and n-1
    if len(indices) > max(num_frames + 2, 10):
        keep = [indices[0]]
        interior = indices[1:-1]
        target_in = max(num_frames - 2, 2)
        s = (len(interior) - 1) / max(target_in - 1, 1)
        for k in range(target_in):
            keep.append(interior[int(round(k * s))])
        keep.append(indices[-1])
        indices = sorted(set(keep))
    return indices


def _parse_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return sys.argv[1:]


def main(argv: list[str] | None = None) -> int:
    import bpy
    from mathutils import Matrix

    parser = argparse.ArgumentParser(description="Render full-timeline Real|Blender audit contact sheet.")
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=8)
    parser.add_argument("--panel-width", type=int, default=420)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--cols", type=int, default=2, help="Number of Real|Blender pairs per row")
    args = parser.parse_args(argv if argv is not None else _parse_argv())

    tf_path = args.transforms.expanduser().resolve()
    doc = json.loads(tf_path.read_text(encoding="utf-8"))
    frames = sorted(doc["frames"], key=lambda f: f["file_path"])
    indices = select_timeline_indices(frames, num_frames=max(2, args.num_frames))
    if not indices:
        raise RuntimeError(f"No frames in {tf_path}")

    w = int(frames[0].get("w", doc.get("w", 1280)))
    h = int(frames[0].get("h", doc.get("h", 720)))
    fl_x = float(frames[0].get("fl_x", doc.get("fl_x", w * 0.85)))
    fl_y = float(frames[0].get("fl_y", doc.get("fl_y", fl_x)))
    cx = float(frames[0].get("cx", doc.get("cx", w * 0.5)))
    cy = float(frames[0].get("cy", doc.get("cy", h * 0.5)))

    pw = int(args.panel_width)
    ph = max(64, int(round(pw * h / max(w, 1))))

    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("TimelineAuditCam")
    cam = bpy.data.objects.new("TimelineAuditCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    sensor_w = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = sensor_w
    cam_data.lens = fl_x * sensor_w / float(w)
    cam_data.shift_x = (w * 0.5 - cx) / float(w)
    cam_data.shift_y = (cy - h * 0.5) / float(w)
    cam_data.clip_start = 0.02
    cam_data.clip_end = 200.0

    scene.render.resolution_x = pw
    scene.render.resolution_y = ph
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = fl_x / max(fl_y, 1e-6)
    scene.render.image_settings.file_format = "PNG"

    if scene.render.engine == "CYCLES":
        scene.cycles.samples = int(args.samples)
        scene.cycles.use_denoising = True
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("METAL", "OPTIX", "CUDA", "HIP"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    if any(d.type == backend for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = (d.type == backend)
                        scene.cycles.device = "GPU"
                        break
                except Exception:
                    continue
        except Exception:
            pass

    base_dir = tf_path.parent
    rendered_pairs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx in indices:
            fr = frames[idx]
            cam.matrix_world = Matrix(fr["transform_matrix"])
            out_png = tmp / f"audit_{idx:04d}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            rendered_pairs.append((idx, Path(fr["file_path"]).name, (base_dir / fr["file_path"]).resolve(), out_png))

        # Stitch contact sheet with pure Blender bpy.data.images (zero PIL dependency!)
        import numpy as np

        pair_w = pw * 2 + 4
        pair_h = ph
        pad = 12
        cols = max(1, int(args.cols))
        rows = math.ceil(len(rendered_pairs) / cols)
        W = cols * pair_w + (cols + 1) * pad
        H = rows * pair_h + (rows + 1) * pad
        canvas = np.full((H, W, 3), 18, dtype=np.uint8)

        def _load_rgb(path: Path) -> np.ndarray:
            im = bpy.data.images.load(str(path), check_existing=False)
            try:
                im.scale(pw, ph)
                buf = np.empty(pw * ph * 4, dtype=np.float32)
                im.pixels.foreach_get(buf)
                arr = buf.reshape(ph, pw, 4)[::-1, :, :3]
                return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            finally:
                bpy.data.images.remove(im)

        for k, (idx, fname, real_p, ren_p) in enumerate(rendered_pairs):
            r, c = divmod(k, cols)
            x0 = pad + c * (pair_w + pad)
            y0 = pad + r * (pair_h + pad)
            if real_p.is_file():
                canvas[y0 : y0 + ph, x0 : x0 + pw] = _load_rgb(real_p)
            canvas[y0 : y0 + ph, x0 + pw + 4 : x0 + pw * 2 + 4] = _load_rgb(ren_p)
            # Crisp cyan divider between real and render
            canvas[y0 : y0 + ph, x0 + pw : x0 + pw + 4] = (46, 150, 190)

        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img = bpy.data.images.new("TimelineAuditSheet", width=W, height=H, alpha=False)
        rgba = np.ones((H, W, 4), dtype=np.float32)
        rgba[:, :, :3] = canvas[::-1, :, :].astype(np.float32) / 255.0
        out_img.pixels.foreach_set(rgba.ravel())
        out_img.filepath_raw = str(out_path)
        out_img.file_format = "JPEG" if out_path.suffix.lower() in (".jpg", ".jpeg") else "PNG"
        out_img.save()
        bpy.data.images.remove(out_img)

    print(f"[TIMELINE_AUDIT] {len(rendered_pairs)} keyframes ({[i for i, _, _, _ in rendered_pairs]}) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
