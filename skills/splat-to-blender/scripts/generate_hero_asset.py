#!/usr/bin/env python3
"""P1 Organic Hero Image-to-3D Asset Generator (TripoSR on MPS / CUDA / CPU).

Crops an organic or sculpted prop (plant, bouquet, fruit basket, soft toy, ornament)
from the sharpest registered capture frame, removes background via `rembg`, runs
TripoSR locally (with automatic `skimage.measure.marching_cubes` shim when
`torchmcubes` is unavailable — e.g. Apple Silicon MPS), and exports a clean
vertex-colored `.glb` ready for `scene_helpers.import_glb_in_bbox(...)`.

Portable across machines (zero hardcoded repo paths):
  - Set `SPLAT_IMG23D_PYTHON` to auto-reexec in the isolated img23d venv.
  - Set `TRIPOSR_DIR` or pass `--triposr-dir` pointing to the TripoSR checkout.
  - Set `HF_HOME` or pass `--cache-dir` for HuggingFace model weights.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _install_torchmcubes_shim() -> str:
    """Ensure `torchmcubes.marching_cubes` is importable even on Apple Silicon MPS.

    Upstream TripoSR calls:
        v_pos, t_pos_idx = marching_cubes(-level.view(R, R, R), 0.0)
        v_pos = v_pos[..., [2, 1, 0]]
    Because `torchmcubes` returns vertices in `(z, y, x)` order whereas
    `skimage.measure.marching_cubes` returns `(x, y, z)`, this shim swaps the
    vertex axes to `(z, y, x)` and preserves outward triangle winding so TripoSR's
    subsequent `[2, 1, 0]` swap restores exact `(x, y, z)` alignment.
    """
    try:
        import torchmcubes  # noqa: F401
        return "torchmcubes"
    except ImportError:
        pass

    import torch
    from skimage.measure import marching_cubes as sk_mc

    def _marching_cubes_shim(volume: torch.Tensor, threshold: float = 0.0):
        vol_np = volume.detach().cpu().numpy().astype(np.float32, copy=False)
        vmin, vmax = float(vol_np.min()), float(vol_np.max())
        if not (vmin < threshold < vmax):
            # Fallback to midpoint if iso-level falls outside range
            threshold = 0.5 * (vmin + vmax)
        verts, faces, _normals, _vals = sk_mc(vol_np, level=float(threshold))
        # Swap (x,y,z) -> (z,y,x) so TripoSR's [2,1,0] restores (x,y,z)
        verts_zyx = np.ascontiguousarray(verts[:, [2, 1, 0]], dtype=np.float32)
        # Swap winding (0, 2, 1) to compensate for reflection of [2, 1, 0]
        faces_cw = np.ascontiguousarray(faces[:, [0, 2, 1]], dtype=np.int64)
        return torch.from_numpy(verts_zyx), torch.from_numpy(faces_cw)

    shim = types.ModuleType("torchmcubes")
    shim.marching_cubes = _marching_cubes_shim  # type: ignore[attr-defined]
    sys.modules["torchmcubes"] = shim
    return "skimage_shim"


def crop_roi(
    img,
    crop: Optional[Tuple[float, float, float, float]],
    pad_ratio: float = 0.06,
):
    """Crop PIL image using either normalized [0, 1] or pixel (x0, y0, x1, y1) box."""
    w, h = img.size
    if crop is None:
        return img
    x0, y0, x1, y1 = [float(v) for v in crop]
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.05:
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    px, py = bw * pad_ratio, bh * pad_ratio
    ix0 = max(0, int(round(x0 - px)))
    iy0 = max(0, int(round(y0 - py)))
    ix1 = min(w, int(round(x1 + px)))
    iy1 = min(h, int(round(y1 + py)))
    if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
        raise ValueError(f"Degenerate crop box {(ix0, iy0, ix1, iy1)} on {w}x{h} image")
    return img.crop((ix0, iy0, ix1, iy1))


def select_device(requested: str) -> str:
    import torch

    req = requested.lower().strip()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_triposr(
    image_path: Path,
    out_glb: Path,
    triposr_dir: Path,
    crop: Optional[Tuple[float, float, float, float]] = None,
    pad_ratio: float = 0.06,
    remove_bg: bool = True,
    rembg_model: str = "u2net",
    foreground_ratio: float = 0.85,
    mc_resolution: int = 256,
    chunk_size: int = 8192,
    device_req: str = "auto",
    model_id: str = "stabilityai/TripoSR",
    preview_png: Optional[Path] = None,
    rotate_zup: bool = True,
) -> dict:
    from PIL import Image
    import torch
    import trimesh

    if not triposr_dir.is_dir():
        raise FileNotFoundError(
            f"TripoSR checkout not found at {triposr_dir}. "
            "Clone https://github.com/VAST-AI-Research/TripoSR and set TRIPOSR_DIR or --triposr-dir."
        )
    if str(triposr_dir) not in sys.path:
        sys.path.insert(0, str(triposr_dir))

    mc_backend = _install_torchmcubes_shim()

    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground

    raw = Image.open(image_path).convert("RGB")
    cropped = crop_roi(raw, crop=crop, pad_ratio=pad_ratio)

    if remove_bg:
        import rembg

        session = rembg.new_session(rembg_model)
        fg = remove_background(cropped, session)
        fg = resize_foreground(fg, float(foreground_ratio))
        arr = np.array(fg).astype(np.float32) / 255.0
        alpha = arr[:, :, 3:4]
        rgb = arr[:, :, :3] * alpha + (1.0 - alpha) * 0.5
        proc_img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8))
    else:
        proc_img = cropped

    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        proc_img.save(preview_png)

    device = select_device(device_req)
    model = TSR.from_pretrained(
        model_id,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(int(chunk_size))
    model.to(device)

    with torch.no_grad():
        scene_codes = model([proc_img], device=device)
        meshes = model.extract_mesh(
            scene_codes,
            has_vertex_color=True,
            resolution=int(mc_resolution),
        )

    mesh = meshes[0]
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Expected trimesh.Trimesh from TripoSR, got {type(mesh)}")

    # TripoSR outputs a front-facing mesh in its canonical frame; align upright (+Z) for glTF -> Blender
    # Note: glTF spec is Y-up; Blender's glTF importer automatically converts Y-up -> Blender Z-up.
    # TripoSR's raw coordinates have Z-up (vertical height along Z) and X/Y horizontal,
    # so rotate -90 deg around X to store standard Y-up in glTF so Blender imports it upright (+Z)!
    if rotate_zup:
        rot_x_neg90 = trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0])
        mesh.apply_transform(rot_x_neg90)

    # Ensure vertex colors are RGBA uint8 so glTF stores COLOR_0 cleanly
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if vc.dtype != np.uint8:
            vc = np.clip(vc * 255.0 if vc.max() <= 1.01 else vc, 0, 255).astype(np.uint8)
        if vc.shape[-1] == 3:
            vc = np.concatenate([vc, np.full((len(vc), 1), 255, dtype=np.uint8)], axis=-1)
        mesh.visual.vertex_colors = vc

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_glb))

    bounds = mesh.bounds.tolist() if mesh.bounds is not None else [[0, 0, 0], [0, 0, 0]]
    return {
        "image": str(image_path.resolve()),
        "out_glb": str(out_glb.resolve()),
        "preview_png": str(preview_png.resolve()) if preview_png else None,
        "device": device,
        "mc_backend": mc_backend,
        "mc_resolution": int(mc_resolution),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds_gltf_yup": [[round(v, 4) for v in row] for row in bounds],
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="P1: Generate a local sculpted vertex-colored .glb hero prop from a cropped reference photo via TripoSR."
    )
    parser.add_argument("--image", type=Path, required=True, help="Source RGB frame path")
    parser.add_argument("--out", type=Path, required=True, help="Output .glb path")
    parser.add_argument(
        "--crop",
        type=float,
        nargs=4,
        default=None,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Optional ROI box in normalized [0..1] or pixel coordinates",
    )
    parser.add_argument("--pad-ratio", type=float, default=0.06)
    parser.add_argument("--no-remove-bg", action="store_true")
    parser.add_argument("--rembg-model", default="u2net", help="rembg segmentation model (default: u2net)")
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    parser.add_argument("--mc-resolution", type=int, default=224)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--model-id", default="stabilityai/TripoSR")
    parser.add_argument("--triposr-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--preview-png", type=Path, default=None)
    parser.add_argument("--no-rotate-zup", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    env_py = os.environ.get("SPLAT_IMG23D_PYTHON")
    if env_py and os.environ.get("_SPLAT_IMG23D_REEXECED") != "1":
        target_py = os.path.abspath(os.path.expanduser(env_py))
        if os.path.isfile(target_py) and os.path.abspath(sys.executable) != target_py:
            child_env = dict(os.environ)
            child_env["_SPLAT_IMG23D_REEXECED"] = "1"
            reexec_argv = argv if argv is not None else sys.argv[1:]
            proc = subprocess.run([target_py, os.path.abspath(__file__), *reexec_argv], env=child_env)
            return proc.returncode

    if args.cache_dir is not None:
        cdir = str(args.cache_dir.expanduser().resolve())
        os.environ["HF_HOME"] = cdir
        os.environ["U2NET_HOME"] = cdir

    tdir = args.triposr_dir or (Path(os.environ["TRIPOSR_DIR"]) if os.environ.get("TRIPOSR_DIR") else None)
    if tdir is None:
        print("[ERROR] Provide --triposr-dir or set TRIPOSR_DIR env var.", file=sys.stderr)
        return 2

    res = run_triposr(
        image_path=args.image.expanduser().resolve(),
        out_glb=args.out.expanduser().resolve(),
        triposr_dir=tdir.expanduser().resolve(),
        crop=tuple(args.crop) if args.crop is not None else None,
        pad_ratio=args.pad_ratio,
        remove_bg=not args.no_remove_bg,
        rembg_model=args.rembg_model,
        foreground_ratio=args.foreground_ratio,
        mc_resolution=args.mc_resolution,
        chunk_size=args.chunk_size,
        device_req=args.device,
        model_id=args.model_id,
        preview_png=args.preview_png.expanduser().resolve() if args.preview_png else None,
        rotate_zup=not args.no_rotate_zup,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[P1-GLB] {res['out_glb']} | verts={res['vertices']} faces={res['faces']} "
            f"device={res['device']} mc={res['mc_backend']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
