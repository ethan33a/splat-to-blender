#!/usr/bin/env python3
"""Clean-room memory-mapped binary 3DGS PLY diagnostics and horizontal slab tomography slicer.

Supports:
  - `stats <splat.ply> [--up Z|Y] [--json]`
  - `slab <splat.ply> --z-min <A> --z-max <B> [--min-opacity 0.1] [--up Z|Y] [--out slab.png] [--json]`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

PLY_DTYPES = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "int": "<i4",
    "int32": "<i4",
}


def load_binary_ply_memmap(ply_path: Path) -> np.memmap:
    props = []
    vertex_count = 0
    in_vertex_section = False
    with open(ply_path, "rb") as fh:
        while True:
            raw = fh.readline()
            if not raw:
                raise ValueError(f"Malformed PLY (missing end_header): {ply_path}")
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("format ") and "binary_little_endian" not in line:
                raise ValueError(f"Only binary_little_endian PLY is supported for memmap, got: {line}")
            if line.startswith("element "):
                parts = line.split()
                in_vertex_section = len(parts) >= 3 and parts[1] == "vertex"
                if in_vertex_section:
                    vertex_count = int(parts[2])
            elif in_vertex_section and line.startswith("property "):
                parts = line.split()
                if len(parts) == 3 and parts[1] in PLY_DTYPES:
                    props.append((parts[2], PLY_DTYPES[parts[1]]))
            elif line == "end_header":
                offset = fh.tell()
                break
    if vertex_count <= 0 or not props:
        raise ValueError(f"No vertices or properties parsed from {ply_path}")
    return np.memmap(ply_path, dtype=np.dtype(props), mode="r", offset=offset, shape=(vertex_count,))


def extract_zup_coords(arr: np.memmap, up_axis: str = "Z") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = arr["x"].astype(np.float32)
    y = arr["y"].astype(np.float32)
    z = arr["z"].astype(np.float32)
    if up_axis.upper() == "Y":
        return x, -z, y
    return x, y, z


def _sigmoid(val: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(val, -30.0, 30.0)))


def cmd_stats(args: argparse.Namespace) -> int:
    arr = load_binary_ply_memmap(Path(args.ply))
    x, y, z = extract_zup_coords(arr, args.up)
    summary: Dict[str, Any] = {"ply": str(Path(args.ply).resolve()), "points": int(len(arr)), "up_axis": args.up, "bounds": {}}
    for axis, vals in (("x", x), ("y", y), ("z", z)):
        p1, p5, p50, p95, p99 = [float(v) for v in np.percentile(vals, [1, 5, 50, 95, 99])]
        summary["bounds"][axis] = {"p01": round(p1, 4), "p05": round(p5, 4), "p50": round(p50, 4), "p95": round(p95, 4), "p99": round(p99, 4)}

    names = arr.dtype.names or ()
    if {"scale_0", "scale_1", "scale_2"}.issubset(names):
        smax = np.maximum(
            np.maximum(np.exp(arr["scale_0"].astype(np.float32)), np.exp(arr["scale_1"].astype(np.float32))),
            np.exp(arr["scale_2"].astype(np.float32)),
        )
        summary["max_scale_percentiles"] = {
            f"p{p}": round(float(np.percentile(smax, p)), 5) for p in (50, 90, 95, 99)
        }
    if "opacity" in names:
        op = _sigmoid(arr["opacity"].astype(np.float32))
        summary["opacity_percentiles"] = {
            f"p{p}": round(float(np.percentile(op, p)), 4) for p in (10, 50, 90)
        }

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Points: {summary['points']:,} (up={args.up})")
        for axis in ("x", "y", "z"):
            b = summary["bounds"][axis]
            print(f"  {axis.upper()} (m): p01={b['p01']:+.3f}  p05={b['p05']:+.3f}  p50={b['p50']:+.3f}  p95={b['p95']:+.3f}  p99={b['p99']:+.3f}")
        if "max_scale_percentiles" in summary:
            print("  Max Gaussian scale:", summary["max_scale_percentiles"])
        if "opacity_percentiles" in summary:
            print("  Opacity:", summary["opacity_percentiles"])
    return 0


def cmd_slab(args: argparse.Namespace) -> int:
    arr = load_binary_ply_memmap(Path(args.ply))
    x, y, z = extract_zup_coords(arr, args.up)
    mask = (z >= args.z_min) & (z <= args.z_max)
    if "opacity" in (arr.dtype.names or ()) and args.min_opacity > 0:
        mask &= _sigmoid(arr["opacity"].astype(np.float32)) >= args.min_opacity

    xs, ys = x[mask], y[mask]
    out_info: Dict[str, Any] = {
        "z_range": [args.z_min, args.z_max],
        "points_in_slab": int(len(xs)),
        "out_png": str(Path(args.out).resolve()) if args.out else None,
    }
    if len(xs) > 0:
        out_info["x_percentiles"] = {f"p{p}": round(float(np.percentile(xs, p)), 4) for p in (5, 50, 95)}
        out_info["y_percentiles"] = {f"p{p}": round(float(np.percentile(ys, p)), 4) for p in (5, 50, 95)}

    if args.out and len(xs) > 0:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_x, plot_y = xs, ys
        if len(plot_x) > 150_000:
            rng = np.random.default_rng(0)
            sel = rng.choice(len(plot_x), size=150_000, replace=False)
            plot_x, plot_y = plot_x[sel], plot_y[sel]

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
        ax.scatter(plot_x, plot_y, s=0.6, alpha=0.45, color="#1d6fa5", linewidths=0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title(f"Horizontal Slab Z in [{args.z_min:.2f}, {args.z_max:.2f}] m ({len(xs):,} pts)")
        ax.grid(True, ls="--", lw=0.5, alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

    if args.json:
        print(json.dumps(out_info, indent=2))
    else:
        print(f"Slab Z=[{args.z_min:.3f}, {args.z_max:.3f}] m -> {len(xs):,} points")
        if len(xs) > 0:
            print(f"  X: {out_info['x_percentiles']}  Y: {out_info['y_percentiles']}")
            if args.out:
                print(f"  Saved plot -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Memory-mapped binary 3DGS PLY stats & Z-slab slicer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("stats", help="Inspect bounding percentiles, Gaussian scales, and opacity.")
    ps.add_argument("ply")
    ps.add_argument("--up", default="Z", choices=["Z", "Y"])
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_stats)

    pl = sub.add_parser("slab", help="Slice a horizontal Z-band and plot top-down XY footprint.")
    pl.add_argument("ply")
    pl.add_argument("--z-min", type=float, required=True)
    pl.add_argument("--z-max", type=float, required=True)
    pl.add_argument("--min-opacity", type=float, default=0.1)
    pl.add_argument("--up", default="Z", choices=["Z", "Y"])
    pl.add_argument("--out", default="slab.png")
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=cmd_slab)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
