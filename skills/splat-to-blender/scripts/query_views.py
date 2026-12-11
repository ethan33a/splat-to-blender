#!/usr/bin/env python3
"""Query the closest, front-facing original capture frames in `transforms.json`
for any 3D target point in unified Blender Z-up world coordinates.

Standalone zero-external-repo-dependency script bundled with `splat-to-blender`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def find_nearest_views(
    transforms_json_path: Path,
    target_xyz: Sequence[float],
    top_k: int = 5,
    min_view_cos: float = 0.25,
    max_distance: Optional[float] = None,
) -> List[Dict[str, Any]]:
    tj = Path(transforms_json_path).resolve()
    if not tj.is_file():
        raise FileNotFoundError(f"transforms.json not found: {tj}")

    data = json.loads(tj.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    if not frames:
        return []

    target = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    base_dir = tj.parent
    scored: List[tuple[float, Dict[str, Any]]] = []

    for idx, frame in enumerate(frames):
        mat = np.asarray(frame["transform_matrix"], dtype=np.float64).reshape(4, 4)
        cam_pos = mat[:3, 3]
        forward = -mat[:3, 2]
        fnorm = float(np.linalg.norm(forward))
        if fnorm < 1e-8:
            continue
        forward = forward / fnorm

        vec = target - cam_pos
        dist = float(np.linalg.norm(vec))
        if max_distance is not None and dist > max_distance:
            continue

        cos_val = 1.0 if dist < 1e-6 else float(np.clip(np.dot(forward, vec / dist), -1.0, 1.0))
        if cos_val < min_view_cos:
            continue

        angle_deg = math.degrees(math.acos(cos_val))
        score = dist / max(cos_val, 1e-3)
        rel_fp = str(frame["file_path"])
        resolved_fp = str((base_dir / rel_fp).resolve())

        scored.append(
            (
                score,
                {
                    "frame_index": idx,
                    "file_path": rel_fp,
                    "resolved_path": resolved_fp,
                    "distance_m": round(dist, 4),
                    "view_cos": round(cos_val, 4),
                    "angle_deg": round(angle_deg, 2),
                    "camera_pos": [round(float(v), 4) for v in cam_pos.tolist()],
                },
            )
        )

    scored.sort(key=lambda pair: pair[0])
    return [item for _, item in scored[:top_k]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Rank nearest front-facing sharp capture frames for a 3D target point (Blender Z-up)."
    )
    parser.add_argument("--transforms", type=Path, required=True, help="Path to Nerfstudio transforms.json")
    parser.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-view-cos", type=float, default=0.25)
    parser.add_argument("--max-distance", type=float, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    matches = find_nearest_views(
        transforms_json_path=args.transforms,
        target_xyz=args.target,
        top_k=args.top_k,
        min_view_cos=args.min_view_cos,
        max_distance=args.max_distance,
    )
    if args.json:
        print(json.dumps(matches, indent=2))
        return 0
    if not matches:
        print("No front-facing capture frames found for the requested target.")
        return 0
    for rank, m in enumerate(matches, 1):
        print(
            f"#{rank} frame={m['frame_index']} dist={m['distance_m']:.3f}m "
            f"angle={m['angle_deg']:.1f}deg cos={m['view_cos']:.3f} -> {m['resolved_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
