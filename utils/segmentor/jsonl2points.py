#!/usr/bin/env python3
"""
Convert hand_pose_logger JSONL entries into points.json for SAM2.

Usage:
    python jsonl2points.py \
        --hand-log ../hand_points.jsonl \
        --poses /path/to/logs/.../poses.json \
        --output points.json \
        --intrinsics intrinsics_288x512.json

Reads the MASt3R snapshot (poses + pointcloud) so we can project the recorded
points into every frame with proper occlusion handling, just like ply2points.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from ply2points import (
    load_intrinsics,
    load_poses,
    precompute_depth_maps,
    project_point_to_frame,
    DEFAULT_INTRINSICS,
)

MAST3R_PYTHON = "/mnt/Volume/conda/envs/mast3r/bin/python"


def load_hand_points(jsonl_path: Path):
    points = []
    with open(jsonl_path, "r") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            pts = data.get("point")
            label_raw = data.get("click_meaning", "0")
            try:
                label = int(label_raw)
            except (TypeError, ValueError):
                label = 0
            if pts is None:
                continue
            obj_id = data.get("object_id", str(idx))
            points.append(
                {"object_id": obj_id, "label": label, "position": np.array(pts)}
            )
    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hand-log", required=True)
    parser.add_argument("--poses", required=True)
    parser.add_argument("--intrinsics", default="segmentor/intrinsics.json")
    parser.add_argument("--output", default="run/points.json")
    parser.add_argument("--create-masks-script", default="segmentor/create_masks.py")
    parser.add_argument("--mask-to-3d-script", default="segmentor/2dmasks23d.py")
    args = parser.parse_args()

    hand_points = load_hand_points(Path(args.hand_log))
    if not hand_points:
        raise RuntimeError("No points found in hand log")

    intrinsics = load_intrinsics(args.intrinsics)
    width, height = intrinsics["width"], intrinsics["height"]
    K = np.array(
        [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    poses = load_poses(args.poses)
    depth_maps = precompute_depth_maps(
        np.stack([p["position"] for p in hand_points]),
        poses,
        K,
        width,
        height,
    )

    results = {"points": []}
    for entry in hand_points:
        projections = []
        for frame_id, pose_entry in poses.items():
            T = pose_entry["T_wc"]
            visible, u, v, depth = project_point_to_frame(
                entry["position"], T, K, width, height
            )
            if not visible:
                continue
            zbuf = depth_maps.get(frame_id)
            if zbuf is not None:
                if depth > zbuf[int(v), int(u)] + 0.05:
                    continue
            projections.append({"frame": frame_id, "u": u, "v": v})

        if projections:
            results["points"].append(
                {
                    "index": entry["object_id"],
                    "label": entry["label"],
                    "position": entry["position"].tolist(),
                    "projections": projections,
                }
            )

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote {len(results['points'])} points to {args.output}")

    create_mask_script = Path(args.create_masks_script)
    if create_mask_script.exists():
        cmd = [
            MAST3R_PYTHON,
            str(create_mask_script),
            "--points",
            args.output,
        ]
        try:
            subprocess.run(cmd, check=True)
            print("create_mask.py executed successfully in mast3r-slam.")
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] create_mask.py failed: {exc}")

    else:
        print(f"[WARNING] create_mask.py not found at {create_mask_script}, skipping.")
    masks3d_script = Path(args.mask_to_3d_script)
    if masks3d_script.exists():
        cmd = [
            MAST3R_PYTHON,
            str(masks3d_script),
            "quest",
        ]
        try:
            subprocess.run(cmd, check=True)
            print("2dmasks23d.py executed successfully in mast3r-slam.")
        except subprocess.CalledProcessError as exc:
            print(f"[ERROR] 2dmasks23d.py failed: {exc}")

    else:
        print(f"[WARNING] 2dmasks23d.py not found at {masks3d_script}, skipping.")

if __name__ == "__main__":
    main()
