#!/usr/bin/env python3
"""
Interactive point labeling + projection with occlusion handling.

Usage:
    python label_points_and_project.py
        (by default it reads ../MASt3R-SLAM/dataset_path.txt to find pointcloud/poses)

What it does:
- Loads pointcloud.ply and poses.json from the latest MASt3R-SLAM log (or a given .ply).
- Loads intrinsics from intrinsics_288x512.json in the current directory.
- Opens a viewer to pick points for label=0, then for label=1.
- For each selected 3D point, projects it into all frames where it is:
    * in front of the camera
    * inside the image bounds
    * NOT occluded by another 3D surface at that pixel (via a per-frame depth map)
- Saves results to points.json:
    {
      "points": [
        {
          "index": <int>,
          "label": 0 or 1,
          "position": [x, y, z],
          "projections": [
            {"frame": "000001", "u": <float>, "v": <float>},
            ...
          ]
        },
        ...
      ]
    }
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d


# ---------- Default intrinsics for 288x512 (you can override with intrinsics_288x512.json) ----------
DEFAULT_INTRINSICS = {
    "fx": 230.7447,
    "fy": 233.2875,
    "cx": 145.7260,
    "cy": 257.8940,
    "width": 288,
    "height": 512,
}


def load_intrinsics(path: str | None) -> dict:
    if path is None:
        print("No intrinsics file provided, using built-in defaults for 288x512:")
        print(DEFAULT_INTRINSICS)
        return DEFAULT_INTRINSICS

    with open(path, "r") as f:
        data = json.load(f)

    required = ["fx", "fy", "cx", "cy", "width", "height"]
    for k in required:
        if k not in data:
            raise ValueError(f"Intrinsics file {path} missing key '{k}'")

    return data


def pick_points_with_label(pcd: o3d.geometry.PointCloud, label: int) -> list[dict]:
    """
    Open an Open3D interactive viewer and let the user pick points.

    Uses VisualizerWithEditing, which returns picked indices directly.
    Returns a list of dicts: [{"index": idx, "label": label}, ...]
    """
    print(f"\n=== Picking points for label {label} ===")
    print("Instructions:")
    print("  - A window will open with the point cloud.")
    print("  - Hold SHIFT and left-click to pick points.")
    print("  - Press 'Q' or ESC to close the window when you're done.")
    print("  - The selected point indices will be printed here.\n")

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name=f"Pick points for label {label}")
    vis.add_geometry(pcd)
    vis.run()             # blocks until you close the window
    vis.destroy_window()

    picked_indices = vis.get_picked_points()
    print(f"Picked {len(picked_indices)} points for label {label}: {picked_indices}")

    return [{"index": int(idx), "label": int(label)} for idx in picked_indices]


def load_poses(poses_path: str) -> dict:
    with open(poses_path, "r") as f:
        poses = json.load(f)

    # Convert transforms to numpy arrays for efficiency
    pose_dict = {}
    for frame_id, entry in poses.items():
        T = np.array(entry["transform"], dtype=np.float64)  # 4x4
        pose_dict[frame_id] = {
            "timestamp": entry.get("timestamp", None),
            "T_wc": T,
        }
    return pose_dict


def world_to_camera_transform(T_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Given T_wc (camera pose in world coordinates): X_w = R_wc * X_c + t_wc.
    The inverse T_cw converts world to camera:
      X_c = R_cw * X_w + t_cw, where
      R_cw = R_wc^T, t_cw = -R_cw * t_wc
    """
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]
    R_cw = R_wc.T
    t_cw = -R_cw @ t_wc
    return R_cw, t_cw


def project_point_to_frame(point_w: np.ndarray,
                           T_wc: np.ndarray,
                           K: np.ndarray,
                           width: int,
                           height: int) -> tuple[bool, float, float, float]:
    """
    Project a single 3D point in world coordinates into the camera defined by T_wc and K.

    Returns (visible, u, v, depth), where:
      - visible=False if behind camera or out of bounds.
      - depth is Z in camera coordinates.
    """
    R_cw, t_cw = world_to_camera_transform(T_wc)

    X_c = R_cw @ point_w + t_cw  # shape (3,)
    Z = X_c[2]
    if Z <= 0:
        return False, 0.0, 0.0, float(Z)

    X, Y = X_c[0], X_c[1]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = fx * X / Z + cx
    v = fy * Y / Z + cy

    if u < 0 or u >= width or v < 0 or v >= height:
        return False, float(u), float(v), float(Z)

    return True, float(u), float(v), float(Z)


def precompute_depth_maps(points: np.ndarray,
                          pose_dict: dict,
                          K: np.ndarray,
                          width: int,
                          height: int) -> dict:
    """
    For each frame, build a depth map (z-buffer) by projecting the entire point cloud.

    depth_maps[frame_id] is a (H, W) array with the minimum depth (Z in camera coords)
    at each pixel, or None if nothing projects into that frame.
    """
    X_w = points.T  # shape (3, N)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    depth_maps = {}

    print("Precomputing depth maps (z-buffers) for occlusion...")
    for frame_id, entry in pose_dict.items():
        T_wc = entry["T_wc"]
        R_cw, t_cw = world_to_camera_transform(T_wc)

        # Project all points into this camera
        X_c = R_cw @ X_w + t_cw.reshape(3, 1)  # (3, N)
        Z = X_c[2, :]
        valid = Z > 0
        if not np.any(valid):
            depth_maps[frame_id] = None
            continue

        Xv = X_c[0, valid]
        Yv = X_c[1, valid]
        Zv = Z[valid]

        u = np.round(fx * Xv / Zv + cx).astype(np.int32)
        v = np.round(fy * Yv / Zv + cy).astype(np.int32)

        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if not np.any(inside):
            depth_maps[frame_id] = None
            continue

        u_i = u[inside]
        v_i = v[inside]
        Z_i = Zv[inside].astype(np.float32)

        depth_map = np.full((height, width), np.inf, dtype=np.float32)
        # minimum depth per pixel (z-buffer)
        np.minimum.at(depth_map, (v_i, u_i), Z_i)

        depth_maps[frame_id] = depth_map

    print("Depth map precomputation finished.")
    return depth_maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ply",
        default="/home/darius/MASt3R-SLAM/dataset_path.txt",
        help="Path to pointcloud .ply file, or a dataset_path.txt file from MASt3R-SLAM"
    )
    parser.add_argument(
        "--device",
        required=True
    )
    args = parser.parse_args()

    # If user passes the MASt3R-SLAM dataset_path.txt, resolve it to pointcloud.ply
    if ".txt" in args.ply:
        args.ply = Path(Path(args.ply).read_text().strip()) / "pointcloud.ply"
        args.ply = str(Path(args.ply).resolve())

    # Derive poses.json path and output path
    args.poses = str(Path(args.ply).resolve().parent / "poses.json")
    args.output = str(Path("./") / "points.json")
    args.intrinsics = str(Path("./intrinsics.json"))

    # Load point cloud
    print(f"Loading point cloud from {args.ply}")
    pcd = o3d.io.read_point_cloud(args.ply)
    if len(pcd.points) == 0:
        raise RuntimeError("Point cloud has no points.")

    points = np.asarray(pcd.points)
    print(f"Point cloud has {points.shape[0]} points.")

    # Load intrinsics
    intr = load_intrinsics(args.intrinsics)
    fx, fy = intr["fx"], intr["fy"]
    cx, cy = intr["cx"], intr["cy"]
    width, height = intr["width"], intr["height"]
    K = np.array([[fx, 0.0, cx],
                  [0.0, fy, cy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    print(f"\nUsing intrinsics K:\n{K}")
    print(f"Image size: width={width}, height={height}")

    # Let user pick points for label 0 and label 1
    labeled_points = []
    labeled_points.extend(pick_points_with_label(pcd, label=0))
    labeled_points.extend(pick_points_with_label(pcd, label=1))

    if not labeled_points:
        print("No points were picked for either label. Nothing to do.")
        return

    # Load poses
    print(f"\nLoading poses from {args.poses}")
    pose_dict = load_poses(args.poses)
    frame_ids = sorted(pose_dict.keys())
    print(f"Found {len(frame_ids)} frames in poses.json")

    # Precompute depth maps for occlusion handling
    depth_maps = precompute_depth_maps(points, pose_dict, K, width, height)

    # For each labeled point, compute occlusion-aware projections
    output_data = {"points": []}
    z_tolerance = 0.01  # in same units as your point cloud (e.g., 1 cm)

    for entry in labeled_points:
        idx = entry["index"]
        label = entry["label"]

        if idx < 0 or idx >= points.shape[0]:
            print(f"Warning: picked index {idx} out of range, skipping.")
            continue

        point_w = points[idx]
        projections = []

        for frame_id in frame_ids:
            T_wc = pose_dict[frame_id]["T_wc"]
            visible, u, v, depth = project_point_to_frame(point_w, T_wc, K, width, height)
            if not visible:
                continue

            ui = int(round(u))
            vi = int(round(v))
            if ui < 0 or ui >= width or vi < 0 or vi >= height:
                continue

            depth_map = depth_maps.get(frame_id, None)
            if depth_map is None:
                continue

            # --- neighborhood-based occlusion check ---
            # radius in pixels for searching nearby occluders
            r_pix = 3       # 3 -> 7x7 window; make bigger to be more conservative
            z_front_margin = 0.02  # meters: how much closer a surface must be to occlude

            u0 = max(0, ui - r_pix)
            u1 = min(width - 1, ui + r_pix)
            v0 = max(0, vi - r_pix)
            v1 = min(height - 1, vi + r_pix)

            patch = depth_map[v0:v1+1, u0:u1+1]
            if patch.size == 0:
                continue

            dm_min = np.min(patch)
            if not np.isfinite(dm_min):
                # no valid depth nearby
                continue

            # If any nearby surface is significantly closer than our point,
            # treat our point as occluded or "too close to blocked".
            if depth > dm_min + z_front_margin:
                continue
            # --- end occlusion check ---

            projections.append({
                "frame": frame_id,
                "u": u,
                "v": v
            })

        output_data["points"].append({
            "index": int(idx),
            "label": int(label),
            "position": point_w.tolist(),
            "projections": projections
        })

    # Save output JSON
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved labeled projections to {args.output}")
    print("Each entry has: index, label, 3D position, and list of frames with (u, v) where it is NOT occluded.")


if __name__ == "__main__":
    main()
