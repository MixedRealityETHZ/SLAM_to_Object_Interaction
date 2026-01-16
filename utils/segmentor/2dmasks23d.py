#!/usr/bin/env python3
import json
import os
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import sys
import zmq
import matplotlib.pyplot as plt

# === 1. Load point cloud ===
repo_root = Path(__file__).resolve().parents[2]
dataset_path = (repo_root / "dataset_path.txt").read_text().strip()
pcd_loaded = o3d.io.read_point_cloud(str(Path(dataset_path) / "pointcloud.ply"))

points = np.asarray(pcd_loaded.points)
N = points.shape[0]
if N == 0:
    raise RuntimeError("Point cloud has no points.")

# Save original colors (or default gray if none present)
if len(pcd_loaded.colors) == N:
    original_colors = np.asarray(pcd_loaded.colors)
else:
    original_colors = np.ones((N, 3), dtype=np.float64) * 0.7  # neutral gray

mask_root = "run/mask_outputs/npy"

# all object subfolders in mask_root
object_folders = sorted(
    d for d in os.listdir(mask_root)
    if os.path.isdir(os.path.join(mask_root, d))
)

if not object_folders:
    raise RuntimeError(f"No object subfolders found under {mask_root}")

print("Found object mask folders:", object_folders)

# map each folder name (object id string) to an internal integer label
obj_name_to_label = {name: idx for idx, name in enumerate(object_folders)}
# inverse map: integer label -> object folder name
label_to_obj_name = {v: k for k, v in obj_name_to_label.items()}

object_ids = np.full(N, fill_value=-1, dtype=np.int32)

if len(sys.argv) != 2:
    print(f"Usage: {Path(__file__).name} <device>")
    sys.exit(1)

device = sys.argv[1]
# === 2. Load intrinsics ===
intrinsics_path = "segmentor/intrinsics.json"
with open(intrinsics_path, "r") as f:
    intr = json.load(f)

fx = intr["fx"]
fy = intr["fy"]
cx = intr["cx"]
cy = intr["cy"]
W = intr["width"]
H = intr["height"]
K = np.array([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

points = points.astype(np.float32)

# Precompute world coordinates once, transposed as (3, N)
X_w = points.T  # (3, N)

# === 3. Load poses ===
with open(str(Path(dataset_path) / "poses.json"), "r") as f:
    poses = json.load(f)
frame_keys = sorted(poses.keys())

for key in frame_keys:
    pose_entry = poses[key]
    T_wc = np.array(pose_entry["transform"], dtype=np.float32)

    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]

    # world→camera transform
    R_cw = R_wc.T
    t_cw = -R_cw @ t_wc

    # Transform all points once for this frame
    X_c = R_cw @ X_w + t_cw.reshape(3, 1)  # (3, N)

    X = X_c[0, :]
    Y = X_c[1, :]
    Z = X_c[2, :]

    valid_z = Z > 0
    if not np.any(valid_z):
        continue

    idx_valid = np.where(valid_z)[0]
    Xv = X[valid_z]
    Yv = Y[valid_z]
    Zv = Z[valid_z]

    # Project
    hom = np.vstack((Xv, Yv, Zv))          # (3, M)
    uvw = K @ hom                          # (3, M)
    u = np.round(uvw[0] / uvw[2]).astype(np.int32)
    v = np.round(uvw[1] / uvw[2]).astype(np.int32)

    # Points that land inside the image
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not np.any(inside):
        continue

    u_i = u[inside]
    v_i = v[inside]
    idx_points = idx_valid[inside]
    Z_i = Zv[inside]

    # -------- Vectorized Z-buffer once per frame --------
    pix = v_i * W + u_i  # shape (M,)

    # Sort primarily by pixel index, secondarily by depth
    order = np.lexsort((Z_i, pix))
    pix_sorted = pix[order]
    idx_sorted = idx_points[order]

    # Keep first occurrence per pixel (nearest depth)
    keep = np.empty_like(pix_sorted, dtype=bool)
    keep[0] = True
    keep[1:] = pix_sorted[1:] != pix_sorted[:-1]

    pix_front = pix_sorted[keep]      # unique pixels
    idx_front = idx_sorted[keep]      # point indices of frontmost points

    # Build 1D index map from pixel → point index
    idx_map_flat = -np.ones(H * W, dtype=np.int64)
    idx_map_flat[pix_front] = idx_front
    # -----------------------------------------------------

    # Now apply all object masks for this frame using the same idx_map
    for obj_name, obj_label in obj_name_to_label.items():
        mask_path = os.path.join(mask_root, obj_name, f"{key}.npy")
        if not os.path.exists(mask_path):
            # this object not annotated in this frame
            continue

        mask_img = np.load(mask_path)

        # Check size matches intrinsics
        H_mask, W_mask = mask_img.shape
        if (H_mask != H) or (W_mask != W):
            raise ValueError(f"Mask size {mask_img.shape} != intrinsics size ({H},{W})")

        mask_flat = mask_img.ravel()

        # Only label frontmost points where mask==1 for this object
        object_pixels = (mask_flat > 0.5) & (idx_map_flat >= 0)
        if not np.any(object_pixels):
            continue

        obj_point_indices = idx_map_flat[object_pixels]

        # Assign these points to this object's label
        object_ids[obj_point_indices] = obj_label

# === 4. 3D filtering: keep only points that belong to some object ===
obj_indices = np.where(object_ids >= 0)[0]
print(f"Initially marked {len(obj_indices)} object points.")

filtered_mask = object_ids >= 0
selected_indices = np.where(filtered_mask)[0]
print(f"Selected {len(selected_indices)} points after filtering.")

os.makedirs("run/outputs", exist_ok=True)
if selected_indices.size == 0:
    print("No objects detected.")
else:
    selected_points = points[selected_indices]
    selected_object_ids = object_ids[selected_indices]

    unique_ids = sorted(int(x) for x in np.unique(selected_object_ids) if x >= 0)
    print("Unique object labels in 3D cloud:", unique_ids)

    # === Build combined cloud (for ZMQ only) with one color per object ===
    color_map = plt.cm.get_cmap("tab10", len(unique_ids))

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(selected_points.astype(np.float64))

    colors = np.zeros((selected_points.shape[0], 3), dtype=np.float32)
    for idx, obj_label in enumerate(unique_ids):
        mask = selected_object_ids == obj_label
        colors[mask] = color_map(idx)[:3]   # one color per object
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    # === Save each object as its own PLY in ORIGINAL colors ===
    for obj_label in unique_ids:
        obj_mask = object_ids == obj_label
        obj_points = points[obj_mask]
        obj_colors = original_colors[obj_mask]

        if obj_points.shape[0] == 0:
            continue

        obj_cloud = o3d.geometry.PointCloud()
        obj_cloud.points = o3d.utility.Vector3dVector(obj_points.astype(np.float64))
        obj_cloud.colors = o3d.utility.Vector3dVector(obj_colors.astype(np.float64))

        obj_name = label_to_obj_name.get(obj_label, f"label_{obj_label}")
        # Fixed filename per object – will be overwritten on re-run
        obj_out_path = f"run/outputs/object_{obj_name}.ply"
        o3d.io.write_point_cloud(obj_out_path, obj_cloud)
        print(f"Saved object '{obj_name}' (label {obj_label}) to {obj_out_path}")

    # --- send combined filtered cloud over ZMQ (unchanged behavior) ---
    ctx = zmq.Context.instance()
    mask_socket = ctx.socket(zmq.PUB)
    mask_socket.bind("tcp://127.0.0.1:5556")

    points_np = np.asarray(cloud.points, dtype=np.float32)
    colors_np = (np.asarray(cloud.colors, dtype=np.float32) * 255).astype(np.uint8)
    N_sel = points_np.shape[0]

    header = np.array([N_sel], dtype=np.int32).tobytes()
    time.sleep(0.5)
    mask_socket.send(header + points_np.tobytes() + colors_np.tobytes())
