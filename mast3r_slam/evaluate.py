import pathlib
from typing import Optional
import json
import cv2
import numpy as np
import time
from mast3r_slam.dataloader import Intrinsics
from mast3r_slam.frame import SharedKeyframes
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.config import config
from mast3r_slam.geometry import (
    constrain_points_to_ray,
    quat_to_rotmat_np,
    rotmat_to_quat_np,
)
from plyfile import PlyData, PlyElement

QUEST_TILT_ANGLE_RAD = -np.pi / 16.0


def _rotation_matrix_x(angle_rad: float) -> np.ndarray:
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    rot = np.eye(4, dtype=np.float32)
    rot[1, 1] = c
    rot[1, 2] = -s
    rot[2, 1] = s
    rot[2, 2] = c
    return rot


def _flip_y_matrix() -> np.ndarray:
    flip = np.eye(4, dtype=np.float32)
    flip[1, 1] = -1.0
    return flip


SLAM_TO_QUEST = _flip_y_matrix() @ _rotation_matrix_x(QUEST_TILT_ANGLE_RAD)


def slam_to_quest_points_np(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).copy()
    if pts.size == 0:
        return pts
    if QUEST_TILT_ANGLE_RAD is not None:
        c = np.cos(QUEST_TILT_ANGLE_RAD)
        s = np.sin(QUEST_TILT_ANGLE_RAD)
        y = pts[:, 1].copy()
        z = pts[:, 2].copy()
        pts[:, 1] = c * y - s * z
        pts[:, 2] = s * y + c * z

    pts[:, 1] *= -1.0
    return pts


def slam_pose_to_quest(pose_mat: np.ndarray) -> np.ndarray:
    return SLAM_TO_QUEST @ pose_mat

def unity_to_ros_points(points: np.ndarray) -> np.ndarray:
    """
    Convert points from Unity-style coords to ROS-style coords.

    Unity: X right, Y up, Z forward  (left-handed)
    ROS:   X forward, Y left, Z up   (right-handed)

    Mapping:
        x_ros =  z_unity
        y_ros = -x_unity
        z_ros =  y_unity
    """
    pts = points.astype(np.float32)
    x_u = pts[:, 0]
    y_u = pts[:, 1]
    z_u = pts[:, 2]

    x_r = z_u
    y_r = -x_u
    z_r = y_u

    return np.stack([x_r, y_r, z_r], axis=1)
def transform_points(T, points):
    """
    T: (4,4)
    points: (N,3)
    Returns transformed points (N,3)
    """
    pts = points.astype(np.float32)
    N = pts.shape[0]
    homog = np.ones((N, 4), dtype=np.float32)
    homog[:, :3] = pts
    out = (T @ homog.T).T
    return out[:, :3]


def prepare_savedir(args, dataset):
    save_dir = pathlib.Path("logs")
    if args.save_as != "default":
        save_dir = save_dir / args.save_as
    else:
        save_dir = save_dir / time.strftime("%Y%m%d-%H%M%S")
    save_dir.mkdir(exist_ok=True, parents=True)
    seq_name = "unknown_sequence"
    return save_dir, seq_name


def save_traj(
    logdir,
    logfile,
    timestamps,
    frames: SharedKeyframes,
    intrinsics: Optional[Intrinsics] = None,
    T_RM: Optional[np.ndarray] = None,
):
    # log
    logdir = pathlib.Path(logdir)
    logdir.mkdir(exist_ok=True, parents=True)
    logfile = logdir / logfile
    poses_json = {}
    with open(logfile, "w") as f:
        for i in range(len(frames)):
            keyframe = frames[i]
            t = timestamps[keyframe.frame_id]
            if intrinsics is None:
                T_WC = as_SE3(keyframe.T_WC)
            else:
                T_WC = intrinsics.refine_pose_with_calibration(keyframe)

            pose = T_WC.data.detach().cpu().numpy().reshape(-1)
            x, y, z, qx, qy, qz, qw = pose

            pose_mat = np.eye(4, dtype=np.float32)
            pose_mat[:3, :3] = quat_to_rotmat_np(qx, qy, qz, qw)
            pose_mat[:3, 3] = np.array([x, y, z], dtype=np.float32)

            pose_mat = slam_pose_to_quest(pose_mat)
            if T_RM is not None:
                pose_mat = T_RM @ pose_mat

            rot = pose_mat[:3, :3]
            x, y, z = pose_mat[:3, 3]
            qw_new, qx_new, qy_new, qz_new = rotmat_to_quat_np(rot)
            qx, qy, qz, qw = qx_new, qy_new, qz_new, qw_new

            f.write(f"{t} {x} {y} {z} {qx} {qy} {qz} {qw}\n")

            frame_id = f"{i:06d}"
            poses_json[frame_id] = {
                "timestamp": float(t),
                "transform": pose_mat.tolist(),
            }

    json_path = logdir / "poses.json"
    with open(json_path, "w") as jf:
        json.dump(poses_json, jf, indent=2)


def save_reconstruction(
    savedir,
    filename,
    keyframes,
    c_conf_threshold,
    T_RM=None,
    save_npz=False,
):
    savedir = pathlib.Path(savedir)
    savedir.mkdir(exist_ok=True, parents=True)
    pointclouds = []
    colors = []
    for i in range(len(keyframes)):
        keyframe = keyframes[i]
        if config["use_calib"]:
            X_canon = constrain_points_to_ray(
                keyframe.img_shape.flatten()[:2], keyframe.X_canon[None], keyframe.K
            )
            keyframe.X_canon = X_canon.squeeze(0)
        pW = keyframe.T_WC.act(keyframe.X_canon).cpu().numpy().reshape(-1, 3)
        color = (keyframe.uimg.cpu().numpy() * 255).astype(np.uint8).reshape(-1, 3)
        valid = (
            keyframe.get_average_conf().cpu().numpy().astype(np.float32).reshape(-1)
            > c_conf_threshold
        )
        pointclouds.append(pW[valid])
        colors.append(color[valid])
    pointclouds = np.concatenate(pointclouds, axis=0)
    colors = np.concatenate(colors, axis=0)
    pointclouds = slam_to_quest_points_np(pointclouds)

    save_ply(
        savedir / filename,
        pointclouds,
        colors,
        use_anchor=T_RM is not None,
        to_ros_coords=False,
        T_RM=T_RM,
    )

    if save_npz:
        stem = pathlib.Path(filename).with_suffix("")
        npz_path = savedir / f"{stem.name}.npz"
        np.savez(npz_path, points=pointclouds, colors=colors)

def save_keyframes(savedir, timestamps, keyframes: SharedKeyframes):
    savedir = pathlib.Path(savedir)
    savedir.mkdir(exist_ok=True, parents=True)
    for i in range(len(keyframes)):
        keyframe = keyframes[i]
        frame_id = f"{i:06d}"
        filename = savedir / f"{frame_id}.png"
        cv2.imwrite(
            str(filename),
            cv2.cvtColor(
                (keyframe.uimg.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
            ),
        )


def save_ply(
    filename,
    points,
    colors,
    use_anchor: bool = False,
    to_ros_coords: bool = False,
    T_RM: np.ndarray | None = None,
):
    """
    Save a PLY file from points and colors.

    Parameters
    ----------
    filename : str or Path
        Output PLY filename.
    points : (N, 3) array-like
        Points in MASt3R map frame M by default.
    colors : (N, 3) array-like
        RGB colors in [0, 255].
    use_anchor : bool
        If True, apply T_RM (M -> real/Quest/Unity) before saving.
    to_ros_coords : bool
        If True, convert from Unity-style coords to ROS-style coords
        before saving. If use_anchor=True, this happens *after* T_RM.
    T_RM : (4,4) or None
        Transform from MASt3R map frame M to real-world / Quest frame R.
        Only used if use_anchor=True.
    """
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)

    # 1) Optional: MASt3R map M --> real-world / Quest Unity frame R
    if use_anchor:
        if T_RM is None:
            print("[save_ply] WARNING: use_anchor=True but T_RM is None; skipping anchor transform.")
        else:
            points = transform_points(T_RM, points)


    

    # Combine XYZ and RGB into a structured array
    pcd = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    pcd["x"], pcd["y"], pcd["z"] = points.T
    pcd["red"], pcd["green"], pcd["blue"] = colors.T

    vertex_element = PlyElement.describe(pcd, "vertex")
    ply_data = PlyData([vertex_element], text=False)
    ply_data.write(filename)
    print(f"[PLY] Saved {len(points)} points to {filename}")
