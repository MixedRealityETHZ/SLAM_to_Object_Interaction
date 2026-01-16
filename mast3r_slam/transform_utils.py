import numpy as np


def quat_to_rotmat(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    return R


def pose_json_to_matrix(pose_resp):
    """
    Convert JSON pose into a 4x4 transform matrix.

    We assume this is the pose of the Quest/camera in the real-world frame,
    i.e. T_R_C0 (real <- camera0).
    Since MASt3R's map frame M is equal to the first camera frame C0,
    we set T_RM = T_R_C0.
    """
    p = pose_resp["pose"]["position"]
    o = pose_resp["pose"]["orientation"]

    px, py, pz = float(p["x"]), float(p["y"]), float(p["z"])
    qx, qy, qz, qw = float(o["x"]), float(o["y"]), float(o["z"]), float(o["w"])

    R = quat_to_rotmat(qx, qy, qz, qw)
    t = np.array([px, py, pz], dtype=np.float32)

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = t

    return T  # T_R_C0


def slam_to_quest_points(points, angle_rad=-3.14159 / 16):
    """
    SLAM: X right, Y down, Z forward
    Quest: X right, Y up, Z forward

    angle_rad: optional rotation angle (radians) around the X axis applied
               to points BEFORE flipping the Y axis.
    """
    pts = points.astype(np.float32).copy()

    if angle_rad is not None:
        c = np.cos(angle_rad).astype(np.float32)
        s = np.sin(angle_rad).astype(np.float32)
        y = pts[:, 1].copy()
        z = pts[:, 2].copy()
        pts[:, 1] = c * y - s * z
        pts[:, 2] = s * y + c * z

    pts[:, 1] *= -1  # flip Y
    return pts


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
