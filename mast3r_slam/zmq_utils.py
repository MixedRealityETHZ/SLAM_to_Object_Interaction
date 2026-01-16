import json
import threading
import time

import numpy as np
import zmq

from mast3r_slam.config import config
from mast3r_slam.geometry import constrain_points_to_ray
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.transform_utils import slam_to_quest_points, transform_points


# Global ZMQ context
_zmq_ctx = zmq.Context.instance()
_zmq_pub = None
_pose_sock = None

# Global transform from MASt3R map frame M -> real-world / Quest frame R
T_RM = None  # will be 4x4 np.ndarray once initialized


def set_T_RM(value):
    global T_RM
    T_RM = value


def get_T_RM():
    return T_RM


def init_pointcloud_zmq_publisher(address="tcp://127.0.0.1:5555"):
    """
    Initialize a global ZMQ PUB socket that the ROS2 node subscribes to.
    Call this once at startup.
    """
    global _zmq_pub
    if _zmq_pub is None:
        _zmq_pub = _zmq_ctx.socket(zmq.PUB)
        _zmq_pub.bind(address)
        print(f"[ZMQ] Bound PUB socket to {address}")
    return _zmq_pub


def init_pose_client(address="tcp://127.0.0.1:6001"):
    """
    Initialize ZMQ REQ socket to the pose server (REP on 6001).
    """
    global _pose_sock
    if _pose_sock is None:
        _pose_sock = _zmq_ctx.socket(zmq.REQ)
        _pose_sock.connect(address)
        print(f"[ZMQ] Connected REQ to pose server at {address}")
    return _pose_sock


def _sim3_to_pose_payload(sim_obj):
    """
    Convert a lietorch Sim3/SE3 object into a JSON-serializable pose dict.
    """
    if sim_obj is None:
        return None

    try:
        se3 = as_SE3(sim_obj)
    except Exception:
        return None

    pose_arr = (
        se3.data.detach()
        .cpu()
        .numpy()
        .reshape(-1)
        .astype(float)
        .tolist()
    )
    if len(pose_arr) != 7:
        return None

    x, y, z, qx, qy, qz, qw = pose_arr
    return {
        "position": {"x": x, "y": y, "z": z},
        "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
    }


def _collect_keyframe_snapshot(keyframes, states):
    keyframe_entries = []
    for idx in range(len(keyframes)):
        keyframe = keyframes[idx]
        keyframe_entries.append(
            {
                "index": idx,
                "frame_id": int(keyframe.frame_id),
                "pose": _sim3_to_pose_payload(keyframe.T_WC),
            }
        )

    current_frame = None
    try:
        frame = states.get_frame()
        current_frame = {
            "frame_id": int(frame.frame_id),
            "pose": _sim3_to_pose_payload(frame.T_WC),
        }
    except Exception:
        current_frame = None

    return keyframe_entries, current_frame


def _keyframe_pose_server_loop(
    address,
    keyframes,
    states,
    save_callback=None,
    shutdown_callback=None,
    start_callback=None,
):
    socket = _zmq_ctx.socket(zmq.REP)
    socket.bind(address)
    print(f"[ZMQ] Keyframe pose server bound to {address}")

    while True:
        try:
            request_str = socket.recv_string()
        except zmq.ContextTerminated:
            break
        except zmq.ZMQError as exc:
            if exc.errno == zmq.ETERM:
                break
            print(f"[ZMQ] State server recv error: {exc}")
            continue

        payload = (request_str or "").strip()
        command = "snapshot"
        request_payload = None
        try:
            maybe_json = json.loads(payload) if payload else None
            if isinstance(maybe_json, dict):
                request_payload = maybe_json
                command = maybe_json.get("command", command)
            elif maybe_json is not None:
                command = str(maybe_json)
        except json.JSONDecodeError:
            if payload:
                command = payload

        if command.lower() in {"quit", "exit", "stop"}:
            socket.send_json({"status": "ok", "message": "State server stopping"})
            break

        cmd_lower = command.lower()
        if cmd_lower == "start":
            if start_callback is None:
                socket.send_json(
                    {
                        "status": "error",
                        "command": command,
                        "reason": "Start command not enabled for this run.",
                    }
                )
                continue

            try:
                started_now = start_callback() or False
                socket.send_json(
                    {
                        "status": "ok",
                        "command": command,
                        "message": (
                            "Start signal delivered."
                            if started_now
                            else "Start signal was already received."
                        ),
                    }
                )
            except Exception as exc:
                socket.send_json(
                    {
                        "status": "error",
                        "command": command,
                        "reason": str(exc),
                    }
                )
            continue

        if cmd_lower in {"save", "save_snapshot"}:
            if save_callback is None:
                socket.send_json(
                    {
                        "status": "error",
                        "reason": "Remote saving not enabled for this run.",
                        "command": command,
                    }
                )
                continue

            threshold = 1.5
            if isinstance(request_payload, dict) and "threshold" in request_payload:
                try:
                    threshold = float(request_payload["threshold"])
                except (TypeError, ValueError):
                    pass

            try:
                save_path = save_callback(threshold)
                socket.send_json(
                    {
                        "status": "ok",
                        "command": command,
                        "save_path": str(save_path),
                        "threshold": threshold,
                    }
                )
            except Exception as exc:
                socket.send_json(
                    {
                        "status": "error",
                        "reason": str(exc),
                        "command": command,
                    }
                )
            continue

        if cmd_lower == "shutdown":
            if shutdown_callback is None:
                socket.send_json(
                    {
                        "status": "error",
                        "command": command,
                        "reason": "Remote shutdown not enabled for this run.",
                    }
                )
                continue

            try:
                shutdown_callback()
                socket.send_json(
                    {
                        "status": "ok",
                        "command": command,
                        "message": "Shutdown requested.",
                    }
                )
            except Exception as exc:
                socket.send_json(
                    {
                        "status": "error",
                        "command": command,
                        "reason": str(exc),
                    }
                )
            continue

        if cmd_lower == "publish":
            print("[ZMQ] Publish command received.")
            threshold = 3.0
            if isinstance(request_payload, dict) and "threshold" in request_payload:
                try:
                    threshold = float(request_payload["threshold"])
                except (TypeError, ValueError):
                    pass

            try:
                send_reconstruction_over_zmq_with_color(keyframes, threshold)
                socket.send_json(
                    {
                        "status": "ok",
                        "command": command,
                        "threshold": threshold,
                        "message": "Point cloud published.",
                    }
                )
            except Exception as exc:
                socket.send_json(
                    {
                        "status": "error",
                        "command": command,
                        "reason": str(exc),
                    }
                )
            continue

        keyframe_entries, current_frame = _collect_keyframe_snapshot(keyframes, states)
        socket.send_json(
            {
                "status": "ok",
                "command": command,
                "num_keyframes": len(keyframe_entries),
                "keyframes": keyframe_entries,
                "current_frame": current_frame,
                "timestamp": time.time(),
            }
        )

    socket.close()
    print("[ZMQ] Keyframe pose server stopped")


def start_keyframe_pose_server(
    address,
    keyframes,
    states,
    save_callback=None,
    shutdown_callback=None,
    start_callback=None,
):
    if not address:
        return None

    thread = threading.Thread(
        target=_keyframe_pose_server_loop,
        args=(
            address,
            keyframes,
            states,
            save_callback,
            shutdown_callback,
            start_callback,
        ),
        daemon=True,
        name="KeyframePoseServer",
    )
    thread.start()
    return thread


def query_quest_pose(query_ts: float):
    """
    Ask the pose server for the pose closest to query_ts (time.time()).
    Assumes the server expects a JSON with 'query_ts' and returns a JSON
    containing pose and status.
    """
    global _pose_sock
    if _pose_sock is None:
        raise RuntimeError("Pose client not initialized. Call init_pose_client().")

    _pose_sock.send_string(str(query_ts))
    resp = _pose_sock.recv_json()

    if resp.get("status") != "ok":
        print("[pose_client] Non-ok status:", resp)
        return None
    return resp


def send_reconstruction_over_zmq_with_color(keyframes, c_conf_threshold, zmq_pub=None):
    global _zmq_pub

    if zmq_pub is None:
        zmq_pub = _zmq_pub
    if zmq_pub is None:
        raise RuntimeError(
            "ZMQ publisher is not initialized. Call init_pointcloud_zmq_publisher() first."
        )

    pointclouds = []
    colors = []

    for i in range(len(keyframes)):
        keyframe = keyframes[i]

        if config["use_calib"]:
            X_canon = constrain_points_to_ray(
                keyframe.img_shape.flatten()[:2],
                keyframe.X_canon[None],
                keyframe.K,
            )
            keyframe.X_canon = X_canon.squeeze(0)

        pM = (
            keyframe.T_WC.act(keyframe.X_canon)
            .cpu()
            .numpy()
            .reshape(-1, 3)
        )

        color = (
            keyframe.uimg.cpu().numpy() * 255
        ).astype(np.uint8).reshape(-1, 3)

        valid = (
            keyframe.get_average_conf()
            .cpu()
            .numpy()
            .astype(np.float32)
            .reshape(-1)
            > c_conf_threshold
        )

        pointclouds.append(pM[valid])
        colors.append(color[valid])

    if len(pointclouds) == 0:
        return

    points = np.concatenate(pointclouds, axis=0)
    colors = np.concatenate(colors, axis=0)
    N = points.shape[0]

    # SLAM -> Quest local
    points = slam_to_quest_points(points)

    # Apply real-world / Unity anchor transform if available
    if T_RM is not None:
        points = transform_points(T_RM, points)
    else:
        print(
            "[send] T_RM is None, sending points in Quest/SLAM frame "
            "(no real-world anchor)."
        )

    points_f32 = points.astype(np.float32)
    colors_u8 = colors.astype(np.uint8)

    header = np.array([N], dtype=np.int32).tobytes()
    body_xyz = points_f32.tobytes()
    body_rgb = colors_u8.tobytes()
    msg = header + body_xyz + body_rgb

    zmq_pub.send(msg)
    print(f"[ZMQ] Sent point cloud with {N} points.")
