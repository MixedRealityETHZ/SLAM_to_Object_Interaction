#!/usr/bin/env python3
"""
Unified ROS/ZMQ bridge that combines the utility nodes used by the Quest workflow.
Configure which components run and their parameters via a YAML file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.logging import LoggingSeverity
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.publisher import Publisher
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Header, String
import yaml
import zmq
from scipy.spatial import cKDTree


# ============================================================
# Pose time query (poseManager.py)
# ============================================================


class PoseTimeQueryNode(Node):
    def __init__(self, parameter_overrides=None):
        super().__init__("pose_time_query_node", parameter_overrides=parameter_overrides)

        self.declare_parameter("topic", "/quest_pose")
        self.declare_parameter("buffer_size", 100)
        self.declare_parameter("zmq_bind_address", "tcp://0.0.0.0:6001")

        topic_name = self.get_parameter("topic").get_parameter_value().string_value
        self.buffer_size = (
            self.get_parameter("buffer_size").get_parameter_value().integer_value
        )
        zmq_bind_address = (
            self.get_parameter("zmq_bind_address").get_parameter_value().string_value
        )

        self.pose_buffer = deque(maxlen=self.buffer_size)

        self.subscription = self.create_subscription(
            PoseStamped,
            topic_name,
            self.pose_callback,
            10,
        )
        self.get_logger().info(
            f"Subscribed to pose topic: {topic_name}, buffer size = {self.buffer_size}"
        )

        self.zmq_context = zmq.Context.instance()
        self.zmq_socket = self.zmq_context.socket(zmq.REP)
        self.zmq_socket.bind(zmq_bind_address)
        self.get_logger().info(f"ZMQ REP server bound to {zmq_bind_address}")

        self.timer = self.create_timer(0.01, self.poll_zmq)

    def pose_callback(self, msg: PoseStamped):
        stamp = msg.header.stamp
        if stamp.sec == 0 and stamp.nanosec == 0:
            sec, nanosec = self.get_clock().now().seconds_nanoseconds()
            t = sec + nanosec * 1e-9
        else:
            t = stamp.sec + stamp.nanosec * 1e-9
        self.pose_buffer.append({"stamp": t, "msg": msg})

    def poll_zmq(self):
        try:
            request_bytes = self.zmq_socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return

        request_str = request_bytes.decode("utf-8").strip()
        self.get_logger().debug(f"Received ZMQ request: {request_str}")

        try:
            query_ts = float(request_str)
        except ValueError:
            error_resp = {"status": "error", "reason": "Invalid timestamp format"}
            self.zmq_socket.send_string(json.dumps(error_resp))
            return

        if not self.pose_buffer:
            resp = {
                "status": "error",
                "reason": "No poses in buffer yet",
                "query_ts": query_ts,
            }
            self.zmq_socket.send_string(json.dumps(resp))
            return

        best = None
        best_dt = math.inf
        for item in self.pose_buffer:
            dt = abs(item["stamp"] - query_ts)
            if dt < best_dt:
                best_dt = dt
                best = item

        pose_msg = best["msg"]
        stamp_ros = best["stamp"]
        print(f"Query ts: {query_ts}, Closest ts: {stamp_ros}, dt: {best_dt}")
        resp = {
            "status": "ok",
            "query_ts": query_ts,
            "stamp_ros": stamp_ros,
            "dt": best_dt,
            "pose": {
                "position": {
                    "x": pose_msg.pose.position.x,
                    "y": pose_msg.pose.position.y,
                    "z": pose_msg.pose.position.z,
                },
                "orientation": {
                    "x": pose_msg.pose.orientation.x,
                    "y": pose_msg.pose.orientation.y,
                    "z": pose_msg.pose.orientation.z,
                    "w": pose_msg.pose.orientation.w,
                },
                "frame_id": pose_msg.header.frame_id,
            },
        }

        self.zmq_socket.send_string(json.dumps(resp))


# ============================================================
# ZMQ cloud/mask publisher (zeromqSocketPublisher.py)
# ============================================================


class ZmqPointCloudPublisher(Node):
    def __init__(self, parameter_overrides=None):
        super().__init__("zmq_pointcloud_publisher", parameter_overrides=parameter_overrides)
        self.get_logger().set_level(LoggingSeverity.DEBUG)

        self.declare_parameter("cloud_zmq_address", "tcp://127.0.0.1:5555")
        self.declare_parameter("mask_zmq_address", "tcp://127.0.0.1:5556")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("topic", "/ply_lidar_points")
        self.declare_parameter("mask_radius", 0.005)
        self.declare_parameter("state_server_address", "tcp://127.0.0.1:6002")
        self.declare_parameter("publish_threshold", 3.0)
        self.declare_parameter("save_first_masked_cloud", True)
        self.declare_parameter("first_cloud_output", "run/first_masked_cloud.ply")

        cloud_zmq_address = (
            self.get_parameter("cloud_zmq_address").get_parameter_value().string_value
        )
        mask_zmq_address = (
            self.get_parameter("mask_zmq_address").get_parameter_value().string_value
        )
        self.frame_id = self.get_parameter("frame_id").get_parameter_value().string_value
        topic_name = self.get_parameter("topic").get_parameter_value().string_value
        self.mask_radius = (
            self.get_parameter("mask_radius").get_parameter_value().double_value
        )
        self.state_server_address = (
            self.get_parameter("state_server_address").get_parameter_value().string_value
        )
        self.publish_threshold = (
            self.get_parameter("publish_threshold").get_parameter_value().double_value
        )
        self.save_first_masked_cloud = (
            self.get_parameter("save_first_masked_cloud")
            .get_parameter_value()
            .bool_value
        )
        self.first_cloud_output = (
            self.get_parameter("first_cloud_output").get_parameter_value().string_value
        )

        self.get_logger().info("ZmqPointCloudPublisher parameters:")
        self.get_logger().info(f"  cloud_zmq_address:      {cloud_zmq_address}")
        self.get_logger().info(f"  mask_zmq_address:       {mask_zmq_address}")
        self.get_logger().info(f"  frame_id:               {self.frame_id}")
        self.get_logger().info(f"  topic:                  {topic_name}")
        self.get_logger().info(f"  mask_radius:            {self.mask_radius:.4f} m")
        self.get_logger().info(f"  state_server_address:   {self.state_server_address}")
        self.get_logger().info(f"  publish_threshold:      {self.publish_threshold:.3f}")
        self.get_logger().info(f"  save_first_masked_cloud:{self.save_first_masked_cloud}")
        self.get_logger().info(f"  first_cloud_output:     {self.first_cloud_output}")

        self.zmq_context = zmq.Context.instance()

        self.cloud_socket = self.zmq_context.socket(zmq.SUB)
        self.cloud_socket.connect(cloud_zmq_address)
        self.cloud_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.get_logger().info(
            f"Connected ZMQ SUB socket for clouds to {cloud_zmq_address}"
        )

        self.mask_socket = self.zmq_context.socket(zmq.SUB)
        self.mask_socket.connect(mask_zmq_address)
        self.mask_socket.setsockopt_string(zmq.SUBSCRIBE, "")
        self.get_logger().info(
            f"Connected ZMQ SUB socket for masks to {mask_zmq_address}"
        )

        self.state_socket = None
        if self.state_server_address:
            try:
                self.state_socket = self.zmq_context.socket(zmq.REQ)
                self.state_socket.connect(self.state_server_address)
                self.get_logger().info(
                    "Connected ZMQ REQ socket for publish commands to "
                    f"{self.state_server_address}"
                )
            except Exception as exc:
                self.get_logger().error(
                    "Failed to connect to MASt3R state server at "
                    f"{self.state_server_address}: {exc}"
                )
                self.state_socket = None
        else:
            self.get_logger().warn(
                "state_server_address is empty; publish requests disabled."
            )

        self.publisher_ = self.create_publisher(PointCloud2, topic_name, 10)
        self.get_logger().info(f"Publishing PointCloud2 on topic: {topic_name}")

        self.mask_points = None
        self.mask_colors = None
        self.mask_tree = None

        self._cloud_msg_count = 0
        self._mask_msg_count = 0
        self._mask_received = False
        self._saved_first_cloud = False

        self.cloud_timer = self.create_timer(0.01, self.poll_cloud_socket)
        self.mask_timer = self.create_timer(0.1, self.poll_mask_socket)

        self.get_logger().debug("ZmqPointCloudPublisher node initialized.")

    def parse_cloud_message(self, msg: bytes):
        msg_len = len(msg)
        if msg_len < 4:
            self.get_logger().warn(
                f"Received message too short ({msg_len} bytes). Ignoring."
            )
            return None, None

        N = np.frombuffer(msg[:4], dtype=np.int32)[0]
        self.get_logger().debug(
            f"Parsing cloud message: raw length={msg_len}, N={N}"
        )

        if N <= 0:
            self.get_logger().warn(f"Received non-positive N={N}. Ignoring.")
            return None, None

        itemsize_f32 = np.dtype(np.float32).itemsize
        itemsize_u8 = np.dtype(np.uint8).itemsize
        bytes_xyz = N * 3 * itemsize_f32
        bytes_rgb = N * 3 * itemsize_u8

        expected_len = 4 + bytes_xyz + bytes_rgb
        if msg_len != expected_len:
            self.get_logger().warn(
                f"Message length mismatch: got {msg_len}, "
                f"expected {expected_len} for N={N}. Ignoring."
            )
            return None, None

        xyz_start = 4
        xyz_end = xyz_start + bytes_xyz
        rgb_start = xyz_end
        rgb_end = rgb_start + bytes_rgb

        points = np.frombuffer(msg[xyz_start:xyz_end], dtype=np.float32).reshape(N, 3)
        colors = np.frombuffer(msg[rgb_start:rgb_end], dtype=np.uint8).reshape(N, 3)

        self.get_logger().debug(
            f"Parsed cloud: N={N}, points.shape={points.shape}, "
            f"colors.shape={colors.shape}"
        )
        return points, colors

    def poll_mask_socket(self):
        try:
            msg = self.mask_socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return

        self._mask_msg_count += 1
        self.get_logger().debug(
            f"Received mask ZMQ message #{self._mask_msg_count} ({len(msg)} bytes)"
        )

        points, colors = self.parse_cloud_message(msg)
        if points is None:
            self.get_logger().debug("Mask message parsing failed; skipping.")
            return

        self.mask_points = np.array(points, copy=True)
        self.mask_colors = np.array(colors, copy=True)
        self.mask_tree = cKDTree(self.mask_points)
        self._mask_received = True

        self.get_logger().info(
            f"Updated mask cloud: {self.mask_points.shape[0]} points, "
            f"mask_radius={self.mask_radius:.3f} m"
        )
        self.get_logger().debug(
            "Mask cloud stats: "
            f"points.dtype={self.mask_points.dtype}, "
            f"colors.dtype={self.mask_colors.dtype}"
        )

        self.request_live_pointcloud()
        self._saved_first_cloud = False

    def overlay_mask_colors(self, points, colors):
        if self.mask_tree is None or self.mask_points is None or self.mask_colors is None:
            self.get_logger().debug(
                "overlay_mask_colors: no mask available; returning original colors."
            )
            return colors

        N = points.shape[0]
        self.get_logger().debug(
            f"overlay_mask_colors: querying {N} live points against "
            f"mask tree with radius {self.mask_radius:.4f} m"
        )

        distances, indices = self.mask_tree.query(
            points, distance_upper_bound=self.mask_radius
        )
        valid = indices < self.mask_points.shape[0]
        num_valid = int(np.count_nonzero(valid))
        self.get_logger().debug(
            f"overlay_mask_colors: {num_valid}/{N} points within mask radius"
        )

        if num_valid == 0:
            return colors

        new_colors = colors.copy()
        new_colors[valid] = self.mask_colors[indices[valid]]
        return new_colors

    def poll_cloud_socket(self):
        try:
            msg = self.cloud_socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return

        self._cloud_msg_count += 1
        self.get_logger().debug(
            f"Received cloud ZMQ message #{self._cloud_msg_count} ({len(msg)} bytes)"
        )

        points, colors = self.parse_cloud_message(msg)
        if points is None:
            self.get_logger().debug("Cloud message parsing failed; skipping.")
            return

        self.get_logger().debug(
            f"Live cloud before mask: N={points.shape[0]}, "
            f"points.dtype={points.dtype}, colors.dtype={colors.dtype}"
        )

        colors = self.overlay_mask_colors(points, colors)

        if self.save_first_masked_cloud and self._mask_received and not self._saved_first_cloud:
            try:
                out_path = self.first_cloud_output
                out_dir = os.path.dirname(out_path)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)

                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
                cloud.colors = o3d.utility.Vector3dVector(
                    (colors.astype(np.float64) / 255.0)
                )

                o3d.io.write_point_cloud(out_path, cloud)
                self._saved_first_cloud = True
                self.get_logger().info(
                    f"Saved first masked cloud as PLY to '{out_path}' "
                    f"with {points.shape[0]} points."
                )
            except Exception as exc:
                self.get_logger().error(
                    "Failed to save first masked cloud to "
                    f"'{self.first_cloud_output}': {exc}"
                )

        pc2_msg = point_cloud_xyzrgb(points, colors, self.frame_id)
        pc2_msg.header.stamp = self.get_clock().now().to_msg()
        self.publisher_.publish(pc2_msg)
        self.get_logger().debug(
            f"Published colored PointCloud2 with {points.shape[0]} points "
            f"on frame '{self.frame_id}'"
        )

    def request_live_pointcloud(self):
        if self.state_socket is None:
            self.get_logger().debug(
                "State server socket unavailable; not requesting publish."
            )
            return

        payload = json.dumps(
            {"command": "publish", "threshold": float(self.publish_threshold)}
        )
        self.get_logger().info(
            f"Requesting MASt3R publish with payload {payload}"
        )

        try:
            self.state_socket.send_string(payload)
            reply = self.state_socket.recv_json()
        except Exception as exc:
            self.get_logger().error(f"Failed to contact MASt3R state server: {exc}")
            return

        if reply.get("status") != "ok":
            self.get_logger().error(f"MASt3R publish request failed: {reply}")
            return

        self.get_logger().info(
            f"MASt3R publish acknowledged: threshold={reply.get('threshold')}"
        )


def point_cloud_xyzrgb(points, colors, parent_frame):
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1),
    ]

    def rgb_to_float(color):
        r, g, b = [int(c) & 0xFF for c in color]
        return (r << 16) | (g << 8) | b

    header = Header()
    header.stamp = rclpy.time.Time().to_msg()
    header.frame_id = parent_frame

    data = [
        (float(x), float(y), float(z), rgb_to_float(color))
        for (x, y, z), color in zip(points.tolist(), colors.tolist())
    ]
    return point_cloud2.create_cloud(header, fields, data)


# ============================================================
# Hand pose logger (hand_pose_logger.py)
# ============================================================


def quat_to_rotmat(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


class HandPoseMsg:
    def __init__(self, msg):
        if hasattr(msg, "header"):
            self.header = msg.header
        elif isinstance(msg, dict):
            self.header = msg.get("header", None)
        else:
            self.header = None

        self.pose = self._extract_pose(msg)
        self.object_id = self._extract_object_id(msg)

        click_meaning = getattr(msg, "click_meaning", None)
        self.click_meaning = click_meaning if click_meaning is not None else 1

    def _extract_object_id(self, msg):
        frame_id = None

        if self.header is not None and hasattr(self.header, "frame_id"):
            frame_id = self.header.frame_id
        elif isinstance(self.header, dict):
            frame_id = self.header.get("frame_id")

        if frame_id is None:
            frame_id = getattr(msg, "frame_id", None)

        print(f"Extracted object_id from frame_id: {frame_id}")

        if frame_id is None:
            return 1
        try:
            return int(frame_id)
        except (TypeError, ValueError):
            return frame_id

    def _extract_pose(self, msg):
        pose = getattr(msg, "pose", None)
        if pose is not None and hasattr(pose, "position"):
            return pose

        if isinstance(msg, dict) and "pose" in msg:
            pose_dict = msg["pose"]
            position = pose_dict.get("position", {})
            orientation = pose_dict.get("orientation", {})
            return SimpleNamespace(
                position=SimpleNamespace(
                    x=position.get("x", 0.0),
                    y=position.get("y", 0.0),
                    z=position.get("z", 0.0),
                ),
                orientation=SimpleNamespace(
                    x=orientation.get("x", 0.0),
                    y=orientation.get("y", 0.0),
                    z=orientation.get("z", 0.0),
                    w=orientation.get("w", 1.0),
                ),
            )

        raise ValueError("HandPoseMsg cannot parse pose data from message.")


class HandPoseLogger(Node):
    def __init__(self, parameter_overrides=None):
        super().__init__("hand_pose_logger", parameter_overrides=parameter_overrides)

        self.declare_parameter("hand_pose_topic", "/unity/controller_pose")
        self.declare_parameter("state_server_address", "tcp://127.0.0.1:6002")
        self.declare_parameter("save_threshold", 2.5)
        self.declare_parameter("cloud_filename", "pointcloud.ply")
        self.declare_parameter("log_file", "run/hand_points.jsonl")
        self.declare_parameter("jsonl2points_script", "./segmentor/jsonl2points.py")
        self.declare_parameter("jsonl2points_output", "run/points.json")
        self.declare_parameter("negative_pose_topic", "/unity/negative_pose")
        self.declare_parameter("start_topic", "/unity/start_slam")
        self.declare_parameter("jsonl2points_delay", 3.0)

        topic = self.get_parameter("hand_pose_topic").get_parameter_value().string_value
        negative_topic = (
            self.get_parameter("negative_pose_topic").get_parameter_value().string_value
        )
        start_topic = self.get_parameter("start_topic").get_parameter_value().string_value
        self.state_addr = (
            self.get_parameter("state_server_address").get_parameter_value().string_value
        )
        self.save_threshold = (
            self.get_parameter("save_threshold").get_parameter_value().double_value
        )
        self.cloud_filename = (
            self.get_parameter("cloud_filename").get_parameter_value().string_value
        )
        self.log_path = Path(
            self.get_parameter("log_file").get_parameter_value().string_value
        ).expanduser()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.jsonl2points_script = Path(
            self.get_parameter("jsonl2points_script").get_parameter_value().string_value
        ).resolve()
        self.jsonl2points_output = Path(
            self.get_parameter("jsonl2points_output").get_parameter_value().string_value
        ).resolve()
        self.jsonl2points_delay = (
            self.get_parameter("jsonl2points_delay").get_parameter_value().double_value
        )

        self.zmq_ctx = zmq.Context.instance()
        self.zmq_sock = self.zmq_ctx.socket(zmq.REQ)
        self.zmq_sock.connect(self.state_addr)
        self.start_sock = self.zmq_ctx.socket(zmq.REQ)
        self.start_sock.connect(self.state_addr)

        self.subscription = self.create_subscription(
            PoseStamped, topic, self._make_hand_pose_callback(), 10
        )
        self.negative_subscription = self.create_subscription(
            PoseStamped,
            negative_topic,
            self._make_hand_pose_callback(forced_click_meaning=0),
            10,
        )
        self.start_subscription = self.create_subscription(
            Bool,
            start_topic,
            self._start_callback,
            10,
        )

        self.last_click_time = None
        self.last_save_path: Optional[str] = None
        self.jsonl2points_pending = False

        self.jsonl2points_timer = self.create_timer(
            0.5, self._jsonl2points_timer_callback
        )

        self.get_logger().info(
            f"HandPoseLogger listening on {topic} (standard) and {negative_topic} "
            f"(negative) and talking to MASt3R at {self.state_addr}"
        )
        self.get_logger().info(
            f"Logging clicks to {self.log_path} (cloud={self.cloud_filename}, "
            f"jsonl2points={self.jsonl2points_script} -> {self.jsonl2points_output}, "
            f"threshold={self.save_threshold:.3f}, "
            f"jsonl2points_delay={self.jsonl2points_delay:.2f}s)"
        )
        self.get_logger().info(f"Listening for start trigger on {start_topic}")

    def _make_hand_pose_callback(self, forced_click_meaning: Optional[int] = None):
        def callback(msg: PoseStamped):
            self.on_hand_pose(msg, forced_click_meaning)

        return callback

    def _start_callback(self, msg: Bool):
        if isinstance(msg, Bool) and not msg.data:
            self.get_logger().info(
                "Received /unity/start_slam message with data=False; ignoring."
            )
            return
        self.get_logger().info(
            "Received /unity/start_slam message. Sending start command to MASt3R-SLAM."
        )
        self.send_mast3r_start_signal()

    def on_hand_pose(self, msg: PoseStamped, forced_click_meaning: Optional[int] = None):
        try:
            hand_msg = HandPoseMsg(msg)
        except ValueError as exc:
            self.get_logger().error(f"Failed to parse incoming pose: {exc}")
            return
        if forced_click_meaning is not None:
            hand_msg.click_meaning = forced_click_meaning
        self.get_logger().info(
            f"Incoming click object_id={hand_msg.object_id} "
            f"click_meaning={hand_msg.click_meaning} "
            f"position=({hand_msg.pose.position.x:.3f}, "
            f"{hand_msg.pose.position.y:.3f}, "
            f"{hand_msg.pose.position.z:.3f})"
        )
        save_path = self.trigger_mast3r_save()
        if not save_path:
            return

        cloud_file = Path(save_path) / self.cloud_filename
        if not cloud_file.exists():
            self.get_logger().error(f"Pointcloud missing: {cloud_file}")
            return

        points = self.load_pointcloud(cloud_file)
        if points.size == 0:
            self.get_logger().warn("Pointcloud is empty.")
            return

        point = self.find_point_along_pose(hand_msg, points)
        if point is None:
            self.get_logger().warn("No point found along the pointing direction.")
            return

        self.write_log_entry(hand_msg, point, save_path)

        self.last_click_time = self.get_clock().now()
        self.last_save_path = save_path
        self.jsonl2points_pending = True

    def send_mast3r_start_signal(self):
        if not self.state_addr:
            self.get_logger().error(
                "State server address is empty; cannot send start command."
            )
            return
        payload = json.dumps({"command": "start"})
        try:
            self.get_logger().info(
                f"Sending start command to MASt3R via payload {payload}"
            )
            self.start_sock.send_string(payload)
            reply = self.start_sock.recv_json()
            self.get_logger().info(f"MASt3R start reply: {reply}")
            if reply.get("status") != "ok":
                self.get_logger().error(
                    f"MASt3R responded with error to start command: {reply}"
                )
        except Exception as exc:
            self.get_logger().error(f"Failed to send start command: {exc}")

    def trigger_mast3r_save(self) -> Optional[str]:
        try:
            payload = json.dumps({"command": "save", "threshold": self.save_threshold})
            self.get_logger().info(
                f"Requesting MASt3R snapshot with payload {payload}"
            )
            self.zmq_sock.send_string(payload)
            reply = self.zmq_sock.recv_json()
            self.get_logger().info(f"MASt3R reply: {reply}")
        except Exception as exc:
            self.get_logger().error(f"Failed to talk to MASt3R server: {exc}")
            return None

        if reply.get("status") != "ok":
            self.get_logger().error(f"MASt3R responded with error: {reply}")
            return None

        save_path = reply.get("save_path")
        if not save_path:
            self.get_logger().error("MASt3R response missing save_path.")
            return None

        self.get_logger().info(f"Snapshot saved at {save_path}")
        return save_path

    def load_pointcloud(self, ply_file: Path) -> np.ndarray:
        self.get_logger().info(f"Loading pointcloud from {ply_file}")
        pcd = o3d.io.read_point_cloud(str(ply_file))
        points = np.asarray(pcd.points, dtype=np.float32)
        self.get_logger().info(f"Loaded {points.shape[0]} points")
        return points

    def find_point_along_pose(self, hand_msg: HandPoseMsg, points: np.ndarray):
        origin = np.array(
            [
                hand_msg.pose.position.x,
                hand_msg.pose.position.y,
                hand_msg.pose.position.z,
            ],
            dtype=np.float32,
        )
        rot = quat_to_rotmat(
            hand_msg.pose.orientation.x,
            hand_msg.pose.orientation.y,
            hand_msg.pose.orientation.z,
            hand_msg.pose.orientation.w,
        )
        direction = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
        direction = direction / (np.linalg.norm(direction) + 1e-8)

        vecs = points - origin
        proj = vecs @ direction
        valid = proj > 0.0
        if not np.any(valid):
            self.get_logger().warn(
                f"All {len(points)} candidate points are behind the controller origin"
            )
            return None
        vecs = vecs[valid]
        proj = proj[valid][:, None]
        perpendicular = vecs - proj * direction
        dist = np.linalg.norm(perpendicular, axis=1)
        idx = np.argmin(dist)
        self.get_logger().info(
            f"Selected point {idx} with lateral distance {dist[idx]:.4f} m"
        )
        return (origin + vecs[idx]).tolist()

    def write_log_entry(self, hand_msg: HandPoseMsg, point, save_path: str):
        entry = {
            "object_id": hand_msg.object_id,
            "click_meaning": hand_msg.click_meaning,
            "point": point,
        }
        self.get_logger().info(
            f"Writing click to log {self.log_path} with snapshot {save_path}"
        )
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.get_logger().info(
            f"Logged hand click for object '{hand_msg.object_id}' at point {point}"
        )

    def _jsonl2points_timer_callback(self):
        if not self.jsonl2points_pending:
            return
        if self.last_click_time is None or self.last_save_path is None:
            return

        now = self.get_clock().now()
        elapsed = (now - self.last_click_time).nanoseconds / 1e9

        if elapsed >= self.jsonl2points_delay:
            self.get_logger().info(
                f"No hand poses for {elapsed:.2f}s "
                f"(>= {self.jsonl2points_delay:.2f}s). Running jsonl2points."
            )
            self.run_jsonl2points(self.last_save_path)
            self.jsonl2points_pending = False

    def run_jsonl2points(self, save_path: str):
        cmd = [
            "python3",
            str(self.jsonl2points_script),
            "--hand-log",
            str(self.log_path),
            "--poses",
            str(Path(save_path) / "poses.json"),
            "--output",
            str(self.jsonl2points_output),
        ]
        try:
            self.get_logger().info(f"Running jsonl2points: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            self.get_logger().info("Updated points.json via jsonl2points.py")
        except subprocess.CalledProcessError as exc:
            self.get_logger().error(f"jsonl2points.py failed: {exc}")


# ============================================================
# Shutdown bridge (ros_shutdown_bridge.py)
# ============================================================


class SlamShutdownBridge(Node):
    _FIELDS_XYZ = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    _FIELDS_XYZRGB = _FIELDS_XYZ + [
        PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1)
    ]

    def __init__(self, parameter_overrides=None) -> None:
        super().__init__("slam_shutdown_bridge", parameter_overrides=parameter_overrides)

        self.stop_topic = self._declare_and_get("stop_topic", "/unity/stop_slam")
        self.segmentation_topic = self._declare_and_get(
            "segmentation_topic", "/segmentation_ready"
        )
        self.scan_list_topic = self._declare_and_get(
            "ply_scan_list_topic", "/ply_scan_list"
        )
        self.frame_id = self._declare_and_get("frame_id", "map")
        self.run_directory = Path(self._declare_and_get("run_directory", "run/outputs"))
        self.recursive = bool(self._declare_and_get("recursive", True))
        self.file_extension = self._declare_and_get("file_extension", ".ply")
        self.state_server = self._declare_and_get(
            "state_server", "tcp://127.0.0.1:6002"
        )
        self.zmq_timeout = float(self._declare_and_get("state_server_timeout", 5.0))

        self._processing = threading.Event()
        self._cloud_publishers: Dict[str, Publisher] = {}

        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.REQ)
        self._socket.connect(self.state_server)
        timeout_ms = int(self.zmq_timeout * 1000)
        self._socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self._socket.setsockopt(zmq.SNDTIMEO, timeout_ms)

        self._latched_qos = QoSProfile(depth=1)
        self._latched_qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        self._latched_qos.reliability = QoSReliabilityPolicy.RELIABLE

        self.segmentation_pub = self.create_publisher(
            Bool, self.segmentation_topic, self._latched_qos
        )
        self.scan_list_pub = self.create_publisher(
            String, self.scan_list_topic, self._latched_qos
        )

        self.create_subscription(Bool, self.stop_topic, self._stop_callback, 10)
        self.get_logger().info(
            f"Listening on {self.stop_topic} (run dir: {self.run_directory})"
        )

    def _stop_callback(self, _: Bool) -> None:
        if self._processing.is_set():
            self.get_logger().info(
                "Stop request already in-progress; ignoring duplicate signal"
            )
            return
        self._processing.set()
        threading.Thread(target=self._handle_stop, daemon=True).start()

    def _handle_stop(self) -> None:
        self.get_logger().info(
            "Stop signal received; sending shutdown request to MASt3R-SLAM"
        )
        shutdown_ok = self._send_shutdown_command()
        if not shutdown_ok:
            self.get_logger().warning(
                "Unable to confirm shutdown command via state server"
            )

        self._publish_segmentation_ready()

        pointcloud_paths = self._gather_pointclouds()
        self._publish_scan_list(pointcloud_paths)
        time.sleep(2)
        self._publish_pointclouds(pointcloud_paths)
        self.get_logger().info(
            f"Shutdown handling complete ({len(pointcloud_paths)} pointclouds published)"
        )
        self._processing.clear()

    def _send_shutdown_command(self) -> bool:
        payload = {"command": "shutdown"}
        try:
            self._socket.send_json(payload)
            response = self._socket.recv_json()
        except zmq.Again:
            self.get_logger().error(
                f"Timed out while talking to state server at {self.state_server}"
            )
            return False
        except Exception as exc:
            self.get_logger().error(f"Failed to talk to state server: {exc}")
            return False

        status = response.get("status")
        if status != "ok":
            self.get_logger().error(
                f"State server rejected shutdown command: {response}"
            )
            return False

        self.get_logger().info(
            f"State server acknowledged shutdown request: {response}"
        )
        return True

    def _publish_segmentation_ready(self) -> None:
        msg = Bool(data=True)
        self.segmentation_pub.publish(msg)
        self.get_logger().info(
            f"Published segmentation ready flag on {self.segmentation_topic}"
        )

    def _publish_scan_list(self, pointcloud_paths: Sequence[Path]) -> None:
        filenames = [f"/{p.stem}" for p in pointcloud_paths]
        payload = ",".join(filenames)
        self.scan_list_pub.publish(String(data=payload))
        self.get_logger().info(
            f"Published ply_scan_list with {len(filenames)} entries"
        )

    def _publish_pointclouds(self, pointcloud_paths: Sequence[Path]) -> None:
        for path in pointcloud_paths:
            pts, colors = self._load_pointcloud(path)
            if pts is None:
                continue
            topic = self._topic_for_path(path)
            publisher = self._cloud_publishers.get(topic)
            if publisher is None:
                publisher = self.create_publisher(
                    PointCloud2, topic, self._latched_qos
                )
                self._cloud_publishers[topic] = publisher

            msg = self._to_pointcloud2(pts, colors)
            publisher.publish(msg)
            self.get_logger().info(f"Published {len(pts)} points to {topic}")

    def _gather_pointclouds(self) -> List[Path]:
        if not self.run_directory.exists():
            self.get_logger().warning(
                f"Run directory {self.run_directory} does not exist"
            )
            return []

        pattern = (
            f"**/*{self.file_extension}"
            if self.recursive
            else f"*{self.file_extension}"
        )
        paths = sorted(self.run_directory.glob(pattern))
        self.get_logger().info(f"Discovered {len(paths)} pointcloud files")
        return paths

    def _load_pointcloud(
        self, ply_path: Path
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        try:
            cloud = o3d.io.read_point_cloud(str(ply_path))
        except Exception as exc:
            self.get_logger().error(f"Failed to read {ply_path}: {exc}")
            return None, None

        pts = np.asarray(cloud.points)
        if pts.size == 0:
            self.get_logger().warning(f"Point cloud {ply_path} is empty")
            return None, None

        pts = pts.astype(np.float32)
        colors = None
        if cloud.has_colors():
            colors = np.asarray(cloud.colors, dtype=np.float32)
            colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        return pts, colors

    def _to_pointcloud2(
        self, pts: np.ndarray, colors: Optional[np.ndarray]
    ) -> PointCloud2:
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame_id
        if colors is None:
            return point_cloud2.create_cloud_xyz32(header, pts.tolist())

        fields = self._FIELDS_XYZRGB
        data = [
            (float(x), float(y), float(z), self._pack_rgb(color))
            for (x, y, z), color in zip(pts.tolist(), colors.tolist())
        ]
        return point_cloud2.create_cloud(header, fields, data)

    @staticmethod
    def _pack_rgb(color: Iterable[int]) -> int:
        r, g, b = [int(channel) & 0xFF for channel in color[:3]]
        return (r << 16) | (g << 8) | b

    def _topic_for_path(self, path: Path) -> str:
        stem = path.stem
        topic = stem.replace(" ", "_")
        if not topic.startswith("/"):
            topic = f"/{topic}"
        return topic

    def _declare_and_get(self, name: str, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def destroy_node(self) -> None:
        try:
            if self._socket is not None:
                self._socket.close(0)
        finally:
            try:
                self._context.term()
            except Exception:
                pass
            super().destroy_node()


# ============================================================
# Config + runner
# ============================================================


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Config file must parse to a dictionary.")
    return data


def build_param_overrides(params: dict) -> List[Parameter]:
    overrides: List[Parameter] = []
    for key, value in (params or {}).items():
        overrides.append(Parameter(name=key, value=value))
    return overrides


def get_node_config(config: dict, key: str) -> dict:
    return (config.get("nodes") or {}).get(key, {})


def main():
    parser = argparse.ArgumentParser(description="Unified ROS/ZMQ utility bridge")
    parser.add_argument(
        "--config",
        default="quest_connector/bridge_config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))

    rclpy.init()
    executor = MultiThreadedExecutor()
    nodes: List[Node] = []

    node_specs = [
        ("pose_manager", PoseTimeQueryNode),
        ("pointcloud_publisher", ZmqPointCloudPublisher),
        ("hand_pose_logger", HandPoseLogger),
        ("shutdown_bridge", SlamShutdownBridge),
    ]

    for key, cls in node_specs:
        cfg = get_node_config(config, key)
        enabled = cfg.get("enabled", True)
        if not enabled:
            continue
        overrides = build_param_overrides(cfg.get("parameters", {}))
        node = cls(parameter_overrides=overrides)
        nodes.append(node)
        executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
