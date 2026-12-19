"""Standalone fusion service (Phase 3, F3).

Inputs (UDP):
- pose observations (JSON datagram): {"type":"pose", "camera", "t", "x", "y",
  "theta", "cov":[9], "n_tags": int}  (matches docs/schemas/nt_topics.md)
- odometry (20-byte binary, tools/fusion/odometry.py)

Output (UDP JSON datagram):
- {"type":"fused_pose", "t", "x", "y", "theta", "cov":[9], "accepted",
   "rejected", "n_cameras"}
"""
import json
import math
import socket

import numpy as np

from .filter import wrap_angle
from .fuse import MultiCameraFusion
from .odometry import MotionSocket, OdometryFusion


class MessageError(ValueError):
    pass


def _finite(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise MessageError(f"{what} must be a number")
    f = float(v)
    if not math.isfinite(f):
        raise MessageError(f"{what} must be finite")
    return f


def encode_pose_msg(camera, t, x, y, theta, cov, n_tags=0):
    obj = {
        "type": "pose",
        "camera": camera,
        "t": float(t),
        "x": float(x),
        "y": float(y),
        "theta": float(theta),
        "cov": [float(v) for v in np.asarray(cov, dtype=float).reshape(-1)],
        "n_tags": int(n_tags),
    }
    return json.dumps(obj).encode()


def decode_pose_msg(data):
    try:
        if isinstance(data, (bytes, bytearray)):
            data = data.decode()
        obj = json.loads(data)
    except Exception as exc:
        raise MessageError(f"invalid json: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("type") != "pose":
        raise MessageError("expected type=pose")
    camera = obj.get("camera")
    if not isinstance(camera, str) or not camera:
        raise MessageError("camera must be a non-empty string")
    t = _finite(obj.get("t"), "t")
    x = _finite(obj.get("x"), "x")
    y = _finite(obj.get("y"), "y")
    theta = _finite(obj.get("theta"), "theta")
    cov_raw = obj.get("cov")
    if not isinstance(cov_raw, list) or len(cov_raw) != 9:
        raise MessageError("cov must have 9 numbers")
    cov = np.array([_finite(v, f"cov[{i}]") for i, v in enumerate(cov_raw)])
    cov = cov.reshape(3, 3)
    if np.any(np.diag(cov) <= 0.0):
        raise MessageError("cov diagonal must be positive")
    return {
        "camera": camera,
        "t": t,
        "x": x,
        "y": y,
        "theta": theta,
        "covariance": cov,
        "n_tags": int(obj.get("n_tags", 0)),
    }


class FusionService:
    def __init__(self, fusion=None, max_gap_s=0.5):
        self.fusion = fusion or MultiCameraFusion(x=0.0, y=0.0, theta=0.0, t0=0.0)
        self.odom = OdometryFusion(self.fusion, max_gap_s=max_gap_s)
        self.errors = 0
        self.updates = 0
        self.latest_observations = {}

    @property
    def state(self):
        return self.fusion.state

    @property
    def time(self):
        return self.fusion.time

    def on_pose(self, msg):
        try:
            obs = msg if isinstance(msg, dict) else decode_pose_msg(msg)
        except MessageError:
            self.errors += 1
            return False
        res = self.fusion.observe(
            obs["camera"],
            obs["t"],
            [obs["x"], obs["y"], obs["theta"]],
            obs["covariance"],
        )
        self.latest_observations[obs["camera"]] = obs
        if res["accepted"]:
            self.updates += 1
        return bool(res["accepted"])

    def on_odom(self, t, vx, vy, omega):
        return self.odom.ingest(t, vx, vy, omega)

    def on_odom_datagram(self, data):
        from .odometry import MotionError, decode_motion

        try:
            t, vx, vy, omega = decode_motion(data)
        except MotionError:
            self.errors += 1
            return False
        return self.on_odom(t, vx, vy, omega)

    def fused_pose(self):
        s = self.fusion.state
        cov = self.fusion.filter.covariance
        return {
            "type": "fused_pose",
            "t": self.fusion.time,
            "x": float(s[0]),
            "y": float(s[1]),
            "theta": float(wrap_angle(s[2])),
            "cov": [float(v) for v in cov.reshape(-1)],
            "accepted": int(self.fusion.accepted),
            "rejected": int(self.fusion.rejected),
            "n_cameras": len(self.latest_observations),
        }


class UDPFusionNode:
    """Binds observation + odometry UDP sockets and publishes fused poses."""

    def __init__(self, service=None, host="127.0.0.1", obs_port=0, odom_port=0):
        self.service = service or FusionService()
        self.obs_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.obs_sock.bind((host, obs_port))
        self.obs_sock.setblocking(False)
        self.obs_address = self.obs_sock.getsockname()
        self.odom = MotionSocket(host, odom_port)
        self.odom_address = self.odom.address
        self.pub_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.publishers = set()

    def add_publisher(self, address):
        self.publishers.add(tuple(address))

    def poll(self):
        """Drain inputs (odometry first so time is current), then publish."""
        processed_odom = 0
        for pkt in self.odom.drain():
            if self.service.on_odom(*pkt):
                processed_odom += 1
        processed_obs = 0
        while True:
            try:
                data, _ = self.obs_sock.recvfrom(4096)
            except BlockingIOError:
                break
            self.service.on_pose(data)
            processed_obs += 1
        if processed_odom or processed_obs:
            self._publish()
        return processed_odom + processed_obs

    def _publish(self):
        if not self.publishers:
            return
        blob = json.dumps(self.service.fused_pose()).encode()
        for addr in self.publishers:
            self.pub_sock.sendto(blob, addr)

    def close(self):
        self.obs_sock.close()
        self.odom.close()
        self.pub_sock.close()
