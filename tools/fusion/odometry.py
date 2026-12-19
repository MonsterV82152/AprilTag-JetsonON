"""Timestamped odometry/gyro motion stream for the fusion filter (Phase 3, F2).

Packet layout (20 bytes, little-endian):
    double t (seconds), float vx, vy (field-frame m/s), float omega (rad/s)
See docs/schemas/nt_topics.md (`odometry` topic).
"""
import json
import math
import socket
import struct

PACKET = struct.Struct("<dfff")


class MotionError(ValueError):
    pass


def encode_motion(t, vx, vy, omega):
    vals = (float(t), float(vx), float(vy), float(omega))
    if not all(math.isfinite(v) for v in vals):
        raise MotionError("non-finite motion input")
    return PACKET.pack(*vals)


def decode_motion(data):
    if len(data) != PACKET.size:
        raise MotionError(f"bad motion packet size {len(data)}")
    t, vx, vy, omega = PACKET.unpack(data)
    if not all(math.isfinite(v) for v in (t, vx, vy, omega)):
        raise MotionError("non-finite motion input")
    return t, vx, vy, omega


def send_motion(sock, addr, t, vx, vy, omega):
    sock.sendto(encode_motion(t, vx, vy, omega), addr)


def encode_motion_json(t, vx, vy, omega):
    vals = (float(t), float(vx), float(vy), float(omega))
    if not all(math.isfinite(v) for v in vals):
        raise MotionError("non-finite motion input")
    return json.dumps(
        {"type": "odometry", "t": vals[0], "vx": vals[1], "vy": vals[2], "omega": vals[3]}
    ).encode()


def decode_motion_json(data):
    try:
        if isinstance(data, (bytes, bytearray)):
            data = data.decode()
        obj = json.loads(data)
    except Exception as exc:
        raise MotionError(f"invalid odometry json: {exc}") from exc
    if not isinstance(obj, dict) or obj.get("type") != "odometry":
        raise MotionError("expected type=odometry")
    try:
        vals = tuple(float(obj[k]) for k in ("t", "vx", "vy", "omega"))
    except (KeyError, TypeError, ValueError) as exc:
        raise MotionError(f"missing odometry field: {exc}") from exc
    if not all(math.isfinite(v) for v in vals):
        raise MotionError("non-finite motion input")
    return vals


class MotionSocket:
    """Non-blocking UDP receiver for motion packets (works over loopback)."""

    def __init__(self, host="127.0.0.1", port=0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.address = self.sock.getsockname()

    def recv(self):
        try:
            data, _ = self.sock.recvfrom(64)
        except BlockingIOError:
            return None
        return decode_motion(data)

    def drain(self):
        out = []
        while True:
            pkt = self.recv()
            if pkt is None:
                return out
            out.append(pkt)

    def close(self):
        self.sock.close()


class OdometryFusion:
    """Drives a MultiCameraFusion from timestamped motion packets."""

    def __init__(self, fusion, max_gap_s=0.5):
        self.fusion = fusion
        self.max_gap_s = float(max_gap_s)
        self.skipped = 0
        self.resyncs = 0
        self._last_u = None

    @property
    def time(self):
        return self.fusion.time

    @property
    def state(self):
        return self.fusion.state

    def ingest(self, t, vx, vy, omega):
        t = float(t)
        if not all(math.isfinite(float(v)) for v in (t, vx, vy, omega)):
            self.skipped += 1
            return False
        dt = t - self.fusion.time
        if dt <= 0.0:
            self.skipped += 1
            return False
        u = (float(vx), float(vy), float(omega))
        if dt > self.max_gap_s:
            # Resync across a gap: propagate with the last known velocity so
            # the filter time does not get stuck behind future packets.
            use = self._last_u if self._last_u is not None else u
            self.fusion.motion(t, *use)
            self.resyncs += 1
        else:
            self.fusion.motion(t, *u)
        self._last_u = u
        return True

    def observe(self, camera_id, t, z, R):
        return self.fusion.observe(camera_id, t, z, R)
