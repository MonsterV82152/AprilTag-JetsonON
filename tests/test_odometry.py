import json
import math
import socket

import cv2
import numpy as np
import pytest

from fusion.fuse import MultiCameraFusion
from fusion.odometry import (
    PACKET,
    MotionError,
    MotionSocket,
    OdometryFusion,
    decode_motion,
    encode_motion,
    send_motion,
)
from fusion.pose import solve_robot_pose
from fusion.sim import simulate_dataset
from harness.atj import Detector


def test_motion_codec_roundtrip_and_rejection():
    blob = encode_motion(1.25, 0.5, -0.25, 0.1)
    assert len(blob) == PACKET.size == 20
    t, vx, vy, omega = decode_motion(blob)
    assert t == pytest.approx(1.25)
    assert vx == pytest.approx(0.5)
    assert vy == pytest.approx(-0.25)
    assert omega == pytest.approx(0.1)
    with pytest.raises(MotionError):
        decode_motion(b"short")
    with pytest.raises(MotionError):
        encode_motion(float("nan"), 0.0, 0.0, 0.0)
    with pytest.raises(MotionError):
        decode_motion(PACKET.pack(float("inf"), 0.0, 0.0, 0.0))


def test_odometry_fusion_advances_state_and_skips_bad_packets():
    fusion = MultiCameraFusion(x=0.0, y=0.0, theta=0.0, t0=0.0)
    odom = OdometryFusion(fusion)
    t = 0.0
    for _ in range(50):
        t += 0.02
        assert odom.ingest(t, 1.0, 0.0, 0.0)
    assert odom.state[0] == pytest.approx(1.0)
    assert odom.time == pytest.approx(t)
    # stale / duplicate packet
    assert not odom.ingest(t - 0.01, 1.0, 0.0, 0.0)
    assert not odom.ingest(t, 1.0, 0.0, 0.0)
    # non-finite packet skipped
    assert not odom.ingest(t + 0.02, float("nan"), 0.0, 0.0)
    assert odom.skipped == 3
    assert odom.time == pytest.approx(t)
    # oversized gap resyncs with the last known velocity (1 m/s for 2 s)
    assert odom.ingest(t + 2.0, 1.0, 0.0, 0.0)
    assert odom.resyncs == 1
    assert odom.time == pytest.approx(t + 2.0)
    assert odom.state[0] == pytest.approx(3.0)


def test_motion_udp_loopback():
    rx = MotionSocket()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for i in range(5):
            send_motion(tx, rx.address, 0.02 * (i + 1), 0.4, -0.1 * i, 0.05)
        packets = rx.drain()
        assert len(packets) == 5
        assert packets[0][0] == pytest.approx(0.02)
        assert packets[4][1] == pytest.approx(0.4)
        assert packets[4][2] == pytest.approx(-0.4)
    finally:
        tx.close()
        rx.close()


def test_odometry_driven_fusion_end_to_end(tmp_path, reference_lib):
    meta_path = simulate_dataset(tmp_path / "sim", frames=10, seed=0)
    meta = json.loads(meta_path.read_text())
    base = meta_path.parent
    cam = meta["camera"]
    K = np.array(
        [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]]
    )
    layout = {int(k): v for k, v in meta["layout"].items()}
    mounts = {name: np.asarray(T, dtype=float) for name, T in meta["mounts"].items()}
    tag_size = float(meta["tag_size_m"])

    speed = 0.5
    omega = 0.15
    fusion = MultiCameraFusion(x=0.0, y=0.0, theta=0.0, t0=0.0)
    odom = OdometryFusion(fusion)
    rx = MotionSocket()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    errors = []
    accepted = 0
    try:
        cur_t = 0.0
        next_t = 0.02
        ox = oy = otheta = 0.0
        with Detector(reference_lib) as det:
            for rec in meta["frames"]:
                t_frame = float(rec["t"])
                while next_t <= t_frame + 1e-9:
                    vx = speed * math.cos(otheta)
                    vy = speed * math.sin(otheta)
                    send_motion(tx, rx.address, next_t, vx, vy, omega)
                    ox += vx * 0.02
                    oy += vy * 0.02
                    otheta += omega * 0.02
                    next_t += 0.02
                for pkt in rx.drain():
                    assert odom.ingest(*pkt)
                assert odom.time == pytest.approx(t_frame, abs=1e-9)

                for name, fn in rec["cameras"].items():
                    img = cv2.imread(str(base / fn), cv2.IMREAD_GRAYSCALE)
                    dets = det.detect(img)
                    if not dets:
                        continue
                    obs = solve_robot_pose(
                        dets, K, np.zeros(5), layout, tag_size, mounts[name]
                    )
                    if not obs.get("ok"):
                        continue
                    res = odom.observe(
                        name,
                        max(0.0, t_frame - 0.015),
                        [obs["x"], obs["y"], obs["theta"]],
                        obs["covariance"],
                    )
                    if res["accepted"]:
                        accepted += 1
                truth = rec["robot"]
                est = fusion.state
                errors.append(
                    float(np.hypot(est[0] - truth[0], est[1] - truth[1]))
                )
    finally:
        tx.close()
        rx.close()

    assert accepted >= 30
    assert max(errors) < 0.1
