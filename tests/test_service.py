import json
import math
import socket

import cv2
import numpy as np
import pytest

from fusion.fuse import MultiCameraFusion
from fusion.odometry import send_motion
from fusion.pose import solve_robot_pose
from fusion.service import (
    FusionService,
    MessageError,
    UDPFusionNode,
    decode_pose_msg,
    encode_pose_msg,
)
from fusion.sim import simulate_dataset
from harness.atj import Detector

COV = (np.diag([0.03 ** 2, 0.03 ** 2, 0.02 ** 2])).reshape(-1).tolist()


def test_pose_message_roundtrip_and_validation():
    blob = encode_pose_msg("front", 0.5, 1.0, 2.0, 0.1, COV, n_tags=2)
    obs = decode_pose_msg(blob)
    assert obs["camera"] == "front"
    assert obs["t"] == pytest.approx(0.5)
    assert obs["n_tags"] == 2
    assert obs["covariance"].shape == (3, 3)

    with pytest.raises(MessageError):
        decode_pose_msg(b"not json")
    with pytest.raises(MessageError):
        decode_pose_msg(json.dumps({"type": "other"}).encode())
    bad = json.loads(blob.decode())
    bad["cov"] = bad["cov"][:8]
    with pytest.raises(MessageError):
        decode_pose_msg(json.dumps(bad).encode())
    bad = json.loads(blob.decode())
    bad["cov"] = [-1.0] * 9
    with pytest.raises(MessageError):
        decode_pose_msg(json.dumps(bad).encode())
    bad = json.loads(blob.decode())
    bad["x"] = float("nan")
    with pytest.raises(MessageError):
        decode_pose_msg(json.dumps(bad).encode())


def test_service_latency_compensated_and_error_counting():
    svc = FusionService()
    t = 0.0
    for _ in range(50):
        t += 0.02
        assert svc.on_odom(t, 1.0, 0.0, 0.0)
    assert svc.state[0] == pytest.approx(1.0)
    assert svc.on_pose(encode_pose_msg("front", 0.5, 0.5, 0.3, 0.0, COV))
    assert svc.time == pytest.approx(t)
    assert svc.state[1] == pytest.approx(0.3, abs=0.02)
    assert svc.on_pose(encode_pose_msg("left", t, 1.0, 0.3, 0.0, COV))
    pose = svc.fused_pose()
    assert pose["type"] == "fused_pose"
    assert pose["accepted"] == 2
    assert pose["n_cameras"] == 2
    assert len(pose["cov"]) == 9
    assert not svc.on_pose(b"garbage")
    assert svc.errors == 1


def test_udp_service_end_to_end(tmp_path, reference_lib):
    meta_path = simulate_dataset(tmp_path / "sim", frames=8, seed=0)
    meta = json.loads(meta_path.read_text())
    base = meta_path.parent
    cam = meta["camera"]
    K = np.array(
        [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]]
    )
    layout = {int(k): v for k, v in meta["layout"].items()}
    mounts = {name: np.asarray(T, dtype=float) for name, T in meta["mounts"].items()}
    tag_size = float(meta["tag_size_m"])
    speed, omega = 0.5, 0.15

    node = UDPFusionNode()
    sub = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sub.bind(("127.0.0.1", 0))
    sub.setblocking(False)
    sub_addr = sub.getsockname()
    node.add_publisher(sub_addr)
    tx_obs = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx_odom = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    errors = []
    fused_msgs = []
    try:
        next_t = 0.02
        ox = oy = otheta = 0.0
        with Detector(reference_lib) as det:
            for rec in meta["frames"]:
                t_frame = float(rec["t"])
                while next_t <= t_frame + 1e-9:
                    vx = speed * math.cos(otheta)
                    vy = speed * math.sin(otheta)
                    send_motion(tx_odom, node.odom_address, next_t, vx, vy, omega)
                    ox += vx * 0.02
                    oy += vy * 0.02
                    otheta += omega * 0.02
                    next_t += 0.02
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
                    blob = encode_pose_msg(
                        name,
                        max(0.0, t_frame - 0.015),
                        obs["x"],
                        obs["y"],
                        obs["theta"],
                        obs["covariance"],
                        obs["n_tags"],
                    )
                    tx_obs.sendto(blob, node.obs_address)
                node.poll()
                while True:
                    try:
                        data, _ = sub.recvfrom(8192)
                    except BlockingIOError:
                        break
                    fused_msgs.append(json.loads(data.decode()))
                truth = rec["robot"]
                est = node.service.state
                errors.append(
                    float(np.hypot(est[0] - truth[0], est[1] - truth[1]))
                )
    finally:
        node.close()
        sub.close()
        tx_obs.close()
        tx_odom.close()

    assert len(fused_msgs) == len(meta["frames"])
    assert fused_msgs[-1]["type"] == "fused_pose"
    assert fused_msgs[-1]["accepted"] >= 25
    assert max(errors) < 0.1
