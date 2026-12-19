import json
import time

import numpy as np
import pytest

ntcore = pytest.importorskip("ntcore")

from fusion.nt_adapter import NTFusionAdapter
from fusion.odometry import decode_motion_json, encode_motion_json
from fusion.service import encode_pose_msg

COV = (np.diag([0.03 ** 2, 0.03 ** 2, 0.02 ** 2])).reshape(-1).tolist()


def test_odometry_json_roundtrip_and_validation():
    blob = encode_motion_json(0.5, 0.4, -0.1, 0.05)
    assert decode_motion_json(blob) == pytest.approx((0.5, 0.4, -0.1, 0.05))
    with pytest.raises(Exception):
        decode_motion_json(b"bad")
    with pytest.raises(Exception):
        decode_motion_json(json.dumps({"type": "odometry", "t": 0, "vx": 0, "vy": 0}).encode())


def test_nt_adapter_local_roundtrip():
    inst = ntcore.NetworkTableInstance.create()
    fused_sub = inst.getStringTopic("/atj/fused_pose").subscribe("")
    odom_pub = inst.getStringTopic("/atj/odometry").publish()
    pose_pubs = {
        cam: inst.getStringTopic(f"/photonvision/{cam}/pose").publish()
        for cam in ("front", "left")
    }
    adapter = NTFusionAdapter(inst=inst, cameras=("front", "back", "left", "right"))

    t = 0.0
    for _ in range(25):
        t += 0.02
        odom_pub.set(encode_motion_json(t, 1.0, 0.0, 0.0).decode())
        inst.flush()
        time.sleep(0.002)
        adapter.poll()
    assert adapter.service.time == pytest.approx(t, abs=1e-4)
    assert adapter.service.state[0] == pytest.approx(t, abs=0.05)

    pose_pubs["front"].set(
        encode_pose_msg("front", 0.5, 0.5, 0.3, 0.0, COV).decode()
    )
    pose_pubs["left"].set(
        encode_pose_msg("left", t, 0.5, 0.3, 0.0, COV).decode()
    )
    inst.flush()
    time.sleep(0.05)
    adapter.poll()
    assert adapter.service.state[1] == pytest.approx(0.3, abs=0.02)
    assert adapter.service.fusion.accepted == 2

    val = fused_sub.get()
    assert val is not None
    msg = json.loads(val)
    assert msg["type"] == "fused_pose"
    assert msg["accepted"] == 2
    assert msg["n_cameras"] == 2
    assert len(msg["cov"]) == 9

    pose_pubs["front"].set("not json")
    inst.flush()
    time.sleep(0.05)
    adapter.poll()
    assert adapter.service.errors == 1
    adapter.close()
