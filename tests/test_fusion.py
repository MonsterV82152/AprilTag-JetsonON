import numpy as np

from fusion.filter import PoseFilter
from fusion.fuse import MultiCameraFusion, cross_camera_residual
from fusion.pose import (
    make_transform,
    quat_to_rot,
    solve_robot_pose,
    tag_corners_from_pose,
)

K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
DIST = np.zeros(5)
TAG_SIZE = 0.1651
# Rotation mapping tag +z to field -x (tag face facing the robot at the origin).
TAG_QUAT = [float(np.sqrt(0.5)), 0.0, float(-np.sqrt(0.5)), 0.0]


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def camera_mount(pos=(0.15, 0.0, 0.6), yaw=0.0):
    # Camera z forward along robot +x, x right along robot -y, y down along robot -z.
    R_base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    return make_transform(rot_z(yaw) @ R_base, np.asarray(pos, dtype=float))


def make_layout():
    return {
        1: {"position": [3.0, 0.0, 1.0], "quaternion": TAG_QUAT},
        2: {"position": [3.0, 1.2, 1.4], "quaternion": TAG_QUAT},
    }


def project(layout, T_fr, T_rc):
    T_fc = T_fr @ T_rc
    R_cf = T_fc[:3, :3].T
    t_cf = -R_cf @ T_fc[:3, 3]
    out = {}
    for tid, pose in layout.items():
        fc = tag_corners_from_pose(pose["position"], pose["quaternion"], TAG_SIZE)
        cam = fc @ R_cf.T + t_cf
        assert np.all(cam[:, 2] > 0.1)
        u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
        v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
        out[tid] = np.stack([u, v], axis=1)
    return out


def test_quat_roundtrip():
    R = quat_to_rot(TAG_QUAT)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.allclose(R @ np.array([0, 0, 1.0]), [-1, 0, 0])


def test_solve_robot_pose_two_tags():
    layout = make_layout()
    T_rc = camera_mount()
    T_fr = make_transform(rot_z(0.05), np.array([0.5, 0.1, 0.0]))
    projected = project(layout, T_fr, T_rc)
    for pts in projected.values():
        assert pts[:, 0].min() > 0 and pts[:, 0].max() < 640
        assert pts[:, 1].min() > 0 and pts[:, 1].max() < 480

    detections = [{"id": tid, "corners": pts} for tid, pts in projected.items()]
    res = solve_robot_pose(detections, K, DIST, layout, TAG_SIZE, T_rc)
    assert res["ok"]
    assert res["n_tags"] == 2
    assert not res["ambiguous"]
    assert abs(res["x"] - 0.5) < 0.01
    assert abs(res["y"] - 0.1) < 0.01
    assert abs(res["theta"] - 0.05) < 0.01
    assert res["reproj_rms_px"] < 0.1
    assert res["covariance"].shape == (3, 3)


def test_single_tag_pose_is_flagged_ambiguous():
    layout = {1: make_layout()[1]}
    T_rc = camera_mount()
    T_fr = make_transform(rot_z(0.0), np.array([0.4, 0.0, 0.0]))
    projected = project(layout, T_fr, T_rc)
    detections = [{"id": 1, "corners": projected[1]}]
    res = solve_robot_pose(detections, K, DIST, layout, TAG_SIZE, T_rc)
    assert res["ok"]
    assert res["n_tags"] == 1
    assert res["ambiguous"]
    assert abs(res["x"] - 0.4) < 0.05
    assert abs(res["theta"]) < 0.05


def test_solve_rejects_unknown_tags():
    res = solve_robot_pose(
        [{"id": 99, "corners": np.zeros((4, 2))}], K, DIST, make_layout(), TAG_SIZE,
        camera_mount(),
    )
    assert not res["ok"]


def test_ekf_converges_with_noisy_vision():
    rng = np.random.default_rng(0)
    f = PoseFilter(x=0.0, y=0.0, theta=0.0, t0=0.0)
    dt, vx = 0.02, 0.5
    R = np.diag([0.03 ** 2, 0.03 ** 2, 0.02 ** 2])
    t = 0.0
    for k in range(150):
        t += dt
        f.predict_to(t, vx=vx)
        if k % 5 == 0:
            truth = np.array([vx * t, 0.0, 0.0])
            z = truth + rng.normal(0.0, [0.03, 0.03, 0.02])
            res = f.update(t, z, R)
            assert res["accepted"]
    truth = np.array([vx * t, 0.0, 0.0])
    err = np.abs(f.state - truth)
    assert err.max() < 0.1


def test_latency_compensated_out_of_order_update():
    f = PoseFilter(x=0.0, y=0.0, theta=0.0, t0=0.0, P0=np.eye(3))
    f.predict_to(1.0, vx=1.0)
    assert abs(f.state[0] - 1.0) < 1e-9
    res = f.update(0.5, [0.5, 0.3, 0.0], np.diag([0.05 ** 2] * 3))
    assert res["accepted"]
    assert f.time == 1.0
    s = f.state
    assert abs(s[0] - 1.0) < 0.05
    assert abs(s[1] - 0.3) < 0.05


def test_outlier_rejected():
    f = PoseFilter(x=1.0, y=2.0, theta=0.0, t0=0.0)
    f.predict_to(0.1)
    res = f.update(0.1, [10.0, 10.0, 0.0], np.eye(3) * 0.01)
    assert not res["accepted"]
    assert np.allclose(f.state, [1.0, 2.0, 0.0])


def test_multi_camera_fusion():
    rng = np.random.default_rng(1)
    fusion = MultiCameraFusion(x=0.0, y=0.0, theta=0.0, t0=0.0)
    dt, vx = 0.02, 0.4
    R = np.diag([0.04 ** 2, 0.04 ** 2, 0.03 ** 2])
    t = 0.0
    for k in range(100):
        t += dt
        fusion.motion(t, vx=vx)
        if k % 5 == 0:
            truth = np.array([vx * t, 0.0, 0.0])
            cam = "front" if (k // 5) % 2 == 0 else "left"
            fusion.observe(cam, t, truth + rng.normal(0.0, [0.04, 0.04, 0.03]), R)
    assert fusion.accepted == 20
    assert fusion.rejected == 0
    assert np.abs(fusion.state - np.array([vx * t, 0.0, 0.0])).max() < 0.1
    d = cross_camera_residual([1.0, 2.0, 0.1], [1.0, 2.0, 0.2])
    assert abs(d[2] + 0.1) < 1e-9
