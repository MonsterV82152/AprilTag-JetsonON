"""Synthetic field simulation for Phase 3 (F1): render a 4-camera robot in a
tagged room, then run detection -> per-camera pose -> fusion end-to-end.
"""
import json
from pathlib import Path

import cv2
import numpy as np

try:
    from harness.synth import _dictionary, _marker_image
except ImportError:  # pragma: no cover - script mode
    from synth import _dictionary, _marker_image  # type: ignore

from .fuse import MultiCameraFusion
from .pose import (
    make_transform,
    quat_to_rot,
    solve_robot_pose,
    tag_corners_from_pose,
)

SQ = float(np.sqrt(0.5))

# Tag faces: quaternions rotating tag +z (out of face) to the given field axis.
FACING = {
    "-x": [SQ, 0.0, -SQ, 0.0],
    "+x": [SQ, 0.0, SQ, 0.0],
    "-y": [SQ, SQ, 0.0, 0.0],
    "+y": [SQ, -SQ, 0.0, 0.0],
}

CAMERA_POS = {
    "front": (0.30, 0.0, 0.70),
    "left": (0.0, 0.30, 0.70),
    "back": (-0.30, 0.0, 0.70),
    "right": (0.0, -0.30, 0.70),
}
CAMERA_YAW = {
    "front": 0.0,
    "left": np.pi / 2,
    "back": np.pi,
    "right": -np.pi / 2,
}


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def field_layout():
    """Eight tag36h11 tags around a 6m x 4m room, facing inward."""
    z = 1.2
    tags = [
        (1, [3.0, -0.8, z], "-x"),
        (2, [3.0, 0.8, z], "-x"),
        (3, [-3.0, -0.8, z], "+x"),
        (4, [-3.0, 0.8, z], "+x"),
        (5, [-0.8, 2.0, z], "-y"),
        (6, [0.8, 2.0, z], "-y"),
        (7, [-0.8, -2.0, z], "+y"),
        (8, [0.8, -2.0, z], "+y"),
    ]
    return {
        tid: {"position": pos, "quaternion": FACING[face]}
        for tid, pos, face in tags
    }


def make_camera_mounts():
    R_base = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    return {
        name: make_transform(
            rot_z(CAMERA_YAW[name]) @ R_base,
            np.asarray(CAMERA_POS[name], dtype=float),
        )
        for name in CAMERA_POS
    }


def make_intrinsics(width, height):
    f = 1.05 * min(width, height)
    return np.array(
        [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def render_view(layout, tag_size, K, width, height, T_fr, T_rc, rng,
                dic=None, marker_cache=None):
    if dic is None:
        dic = _dictionary()
    if marker_cache is None:
        marker_cache = {}
    T_fc = T_fr @ T_rc
    R_fc = T_fc[:3, :3]
    t_fc = T_fc[:3, 3]
    R_cf = R_fc.T
    t_cf = -R_cf @ t_fc

    base = float(rng.integers(90, 150))
    gy, gx = np.mgrid[0:height, 0:width].astype(np.float32)
    img = (
        base
        + (gx / max(width - 1, 1) - 0.5) * rng.uniform(-20, 20)
        + (gy / max(height - 1, 1) - 0.5) * rng.uniform(-20, 20)
        + rng.normal(0.0, 1.5, (height, width))
    )
    canvas = np.clip(img, 0, 255).astype(np.uint8)

    for tid, pose in layout.items():
        pos = np.asarray(pose["position"], dtype=float)
        normal = quat_to_rot(pose["quaternion"]) @ np.array([0.0, 0.0, 1.0])
        if float(np.dot(normal, t_fc - pos)) <= 0.05:
            continue  # tag facing away from the camera
        corners_f = tag_corners_from_pose(pos, pose["quaternion"], tag_size)
        cam = corners_f @ R_cf.T + t_cf
        if np.any(cam[:, 2] <= 0.1):
            continue
        u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
        v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
        pts = np.stack([u, v], axis=1)
        if (
            pts[:, 0].min() < 1
            or pts[:, 0].max() > width - 2
            or pts[:, 1].min() < 1
            or pts[:, 1].max() > height - 2
        ):
            continue
        if tid not in marker_cache:
            marker_cache[tid] = _marker_image(dic, tid)
        padded, src, _ = marker_cache[tid]
        H = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
        warped = cv2.warpPerspective(
            padded, H, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        mask = cv2.warpPerspective(
            np.full(padded.shape, 255, np.uint8), H, (width, height),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        sel = mask > 0
        canvas[sel] = warped[sel]
    return canvas


def simulate_dataset(out_dir, frames=10, dt=0.1, width=640, height=480,
                     tag_size=0.1651, seed=0, speed=0.5, omega=0.15):
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    K = make_intrinsics(width, height)
    layout = field_layout()
    mounts = make_camera_mounts()
    rng = np.random.default_rng(seed)
    dic = _dictionary()
    cache = {}

    records = []
    x = y = theta = 0.0
    for i in range(frames):
        t = i * dt
        T_fr = make_transform(rot_z(theta), np.array([x, y, 0.0]))
        cams = {}
        for name, T_rc in mounts.items():
            img = render_view(layout, tag_size, K, width, height, T_fr, T_rc,
                              rng, dic=dic, marker_cache=cache)
            fn = f"frames/{i:03d}_{name}.png"
            cv2.imwrite(str(out / fn), img)
            cams[name] = fn
        records.append({"frame": i, "t": t, "robot": [x, y, theta], "cameras": cams})
        x += speed * np.cos(theta) * dt
        y += speed * np.sin(theta) * dt
        theta += omega * dt

    meta = {
        "camera": {
            "width": width,
            "height": height,
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        },
        "tag_size_m": tag_size,
        "layout": {str(k): v for k, v in layout.items()},
        "mounts": {name: T.tolist() for name, T in mounts.items()},
        "frames": records,
    }
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta_path


def run_fusion_simulation(meta_path, lib_path, latency_s=0.0, speed=0.5,
                          omega=0.15, frame_dt=0.02, max_detections=64):
    """Detect, solve per-camera poses, and fuse along the simulated trajectory."""
    try:
        from harness.atj import Detector
    except ImportError:  # pragma: no cover
        from atj import Detector  # type: ignore

    meta_path = Path(meta_path)
    meta = json.loads(meta_path.read_text())
    base = meta_path.parent
    cam = meta["camera"]
    width, height = int(cam["width"]), int(cam["height"])
    K = np.array(
        [[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]], [0.0, 0.0, 1.0]]
    )
    layout = {int(k): v for k, v in meta["layout"].items()}
    mounts = {name: np.asarray(T, dtype=float) for name, T in meta["mounts"].items()}
    tag_size = float(meta["tag_size_m"])

    fusion = MultiCameraFusion(x=0.0, y=0.0, theta=0.0, t0=0.0)
    observations = 0
    solved = 0
    errors_pos = []
    errors_yaw = []
    cur_t = 0.0

    def advance_to(t_target):
        nonlocal cur_t
        while cur_t + 1e-12 < t_target:
            step = min(frame_dt, t_target - cur_t)
            s = fusion.state
            vx = speed * np.cos(s[2])
            vy = speed * np.sin(s[2])
            cur_t += step
            fusion.motion(cur_t, vx, vy, omega)

    with Detector(lib_path, max_detections=max_detections) as det:
        for rec in meta["frames"]:
            t = float(rec["t"])
            advance_to(t)
            for name, fn in rec["cameras"].items():
                img = cv2.imread(str(base / fn), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise FileNotFoundError(base / fn)
                dets = det.detect(img, frame_id=rec["frame"], timestamp_ns=int(t * 1e9))
                if not dets:
                    continue
                obs = solve_robot_pose(
                    dets, K, np.zeros(5), layout, tag_size, mounts[name]
                )
                if not obs.get("ok"):
                    continue
                solved += 1
                observations += 1
                t_obs = max(0.0, t - latency_s)
                fusion.observe(
                    name, t_obs, [obs["x"], obs["y"], obs["theta"]], obs["covariance"]
                )
            truth = rec["robot"]
            est = fusion.state
            errors_pos.append(float(np.hypot(est[0] - truth[0], est[1] - truth[1])))
            dyaw = float((est[2] - truth[2] + np.pi) % (2 * np.pi) - np.pi)
            errors_yaw.append(abs(dyaw))

    return {
        "frames": len(meta["frames"]),
        "solved": solved,
        "observations": observations,
        "accepted": fusion.accepted,
        "rejected": fusion.rejected,
        "max_pos_error_m": float(max(errors_pos)),
        "mean_pos_error_m": float(np.mean(errors_pos)),
        "max_yaw_error_rad": float(max(errors_yaw)),
        "mean_yaw_error_rad": float(np.mean(errors_yaw)),
        "final_state": [float(v) for v in fusion.state],
    }
