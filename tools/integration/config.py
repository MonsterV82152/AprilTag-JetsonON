"""Robot vision configuration loader/validator (Phase 2, I1).

The JSON shape is docs/schemas/robot_config.schema.json.
"""
import json
import math
from pathlib import Path

import numpy as np

CAMERA_NAMES = ("front", "back", "left", "right")
TAG_FAMILY = "tag36h11"


class ConfigError(ValueError):
    pass


def _num(v, what, *, positive=False, nonneg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{what} must be a number")
    f = float(v)
    if not math.isfinite(f):
        raise ConfigError(f"{what} must be finite")
    if positive and f <= 0:
        raise ConfigError(f"{what} must be > 0")
    if nonneg and f < 0:
        raise ConfigError(f"{what} must be >= 0")
    return f


def _int(v, what, *, positive=True):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{what} must be an integer")
    if positive and v <= 0:
        raise ConfigError(f"{what} must be > 0")
    return int(v)


def validate_config(doc):
    if not isinstance(doc, dict):
        raise ConfigError("config must be an object")
    if "tag_size_m" not in doc:
        raise ConfigError("tag_size_m is required")
    out = {"tag_size_m": _num(doc["tag_size_m"], "tag_size_m", positive=True)}
    family = doc.get("tag_family", TAG_FAMILY)
    if family != TAG_FAMILY:
        raise ConfigError(f"unsupported tag_family: {family!r}")
    out["tag_family"] = family

    cams = doc.get("cameras")
    if not isinstance(cams, list) or not cams:
        raise ConfigError("cameras must be a non-empty list")
    names = set()
    out_cams = []
    for i, c in enumerate(cams):
        ctx = f"cameras[{i}]"
        if not isinstance(c, dict):
            raise ConfigError(f"{ctx} must be an object")
        name = c.get("name")
        if name not in CAMERA_NAMES:
            raise ConfigError(f"{ctx}.name must be one of {CAMERA_NAMES}")
        if name in names:
            raise ConfigError(f"duplicate camera name: {name}")
        names.add(name)
        width = _int(c.get("width"), f"{ctx}.width")
        height = _int(c.get("height"), f"{ctx}.height")

        intr = c.get("intrinsics")
        if not isinstance(intr, dict):
            raise ConfigError(f"{ctx}.intrinsics must be an object")
        for k in ("fx", "fy", "cx", "cy"):
            if k not in intr:
                raise ConfigError(f"{ctx}.intrinsics.{k} is required")
        fx = _num(intr["fx"], f"{ctx}.intrinsics.fx", positive=True)
        fy = _num(intr["fy"], f"{ctx}.intrinsics.fy", positive=True)
        cx = _num(intr["cx"], f"{ctx}.intrinsics.cx")
        cy = _num(intr["cy"], f"{ctx}.intrinsics.cy")
        dist_raw = intr.get("distortion", [])
        if not isinstance(dist_raw, list):
            raise ConfigError(f"{ctx}.intrinsics.distortion must be a list")
        dist = [
            _num(v, f"{ctx}.intrinsics.distortion[{j}]")
            for j, v in enumerate(dist_raw)
        ]

        cin = c.get("camera_in_robot")
        if not isinstance(cin, dict):
            raise ConfigError(f"{ctx}.camera_in_robot must be an object")
        mat = cin.get("matrix")
        if not isinstance(mat, list) or len(mat) != 16:
            raise ConfigError(f"{ctx}.camera_in_robot.matrix must have 16 numbers")
        vals = [
            _num(v, f"{ctx}.camera_in_robot.matrix[{j}]")
            for j, v in enumerate(mat)
        ]
        T = np.array(vals, dtype=float).reshape(4, 4)
        if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ConfigError(f"{ctx}.camera_in_robot.matrix last row must be [0,0,0,1]")
        R = T[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-3):
            raise ConfigError(f"{ctx}.camera_in_robot rotation is not orthonormal")
        if abs(float(np.linalg.det(R)) - 1.0) > 1e-3:
            raise ConfigError(f"{ctx}.camera_in_robot rotation must have det +1")

        cam = {
            "name": name,
            "width": width,
            "height": height,
            "intrinsics": {
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "distortion": dist,
            },
            "camera_in_robot": {"matrix": vals},
        }
        for key in ("usb_path", "serial"):
            if key in c:
                if not isinstance(c[key], str):
                    raise ConfigError(f"{ctx}.{key} must be a string")
                cam[key] = c[key]
        if "fps" in c:
            cam["fps"] = _int(c["fps"], f"{ctx}.fps")
        if "exposure_ms" in c:
            cam["exposure_ms"] = _num(c["exposure_ms"], f"{ctx}.exposure_ms", nonneg=True)
        out_cams.append(cam)
    out["cameras"] = out_cams
    return out


def load_config(path):
    return validate_config(json.loads(Path(path).read_text()))


def save_config(doc, path):
    validated = validate_config(doc)
    Path(path).write_text(json.dumps(validated, indent=1))
    return validated


def camera_matrix(cam):
    intr = cam["intrinsics"]
    return np.array(
        [
            [intr["fx"], 0.0, intr["cx"]],
            [0.0, intr["fy"], intr["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def distortion(cam):
    d = cam["intrinsics"].get("distortion") or []
    return np.array(d, dtype=float) if d else np.zeros(5)


def robot_to_camera(cam):
    return np.array(cam["camera_in_robot"]["matrix"], dtype=float).reshape(4, 4)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def default_robot_config(width=1280, height=800, fps=120, exposure_ms=5.0,
                         tag_size_m=0.1651):
    """Four side-mounted cameras with generic intrinsics and mounts."""
    f = 1.05 * min(width, height)
    R_base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    mounts = {
        "front": ((0.30, 0.0, 0.70), 0.0),
        "left": ((0.0, 0.30, 0.70), np.pi / 2.0),
        "back": ((-0.30, 0.0, 0.70), np.pi),
        "right": ((0.0, -0.30, 0.70), -np.pi / 2.0),
    }
    cams = []
    for name, (pos, yaw) in mounts.items():
        T = np.eye(4)
        T[:3, :3] = _rot_z(yaw) @ R_base
        T[:3, 3] = pos
        cams.append(
            {
                "name": name,
                "width": width,
                "height": height,
                "fps": fps,
                "exposure_ms": exposure_ms,
                "intrinsics": {
                    "fx": float(f),
                    "fy": float(f),
                    "cx": width / 2.0,
                    "cy": height / 2.0,
                    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                },
                "camera_in_robot": {"matrix": T.reshape(-1).tolist()},
            }
        )
    return validate_config(
        {"tag_size_m": tag_size_m, "tag_family": TAG_FAMILY, "cameras": cams}
    )
