import copy
import json

import cv2
import numpy as np
import pytest

from fusion.sim import simulate_dataset
from harness.atj import Detector
from integration.config import (
    ConfigError,
    camera_matrix,
    default_robot_config,
    distortion,
    load_config,
    robot_to_camera,
    save_config,
    validate_config,
)
from integration.extrinsic_check import check_extrinsics


def test_default_config_roundtrip(tmp_path):
    cfg = default_robot_config()
    path = tmp_path / "robot_config.json"
    save_config(cfg, path)
    loaded = load_config(path)
    names = [c["name"] for c in loaded["cameras"]]
    assert set(names) == {"front", "back", "left", "right"}
    for cam in loaded["cameras"]:
        assert camera_matrix(cam).shape == (3, 3)
        assert distortion(cam).shape == (5,)
        T = robot_to_camera(cam)
        assert T.shape == (4, 4)
        assert np.allclose(T[3], [0, 0, 0, 1])
        R = T[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert abs(np.linalg.det(R) - 1.0) < 1e-6


def test_invalid_configs_rejected():
    good = default_robot_config()

    bad = copy.deepcopy(good)
    bad["cameras"][1]["name"] = "front"
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    bad["cameras"][0]["camera_in_robot"]["matrix"] = [0.0] * 15
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    bad["cameras"][0]["camera_in_robot"]["matrix"][0] = 2.0
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    del bad["tag_size_m"]
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    bad["tag_size_m"] = -1.0
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    bad["cameras"][0]["name"] = "top"
    with pytest.raises(ConfigError):
        validate_config(bad)

    bad = copy.deepcopy(good)
    bad["cameras"][0]["intrinsics"]["fx"] = float("nan")
    with pytest.raises(ConfigError):
        validate_config(bad)


def _config_from_meta(meta):
    cam = meta["camera"]
    cams = []
    for name, T in meta["mounts"].items():
        cams.append(
            {
                "name": name,
                "width": int(cam["width"]),
                "height": int(cam["height"]),
                "intrinsics": {
                    "fx": cam["fx"],
                    "fy": cam["fy"],
                    "cx": cam["cx"],
                    "cy": cam["cy"],
                },
                "camera_in_robot": {
                    "matrix": np.asarray(T, dtype=float).reshape(-1).tolist()
                },
            }
        )
    return validate_config({"tag_size_m": meta["tag_size_m"], "cameras": cams})


def _detect_frames(meta_path, meta, lib_path):
    base = meta_path.parent
    frames = []
    with Detector(lib_path) as det:
        for rec in meta["frames"]:
            cams = {}
            for name, fn in rec["cameras"].items():
                img = cv2.imread(str(base / fn), cv2.IMREAD_GRAYSCALE)
                dets = det.detect(img)
                cams[name] = [
                    {"id": d["id"], "corners": d["corners"].tolist()} for d in dets
                ]
            frames.append({"t": rec["t"], "cameras": cams})
    return frames


def test_extrinsic_check_flags_bad_mount(tmp_path, reference_lib):
    meta_path = simulate_dataset(tmp_path / "sim", frames=6, seed=0)
    meta = json.loads(meta_path.read_text())
    cfg = _config_from_meta(meta)
    frames = _detect_frames(meta_path, meta, reference_lib)
    layout = {int(k): v for k, v in meta["layout"].items()}

    report = check_extrinsics(frames, cfg, layout, pos_tol_m=0.25, yaw_tol_rad=0.05)
    assert report["n_pairs"] >= 10
    assert report["max_pos_residual_m"] < 0.25
    assert report["max_yaw_residual_rad"] < 0.05
    assert report["ok"]

    bad = copy.deepcopy(cfg)
    bad["cameras"][0]["camera_in_robot"]["matrix"][3] += 0.50
    bad_report = check_extrinsics(
        frames, validate_config(bad), layout, pos_tol_m=0.25, yaw_tol_rad=0.05
    )
    assert not bad_report["ok"]
    assert bad_report["max_pos_residual_m"] > 0.3
