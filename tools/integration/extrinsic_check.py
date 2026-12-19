"""Cross-camera extrinsic consistency check (Phase 2, I1).

Given per-frame, per-camera tag detections and a field tag layout, solve each
camera's robot pose independently and compare cameras pairwise. A wrong mount
(e.g. camera_in_robot transform) shows up as a large cross-camera residual.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from fusion.pose import solve_robot_pose

from .config import camera_matrix, distortion, robot_to_camera


def check_extrinsics(frames, config, tag_layout, tag_size=None,
                     pos_tol_m=0.05, yaw_tol_rad=0.05):
    """frames: [{"t": float, "cameras": {name: [{"id", "corners"}]}}]

    Returns a report with per-frame per-camera poses, pairwise residuals, and
    an overall ok flag.
    """
    tag_size = float(config["tag_size_m"] if tag_size is None else tag_size)
    cams = {c["name"]: c for c in config["cameras"]}
    out_frames = []
    all_pairs = []
    max_pos = 0.0
    max_yaw = 0.0

    for frec in frames:
        poses = {}
        for name, dets in frec.get("cameras", {}).items():
            if name not in cams or not dets:
                continue
            cam = cams[name]
            res = solve_robot_pose(
                dets,
                camera_matrix(cam),
                distortion(cam),
                tag_layout,
                tag_size,
                robot_to_camera(cam),
            )
            if res.get("ok"):
                poses[name] = res

        names = sorted(poses)
        fpairs = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                pa, pb = poses[a], poses[b]
                dpos = float(np.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"]))
                dyaw = float(
                    abs((pa["theta"] - pb["theta"] + np.pi) % (2 * np.pi) - np.pi)
                )
                pair = {"a": a, "b": b, "pos_m": dpos, "yaw_rad": dyaw}
                fpairs.append(pair)
                all_pairs.append(pair)
                max_pos = max(max_pos, dpos)
                max_yaw = max(max_yaw, dyaw)
        out_frames.append(
            {
                "t": frec.get("t", 0.0),
                "poses": {
                    k: {
                        "x": v["x"],
                        "y": v["y"],
                        "theta": v["theta"],
                        "n_tags": v["n_tags"],
                    }
                    for k, v in poses.items()
                },
                "pairs": fpairs,
            }
        )

    return {
        "frames": out_frames,
        "pairs": all_pairs,
        "n_pairs": len(all_pairs),
        "max_pos_residual_m": max_pos,
        "max_yaw_residual_rad": max_yaw,
        "ok": bool(
            len(all_pairs) > 0
            and max_pos <= pos_tol_m
            and max_yaw <= yaw_tol_rad
        ),
    }


def main():
    ap = argparse.ArgumentParser(description="Check cross-camera extrinsics.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--layout", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--max-pos", type=float, default=0.05)
    ap.add_argument("--max-yaw", type=float, default=0.05)
    args = ap.parse_args()
    from .config import load_config

    cfg = load_config(args.config)
    layout = {int(k): v for k, v in json.loads(args.layout.read_text()).items()}
    frames = json.loads(args.frames.read_text())
    report = check_extrinsics(frames, cfg, layout, pos_tol_m=args.max_pos,
                              yaw_tol_rad=args.max_yaw)
    print(
        f"pairs={report['n_pairs']} max_pos={report['max_pos_residual_m']:.4f} m "
        f"max_yaw={report['max_yaw_residual_rad']:.4f} rad ok={report['ok']}"
    )
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
