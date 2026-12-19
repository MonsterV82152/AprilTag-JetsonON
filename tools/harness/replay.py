"""Run an atj detector plugin over a dataset and write detections JSON."""
import argparse
import json
import time
from pathlib import Path

import cv2

try:
    from harness.atj import Detector
except ImportError:  # running as a script
    from atj import Detector


def run_replay(labels_path, lib_path, out_path, max_detections=64):
    labels_path = Path(labels_path)
    labels = json.loads(labels_path.read_text())
    base = labels_path.parent
    frames_out = []
    with Detector(lib_path, max_detections=max_detections) as det:
        for rec in labels["frames"]:
            img = cv2.imread(str(base / rec["file"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(base / rec["file"])
            t0 = time.perf_counter_ns()
            dets = det.detect(
                img,
                frame_id=rec["frame"],
                timestamp_ns=rec.get("timestamp_ns", 0),
            )
            t1 = time.perf_counter_ns()
            frames_out.append(
                {
                    "frame": rec["frame"],
                    "latency_ms": (t1 - t0) / 1e6,
                    "detections": [
                        {
                            "id": d["id"],
                            "corners": d["corners"].tolist(),
                            "decision_margin": d["decision_margin"],
                            "hamming": d["hamming"],
                        }
                        for d in dets
                    ],
                }
            )
    result = {"detector": str(lib_path), "frames": frames_out}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result))
    return result


def main():
    ap = argparse.ArgumentParser(description="Replay a detector over a dataset.")
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-detections", type=int, default=64)
    args = ap.parse_args()
    run_replay(args.labels, args.lib, args.out, args.max_detections)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
