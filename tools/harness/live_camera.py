"""Live USB camera -> detector loop for bring-up (Phase 1/2)."""
import argparse
import time

import cv2
import numpy as np

try:
    from harness.atj import Detector
except ImportError:  # script mode
    from atj import Detector  # type: ignore


def main():
    ap = argparse.ArgumentParser(description="Benchmark a detector on a live camera.")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--save", type=str, default=None)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit("cannot open camera")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = cap.get(cv2.CAP_PROP_FPS)

    det = Detector(args.lib)
    for _ in range(args.warmup):
        ok, frame = cap.read()
        if not ok or frame is None:
            raise SystemExit("camera read failed during warmup")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det.detect(gray)

    cap_ms, det_ms = [], []
    total_dets = 0
    shapes = set()
    brightness = []
    t0 = time.perf_counter()
    read_failures = 0
    for i in range(args.frames):
        c0 = time.perf_counter()
        ok, frame = cap.read()
        c1 = time.perf_counter()
        if not ok or frame is None:
            read_failures += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        d0 = time.perf_counter()
        dets = det.detect(gray)
        d1 = time.perf_counter()
        cap_ms.append((c1 - c0) * 1e3)
        det_ms.append((d1 - d0) * 1e3)
        total_dets += len(dets)
        shapes.add(gray.shape)
        brightness.append(float(gray.mean()))
        if args.save and i == args.frames // 2:
            cv2.imwrite(args.save, frame)
    elapsed = time.perf_counter() - t0
    cap.release()
    det.close()

    print(
        f"camera: {actual_w}x{actual_h} (reported {reported_fps:.1f} fps), "
        f"frames={len(det_ms)} failures={read_failures}, loop_fps={len(det_ms) / elapsed:.1f}"
    )
    if det_ms:
        print(
            f"capture_ms median={np.median(cap_ms):.2f}; "
            f"detect_ms median={np.median(det_ms):.2f} "
            f"p95={np.percentile(det_ms, 95):.2f} max={np.max(det_ms):.2f}"
        )
        print(
            f"shapes={sorted(shapes)} mean_brightness={np.mean(brightness):.1f} "
            f"detections={total_dets}"
        )


if __name__ == "__main__":
    main()
