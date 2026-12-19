"""Score detector output against dataset labels."""
import argparse
import json
from pathlib import Path

import numpy as np

SIZE_BUCKETS = [0, 16, 24, 32, 48, 64, 96, 1e9]


def _bucket_index(size_px):
    for i in range(len(SIZE_BUCKETS) - 1):
        if SIZE_BUCKETS[i] <= size_px < SIZE_BUCKETS[i + 1]:
            return i
    return len(SIZE_BUCKETS) - 2


def _cyclic_corner_error(gt_corners, det_corners):
    gt = np.asarray(gt_corners, dtype=np.float64)
    det = np.asarray(det_corners, dtype=np.float64)
    best = float("inf")
    for k in range(4):
        shifted = np.roll(det, k, axis=0)
        err = float(np.linalg.norm(shifted - gt, axis=1).max())
        if err < best:
            best = err
    return best


def score_dataset(labels, detections):
    det_by_frame = {rec["frame"]: rec for rec in detections["frames"]}
    n_gt = 0
    n_det = 0
    matched = 0
    false_positives = 0
    false_ids = 0
    corner_errors = []
    bucket_hit = [0] * (len(SIZE_BUCKETS) - 1)
    bucket_tot = [0] * (len(SIZE_BUCKETS) - 1)

    for frec in labels["frames"]:
        gt_tags = frec["tags"]
        drec = det_by_frame.get(frec["frame"], {"detections": [], "latency_ms": 0.0})
        dets = drec["detections"]
        n_gt += len(gt_tags)
        n_det += len(dets)
        gt_ids = {t["id"] for t in gt_tags}
        for d in dets:
            if d["id"] not in gt_ids:
                false_ids += 1

        used = [False] * len(dets)
        for t in gt_tags:
            bi = _bucket_index(t["size_px"])
            bucket_tot[bi] += 1
            best_j = None
            best_dist = float("inf")
            gt_c = np.asarray(t["corners"], dtype=np.float64)
            gt_center = gt_c.mean(axis=0)
            for j, d in enumerate(dets):
                if used[j] or d["id"] != t["id"]:
                    continue
                det_c = np.asarray(d["corners"], dtype=np.float64)
                dist = float(np.linalg.norm(det_c.mean(axis=0) - gt_center))
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
            if best_j is None:
                continue
            used[best_j] = True
            matched += 1
            bucket_hit[bi] += 1
            corner_errors.append(
                _cyclic_corner_error(t["corners"], dets[best_j]["corners"])
            )
        false_positives += used.count(False)

    latencies = [rec["latency_ms"] for rec in detections["frames"]]
    report = {
        "n_frames": len(labels["frames"]),
        "n_gt_tags": n_gt,
        "n_detections": n_det,
        "matched": matched,
        "recall": matched / n_gt if n_gt else 1.0,
        "false_positives": false_positives,
        "false_ids": false_ids,
        "corner_error_mean_px": float(np.mean(corner_errors)) if corner_errors else None,
        "corner_error_p95_px": float(np.percentile(corner_errors, 95)) if corner_errors else None,
        "corner_error_max_px": float(np.max(corner_errors)) if corner_errors else None,
        "latency_median_ms": float(np.median(latencies)) if latencies else None,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
        "latency_max_ms": float(np.max(latencies)) if latencies else None,
        "recall_by_size": {
            f"{SIZE_BUCKETS[i]:.0f}-{SIZE_BUCKETS[i+1] if SIZE_BUCKETS[i+1] < 1e8 else 'inf'}px": {
                "hit": bucket_hit[i],
                "total": bucket_tot[i],
                "recall": (bucket_hit[i] / bucket_tot[i]) if bucket_tot[i] else None,
            }
            for i in range(len(SIZE_BUCKETS) - 1)
            if bucket_tot[i] > 0
        },
    }
    return report


def print_report(report):
    print(
        f"frames={report['n_frames']} gt_tags={report['n_gt_tags']} "
        f"detections={report['n_detections']} matched={report['matched']}"
    )
    print(
        f"recall={report['recall']:.3f} false_ids={report['false_ids']} "
        f"false_positives={report['false_positives']}"
    )
    ce = report["corner_error_mean_px"]
    if ce is not None:
        print(
            f"corner_err px: mean={ce:.3f} p95={report['corner_error_p95_px']:.3f} "
            f"max={report['corner_error_max_px']:.3f}"
        )
    if report["latency_median_ms"] is not None:
        print(
            f"latency ms: median={report['latency_median_ms']:.3f} "
            f"p95={report['latency_p95_ms']:.3f} max={report['latency_max_ms']:.3f}"
        )
    for k, v in report["recall_by_size"].items():
        print(f"  size {k}: {v['hit']}/{v['total']} ({v['recall']:.2f})")


def main():
    ap = argparse.ArgumentParser(description="Score detections against labels.")
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--detections", required=True, type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--min-recall", type=float, default=None)
    ap.add_argument("--max-false-ids", type=int, default=None)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text())
    detections = json.loads(args.detections.read_text())
    report = score_dataset(labels, detections)
    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    ok = True
    if args.min_recall is not None and report["recall"] < args.min_recall:
        print(f"FAIL: recall {report['recall']:.3f} < {args.min_recall}")
        ok = False
    if args.max_false_ids is not None and report["false_ids"] > args.max_false_ids:
        print(f"FAIL: false_ids {report['false_ids']} > {args.max_false_ids}")
        ok = False
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
