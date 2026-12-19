"""Detector evaluation matrix across synthetic conditions (Phase 1 harness)."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

try:
    from harness.replay import run_replay
    from harness.score import score_dataset
    from harness.synth import generate_dataset
except ImportError:  # script mode
    from replay import run_replay  # type: ignore
    from score import score_dataset  # type: ignore
    from synth import generate_dataset  # type: ignore

CONDITIONS = {
    "baseline": dict(width=640, height=480, max_tags=2, min_dist=1.2,
                     max_dist=3.5, noise_sigma=2.0, blur_sigma=0.0),
    "far": dict(width=640, height=480, max_tags=1, min_dist=3.5, max_dist=5.5,
                noise_sigma=2.0, blur_sigma=0.0),
    "noisy": dict(width=640, height=480, max_tags=2, min_dist=1.2,
                  max_dist=3.5, noise_sigma=10.0, blur_sigma=0.0),
    "blur": dict(width=640, height=480, max_tags=2, min_dist=1.2,
                 max_dist=3.5, noise_sigma=2.0, blur_sigma=1.0),
}


def _aggregate(reports):
    gt = sum(r["n_gt_tags"] for r in reports)
    matched = sum(r["matched"] for r in reports)
    false_ids = sum(r["false_ids"] for r in reports)
    false_pos = sum(r["false_positives"] for r in reports)
    errs = [r["corner_error_mean_px"] for r in reports
            if r["corner_error_mean_px"] is not None]
    lats = [r["latency_median_ms"] for r in reports
            if r["latency_median_ms"] is not None]
    return {
        "tags": gt,
        "matched": matched,
        "recall": matched / gt if gt else 1.0,
        "false_ids": false_ids,
        "false_positives": false_pos,
        "corner_error_mean_px": float(np.mean(errs)) if errs else None,
        "latency_median_ms": float(np.median(lats)) if lats else None,
    }


def run_matrix(lib_path, frames=8, seeds=(0, 1), conditions=None, workdir=None):
    conditions = conditions or CONDITIONS
    rows = []
    for cond_name, params in conditions.items():
        reports = []
        for seed in seeds:
            base = Path(workdir) if workdir else Path(tempfile.mkdtemp())
            ds = base / f"{cond_name}_{seed}"
            labels_path = generate_dataset(ds, frames=frames, seed=seed, **params)
            labels = json.loads(labels_path.read_text())
            det = run_replay(labels_path, lib_path, ds / "detections.json")
            reports.append(score_dataset(labels, det))
        agg = _aggregate(reports)
        agg["condition"] = cond_name
        rows.append(agg)
    return rows


def format_table(rows):
    lines = [
        "| condition | tags | recall | false_ids | corner_err_px | latency_ms |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        ce = f"{r['corner_error_mean_px']:.2f}" if r["corner_error_mean_px"] is not None else "-"
        lat = f"{r['latency_median_ms']:.2f}" if r["latency_median_ms"] is not None else "-"
        lines.append(
            f"| {r['condition']} | {r['tags']} | {r['recall']:.3f} | "
            f"{r['false_ids']} | {ce} | {lat} |"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Evaluate a detector across conditions.")
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    conds = {k: CONDITIONS[k] for k in args.conditions}
    rows = run_matrix(args.lib, frames=args.frames, seeds=args.seeds,
                      conditions=conds)
    print(format_table(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
