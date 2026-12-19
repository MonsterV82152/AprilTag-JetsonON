import json

from harness.replay import run_replay
from harness.score import print_report, score_dataset
from harness.synth import generate_dataset


def test_synthetic_pipeline(tmp_path, reference_lib):
    ds = tmp_path / "ds"
    labels_path = generate_dataset(
        ds, frames=8, seed=3, width=640, height=480, max_tags=2,
        min_dist=1.2, max_dist=3.5,
    )
    labels = json.loads(labels_path.read_text())
    n_gt = sum(len(f["tags"]) for f in labels["frames"])
    assert n_gt > 0, "dataset has no tags to detect"

    det = run_replay(labels_path, reference_lib, ds / "detections.json")
    report = score_dataset(labels, det)
    print_report(report)

    assert report["false_ids"] == 0
    assert report["false_positives"] == 0
    assert report["recall"] >= 0.9
    assert report["corner_error_mean_px"] < 2.0
