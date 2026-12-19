import json
import subprocess

from conftest import ROOT
from harness.replay import run_replay
from harness.score import print_report, score_dataset
from harness.synth import generate_dataset


def test_adaptive_binarize_matches_cpu():
    exe = ROOT / "build" / "tools" / "binarize_test"
    if not exe.exists():
        import pytest

        pytest.skip("build the project first: binarize_test missing")
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS" in run.stdout


def test_component_labeling_matches_cpu():
    exe = ROOT / "build" / "tools" / "cc_label_test"
    if not exe.exists():
        import pytest

        pytest.skip("build the project first: cc_label_test missing")
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS" in run.stdout


def test_custom_detector_on_synthetic_dataset(tmp_path, custom_detector_lib):
    ds = tmp_path / "ds"
    labels_path = generate_dataset(
        ds, frames=8, seed=3, width=640, height=480, max_tags=2,
        min_dist=1.2, max_dist=3.5,
    )
    labels = json.loads(labels_path.read_text())
    det = run_replay(labels_path, custom_detector_lib, ds / "detections.json")
    report = score_dataset(labels, det)
    print_report(report)

    assert report["false_ids"] == 0
    assert report["false_positives"] == 0
    assert report["recall"] >= 0.9
    assert report["corner_error_mean_px"] < 2.0
