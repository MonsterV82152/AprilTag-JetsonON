import json
import shutil
import subprocess

import cv2
import pytest

from conftest import JNI_LIB, ROOT
from harness.synth import generate_dataset


def test_jni_bridge_detects_tag(tmp_path):
    java = shutil.which("java")
    javac = shutil.which("javac")
    if not java or not javac:
        pytest.skip("JDK not available in this environment")
    if not JNI_LIB.exists():
        pytest.skip(f"build the project first: {JNI_LIB} missing")

    ds = tmp_path / "ds"
    labels_path = generate_dataset(
        ds, frames=1, seed=1, width=640, height=480, max_tags=1,
        min_dist=1.2, max_dist=2.5,
    )
    labels = json.loads(labels_path.read_text())
    tags = labels["frames"][0]["tags"]
    assert tags, "synthetic frame has no tags"
    tag_id = tags[0]["id"]

    img = cv2.imread(str(ds / labels["frames"][0]["file"]), cv2.IMREAD_GRAYSCALE)
    assert img is not None
    raw = tmp_path / "frame.raw"
    raw.write_bytes(img.tobytes())

    classes = tmp_path / "classes"
    classes.mkdir()
    sources = sorted((ROOT / "src" / "integration" / "java").rglob("*.java"))
    cp = subprocess.run(
        [javac, "-d", str(classes), *[str(s) for s in sources]],
        capture_output=True, text=True,
    )
    assert cp.returncode == 0, cp.stderr

    run = subprocess.run(
        [java, f"-Djava.library.path={JNI_LIB.parent}", "-cp", str(classes),
         "atjtest.AtjBridgeSmoke", str(raw), str(img.shape[1]), str(img.shape[0]),
         str(tag_id)],
        capture_output=True, text=True,
    )
    assert run.returncode == 0, f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    assert "PASS" in run.stdout
