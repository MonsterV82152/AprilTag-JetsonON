import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
for _p in (str(TOOLS), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REF_LIB = ROOT / "build" / "src" / "detector" / "reference" / "libatj_reference.so"
DECODE_LIB = ROOT / "build" / "src" / "detector" / "custom" / "libatj_custom.so"
CUSTOM_DETECTOR_LIB = (
    ROOT / "build" / "src" / "detector" / "custom" / "libatj_custom_detector.so"
)
JNI_LIB = ROOT / "build" / "src" / "integration" / "jni" / "libatj_jni.so"


@pytest.fixture(scope="session")
def reference_lib():
    if not REF_LIB.exists():
        pytest.skip(f"build the project first: {REF_LIB} missing")
    return REF_LIB


@pytest.fixture(scope="session")
def decode_lib():
    if not DECODE_LIB.exists():
        pytest.skip(f"build the project first: {DECODE_LIB} missing")
    return DECODE_LIB


@pytest.fixture(scope="session")
def custom_detector_lib():
    if not CUSTOM_DETECTOR_LIB.exists():
        pytest.skip(f"build the project first: {CUSTOM_DETECTOR_LIB} missing")
    return CUSTOM_DETECTOR_LIB
