import json

import numpy as np

from harness.atj import Detector
from harness.decode import Decoder
from harness.replay import run_replay
from harness.synth import _dictionary, _marker_image, generate_dataset


def _padded_corners(padded_shape, src):
    # Outer black square corners in padded-image coordinates.
    x0 = float(src[0, 0])
    y0 = float(src[0, 1])
    x1 = float(src[2, 0])
    y1 = float(src[2, 1])
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)


def test_decoder_all_ids_canonical(decode_lib):
    dec = Decoder(decode_lib)
    dic = _dictionary()
    for tid in range(587):
        padded, src, _ = _marker_image(dic, tid)
        corners = _padded_corners(padded.shape, src)
        res = dec.decode(padded, corners)
        assert res["ok"] and res["id"] == tid, (tid, res)
        assert res["hamming"] == 0
        assert res["corner_shift"] == 0


def test_decoder_recovers_corner_orientation(decode_lib):
    dec = Decoder(decode_lib)
    dic = _dictionary()
    padded, src, _ = _marker_image(dic, 42)
    canonical = _padded_corners(padded.shape, src)
    for shift in range(4):
        inp = np.roll(canonical, shift, axis=0)
        res = dec.decode(padded, inp)
        assert res["ok"] and res["id"] == 42, (shift, res)
        assert res["corner_shift"] == shift
        # Reordering by the returned shift restores canonical corner order.
        restored = np.roll(inp, -res["corner_shift"], axis=0)
        assert np.allclose(restored, canonical)


def test_decoder_agrees_with_reference_detector(tmp_path, reference_lib, decode_lib):
    ds = tmp_path / "ds"
    labels_path = generate_dataset(
        ds, frames=4, seed=3, width=640, height=480, max_tags=2,
        min_dist=1.2, max_dist=3.5,
    )
    det = run_replay(labels_path, reference_lib, ds / "detections.json")
    import cv2

    dec = Decoder(decode_lib)
    seen = 0
    for frec in det["frames"]:
        img = cv2.imread(str(ds / f"frames/{frec['frame']:06d}.png"), cv2.IMREAD_GRAYSCALE)
        for d in frec["detections"]:
            res = dec.decode(img, np.array(d["corners"], dtype=np.float32))
            assert res["ok"], d
            assert res["id"] == d["id"]
            assert res["hamming"] <= 1
            seen += 1
    assert seen > 0


def test_decoder_rejects_blank_and_bad_quads(decode_lib):
    dec = Decoder(decode_lib)
    blank = np.full((240, 320), 128, dtype=np.uint8)
    corners = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], dtype=np.float32)
    res = dec.decode(blank, corners)
    assert not res["ok"]
    # Self-intersecting / scrambled corner order must not decode.
    dic = _dictionary()
    padded, src, _ = _marker_image(dic, 7)
    c = _padded_corners(padded.shape, src)
    bad = c[[0, 2, 1, 3]]
    assert not dec.decode(padded, bad)["ok"]
