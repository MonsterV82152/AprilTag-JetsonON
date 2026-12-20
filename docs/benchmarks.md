# Synthetic detector benchmarks

`tools/harness/eval_matrix.py` runs a detector over synthetic datasets across
conditions and reports aggregate recall, false IDs, corner error and latency.

Method: 640×480 pinhole scenes, 8 frames per seed, seeds 0 and 1, tags rendered with
the synthetic generator (`tools/harness/synth.py`, 2-cell quiet zone, Gaussian noise,
optional Gaussian blur). Latency is wall-clock per frame including Python ctypes call
(median over frames), on the RTX 3060 Ti dev container. First-call CUDA init (~100 ms)
excluded by median. This is a smoke/regression matrix, not a field-accuracy claim.

Conditions:
- `baseline`: 1–2 tags, 1.2–3.5 m, noise σ=2
- `far`: 1 tag, 3.5–5.5 m, noise σ=2 (tags ~15–22 px)
- `noisy`: 1–2 tags, 1.2–3.5 m, noise σ=10
- `blur`: 1–2 tags, 1.2–3.5 m, σ=2, Gaussian blur σ=1.0

## Results (custom v0 vs OpenCV reference)

| condition | tags | custom recall | custom false IDs | custom corner px | custom ms | ref recall | ref corner px | ref ms |
|---|---|---|---|---|---|---|---|---|
| baseline | 26 | 1.000 | 0 | 0.30 | 1.40 | 1.000 | 1.09 | 2.04 |
| far | 16 | 0.875 | 0 | 1.07 | 1.16 | 0.750 | 1.09 | 1.50 |
| noisy | 26 | 1.000 | 0 | 0.32 | 8.09 | 1.000 | 1.07 | 9.49 |
| blur | 26 | 1.000 | 0 | 0.26 | 1.20 | 0.885 | 1.20 | 0.77 |

## Observations

- Custom detector has ~3× lower corner error and better blur recall; no false IDs in
  any condition.
- **Far range:** initially 0.625 on ~15–20 px tags. Cause: sub-pixel edge-fit refinement
  can shift a corner ~2 px on tiny tags, breaking decode. Fix: keep the pre-refinement
  hull quad and fall back to decoding it when the refined corners fail (`approx_corners`).
  Far recall is now 0.875, above the reference's 0.750; corner error on those recovered
  tags is naturally higher (~1 px) since they use the unrefined corners.
- **Noisy latency:** was 12–13 ms because hundreds of noise candidates each paid for
  9-sample × 13-probe edge refinement (272 candidates → ~13 ms). Pre-filters (bbox/hull
  area before quad search) plus a 7-sample edge fit with a 0.5 px gradient probe step
  (parabolic sub-pixel peak) cut noisy latency to ~8 ms while keeping 0.3 px corner
  accuracy. Decoding now samples the 8×8 grid once per quad and rotates the sampled grid
  for the 4 corner orientations (tests cover all 587 IDs and all shifts).

Reproduce:

```bash
./dev/dev.sh python3 /work/tools/harness/eval_matrix.py \
  --lib /work/build/src/detector/custom/libatj_custom_detector.so
./dev/dev.sh python3 /work/tools/harness/eval_matrix.py \
  --lib /work/build/src/detector/reference/libatj_reference.so
```

## On-device: Jetson Orin Nano Super (JetPack 7.2.1, CUDA 13.2, sm_87)

Same synthetic matrix, built and run on the Jetson (`-DATJ_CUDA_ARCHITECTURES=87`):

| condition | tags | recall | false IDs | corner px | Orin ms |
|---|---|---|---|---|---|
| baseline | 26 | 1.000 | 0 | 0.30 | 8.76 |
| far | 16 | 0.875 | 0 | 1.07 | 7.14 |
| noisy | 26 | 1.000 | 0 | 0.32 | 33.79 |
| blur | 26 | 1.000 | 0 | 0.26 | 6.26 |

Live camera test (`tools/harness/live_camera.py`) on a generic UVC color camera
(`VID:PID 32e6:9221`, USB 2.0, 1280×720 MJPG @ 30 fps, `/dev/video0`), 60 frames:

- detector median **31.5 ms** (p95 33.4 ms), capture median 8.6 ms, loop ~23.7 fps,
  0 read failures, 0 detections (no AprilTag in view)
- first real-scene frame initially took ~220 ms. Profiling with `custom_diag` found two
  bottlenecks that synthetic frames hid:
  1. GPU iterative CCL on large connected dark regions (hundreds of propagation
     iterations → 234 ms). Fix: cap GPU iterations (16) and fall back to a two-pass
     union-find CPU labeler.
  2. Sub-pixel refinement on every candidate quad in a cluttered scene. Fix: decode the
     unrefined hull quad first; refine only decoded or small-area quads.
  3. Hulls were built from all component pixels; now only boundary pixels are collected
     and huge irregular hulls (>64 vertices) are skipped.
- Remaining real-scene cost on Orin is CPU-side labeling + hull/quad work (~25 ms at
  1280×720); tiled/sparse-grid candidate generation and further CPU optimization are the
  next steps for 120 fps multi-camera use.
