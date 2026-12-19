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
| baseline | 26 | 1.000 | 0 | 0.35 | 1.35 | 1.000 | 1.09 | 2.04 |
| far | 16 | 0.625 | 0 | 1.03 | 1.09 | 0.750 | 1.09 | 1.50 |
| noisy | 26 | 1.000 | 0 | 0.39 | 11.47 | 1.000 | 1.07 | 9.49 |
| blur | 26 | 1.000 | 0 | 0.35 | 1.14 | 0.885 | 1.20 | 0.77 |

## Observations

- Custom detector has ~3× lower corner error and better blur recall; no false IDs in
  any condition.
- **Far-range weakness:** custom recall is lower than reference (0.625 vs 0.750) on
  ~15–20 px tags. Likely the fixed adaptive-threshold window (radius 7) relative to tag
  size washes out the 6×6 cell pattern; tuning a smaller window for small tags is the
  next improvement.
- **Noisy latency spike (11 ms):** heavy Gaussian noise creates dense binary speckle,
  increasing component/hull work (and CCL convergence). Pre-filtering or tightening the
  adaptive threshold constant for noisy frames should bring this down; not a bottleneck
  on clean field images but worth addressing.

Reproduce:

```bash
./dev/dev.sh python3 /work/tools/harness/eval_matrix.py \
  --lib /work/build/src/detector/custom/libatj_custom_detector.so
./dev/dev.sh python3 /work/tools/harness/eval_matrix.py \
  --lib /work/build/src/detector/reference/libatj_reference.so
```
