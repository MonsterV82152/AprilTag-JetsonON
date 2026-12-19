# Detector roadmap

**Status: M0 done; M1/M2 in progress.** Replay harness + synthetic dataset live in
`tools/harness/`; reference detector plugin in `src/detector/reference/`; first custom GPU
kernel in `src/detector/gpu/`.

The current focus. Goal: a production-grade GPU AprilTag detector for the Jetson Orin Nano,
with 971's CUDA detector as the safety baseline and a custom detector as the research track,
both behind one plugin contract.

## Plugin contract

The detector is a shared library with a C ABI (JNI-compatible, callable from the
PhotonVision fork and from standalone replay tools). It knows nothing about cameras,
NetworkTables, or the UI. The contract header lives in `include/atj/atj.h`.

```c
typedef struct {
    uint64_t frame_id;
    int64_t  timestamp_ns;   // robot-synchronized, mid-exposure
    uint16_t width, height;
    const uint8_t* gray;     // grayscale 8-bit; GPU-resident variant TBD
} atj_frame;

typedef struct {
    int16_t id;
    float   corners[8];      // 4x (x, y), sub-pixel, image coordinates
    float   decision_margin;
    uint8_t hamming;
} atj_detection;

typedef struct {
    atj_detection* dets;    // caller-owned buffer
    uint32_t       count;
} atj_result;

atj_detector* atj_create(const atj_config* cfg);
void          atj_detect(atj_detector*, const atj_frame*, atj_result*);
void          atj_destroy(atj_detector*);
```

Rules:
- The contract covers **detection only** (IDs + corners + margin). Pose solving stays in
  the pipeline, so detector swaps never touch pose/fusion code.
- Production and research detectors produce comparable output for the regression suite.
- Never change detector and pipeline in the same step.

## Production baseline: 971 CUDA detector

Austin Schuh's detector (`frc971/bos`, maintained in `RealtimeRoboticsGroup/aos`), as run by
Spectrum 3847 and 4143. ~1.3–1.6 ms/frame at 1280x800 on the Orin Nano, CUDA-graph batched.
This is the baseline to match, and the fallback if the research detector regresses.

**Import assessment (this repo):**
- `frc971/bos` has no license file/metadata and its top-level CMake requires WPILib, VPI,
  Eigen, libuvc and ARM flags; the detector lives in `third_party/971apriltag` (uses absl,
  CUB/Thrust, CUDA C++20).
- `RealtimeRoboticsGroup/aos` is Apache-2.0 and carries the maintained detector in
  `frc/orin` plus a Bazel `BUILD`. It depends on AOS event-loop code, flatbuffers,
  WPILib's AprilTag C library and Eigen/OpenCV — not a drop-in x86 extraction.
- Preferred path: vendor the Apache-2.0 `frc/orin` detector core (or its `frc971/bos`
  equivalent) with a small standalone CMake shim (absl + WPILib AprilTag C lib + CUDA),
  or build the full aos tree on the Jetson. Tracked as a separate task; the CPU reference
  plugin (`libatj_reference.so`) and the custom detector cover evaluation meanwhile.

## Replay harness (first deliverable)

Both the development loop and the regression test:

- **Dataset:** recorded frames from bench + field, labeled with tag IDs and corner
  ground truth. Spectrum's approach — replaying 54k recorded match frames — is the model.
  Start with a few thousand frames covering: empty, clutter, small/far tags, steep angles,
  motion blur, low contrast, flicker.
- **Tools:** record (camera → JPEG sequence + timestamps), label (semi-automatic: run
  baseline detector, hand-correct), replay (run any detector over the set), score.
- **Metrics, per frame and aggregate (p50 / p95 / worst):**
  - Recall, bucketed by tag size in pixels (the range metric)
  - False ID rate
  - Worst-corner error (px)
  - Latency (ms) at 1280x800, single frame and sustained
  - CPU/GPU utilization, memory
- The harness must be able to run the 971 detector and the custom detector on identical
  inputs and diff the results.

## Research directions (ranked by expected payoff)

1. **Sparse-grid detection on the GPU (NAPA-style).** NAPA samples a sparse pixel grid to
   find candidate tags and does full-resolution work only on the tags themselves — ~25x
   faster than AprilTag 3 at WPILib defaults, ~3.6x the detection range at the same
   resolution. A CUDA port is the most promising v0 for the research detector.
   (NAPA is GPLv3 — study the approach, don't link it into a non-GPL binary.)
2. **Tracking-assisted detection.** Use last frame's tag poses to search small ROIs at full
   resolution instead of full-frame every frame; fall back to full-frame search when
   tracking is lost (Spectrum's "far search" is a crude version). Biggest win at high fps,
   where successive frames overlap heavily.
3. **ML candidate proposals.** A small TensorRT network proposes tag regions; the geometric
   decoder confirms IDs (3476's "MLTag" idea). Useful for tiny/blurred tags where gradient
   clustering fails.
4. **Native covariance output.** Per-detection covariance (from corner error + geometry)
   so the pose filter can weight measurements properly instead of using fixed std devs.
5. **Sub-pixel refinement.** Better corner estimates directly reduce pose noise; NAPA claims
   ~5x more accurate corners than AprilTag 3 defaults.

## Benchmarks

Synthetic condition matrix (baseline / far / noisy / blur), custom vs reference:
see [benchmarks.md](benchmarks.md).

## Milestones

| # | Milestone | Done when | Status |
|---|-----------|-----------|--------|
| M0 | Replay harness + labeled dataset | Can record, replay, and score any detector on ≥2k frames | harness/dataset/scorer built (`tools/harness/`), synthetic dataset supported; real-frame recording tool pending |
| M1 | 971 baseline measured | Full metrics table on the dataset; regression gate defined | CPU reference plugin (`libatj_reference.so`) implemented + scored; 971 import assessed (Apache-2.0 `aos/frc/orin` preferred; standalone port pending) |
| M2 | Custom detector v0 (sparse-grid CUDA) | Matches 971's recall at ≤ its latency on the dataset | v0 pipeline, no OpenCV: CUDA adaptive binarize + CUDA 8-connected labeling (CPU-parity tested) + CPU convex-hull max-area quad selection + gradient edge-line subpixel refinement (approx-quad decode fallback for tiny tags) + standalone decoder (single grid sample per quad, grid rotation for corner shifts). Synthetic matrix (`docs/benchmarks.md`): baseline 1.000, far (15–22 px) 0.875, blur 1.000, noisy 1.000; 0 false IDs; 0.30 px mean corner error on baseline; ~1.4 ms/frame at 640×480 (clean), ~8 ms on heavy-noise frames, ~4–5 ms at 1280×800. Remaining: tiled/sparse-grid candidate stage, 971 benchmark |
| M3 | Beat the baseline | Better range or latency at equal recall/accuracy; tracking mode works | planned |
| M4 | Field integration | Behind PhotonVision via JNI; 4 cameras at 120 fps on the robot | planned |

## Known constraints

- Heavy motion blur degrades NAPA-style detectors; measure blur tolerance explicitly
  (Spectrum's data: NAPA's worst-quarter corners ~0.2 px worse than the CUDA detector).
- Exposure is 5–8.3 ms in practice (flicker multiples); the detector must stay robust at
  the resulting decision margins (~15–44 margin at 3–8 ms exposure).
- Detection must tolerate the 1280x800 grayscale NVJPG-decoded frames as-is — no colour,
  no bayer, no extra copies.
