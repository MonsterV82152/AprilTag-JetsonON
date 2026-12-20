# Roadmap

Overall plan and phase status for AprilTag-JetsonON. Each phase has its own roadmap doc
with milestones and current status.

## Phases

| Phase | Doc | Scope | Status |
|---|---|---|---|
| 1 — Detector | [detector-roadmap.md](detector-roadmap.md) | Replay harness, 971 baseline, custom GPU detector | M0 done; M1/M2 in progress |
| 2 — Integration | [phase-2-integration.md](phase-2-integration.md) | PhotonVision fork, JNI bridge, 4-camera config, NT contract | I0/I1 done |
| 3 — Fusion | [phase-3-fusion.md](phase-3-fusion.md) | Per-camera multi-tag pose, covariance, temporal/cross-camera fusion | F0–F3 done |

Verification: `./dev/dev.sh cmake --build build && ./dev/dev.sh python3 -m pytest tests -q`
(31 tests: harness, JNI bridge, fusion, field simulation, custom tag decoder/detector,
component labeling parity, config + extrinsic check, odometry stream, fusion service,
NetworkTables adapter, detector eval matrix).

## Working agreement

- All code builds and tests inside the dev container (`./dev/dev.sh ...`), from the repo
  root. Verification for every change: CMake build + `pytest tools/ tests/`.
- `docs/` is updated in the same commit as the code it describes.
- Detector contract: `include/atj/atj.h` — no phase bypasses it.
- Commit per coherent step; push after verification.
- Without Jetson hardware: fully develop detector math, harness, fusion, and JNI on x86
  (RTX 3060 Ti, sm_86 ≈ Orin sm_87). Hardware-dependent milestones are marked **HW** in
  the phase docs and are not blockers for development.

## Repo layout

```
include/atj/atj.h        detector plugin contract (C ABI)
src/detector/reference/  CPU reference detector (OpenCV aruco)
src/detector/gpu/        CUDA tile-contrast kernel (sparse-grid stage 1)
src/detector/custom/     custom CUDA detector + decoder (no OpenCV)
src/integration/jni/     JNI bridge to PhotonVision
src/integration/java/    Java NativeDetector + smoke test
tools/harness/           synthetic dataset, replay, scoring, eval matrix
tools/fusion/            pose solver, filter, odometry, service, NT adapter
tools/integration/       config validator, extrinsic check
tools/custom_diag/       detector stage timings/candidate inspection
tests/                   pytest suites (31 tests)
docs/                    research, architecture, phase roadmaps, benchmarks, schemas
```

## Hardware bring-up status

Jetson Orin Nano Super dev kit is online (Ubuntu 24.04.4, JetPack 7.2.1 / L4T 39.2.1,
CUDA 13.2, 25 W mode). Repo builds on-device (`sm_87`); 25 tests pass / 6 skipped there.
Current camera is a generic 30 fps 1280×720 color UVC webcam (`VID:PID 32e6:9221`) for
early development; target OV9281 global-shutter 120 fps cameras come later. A clean
reflash (JetPack 7.2.1, headless, partition scheme) is planned for later cleanup.

## Next steps (hardware bring-up)

Software development milestones are complete and verified on the dev container. The
remaining roadmap items need hardware or large external-fork integration:

1. **Jetson bring-up (I3/I4/I5, M4, F4):** flash JetPack 6.2.x on NVMe, MAXN SUPER,
   `uvcvideo` bandwidth cap, 4x OV9281 @ 120 fps, NVJPG hardware decode, install the
   PhotonVision fork + JNI detector, run the NT fusion service, bench/field validation.
2. **PhotonVision fork (I2):** fork GPL-3.0 PhotonVision, add a selectable native
   detector backend behind the existing AprilTag pipeline.
3. **971 baseline port (M1):** vendor the Apache-2.0 `aos/frc/orin` detector core with a
   standalone CMake shim, or build the aos tree on the Jetson; benchmark against the
   custom detector.
4. **Detector optimization (M2):** tiled/sparse-grid candidate generation, 1280×800
   profiling on Orin, corner-covariance output.
