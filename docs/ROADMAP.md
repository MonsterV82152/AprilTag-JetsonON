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
src/detector/reference/  CPU reference detector (OpenCV aruco) — M1 baseline stand-in
src/detector/gpu/        custom CUDA detector (research track)
src/integration/jni/     JNI bridge to PhotonVision
tools/harness/           synthetic dataset, replay, scoring
tools/fusion/            pose solver + filter prototype
tests/                   pytest suites
docs/                    research, architecture, phase roadmaps
```
