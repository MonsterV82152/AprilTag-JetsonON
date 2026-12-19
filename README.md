# AprilTag-JetsonON

Research and development of an FRC AprilTag recognition and localization system on the
NVIDIA Jetson Orin Nano 8GB Developer Kit (2024, "Super" generation).

**Status: software phases implemented and tested on the x86 CUDA dev box; remaining
work requires Jetson/robot hardware or large upstream-fork integration.**

## Hardware

- Jetson Orin Nano 8GB Developer Kit (2024) — Ampere GPU (1024 CUDA cores), 6-core
  Cortex-A78AE, 8 GB LPDDR5, up to 25 W (MAXN SUPER)
- 4x OV9281 mono global-shutter USB cameras (1280x800 @ 120 fps, MJPEG), one per robot side
- NVMe SSD (DRAM / power-loss protected), wired Ethernet to the robot

## Software stack

| Layer | Choice | Status |
|---|---|---|
| App shell | PhotonVision fork — capture, calibration UI, NetworkTables, time sync | JNI bridge + config tooling ready; fork integration pending (I2) |
| Production detector | 971 CUDA AprilTag detector (Apache-2.0 `aos/frc/orin`) | import assessed; standalone port pending |
| Research detector | Custom GPU detector (`src/detector/custom/`) | v0 complete, no OpenCV |
| Fusion | Jetson-side multi-camera pose fusion (`tools/fusion/`) | F0–F3 complete (pose, EKF, odometry, UDP + NT4 service) |

## What exists

- **Custom detector** (`libatj_custom_detector.so`): CUDA adaptive binarize → CUDA
  8-connected labeling → native convex-hull max-area quad selection → gradient
  edge-line sub-pixel refinement (approx-quad fallback for tiny tags) → tag36h11 decoder
  with own codebook. Synthetic matrix: baseline 1.000, far (15–22 px) 0.875, blur 1.000,
  noisy 1.000 recall; 0 false IDs; ~0.3 px mean corner error; ~1.4 ms/frame at 640×480.
  See [docs/benchmarks.md](docs/benchmarks.md).
- **Replay harness** (`tools/harness/`): synthetic dataset generator, replay runner,
  scorer, evaluation matrix, 971/OpenCV reference plugin (`libatj_reference.so`).
- **Fusion prototype** (`tools/fusion/`): per-camera multi-tag PnP, EKF with
  latency-compensated out-of-order updates, multi-camera fusion, timestamped odometry
  stream (UDP + NT4 JSON), standalone service, NetworkTables adapter. End-to-end
  simulated 4-camera run: max position error ~4.7 cm, max yaw error ~0.016 rad.
- **Integration** (`src/integration/`, `tools/integration/`): JNI bridge with Java smoke
  test, robot config validator, default 4-camera config, cross-camera extrinsic checker.
- **Tests**: 31 pytest tests + 4 C++ test binaries (CUDA smoke, sparse-grid, binarize
  parity, component-labeling parity).

## Development

CUDA 12.6 dev container (matches JetPack 6.2) on an x86 host with an NVIDIA GPU —
no Jetson needed to start; kernels developed here run on the Orin (same Ampere family).

```bash
./dev/dev.sh                          # shell, repo mounted at /work
./dev/dev.sh cmake -B build -G Ninja
./dev/dev.sh cmake --build build
./dev/dev.sh python3 -m pytest tests -q
```

See [dev/README.md](dev/README.md) for what can and cannot be done without real hardware.
The detector plugin contract lives in [`include/atj/atj.h`](include/atj/atj.h).

## Docs

- [Roadmap and phase status](docs/ROADMAP.md)
- [Research landscape](docs/research-landscape.md) — existing FRC vision systems and measured numbers
- [Architecture](docs/architecture.md) — system design and decisions
- [Phase 1 — detector roadmap](docs/detector-roadmap.md)
- [Phase 2 — PhotonVision integration](docs/phase-2-integration.md)
- [Phase 3 — fusion](docs/phase-3-fusion.md)
- [Benchmarks](docs/benchmarks.md)
- [Robot config schema](docs/schemas/robot_config.schema.json), [NT topics](docs/schemas/nt_topics.md)
