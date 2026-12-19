# AprilTag-JetsonON

Research and development of an FRC AprilTag recognition and localization system on the
NVIDIA Jetson Orin Nano 8GB Developer Kit (2024, "Super" generation).

**Status: research & planning.** Current focus: the AprilTag detector.

## Hardware

- Jetson Orin Nano 8GB Developer Kit (2024) — Ampere GPU (1024 CUDA cores), 6-core
  Cortex-A78AE, 8 GB LPDDR5, up to 25 W (MAXN SUPER)
- 4x OV9281 mono global-shutter USB cameras (1280x800 @ 120 fps, MJPEG), one per robot side
- NVMe SSD (DRAM / power-loss protected), wired Ethernet to the robot

## Software stack

| Layer | Choice |
|---|---|
| App shell | PhotonVision fork — camera capture, calibration UI, NetworkTables, time sync |
| Production detector | 971 CUDA AprilTag detector (frc971/bos, ~1.3–1.6 ms/frame @ 1280x800) |
| Research detector | Custom GPU detector behind the same plugin contract |
| Fusion (later) | Jetson-side multi-camera pose fusion, publishing fused + per-camera poses |

## Development

CUDA 12.6 dev container (matches JetPack 6.2) on an x86 host with an NVIDIA GPU —
no Jetson needed to start; kernels developed here run on the Orin (same Ampere family).

```bash
./dev/dev.sh                          # shell, repo mounted at /work
./dev/dev.sh cmake -B build -G Ninja
./dev/dev.sh cmake --build build
./dev/dev.sh ./build/tools/cuda_smoke
```

See [dev/README.md](dev/README.md) for what can and cannot be done without real hardware.
The detector plugin contract lives in [`include/atj/atj.h`](include/atj/atj.h).

## Docs

- [Research landscape](docs/research-landscape.md) — existing FRC vision systems and measured numbers
- [Architecture](docs/architecture.md) — system design and decisions
- [Detector roadmap](docs/detector-roadmap.md) — plugin contract, replay harness, milestones
