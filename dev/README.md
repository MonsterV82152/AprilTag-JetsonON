# Development environment

A containerized CUDA 12.6 toolchain that matches JetPack 6.2.x on the Jetson Orin Nano,
run on an x86_64 host with an NVIDIA GPU. No host `nvcc` or system-wide installs needed.

## Requirements

- Docker with the NVIDIA container runtime (`docker run --gpus all` works)
- An NVIDIA GPU. The team dev box has an RTX 3060 Ti (Ampere, sm_86) — same architecture
  family as the Orin Nano GPU (sm_87), so kernels developed here run there.

## Usage

```bash
./dev/dev.sh                          # interactive shell, repo mounted at /work
./dev/dev.sh cmake -B build -G Ninja  # configure
./dev/dev.sh cmake --build build      # build
./dev/dev.sh ./build/tools/cuda_smoke # run the GPU smoke test
```

The container image (`atj-dev:cuda12.6`) is built on first use; rebuild with
`docker compose -f dev/docker-compose.yml build`. It includes Python OpenCV/NumPy/pytest
and `pyntcore` (NT4 bindings) for the fusion service adapter.

## What you can develop without a Jetson

- **The detector itself.** CUDA kernels are portable between sm_86 (desktop Ampere) and
  sm_87 (Orin). Correctness, recall, and corner accuracy can all be developed and verified
  locally on the replay dataset.
- **Replay harness, dataset recording/labeling tools, scoring** — pure C++/Python.
- **CPU detectors** (AprilTag 3, NAPA) for baseline comparisons.
- **PhotonVision fork** — Java builds anywhere.

## What needs the real Jetson

- **Performance numbers.** The RTX 3060 Ti has several times the memory bandwidth and
  twice the SMs of the Orin Nano GPU, and desktop latency says nothing about Orin power/
  thermal behavior. Treat the desktop box as a functional dev machine; absolute ms numbers
  come only from the Orin.
- **NVJPG hardware JPEG decode** — Jetson-specific silicon, not present on desktop GPUs.
- **Camera pipeline** — USB/UVC capture, the `uvcvideo` bandwidth cap, CSI, frame timing.
- **aarch64 build** — the detector is compiled on the Jetson (or cross-compiled).
- **PhotonVision integration and end-to-end latency.**

## Why not a VM

- A QEMU aarch64 VM emulates the CPU but has no CUDA, no NVIDIA GPU, and runs ~10–50x
  slower than real hardware — it can validate that code *builds* for arm64, not anything
  about the detector.
- GPU passthrough to an x86 VM is possible but fragile, and a desktop GPU's performance is
  not representative of the Orin anyway.
- Docker gives a pinned, reproducible CUDA 12.6 toolchain (the JetPack 6.2 baseline)
  without touching the host, and GPU access is native.

If you need an arm64 build sanity check (non-CUDA code), run an ARM64 Ubuntu container
under qemu: `docker run --platform linux/arm64 -v "$PWD":/work ubuntu:24.04 bash`.
