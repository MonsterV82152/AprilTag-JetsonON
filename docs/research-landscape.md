# Research landscape

Existing FRC vision systems and what can be learned from them. Numbers are from the cited
sources; see links.

## Commercial / open-source systems

### Limelight 4
Raspberry Pi CM5 + Hailo-8 with integrated OV9281 global-shutter sensor.
45 fps AprilTag @ 1280x960 (1x downscale, Hailo), 240 fps color pipeline @ 640x480, ~12 W.
One camera per unit — scale by buying more units. Localization on-unit (MegaTag2),
publishing a single field pose. Closed source.
[Hardware comparison](https://docs.limelightvision.io/docs/docs-limelight/getting-started/hardware-comparison)

### PhotonVision
Open-source Java vision app: CPU AprilTag 3 (WPILib), web UI, NetworkTables, NT 4.1
time sync, PhotonLib client. Multiple cameras per coprocessor, asynchronous, fused in
robot code. Official coprocessors: Raspberry Pi, Orange Pi 5, Luma P1 — Jetson only via
community forks.
[Hardware selection](https://docs.photonvision.org/en/latest/docs/hardware/selecting-hardware.html)

### Team 581 "Spot"
Purpose-built AprilTag system for Jetson Orin Nano: per-camera pose estimation,
NetworkTables output, web dashboard for calibration.
[GitHub](https://github.com/team581/spot) · [Docs](https://spot.frc581.com)

### Spectrum 3847 "SpectrumJetson" — the reference design
Jetson Orin Nano Super + PhotonVision fork + 971 CUDA detector. The best-documented
Jetson FRC system; most numbers in this project's architecture come from it.
Measured (2 cameras, 1280x800): 122 fps per camera, ~15 ms median capture-to-result,
1.3–1.6 ms/frame GPU detection, ~25% of one CPU core, 7.7 W idle.
[GitHub](https://github.com/Spectrum3847/SpectrumJetson)

## Detectors

| Detector | Where | Speed (1280x800-class) | Notes |
|---|---|---|---|
| AprilTag 3 (WPILib) | CPU | 7–17 ms/frame, 4 threads | Default for PhotonVision |
| 971 CUDA detector | Jetson GPU | 1.3–1.6 ms/frame | Proven at 122 fps/camera; production baseline |
| NAPA | CPU (single core) | 0.48–2.4 ms/frame | Sparse-grid detection, ~25x faster than AprilTag 3; GPLv3; weaker under motion blur |
| Isaac ROS AprilTag | GPU (ROS2) | 104 fps @ 720p, 9.6 ms | ROS2 dependency; less FRC-idiomatic |
| NVIDIA VPI AprilTag | PVA+CPU | — | Drop-in API; reports of false detections on Orin Nano |

[NAPA](https://github.com/zwatx/NAPA) · [NAPA benchmarks](https://www.chiefdelphi.com/t/introducing-napa-a-faster-apriltag-detector/525801) ·
[Isaac ROS performance](https://nvidia-isaac-ros.github.io/performance/index.html) · [VPI AprilTag](https://docs.nvidia.com/vpi/algo_apriltags.html)

## Key engineering lessons

1. **The detector is never the bottleneck.** Spectrum went 33 → 122 fps per camera purely
   by fixing capture: exposure units (UVC 100 µs units — "295" is 29.5 ms), grayscale JPEG
   decode (2.6 ms vs 8.9 ms for colour), hardware JPEG decode (NVJPG), low-latency frame
   reading. Their measured budget at 122 fps:

   ```
   2.5 ms  half of 5 ms exposure
   8.1 ms  camera → USB transfer   ← dominant
   0.15 ms queue
   2.8 ms  JPEG decode
   1.2 ms  GPU detection
   ~14.5 ms mid-exposure → robot
   ```

2. **Multi-camera is a USB bandwidth problem.** The Orin Nano has one shared USB 2.0 bus
   (~430 Mbps) across all USB-A ports and USB-C. Stock `uvcvideo` reserves ~196 Mbps per
   camera (2 cameras max); a patched driver caps the reservation at 82 Mbps → 4 cameras on
   USB-A + a 5th on a USB-C hub, all at 122 fps.

3. **Timestamps are the product.** Use V4L2 start-of-exposure stamps corrected to
   mid-exposure, synced to the robot clock via NT 4.1 time sync (~1 ms over wired
   Ethernet). V4L frame-time use cut sync error from 26 ms to 11 ms in PhotonVision's tests.
   [Latency characterization](https://docs.photonvision.org/en/latest/docs/contributing/design-descriptions/e2e-latency.html) ·
   [Time sync spec](https://docs.photonvision.org/en/latest/docs/contributing/design-descriptions/time-sync.html)

4. **Fusion happens after per-camera solves.** Cameras are asynchronous; each solves an
   independent 6-DoF pose against the field map, and the filter handles the timestamp
   differences. Hardware shutter sync is unnecessary for field pose.

## Platform notes (Jetson Orin Nano 8GB, 2024 kit)

- MAXN SUPER (25 W) unlocks the "Super" performance; 6 cores at 1.7 GHz; clocks locked
  during matches, throttled when idle.
- NVJPG (hardware JPEG decode, both engines), TensorRT, CUDA available.
- 2x 22-pin CSI connectors, 4x USB3.2 Type-A (USB 2.0 bus shared), 1x USB-C (same bus),
  GbE, M.2 Key M for NVMe, spare M.2 Key M 2230 (PCIe x2) for a USB controller card.
- Power-cut survival matters: DRAM-less SSDs corrupt under robot power cuts; use
  industrial SSDs with power-loss protection and read-only rootfs overlays.
