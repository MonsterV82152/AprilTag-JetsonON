# Architecture

## Decisions

1. **PhotonVision stays as the app shell.** We take from it: camera capture (cscore/V4L2),
   camera matching, calibration UI and pipeline config, NetworkTables publishing, NT 4.1
   time sync with mid-exposure timestamps, and operational robustness. We add a detector
   plugin and (later) a fusion service. Nothing removes PhotonVision's role as camera
   manager — fusion runs as a subscriber, not a replacement.

2. **Four cameras, one per side.** 4x OV9281 mono global-shutter USB at 1280x800 @ 120 fps
   — Spectrum 3847's proven configuration: ~1.1–1.4 CPU cores with NVJPG decode, ~25% GPU,
   ~11 W, ~86 °C peak. Requires the `uvcvideo` payload-cap patch (82 Mbps per camera) to fit
   the shared USB 2.0 bus. A 5th camera (e.g. game piece) can go on a USB-C hub at a
   reduced cap, at the edge of the budget.

3. **Fusion on the Jetson, with an escape hatch.** The Jetson publishes both a fused field
   pose (+ covariance + timestamp) and per-camera raw multi-tag poses. The robot treats the
   fused pose as a measurement, rejects outliers against odometry, and can fall back to
   raw poses. The Jetson-side filter needs motion context: a compact odometry + gyro stream
   robot → Jetson (~100 Hz) enables MegaTag2-class filtering with out-of-order measurement
   insertion.

4. **Clock sync only; no shutter sync in the baseline.** NT 4.1 time sync + mid-exposure
   timestamps (~1 ms accuracy, worth ~4 mm at 4 m/s). Hardware shutter sync is only needed
   for raw multi-camera geometry (stereo / tightly-coupled bundle adjustment) — a future
   research branch on CSI cameras, not part of the 4x USB baseline.

## Pipeline

```
Camera (OV9281 mono GS, 1280x800 @120, MJPEG over USB)
   │  V4L2 mmap buffers, start-of-exposure timestamp, grayscale request
   ▼
Decode ── NVJPG hardware (both engines) or libjpeg-turbo
   │  keep frame in GPU/CUDA memory (zero-copy)
   ▼
Detect ── 971 CUDA detector (production) or custom detector (research)
   │  same plugin contract either way
   ▼
Pose ───── per-tag PnP (IPPE/SQPNP) → multi-tag joint solve
   │  covariance from reprojection error + tag geometry
   ▼
Publish ── NetworkTables over wired Ethernet (~0.5–1.5 KB/frame)
   │  mid-exposure timestamp in robot timebase
   ▼
Robot ──── fused pose as a vision measurement in the pose estimator
```

## Operational setup (Jetson)

- JetPack 6.2.1 (Ubuntu 22.04) baseline; MAXN SUPER power mode, clocks locked in matches
- NVMe SSD with power-loss protection; split system / settings / scratch partitions;
  read-only rootfs overlay
- Headless: systemd service, desktop/snapd/Bluetooth off, USB autosuspend off,
  OpenCV threads sleeping not spinning
- Watchdogs: hardware watchdog, USB controller watchdog, thermal guard (fps cap at 95 °C)
- `uvcvideo` payload-cap patch installed and verified before matches

## Phasing (detector-first)

1. **Detector + replay harness** — the current focus. See detector-roadmap.md.
2. **Integration** — detector behind PhotonVision via JNI wrapper; 4-camera field testing.
3. **Fusion research** — Jetson-side filter, odometry/gyro stream, cross-camera consistency.
