# Phase 2 — PhotonVision integration

**Status: I0/I1 done.** JNI bridge (`libatj_jni.so` + Java `NativeDetector`) builds and
passes a smoke test on a synthetic frame. Tooling in `tools/integration/`: config
loader/validator (`config.py`, matching `docs/schemas/robot_config.schema.json`),
default 4-camera config generator, and cross-camera extrinsic checker
(`extrinsic_check.py`) — verified on simulated scenes, including detection of a
0.5 m mount fault. NT topic schema: `docs/schemas/nt_topics.md`.

## Workstreams

### A. Native bridge (JNI)
A small JNI library (`libatj_jni.so`) wraps the `atj` C ABI for the Java vision app:
- Java owns the `atj_detector` handle lifecycle (create on pipeline start, destroy on stop).
- Frame handoff: Java passes a direct `ByteBuffer` / off-heap pointer to a grayscale
  frame; the bridge must not copy pixels more than once. Future: GPU-resident frame path.
- Output marshalling: detections (id, 4 corners, margin, hamming) into Java arrays or a
  reused off-heap struct.
- Errors surface as Java exceptions with detector error strings.

### B. PhotonVision fork
- Base: upstream PhotonVision fork (Spectrum 3847's `spectrum-2027` is the reference
  pattern) with a selectable native detector backend.
- Keep upstream UI, calibration, NetworkTables, and time sync untouched; the detector is a
  plugin behind the existing AprilTag pipeline.
- Message-hash rule: robot PhotonLib and Jetson PhotonVision must match — document the
  pinned pair per season.
- Do not modify upstream interfaces used by PhotonLib.

### C. Config, calibration, and camera layout
- 4 cameras, one per side (front/back/left/right), OV9281 mono global shutter 1280x800 @120.
- Per-camera intrinsics (calibration) + robot-to-camera extrinsics (4 fixed transforms).
- Camera identity by USB path/serial (strict matching), not enumeration order.
- Config schema (JSON) shared between the PhotonVision fork and the standalone tools:
  `docs/schemas/robot_config.schema.json`.
- Extrinsic validation: a tag seen by two cameras must yield agreeing field poses
  (cross-camera residual); a mount check flags wrong extrinsics.

### D. Time sync and NetworkTables contract
- NT 4.1 time sync coprocessor ↔ robot; frames stamped at mid-exposure in robot timebase.
- Topics published per camera: detections (corners, ids), per-camera field pose +
  covariance, and later the fused field pose. Topic schema:
  `docs/schemas/nt_topics.md`.
- Rate limiting: dashboard streams ≤30 fps and only while watched; results over wired
  Ethernet only.

### E. Build, deploy, and health
- Jetson (aarch64, JetPack 6.2 / CUDA 12.6) builds detector natively; x86 builds the JNI
  bridge and Java tests for development.
- Packaging: systemd service, health check (camera fps/latency, detector state, disk,
  thermal), read-only rootfs overlay.
- Camera pipeline on Jetson: `uvcvideo` payload-cap patch (82 Mbps/cam), NVJPG decode,
  low-latency MJPEG mode, exposure in ms.

### F. Verification
- JVM unit test: JNI bridge round-trip on a synthetic frame.
- Replay integration test: recorded frames → PhotonVision pipeline → NT values.
- Bench test on Jetson: 4 cameras at 120 fps, end-to-end latency, thermal soak.
- Field test plan: static tags, moving robot, cross-camera consistency.

## Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| I0 | Contracts + JNI bridge skeleton | JNI library builds; Java smoke test detects tags in a synthetic frame | done |
| I1 | Config/calibration schemas + tooling | Robot config JSON schema, calibration loader, extrinsic check tool | done |
| I2 | PhotonVision fork with detector plugin | Fork builds on x86; pipeline selects native detector | planned |
| I3 | Jetson build + camera pipeline | 4 cameras @120 fps, hardware decode, ms exposure | planned (**HW**) |
| I4 | NT contract + robot-side test | Robot code receives poses with correct timestamps | planned |
| I5 | Bench + field validation | 4-camera end-to-end test on robot | planned (**HW**) |

## Risks

- Upstream PhotonVision drift — keep fork diff small, rebase per season.
- PhotonLib message-hash coupling — pin versions, document upgrade procedure.
- JNI copy overhead — measure; move to zero-copy/GPU-resident handoff if >0.2 ms.
- Hardware-only pieces (NVJPG, USB bandwidth, CSI) can only be measured on the Jetson.
