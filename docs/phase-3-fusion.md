# Phase 3 — Jetson-side localization and fusion

**Status: F0–F3 done.** Prototype in `tools/fusion/` (`pose.py`, `filter.py`, `fuse.py`,
`sim.py`, `odometry.py`, `service.py`, `nt_adapter.py`) with tests: multi-tag PnP pose
recovery, EKF convergence, latency-compensated out-of-order updates, outlier rejection,
multi-camera fusion, an end-to-end synthetic field simulation (4 cameras, moving robot,
15 ms observation latency: max position error ~4.7 cm, max yaw error ~0.016 rad), a
timestamped odometry stream (20-byte UDP packet `t, vx, vy, omega`; gap resync using the
last known velocity), a standalone fusion service (`FusionService` + `UDPFusionNode`),
and a NetworkTables NT4 adapter (`NTFusionAdapter` via `pyntcore`: subscribes
`/photonvision/<camera>/pose` + `/atj/odometry`, publishes `/atj/fused_pose`; tested on
a local NT instance). Remaining: F4 field validation (hardware).

## Data flow

```
detections (4 cameras, async, mid-exposure timestamps)
   │  per-camera multi-tag PnP → camera-in-field pose + covariance
   ▼
robot pose per camera (extrinsic-compensated)
   │
   ├── robot odometry/gyro stream (robot → Jetson, ~100 Hz, timestamped)
   ▼
temporal filter with timestamped history (out-of-order measurement insertion)
   │
   ▼
fused field pose + covariance + timestamp   (primary output)
per-camera raw poses + covariance            (secondary / fallback / debug)
```

## Math spec (v0)

### Field layout
- Field frame: WPILib convention (x forward, y left, z up; meters, radians).
- Tag layout JSON: `tag_id → { position: [x, y, z], quaternion: [w, x, y, z] }` (tag
  frame: +x right, +y up, +z out of the tag face, matching WPILib AprilTag field layout).
- Tag size: 0.1651 m (6.5 in) FRC standard. Object points for tag corners derived from
  the layout pose and tag half-size.

### Per-camera solve
- Collect all detected tag corners in a frame; assemble matching 3D field points.
- PnP:
  - ≥2 tags or ≥2 non-coplanar configurations: `SOLVEPNP_SQPNP` (or iterative) on all
    corners — one field→camera transform.
  - 1 tag: planar pose has two solutions — `SOLVEPNP_IPPE_SQUARE`, pick by reprojection
    error; mark ambiguity; low weight.
- Transform camera→field to robot→field with the known robot-to-camera extrinsic.
- Reprojection error → measurement covariance heuristic (reprojection RMS, tag area in
  pixels, tag count, distance); v0 formula documented in code, calibrated later on data.

### Temporal filter
- State `[x, y, θ]` (v0), EKF with covariance.
- Predict: odometry/gyro stream (velocity + yaw rate), or constant-velocity fallback.
- Update: vision pose observation at its timestamp. Keep a bounded history of states at
  measurement timestamps: roll back to the measurement time, apply the update, replay
  predictions to "now" (latency compensation, same idea as WPILib's pose estimator).
- Outlier rejection: Mahalanobis gate (χ²) against the predicted state.

### Multi-camera
- Each camera's measurement is applied sequentially at its own timestamp (cameras are
  asynchronous by design).
- Cross-camera consistency: when two cameras see a tag/overlap, compare their field
  estimates; a running residual is an extrinsic-health monitor and outlier signal.
- Covariance comes from the per-camera solver; a 2-camera overlapping view is naturally
  down-weighted when one is ambiguous.

## Inputs / outputs

- Input: detection frames with mid-exposure timestamps (Phase 1/2 pipeline).
- Input: robot odometry + gyro stream (v0: supplied in tests; later NT/UDP from robot,
  ~100 Hz, fields: time, dx, dy, dθ or velocities).
- Output: fused pose `{t, x, y, θ, covariance}`; per-camera poses
  `{camera_id, t, x, y, θ, covariance, tag_ids}`.

## Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| F0 | Math prototype + tests | Synthetic detections → correct robot pose; EKF converges; out-of-order update works | done |
| F1 | Replay integration | Harness dataset detections drive the fusion end-to-end | done |
| F2 | Odometry/gyro interface | Timestamped motion stream consumed + tested with simulated motion | done |
| F3 | Jetson service + NT | Standalone fusion service subscribes to PhotonVision topics, publishes fused + raw | done |
| F4 | Field validation | Cross-camera residuals, covariance calibration on real field data | planned (**HW**) |

## Research questions

- Covariance calibration: how well does the heuristic match empirical error?
- Single-tag ambiguity: best rejection/weighting strategy.
- Online extrinsic refinement from cross-camera observations.
- Cross-camera residual as a live mount/extrinsic health check.
