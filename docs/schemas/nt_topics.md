# NetworkTables contract (draft v0)

Coprocessor publishes; robot consumes. Wired Ethernet only. Timestamps are in the
robot timebase (NT 4.1 time sync) and refer to mid-exposure.

## Per camera (`/photonvision/<camera_name>/...`)

| Topic / key | Type | Fields |
|---|---|---|
| `detections` | struct / JSON | `{t, frame_id, dets: [{id, corners:[8], margin, hamming}]}` |
| `pose` | struct / JSON | `{t, x, y, theta, cov:[9], n_tags, reproj_rms, ambiguous}` |
| `health` | struct / JSON | `{fps, latency_ms, failed_decodes}` |
| `camera_info` | struct / JSON | intrinsics, resolution, exposure |

## Fusion service (`/atj/...`)

| Topic / key | Type | Fields |
|---|---|---|
| `fused_pose` | struct / JSON | `{t, x, y, theta, cov:[9], n_cameras, n_tags}` |
| `fused_pose/status` | struct / JSON | `{accepted, rejected, last_residual}` |
| `fusion/cross_camera_residual` | array | per-camera-pair position/yaw residuals |

## Robot → coprocessor

| Topic / key | Type | Fields |
|---|---|---|
| `odometry` | struct / JSON | `{t, vx, vy, omega}` (field-frame velocity, rad/s) at ~100 Hz |
| `time_sync` | NT 4.1 PING/PONG | coprocessor ↔ robot clock offset |

## Rules

- Results over wired Ethernet; dashboard video streams capped at 30 fps and only while
  watched.
- Never block the detection path on NetworkTables or disk writes.
- Payload budget: ~0.5–1.5 KB per camera frame at 120 fps (well within Ethernet).
