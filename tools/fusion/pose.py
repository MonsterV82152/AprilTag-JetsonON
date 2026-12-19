"""Per-camera multi-tag pose estimation (Phase 3, F0 prototype).

Conventions:
- Field frame: x forward, y left, z up; meters, radians.
- Tag frame: origin at tag center, +x right, +y up, +z out of the tag face.
- Corner order: TL, TR, BR, BL as seen facing the tag.
- All transforms are 4x4 homogeneous: T_ab maps points from frame b to frame a.
"""
import numpy as np
import cv2

TAG_CORNERS_LOCAL = np.array(
    [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]],
    dtype=np.float64,
)


def quat_to_rot(q):
    w, x, y, z = [float(v) for v in q]
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_transform(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def tag_corners_from_pose(position, quaternion, tag_size):
    R = quat_to_rot(quaternion)
    return (TAG_CORNERS_LOCAL * float(tag_size)) @ R.T + np.asarray(
        position, dtype=np.float64
    )


def layout_tag_corners(tag_layout, tag_size):
    return {
        int(tid): tag_corners_from_pose(
            pose["position"], pose["quaternion"], tag_size
        )
        for tid, pose in tag_layout.items()
    }


def _reproj_rms(obj_pts, img_pts, rvec, tvec, K, dist):
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    d = proj.reshape(-1, 2) - img_pts.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def solve_robot_pose(detections, camera_matrix, dist_coeffs, tag_layout, tag_size,
                     robot_to_camera):
    """Estimate the robot field pose from one camera's tag detections.

    detections: list of {"id": int, "corners": (4,2) image points}
    tag_layout: {tag_id: {"position": [x,y,z], "quaternion": [w,x,y,z]}}
    robot_to_camera: 4x4 transform T_rc (camera pose in robot frame)
    """
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    dist = (
        np.zeros(5, dtype=np.float64)
        if dist_coeffs is None
        else np.asarray(dist_coeffs, dtype=np.float64)
    )
    corners_by_tag = layout_tag_corners(tag_layout, tag_size)

    obj, img = [], []
    tag_ids = []
    side_px = []
    for d in detections:
        tid = int(d["id"])
        if tid not in corners_by_tag:
            continue
        pts = np.asarray(d["corners"], dtype=np.float64).reshape(4, 2)
        obj.append(corners_by_tag[tid])
        img.append(pts)
        tag_ids.append(tid)
        side_px.append(
            float(
                np.mean(
                    [
                        np.linalg.norm(pts[1] - pts[0]),
                        np.linalg.norm(pts[2] - pts[1]),
                        np.linalg.norm(pts[3] - pts[2]),
                        np.linalg.norm(pts[0] - pts[3]),
                    ]
                )
            )
        )

    if not obj:
        return {"ok": False, "reason": "no known tags detected"}

    obj_pts = np.concatenate(obj, axis=0).astype(np.float64)
    img_pts = np.concatenate(img, axis=0).astype(np.float64)
    n_tags = len(tag_ids)

    if n_tags == 1:
        flags = cv2.SOLVEPNP_IPPE
        ambiguous = True
    else:
        flags = cv2.SOLVEPNP_SQPNP
        ambiguous = False

    try:
        pnp = cv2.solvePnPGeneric(obj_pts, img_pts, K, dist, flags=flags)
    except cv2.error as exc:
        return {"ok": False, "reason": f"solvePnP failed: {exc}"}
    ok, rvecs, tvecs = pnp[0], pnp[1], pnp[2]
    if not ok or not rvecs:
        return {"ok": False, "reason": "solvePnP returned no solution"}

    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        rms = _reproj_rms(obj_pts, img_pts, rvec, tvec, K, dist)
        if best is None or rms < best[0]:
            best = (rms, rvec, tvec)
    rms, rvec, tvec = best

    R_cf, _ = cv2.Rodrigues(rvec)
    t_cf = np.asarray(tvec, dtype=np.float64).reshape(3)
    T_cf = make_transform(R_cf, t_cf)  # field -> camera
    T_fc = invert_transform(T_cf)  # camera in field
    T_fr = T_fc @ invert_transform(np.asarray(robot_to_camera, dtype=np.float64))

    x, y = float(T_fr[0, 3]), float(T_fr[1, 3])
    theta = float(np.arctan2(T_fr[1, 0], T_fr[0, 0]))

    mean_side = float(np.mean(side_px))
    sigma_xy = float(np.clip(0.25 * rms * (50.0 / max(mean_side, 10.0)), 0.01, 2.0))
    sigma_theta = float(np.clip(sigma_xy / 0.5, 0.01, 1.2))
    covariance = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_theta ** 2])

    return {
        "ok": True,
        "x": x,
        "y": y,
        "theta": theta,
        "transform": T_fr,
        "covariance": covariance,
        "reproj_rms_px": rms,
        "n_tags": n_tags,
        "n_corners": int(len(obj_pts)),
        "ambiguous": ambiguous,
        "tag_ids": tag_ids,
    }
