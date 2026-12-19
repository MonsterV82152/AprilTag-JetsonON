"""Synthetic AprilTag dataset generator.

Renders AprilTag 36h11 markers at known 3D poses through a pinhole camera and
writes grayscale PNG frames + a ground-truth labels JSON.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TAG_CORNERS_LOCAL = np.array(
    [[-0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, -0.5, 0.0]],
    dtype=np.float64,
)
TAG_CORNER_NAMES = ("TL", "TR", "BR", "BL")


def _dictionary():
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)


def _draw_marker(dic, tag_id, side_px):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dic, tag_id, side_px)
    return cv2.aruco.drawMarker(dic, tag_id, side_px)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _rot_xyz(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _marker_image(dic, tag_id, side_px=None):
    if side_px is None:
        side_px = 160
    marker = _draw_marker(dic, tag_id, side_px)
    # 2-cell quiet zone: a 1-cell zone against a non-white background confuses
    # adaptive thresholding in OpenCV's detector.
    pad = max(8, side_px // 4)
    padded = cv2.copyMakeBorder(marker, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    dark = np.where(padded < 128)
    y0, y1 = int(dark[0].min()), int(dark[0].max())
    x0, x1 = int(dark[1].min()), int(dark[1].max())
    # Continuous image coordinates of the outer black square corners.
    src = np.array(
        [
            [x0 - 0.5, y0 - 0.5],
            [x1 + 0.5, y0 - 0.5],
            [x1 + 0.5, y1 + 0.5],
            [x0 - 0.5, y1 + 0.5],
        ],
        dtype=np.float32,
    )
    return padded, src, marker


def _project(R_cam_tag, t_cam_tag, K, tag_size):
    pts_cam = ((TAG_CORNERS_LOCAL * float(tag_size)) @ R_cam_tag.T) + t_cam_tag
    if np.any(pts_cam[:, 2] <= 0.1):
        return None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * pts_cam[:, 0] / pts_cam[:, 2] + cx
    v = fy * pts_cam[:, 1] / pts_cam[:, 2] + cy
    return np.stack([u, v], axis=1)


def _inside(pts, w, h, margin=2.0):
    return np.all(pts[:, 0] >= margin) and np.all(pts[:, 0] <= w - margin) and np.all(
        pts[:, 1] >= margin
    ) and np.all(pts[:, 1] <= h - margin)


def _quads_overlap(a, b):
    for p in a:
        if cv2.pointPolygonTest(b.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0:
            return True
    for p in b:
        if cv2.pointPolygonTest(a.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0:
            return True
    return False


def generate_frame(rng, K, width, height, dic, tag_size, max_tags, min_dist, max_dist,
                   noise_sigma, blur_sigma, max_id=32, marker_cache=None):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if marker_cache is None:
        marker_cache = {}
    n_tags = int(rng.integers(0 if max_tags == 0 else 1, max_tags + 1))

    base = float(rng.integers(100, 160))
    gy, gx = np.mgrid[0:height, 0:width].astype(np.float32)
    gx = (gx / max(width - 1, 1) - 0.5) * float(rng.uniform(-30, 30))
    gy = (gy / max(height - 1, 1) - 0.5) * float(rng.uniform(-30, 30))
    canvas = np.clip(base + gx + gy + rng.normal(0, 2.0, (height, width)), 0, 255).astype(np.uint8)

    tags = []
    placed = []
    attempts = 0
    while len(tags) < n_tags and attempts < 200:
        attempts += 1
        tid = int(rng.integers(0, max_id))
        if any(t["id"] == tid for t in tags):
            continue
        dist = float(rng.uniform(min_dist, max_dist))
        # Tag center inside the field of view at that depth.
        max_x = (width * 0.42) * dist / fx
        max_y = (height * 0.42) * dist / fy
        cx_tag = float(rng.uniform(-max_x, max_x))
        cy_tag = float(rng.uniform(-max_y, max_y))

        # Tag frame -> camera frame base: +x right, +y up, +z out of tag toward camera.
        R0 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        R_local = _rot_xyz(
            np.deg2rad(rng.uniform(-35, 35)),
            np.deg2rad(rng.uniform(-35, 35)),
            np.deg2rad(rng.uniform(-35, 35)),
        )
        R = R0 @ R_local
        t = np.array([cx_tag, cy_tag, dist], dtype=np.float64)
        pts = _project(R, t, K, tag_size)
        if pts is None or not _inside(pts, width, height):
            continue
        side = np.mean(
            [
                np.linalg.norm(pts[1] - pts[0]),
                np.linalg.norm(pts[2] - pts[1]),
                np.linalg.norm(pts[3] - pts[2]),
                np.linalg.norm(pts[0] - pts[3]),
            ]
        )
        if side < 14.0:
            continue
        if any(_quads_overlap(pts, prev) for prev in placed):
            continue

        if tid not in marker_cache:
            marker_cache[tid] = _marker_image(dic, tid)
        padded, src, _ = marker_cache[tid]
        H = cv2.getPerspectiveTransform(src, pts.astype(np.float32))
        warped = cv2.warpPerspective(padded, H, (width, height), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ones = np.full(padded.shape, 255, dtype=np.uint8)
        mask = cv2.warpPerspective(ones, H, (width, height), flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        sel = mask > 0
        canvas[sel] = warped[sel]
        placed.append(pts)
        tags.append(
            {
                "id": tid,
                "corners": [[round(float(x), 4), round(float(y), 4)] for x, y in pts],
                "size_px": round(float(side), 3),
            }
        )

    if noise_sigma > 0:
        canvas = np.clip(
            canvas.astype(np.float32) + rng.normal(0, noise_sigma, canvas.shape), 0, 255
        ).astype(np.uint8)
    if blur_sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), blur_sigma)
    return canvas, tags


def generate_dataset(out_dir, frames=20, seed=0, width=1280, height=800, tag_size=0.1651,
                     max_tags=4, min_dist=1.0, max_dist=7.0, noise_sigma=2.0,
                     blur_sigma=0.0, max_id=32):
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    K = np.array(
        [[1.05 * min(width, height), 0.0, width / 2.0],
         [0.0, 1.05 * min(width, height), height / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    dic = _dictionary()
    marker_cache = {}
    records = []
    for i in range(frames):
        img, tags = generate_frame(
            rng, K, width, height, dic, tag_size, max_tags, min_dist, max_dist,
            noise_sigma, blur_sigma, max_id=max_id, marker_cache=marker_cache,
        )
        name = f"frames/{i:06d}.png"
        cv2.imwrite(str(out_dir / name), img)
        records.append(
            {
                "frame": i,
                "file": name,
                "timestamp_ns": int(i * 100_000_000),
                "tags": tags,
            }
        )
    labels = {
        "version": 0,
        "camera": {
            "width": width,
            "height": height,
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
        },
        "tag_size_m": tag_size,
        "tag_family": "tag36h11",
        "frames": records,
    }
    labels_path = out_dir / "labels.json"
    labels_path.write_text(json.dumps(labels, indent=1))
    return labels_path


def main():
    ap = argparse.ArgumentParser(description="Generate a synthetic AprilTag dataset.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--tag-size", type=float, default=0.1651)
    ap.add_argument("--max-tags", type=int, default=4)
    ap.add_argument("--min-dist", type=float, default=1.0)
    ap.add_argument("--max-dist", type=float, default=7.0)
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--blur", type=float, default=0.0)
    ap.add_argument("--max-id", type=int, default=32)
    args = ap.parse_args()
    path = generate_dataset(
        args.out, frames=args.frames, seed=args.seed, width=args.width,
        height=args.height, tag_size=args.tag_size, max_tags=args.max_tags,
        min_dist=args.min_dist, max_dist=args.max_dist, noise_sigma=args.noise,
        blur_sigma=args.blur, max_id=args.max_id,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
