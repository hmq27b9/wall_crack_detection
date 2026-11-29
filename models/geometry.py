"""Scale and geometry correction.

The pinhole formula (paper Eq. 6) assumes the camera looks perpendicularly at
the wall and the lens has no distortion. Two optional corrections remove these
assumptions:

  * radial lens-distortion correction (k1, k2)
  * perspective rectification: four corners of a rectangle of known size on the
    wall (e.g. a printed scale card) define a homography that warps the whole
    image to a fronto-parallel view with a uniform, known mm/pixel.
"""
from __future__ import annotations

import cv2
import numpy as np


def _camera_matrix(w: int, h: int) -> np.ndarray:
    f = float(max(w, h))  # nominal focal length in pixels (only the ratio matters for small k)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], np.float64)


def undistort_image(bgr: np.ndarray, k1: float, k2: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    return cv2.undistort(bgr, _camera_matrix(w, h), np.array([k1, k2, 0, 0], np.float64))


def undistort_points(pts: np.ndarray, w: int, h: int, k1: float, k2: float) -> np.ndarray:
    K = _camera_matrix(w, h)
    out = cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K,
                              np.array([k1, k2, 0, 0], np.float64), P=K)
    return out.reshape(-1, 2)


def rectify_plane(bgr: np.ndarray, corners: np.ndarray, real_w_mm: float, real_h_mm: float,
                  max_pixels: float = 60e6):
    """Warp the full image so that the reference rectangle becomes upright.

    corners: 4x2 array ordered top-left, top-right, bottom-right, bottom-left.
    Returns (warped_bgr, valid_mask, mm_per_pixel, matrix) where ``matrix`` maps original
    pixel coordinates to rectified ones.
    """
    if real_w_mm <= 0 or real_h_mm <= 0:
        raise ValueError("Reference width and height must be positive.")
    src = np.asarray(corners, np.float32).reshape(4, 2)
    tl, tr, br, bl = src
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    if min(top, bottom, left, right) < 5:
        raise ValueError("Reference corners are too close together.")
    # finest scale among the reference sides, so no detail is thrown away
    mm_px = min(real_w_mm / max(top, bottom), real_h_mm / max(left, right))

    h, w = bgr.shape[:2]
    img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    for _ in range(6):
        dst = np.array([[0, 0], [real_w_mm / mm_px, 0], [real_w_mm / mm_px, real_h_mm / mm_px],
                        [0, real_h_mm / mm_px]], np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        warped_c = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
        if not np.isfinite(warped_c).all():
            raise ValueError("Degenerate perspective: check the order/position of the corners.")
        x0, y0 = warped_c.min(axis=0)
        x1, y1 = warped_c.max(axis=0)
        out_w, out_h = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
        if out_w * out_h <= max_pixels and max(out_w, out_h) < 30000:
            break
        mm_px *= max(np.sqrt(out_w * out_h / max_pixels), 1.2)  # coarser scale, try again
    else:
        raise ValueError("Perspective too extreme: the rectified image would be too large.")

    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    M = T @ H
    warped = cv2.warpPerspective(bgr, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones((h, w), np.float32), M, (out_w, out_h), flags=cv2.INTER_LINEAR) >= 0.999  # fully interior pixels only
    return warped, valid, float(mm_px), M
