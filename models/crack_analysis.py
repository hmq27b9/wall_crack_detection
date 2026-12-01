"""Edges, centreline and crack-width measurement.

Paper: Laplacian edges (Eq. 5), skeleton, width along the perpendicular to the
skeleton, pixel size from the pinhole model (Eq. 6).

Improvement: sub-pixel width. Instead of counting thresholded pixels (which
overestimates width, the paper's main weakness) the intensity profile across the
crack is sampled with bilinear interpolation and the width is taken as the full
width at half minimum (FWHM) between the crack floor and the local background.
"""
from __future__ import annotations

import math
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates, uniform_filter1d
from scipy.spatial import KDTree
from skimage.morphology import skeletonize


def laplacian_edges(mask: np.ndarray) -> np.ndarray:
    lap = cv2.Laplacian(mask.astype(np.float32), cv2.CV_32F, ksize=1)
    return (lap < 0) & mask


def compute_skeleton(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask)


_NEIGH = np.ones((3, 3), np.uint8)
_NEIGH[1, 1] = 0


def _endpoints(sk: np.ndarray) -> np.ndarray:
    n = np.asarray(cv2.filter2D(sk, -1, _NEIGH, borderType=cv2.BORDER_CONSTANT))
    return (sk == 1) & (n <= 1)


def prune_spurs(skeleton: np.ndarray, length: int) -> np.ndarray:
    """Remove skeleton branches shorter than ``length`` pixels.

    Short spurs come from irregular crack borders; their local direction is
    unreliable and would corrupt the width measurement. Classic pruning: erode
    end points ``length`` times, then regrow the ends of the surviving branches
    inside the original skeleton so true crack tips keep their length.
    """
    if length <= 0 or not skeleton.any():
        return skeleton
    sk = skeleton.astype(np.uint8)
    cur = sk.copy()
    for _ in range(length):
        ep = _endpoints(cur)
        if not ep.any():
            break
        cur[ep] = 0
    grow = _endpoints(cur).astype(np.uint8)
    for _ in range(length):
        grow = np.asarray(cv2.bitwise_and(cv2.dilate(grow, np.ones((3, 3), np.uint8)), sk))
    return np.logical_or(cur, grow)


def reject_width_outliers(pts: np.ndarray, widths: np.ndarray, k: int = 15, factor: float = 2.5) -> np.ndarray:
    """Replace widths that exceed ``factor`` x the local median (k nearest centreline points)."""
    if len(pts) < 5:
        return widths
    _, idx = KDTree(pts).query(pts, k=min(k, len(pts)))
    med = np.median(widths[idx], axis=1)
    return np.where(widths > factor * np.maximum(med, 1.0), med, widths)


def pixel_size_mm(distance_mm: float, angle_of_view_deg: float, sensor_width_px: int) -> float:
    """Eq. (6)."""
    return 2.0 * math.tan(math.radians(angle_of_view_deg) / 2.0) * distance_mm / sensor_width_px


def skeleton_points_and_normals(skeleton: np.ndarray, neighbours: int = 15):
    """Skeleton pixels (x, y) and unit normals from a local PCA of the skeleton."""
    ys, xs = np.nonzero(skeleton)
    pts = np.stack([xs, ys], axis=1)
    n = len(pts)
    if n < 3:
        return pts, np.tile([0.0, 1.0], (n, 1))
    _, idx = KDTree(pts).query(pts, k=min(neighbours, n))
    local = pts[idx.reshape(n, -1)].astype(np.float64)
    local -= local.mean(axis=1, keepdims=True)
    cxx = (local[..., 0] ** 2).mean(1)
    cyy = (local[..., 1] ** 2).mean(1)
    cxy = (local[..., 0] * local[..., 1]).mean(1)
    theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    return pts, np.stack([-np.sin(theta), np.cos(theta)], axis=1)


def mask_widths(mask: np.ndarray, pts: np.ndarray, normals: np.ndarray,
                max_half_width_px: int = 80, step: float = 0.5) -> np.ndarray:
    """Paper-style width: march along the normal until leaving the crack mask."""
    h, w = mask.shape
    dist = {s: np.full(len(pts), float(max_half_width_px)) for s in (+1, -1)}
    done = {s: np.zeros(len(pts), bool) for s in (+1, -1)}
    for t in np.arange(step, max_half_width_px + step, step):
        for sign in (+1, -1):
            todo = ~done[sign]
            if not todo.any():
                continue
            p = pts[todo] + sign * t * normals[todo]
            xi, yi = np.rint(p[:, 0]).astype(int), np.rint(p[:, 1]).astype(int)
            inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            hit = np.ones(len(p), bool)
            hit[inside] = ~mask[yi[inside], xi[inside]]
            idx = np.nonzero(todo)[0][hit]
            dist[sign][idx] = t
            done[sign][idx] = True
        if done[+1].all() and done[-1].all():
            break
    return np.clip(dist[+1] + dist[-1] - 1.0, 1.0, None)


def fwhm_widths(grey: np.ndarray, pts: np.ndarray, normals: np.ndarray, crude_px: np.ndarray,
                step: float = 0.25, min_contrast: float = 8.0, chunk: int = 20000):
    """Sub-pixel width = full width at half minimum of the cross-section profile.

    Returns (widths, valid); where the profile has too little contrast the width
    falls back to ``crude_px`` and ``valid`` is False.
    """
    if len(pts) == 0:
        return crude_px, np.zeros(0, bool)
    R = float(np.clip(np.ceil(np.percentile(crude_px, 95) / 2.0) + 4, 5, 40))
    t = np.arange(-R, R + step / 2, step, dtype=np.float32)
    nT = len(t)
    idx = np.arange(nT)[None, :]
    m = max(2, int(0.15 * nT))
    out = crude_px.astype(np.float64).copy()
    valid_all = np.zeros(len(pts), bool)

    for s0 in range(0, len(pts), chunk):
        sl = slice(s0, min(s0 + chunk, len(pts)))
        p = pts[sl, None, :].astype(np.float32) + t[None, :, None] * normals[sl, None, :].astype(np.float32)
        prof = map_coordinates(grey, [p[..., 1], p[..., 0]], order=1, mode="nearest", output=np.float32)
        prof = uniform_filter1d(prof, size=3, axis=1, mode="nearest")

        window = np.abs(t)[None, :] <= (crude_px[sl, None] / 2.0 + 2.0)
        c = np.where(window, prof, np.inf).argmin(axis=1)
        vmin = prof[np.arange(len(prof)), c]
        base = 0.5 * (np.median(prof[:, :m], axis=1) + np.median(prof[:, -m:], axis=1))
        contrast = base - vmin
        half = vmin + 0.5 * contrast

        above = prof >= half[:, None]
        right_c = above & (idx > c[:, None])
        left_c = above & (idx < c[:, None])
        has = right_c.any(1) & left_c.any(1)
        r = right_c.argmax(1)
        l = nT - 1 - left_c[:, ::-1].argmax(1)
        r = np.clip(r, 1, nT - 1)
        l = np.clip(l, 0, nT - 2)
        rows = np.arange(len(prof))

        def frac(a, b):  # position of the half-level crossing between samples a and b
            den = prof[rows, b] - prof[rows, a]
            den = np.where(np.abs(den) < 1e-6, 1e-6, den)
            return np.clip((half - prof[rows, a]) / den, 0.0, 1.0)

        tr = t[r - 1] + frac(r - 1, r) * step
        tl = t[l] + frac(l, l + 1) * step
        width = tr - tl
        ok = has & (contrast >= min_contrast) & (width > 0.3) & (width < 2 * R - 1)
        seg = out[sl]
        seg[ok] = width[ok]
        out[sl] = seg
        valid_all[sl] = ok
    return out, valid_all


def fill_invalid_widths(pts: np.ndarray, widths: np.ndarray, valid: np.ndarray, k: int = 25) -> np.ndarray:
    """Give points without a reliable profile the median width of nearby reliable points."""
    if valid.all() or not valid.any():
        return widths
    tree = KDTree(pts[valid])
    _, idx = tree.query(pts[~valid], k=min(k, int(valid.sum())))
    out = widths.copy()
    out[~valid] = np.median(widths[valid][np.atleast_2d(idx)], axis=1)
    return out


def drop_wide_components(skeleton: np.ndarray, pts: np.ndarray, widths: np.ndarray,
                         widths_mask: np.ndarray, max_width_px: float):
    """Remove centreline components whose median width exceeds ``max_width_px``.

    Wide dark bands (shadow of a pole, a painted line, a stain) are not cracks, even though
    they are darker than both of their sides.
    """
    n, labels_ = cv2.connectedComponents(skeleton.astype(np.uint8), connectivity=8)
    labels = cast(NDArray[np.int32], labels_)
    lab = labels[pts[:, 1], pts[:, 0]]
    keep_label = np.ones(n, bool)
    keep_label[0] = False
    for k in range(1, n):
        sel = lab == k
        if sel.any() and np.median(widths[sel]) > max_width_px:
            keep_label[k] = False
    keep = keep_label[lab]
    return pts[keep], widths[keep], widths_mask[keep], keep_label[labels]


def draw_width_mask(shape, pts: np.ndarray, widths_px: np.ndarray) -> np.ndarray:
    """Crack mask rebuilt from the centreline: discs of the measured width."""
    m = np.zeros(shape, np.uint8)
    for (x, y), w in zip(pts, widths_px):
        cv2.circle(m, (int(x), int(y)), max(int(round(w / 2.0)), 0), 1, -1)
    return m.astype(bool)


def measure_widths(mask: np.ndarray, skeleton: np.ndarray, grey: np.ndarray | None = None,
                   subpixel: bool = False, min_contrast: float = 8.0,
                   assumed_width_px: float | None = None):
    """Return (points_xy, final_widths_px, mask_widths_px).

    ``assumed_width_px`` is used by the line detector, whose mask is not a
    reliable width estimate: the profile window then has that width and points
    without a clear profile inherit the width of their neighbours.
    """
    pts, normals = skeleton_points_and_normals(skeleton)
    if len(pts) == 0:
        e = np.empty(0, float)
        return pts, e, e
    if len(pts) < 3:
        one = np.ones(len(pts))
        return pts, one, one
    if assumed_width_px is not None and grey is not None:
        crude = np.full(len(pts), float(assumed_width_px))
        final, valid = fwhm_widths(grey, pts, normals, crude, min_contrast=min_contrast)
        final = reject_width_outliers(pts, fill_invalid_widths(pts, final, valid))
        return pts, final, final
    crude = reject_width_outliers(pts, mask_widths(mask, pts, normals))
    if subpixel and grey is not None:
        final, _ = fwhm_widths(grey, pts, normals, crude, min_contrast=min_contrast)
        final = reject_width_outliers(pts, final)
    else:
        final = crude
    return pts, final, crude
