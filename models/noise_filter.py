"""Component-level noise rejection (shape descriptors + ridge strength).

A crack is long, thin and line-like, whereas pits, stains and aggregate
shadows are compact (blob-like) or form tangled webs. For every connected
component of the candidate mask we compute

  * skeleton length  L                      (crack length)
  * elongation       L^2 / A                (~ length / mean width, tiny for blobs)
  * tortuosity       L / bounding-box diag  (huge for noise webs)
  * ridge strength   mean line-contrast along the skeleton (Hessian based;
                     responds to lines, not to blobs)
"""
from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray


def _ridge_response(crop: np.ndarray, sigmas=(1.5, 2.5, 4.0)) -> np.ndarray:
    """Dark-line strength in grey levels: sigma^2 * (lambda1 - |lambda2|)."""
    f = crop.astype(np.float32)
    kxx = np.array([[1, -2, 1]], np.float32)
    kyy = kxx.T.copy()
    kxy = 0.25 * np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], np.float32)
    best = np.zeros_like(f)
    for s in sigmas:
        g = cv2.GaussianBlur(f, (0, 0), s)
        a, d, b = cv2.filter2D(g, -1, kxx), cv2.filter2D(g, -1, kyy), cv2.filter2D(g, -1, kxy)
        mean = 0.5 * (a + d)
        rad = np.sqrt((0.5 * (a - d)) ** 2 + b * b)
        l1, l2 = mean + rad, mean - rad          # l1 >= l2 ; dark valley => l1 >> 0
        best = np.maximum(best, np.maximum(s * s * (l1 - np.abs(l2)), 0))
    return best


def ridge_at_points(grey: np.ndarray, pts_xy: np.ndarray, band: int = 512, pad: int = 20) -> np.ndarray:
    """Ridge response sampled at given points; computed band by band to limit memory."""
    out = np.zeros(len(pts_xy), np.float32)
    h = grey.shape[0]
    for r0 in range(0, h, band):
        r1 = min(r0 + band, h)
        sel = np.nonzero((pts_xy[:, 1] >= r0) & (pts_xy[:, 1] < r1))[0]
        if sel.size == 0:
            continue
        a, b = max(r0 - pad, 0), min(r1 + pad, h)
        resp = _ridge_response(grey[a:b])
        out[sel] = resp[pts_xy[sel, 1] - a, pts_xy[sel, 0]]
    return out


def filter_components(mask: np.ndarray, skeleton: np.ndarray, grey: np.ndarray, *,
                      use_shape: bool, min_length_px: float, min_elongation: float,
                      max_tortuosity: float, use_ridge: bool, ridge_min: float):
    """Return (filtered_mask, filtered_skeleton, info)."""
    n, labels_, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    labels = cast(NDArray[np.int32], labels_)
    keep = np.ones(n, bool)
    keep[0] = False
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    length = np.bincount(labels[skeleton], minlength=n).astype(np.float64)

    if use_shape:
        diag = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]).astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            elong = np.where(area > 0, length ** 2 / area, 0.0)
            tort = length / np.maximum(diag, 1.0)
        keep &= (length >= min_length_px) & (elong >= min_elongation) & (tort <= max_tortuosity)

    if use_ridge:
        ys, xs = np.nonzero(skeleton)
        pts = np.stack([xs, ys], 1)
        resp = ridge_at_points(grey, pts)
        total = np.bincount(labels[ys, xs], weights=resp, minlength=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_ridge = np.where(length > 0, total / length, 0.0)
        keep &= mean_ridge >= ridge_min

    new_mask = keep[labels]
    info = {"components_before": int(n - 1), "components_after": int(keep.sum())}
    return new_mask, skeleton & new_mask, info
