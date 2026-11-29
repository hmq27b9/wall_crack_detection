"""Oriented line detector for textured surfaces (asphalt, rough concrete).

On rough surfaces a crack is hardly darker than the gaps between aggregate
grains, so thresholding intensity (the paper's approach) fails. What does
separate it is *shape*: a crack is a long, continuous dark line. The response

    R(x, y) = max over orientations and scales of  -(d2/dv2 G_v) * G_u  applied to the image

uses elongated kernels (long Gaussian along the line, narrow second-derivative
profile across it), so isolated specks give a weak response and continuous
lines a strong one. R is then segmented with the same adaptive MAD thresholds
and hysteresis as the intensity mode.
"""
from __future__ import annotations

import cv2
import numpy as np

_SIGMAS_V = (1.2, 2.0, 3.2, 5.0)       # cross-section sigmas (working-resolution px)


def _kernel(sig_u: float, sig_v: float, theta: float) -> np.ndarray:
    half = int(np.ceil(3 * sig_u))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    u = xx * np.cos(theta) + yy * np.sin(theta)      # along the line
    v = -xx * np.sin(theta) + yy * np.cos(theta)     # across the line
    k = np.exp(-u ** 2 / (2 * sig_u ** 2)) * (1 - v ** 2 / sig_v ** 2) * np.exp(-v ** 2 / (2 * sig_v ** 2))
    k -= k.mean()                                     # zero response on flat regions
    k /= np.abs(k).sum()                              # response ~ contrast in grey levels
    return k


def _response(f: np.ndarray, max_width_px: float, n_orient: int) -> np.ndarray:
    sig = [s for s in _SIGMAS_V if 2.5 * s <= max(max_width_px, 3.0)] or [_SIGMAS_V[0]]
    best = np.zeros_like(f)
    neg = -f                                           # dark line -> bright ridge
    for sv in sig:
        su = max(6.0, 3.0 * sv)
        for i in range(n_orient):
            r = cv2.filter2D(neg, -1, _kernel(su, sv, np.pi * i / n_orient), borderType=cv2.BORDER_REFLECT)
            np.maximum(best, r, out=best)
    return best


def line_response(grey: np.ndarray, max_width_px: float = 6.0, n_orient: int = 16,
                  max_work_pixels: float = 6e6) -> np.ndarray:
    """Dark-line response map (float32, same size as ``grey``).

    Large images are processed at reduced resolution (so the cost stays bounded)
    and the map is resized back; cracks must then be a few pixels wide at full resolution.
    """
    h, w = grey.shape
    f = grey.astype(np.float32)
    factor = max(1, int(np.ceil(np.sqrt(h * w / max_work_pixels))))
    if factor > 1:
        small = cv2.resize(f, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        r = _response(small, max_width_px / factor, n_orient)
        return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)
    return _response(f, max_width_px, n_orient)
