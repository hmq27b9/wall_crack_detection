"""Oriented line detector for textured surfaces (asphalt, rough concrete).

On rough surfaces a crack is hardly darker than the gaps between aggregate
grains, so thresholding intensity (the paper's approach) fails. What does
separate it is *shape*: a crack is a long, continuous dark line.

Two design points make the detector robust to shadows:

* **Two-sided test.** For every orientation the mean brightness of a thin
  strip along the candidate line (C) is compared with the strips on its left (L)
  and right (R):      response = min(L, R) - C
  A crack is darker than *both* sides, so it responds; the edge of a shadow
  (darker on one side only) does not.
* **Log domain.** A shadow multiplies the brightness, so the detector works on
  log(brightness): a crack inside a shadow has the same relative contrast as one
  in the sun and is not drowned by the global brightness difference.

* **Saturation.** Very dark specks (pits, holes) would otherwise out-shout a thin crack, so
  darkness is capped at a few robust standard deviations below the local mean: the filter then
  counts *how far a dark structure extends*, not how black it is.
* **Directionality.** A round pit responds at every orientation, a crack at one. The response
  is  R(best orientation) - R(perpendicular orientation),  which is ~0 for blobs.

The response is then segmented with the same adaptive MAD thresholds and
hysteresis as the intensity mode.
"""
from __future__ import annotations

import cv2
import numpy as np

_SIGMAS_V = (1.2, 2.0, 3.2, 5.0)       # cross-section sigmas (working-resolution px)


def log_encode(grey: np.ndarray) -> np.ndarray:
    """log brightness, scaled so that its slope is 1 at mid-grey (128): a contrast of
    N grey levels in mid-tones is ~N units, and relatively larger in shadows."""
    return (136.0 * np.log(grey.astype(np.float32) + 8.0)).astype(np.float32)


def _strip_kernels(sig_u: float, sig_v: float, theta: float, offset: float):
    """Centre, left and right strip-averaging kernels (each sums to 1)."""
    half = int(np.ceil(max(3 * sig_u, offset + 3 * sig_v)))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    u = xx * np.cos(theta) + yy * np.sin(theta)       # along the line
    v = -xx * np.sin(theta) + yy * np.cos(theta)      # across the line
    gu = np.exp(-u ** 2 / (2 * sig_u ** 2))
    out = []
    for centre in (0.0, -offset, +offset):
        k = gu * np.exp(-(v - centre) ** 2 / (2 * sig_v ** 2))
        out.append((k / k.sum()).astype(np.float32))
    return out


def _saturate(f: np.ndarray, c: float, sigma: float = 12.0) -> np.ndarray:
    """Cap darkness at ``c`` robust standard deviations below the local mean."""
    if c <= 0:
        return f
    bg = cv2.GaussianBlur(f, (0, 0), sigma)
    d = f - bg
    scale = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    return bg + np.maximum(d, -c * max(scale, 1e-3))


def _response(f: np.ndarray, max_width_px: float, n_orient: int, length_sigma: float = 6.0) -> np.ndarray:
    n_orient += n_orient % 2                     # the perpendicular orientation must exist
    sig = [s for s in _SIGMAS_V if 2.5 * s <= max(max_width_px, 3.0)] or [_SIGMAS_V[0]]
    best = np.zeros_like(f)
    stack = np.empty((n_orient,) + f.shape, np.float32)
    for sv in sig:
        su, d = max(length_sigma, 3.0 * sv), 3.0 * sv
        for i in range(n_orient):
            kc, kl, kr = _strip_kernels(su, sv, np.pi * i / n_orient, d)
            c = cv2.filter2D(f, -1, kc, borderType=cv2.BORDER_REFLECT)
            l = cv2.filter2D(f, -1, kl, borderType=cv2.BORDER_REFLECT)
            r = cv2.filter2D(f, -1, kr, borderType=cv2.BORDER_REFLECT)
            stack[i] = np.minimum(l, r) - c
        idx = stack.argmax(axis=0)
        rmax = np.take_along_axis(stack, idx[None], axis=0)[0]
        rperp = np.take_along_axis(stack, ((idx + n_orient // 2) % n_orient)[None], axis=0)[0]
        np.maximum(best, rmax - np.maximum(rperp, 0.0), out=best)
    return np.maximum(best, 0.0)


def line_response(image: np.ndarray, max_width_px: float = 6.0, n_orient: int = 16,
                  max_work_pixels: float = 4e6, saturation: float = 2.5,
                  length_sigma: float = 6.0) -> np.ndarray:
    """Dark-line response map (float32, same size as ``image``).

    ``image`` should already be in the log domain (see ``log_encode``). Large images
    are processed at reduced resolution so the cost stays bounded, and the map is
    resized back; cracks must then be a few pixels wide at full resolution.
    """
    h, w = image.shape
    f = image.astype(np.float32)
    factor = max(1, int(np.ceil(np.sqrt(h * w / max_work_pixels))))
    if factor > 1:
        small = cv2.resize(f, (w // factor, h // factor), interpolation=cv2.INTER_AREA)
        r = _response(_saturate(small, saturation), max_width_px / factor, n_orient, length_sigma / factor)
        return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR)
    return _response(_saturate(f, saturation), max_width_px, n_orient, length_sigma)
