"""Crack segmentation with adaptive MAD thresholds.

Paper (Sec. 2.2-2.3): per sub-image threshold T = median - k * MAD, pixels
darker than T are crack candidates.

Improvements on top of the paper
  * Double MAD (separate scale for the dark side) - robust to skewed textures
  * tile statistics are bilinearly interpolated between overlapping tiles,
    so thresholds change smoothly and there are no seams at tile borders
  * optional illumination normalisation (removes shading / shadows)
  * strict seeds + loose mask for hysteresis thresholding, and per-tile gating
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray


# --------------------------------------------------------------- greyscale
def to_greyscale(bgr: np.ndarray) -> np.ndarray:
    """Eq. (1): Y = 0.299 R + 0.587 G + 0.114 B (what cv2 uses for BGR2GRAY)."""
    if bgr.ndim == 2:
        return bgr.copy()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def normalise_illumination(grey: np.ndarray, sigma_px: float = 150.0) -> np.ndarray:
    """Flatten slow brightness variation (shading, shadows).

    The background is estimated on a down-sampled copy: a grey closing removes
    thin dark structures (cracks), then a wide Gaussian smooths the result.
    """
    h, w = grey.shape
    s = 8 if min(h, w) >= 256 else 1
    small = cv2.resize(grey, (max(w // s, 1), max(h // s, 1)), interpolation=cv2.INTER_AREA)
    if s > 1:
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    small = cv2.GaussianBlur(small.astype(np.float32), (0, 0), max(sigma_px / s, 1.0))
    bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    out = grey.astype(np.float32) - bg + float(bg.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------- statistics
def robust_scale(values: np.ndarray, median: float, double_mad: bool = True) -> float:
    """MAD (Eq. 2) or the lower-side MAD ("double MAD")."""
    dev = values - median
    if double_mad:
        low = -dev[dev <= 0]
        return float(np.median(low)) if low.size else 0.0
    return float(np.median(np.abs(dev)))


def _starts(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, stride))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


@dataclass
class TileStats:
    ys: list[int]
    xs: list[int]
    th: int
    tw: int
    median: np.ndarray      # (ny, nx)
    scale: np.ndarray       # (ny, nx)  MAD or lower MAD, floored at 1 grey level
    extreme: np.ndarray     # (ny, nx)  pixels darker than median - gate_k*scale


def tile_statistics(grey: np.ndarray, tile_size: int, overlap: float,
                    double_mad: bool, gate_k: float, min_scale: float = 1.0) -> TileStats:
    h, w = grey.shape
    th, tw = min(tile_size, h), min(tile_size, w)
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    ys, xs = _starts(h, th, stride), _starts(w, tw, stride)
    med = np.zeros((len(ys), len(xs)), np.float32)
    sc = np.zeros_like(med)
    ext = np.zeros(med.shape, np.int32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            v = grey[y:y + th, x:x + tw].astype(np.float32).ravel()
            m = float(np.median(v))
            s = max(robust_scale(v, m, double_mad), min_scale)
            med[i, j], sc[i, j] = m, s
            ext[i, j] = np.count_nonzero(v < m - gate_k * s)
    return TileStats(ys, xs, th, tw, med, sc, ext)


def _axis_interp(n: int, centres: np.ndarray):
    """Lower index, upper index and fraction for linear interpolation between
    tile centres along one axis (clamped outside the first/last centre)."""
    if len(centres) == 1:
        z = np.zeros(n, int)
        return z, z, np.zeros(n, np.float32)
    idx = np.interp(np.arange(n), centres, np.arange(len(centres)))
    lo = np.clip(np.floor(idx).astype(int), 0, len(centres) - 2)
    return lo, lo + 1, (idx - lo).astype(np.float32)


# --------------------------------------------------------------- segmentation
@dataclass
class Segmentation:
    loose: np.ndarray      # pixels darker than median - k_loose * scale
    seeds: np.ndarray      # pixels darker than median - k_strict * scale
    gate: np.ndarray       # pixels inside at least one tile with strong dark outliers
    n_gated_tiles: int
    n_tiles: int


def segment_cracks(grey: np.ndarray, k_loose: float, k_strict: float | None = None,
                   tile_size: int = 224, overlap: float = 0.5, double_mad: bool = True,
                   gate_k: float = 5.0, gate_min_pixels: int = 15, band: int = 512,
                   min_scale: float = 1.0) -> Segmentation:
    h, w = grey.shape
    st = tile_statistics(grey, tile_size, overlap, double_mad, gate_k, min_scale)
    cy = np.array(st.ys, float) + st.th / 2.0
    cx = np.array(st.xs, float) + st.tw / 2.0
    ylo, yhi, yf = _axis_interp(h, cy)
    xlo, xhi, xf = _axis_interp(w, cx)

    # interpolate along x once for every tile row -> (ny, w)
    Mx = st.median[:, xlo] * (1 - xf) + st.median[:, xhi] * xf
    Sx = st.scale[:, xlo] * (1 - xf) + st.scale[:, xhi] * xf

    loose = np.zeros((h, w), bool)
    seeds = np.zeros((h, w), bool) if k_strict is not None else np.zeros((1, 1), bool)
    for r0 in range(0, h, band):
        r1 = min(r0 + band, h)
        f = yf[r0:r1, None]
        M = Mx[ylo[r0:r1]] * (1 - f) + Mx[yhi[r0:r1]] * f
        S = Sx[ylo[r0:r1]] * (1 - f) + Sx[yhi[r0:r1]] * f
        g = grey[r0:r1]
        loose[r0:r1] = g < M - k_loose * S
        if k_strict is not None:
            seeds[r0:r1] = g < M - k_strict * S

    gate = np.zeros((h, w), bool)
    gated = st.extreme >= gate_min_pixels
    for i, y in enumerate(st.ys):
        for j, x in enumerate(st.xs):
            if gated[i, j]:
                gate[y:y + st.th, x:x + st.tw] = True
    return Segmentation(loose, seeds, gate, int(gated.sum()), gated.size)


def hysteresis(loose: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Keep only the connected components of ``loose`` that contain a seed."""
    n, labels_ = cv2.connectedComponents(loose.astype(np.uint8), connectivity=8)
    labels = cast(NDArray[np.int32], labels_)
    keep = np.zeros(n, bool)
    keep[np.unique(labels[seeds])] = True
    keep[0] = False
    return keep[labels]
