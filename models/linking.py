"""Gap bridging between crack fragments.

Faint stretches of a crack fall below the threshold, so one crack often shows up as a
chain of separate fragments. Two fragment ends are joined when

  * they belong to different fragments and are at most ``max_gap`` pixels apart, and
  * each end points toward the other (angle between its outward tangent and the
    connecting line below ``max_angle_deg``).

Random noise fragments rarely satisfy both, so chains only form along smooth, continuous
paths - which is what a crack is.
"""
from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

from .crack_analysis import _endpoints
from .noise_filter import longest_path


def _end_tangents(skeleton: np.ndarray, sk: np.ndarray, labels: np.ndarray, tangent_radius: float):
    """End points of skeleton fragments, their fragment label and outward unit tangent.

    The tangent points from the centroid of the nearby part of the same fragment to the end.
    ``ok`` is False where the fragment is too short for a direction estimate.
    """
    ey, ex = np.nonzero(_endpoints(sk))
    ends = np.stack([ex, ey], axis=1).astype(np.float64)
    end_lab = labels[ey, ex]
    tang = np.zeros_like(ends)
    ok = np.zeros(len(ends), bool)
    if len(ends) == 0:
        return ends, end_lab, tang, ok
    sy, sx = np.nonzero(skeleton)
    spts = np.stack([sx, sy], axis=1).astype(np.float64)
    slab = labels[sy, sx]
    stree = KDTree(spts)
    for i, (p, lab) in enumerate(zip(ends, end_lab)):
        idx = [j for j in stree.query_ball_point(p, tangent_radius) if slab[j] == lab]
        if len(idx) < 4:
            continue
        v = p - spts[idx].mean(axis=0)
        norm = np.linalg.norm(v)
        if norm > 1e-6:
            tang[i], ok[i] = v / norm, True
    return ends, end_lab, tang, ok


def link_gaps(mask: np.ndarray, skeleton: np.ndarray, max_gap: float = 20.0,
              max_angle_deg: float = 50.0, tangent_radius: float = 10.0):
    """Return (mask, skeleton, number_of_links) with fragment ends bridged."""
    if max_gap <= 0 or not skeleton.any():
        return mask, skeleton, 0
    sk = skeleton.astype(np.uint8)
    n, labels_ = cv2.connectedComponents(sk, connectivity=8)
    if n <= 2:
        return mask, skeleton, 0           # a single fragment: nothing to join
    labels = cast(NDArray[np.int32], labels_)

    ends, end_lab, tang, ok = _end_tangents(skeleton, sk, labels, tangent_radius)
    if len(ends) < 2:
        return mask, skeleton, 0

    cos_t = np.cos(np.radians(max_angle_deg))
    etree = KDTree(ends)
    pairs = set()
    for i in range(len(ends)):
        if not ok[i]:
            continue
        best, best_score = -1, np.inf
        for j in etree.query_ball_point(ends[i], max_gap):
            if j == i or not ok[j] or end_lab[j] == end_lab[i]:
                continue
            v = ends[j] - ends[i]
            d = float(np.linalg.norm(v))
            if d < 1e-6:
                continue
            if tang[i] @ v / d < cos_t or tang[j] @ (-v) / d < cos_t:
                continue
            score = d * (2.0 - 0.5 * (tang[i] @ v / d + tang[j] @ (-v) / d))   # shorter + straighter wins
            if score < best_score:
                best, best_score = j, score
        if best >= 0:
            pairs.add((min(i, best), max(i, best)))

    m = mask.astype(np.uint8).copy()
    s = sk.copy()
    for i, j in pairs:
        a = (int(ends[i][0]), int(ends[i][1]))
        b = (int(ends[j][0]), int(ends[j][1]))
        cv2.line(s, a, b, 1, 1)
        cv2.line(m, a, b, 1, 3)
    return m.astype(bool), s.astype(bool), len(pairs)


def trace_extensions(response: np.ndarray, mask: np.ndarray, skeleton: np.ndarray, max_len: float = 150.0,
                     percentile: float = 96.0, cone_deg: float = 35.0, step: float = 2.0,
                     window: int = 12, tangent_radius: float = 10.0, min_seed_px: int = 25):
    """Extend fragment ends along the line-response ridge (tracking).

    From every fragment end the tracker repeatedly looks at candidate positions inside a narrow
    forward cone and moves to the one with the strongest line response, steering with momentum.
    It stops when the response averaged over the last ``window`` steps falls below the given
    percentile of the whole response map (the clutter level), or when it leaves the image or
    touches another fragment; the trailing stretch that no longer met the criterion is discarded.
    Clutter cannot sustain a high average along a smooth path, a faint crack can.

    Only the two ends of the longest path of each fragment (with at least ``min_seed_px`` skeleton
    pixels) are extended: a crack continues from its main path, not from the tips of small side spurs.

    Returns (mask, skeleton, number_of_traced_extensions).
    """
    if max_len <= 0 or not skeleton.any():
        return mask, skeleton, 0
    sk = skeleton.astype(np.uint8)
    n, labels_, cstats, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    labels = cast(NDArray[np.int32], labels_)
    ends, end_lab, tang, ok = _end_tangents(skeleton, sk, labels, tangent_radius)
    if len(ends) == 0:
        return mask, skeleton, 0

    # ends of the longest path of every substantial fragment: the only places a crack may continue from
    count = np.bincount(labels[skeleton], minlength=n)
    main_ends = []
    for k in range(1, n):
        if count[k] < min_seed_px:
            continue
        x0, y0, cw, ch = (int(cstats[k, i]) for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        crop = skeleton[y0:y0 + ch, x0:x0 + cw] & (labels[y0:y0 + ch, x0:x0 + cw] == k)
        _, _, a, b = longest_path(crop)
        main_ends += [(x0 + a[0], y0 + a[1]), (x0 + b[0], y0 + b[1])]
    if not main_ends:
        return mask, skeleton, 0
    main_ends_arr = np.array(main_ends, float)

    h, w = response.shape
    tau = float(np.percentile(response, percentile))
    # smooth slightly so that the single-pixel maximum search is stable
    resp = cv2.GaussianBlur(response.astype(np.float32), (0, 0), 1.0)
    angles = np.radians(np.linspace(-cone_deg, cone_deg, 9))
    m = mask.astype(np.uint8).copy()
    s = sk.copy()
    n_traced = 0

    def sample(p: np.ndarray) -> float:
        x, y = float(p[0]), float(p[1])
        if x < 0 or y < 0 or x > w - 1 or y > h - 1:
            return -1.0
        x0, y0 = int(x), int(y)
        x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
        fx, fy = x - x0, y - y0
        return float((resp[y0, x0] * (1 - fx) + resp[y0, x1] * fx) * (1 - fy)
                     + (resp[y1, x0] * (1 - fx) + resp[y1, x1] * fx) * fy)

    for i in range(len(ends)):
        if not ok[i] or np.min(np.hypot(*(main_ends_arr - ends[i]).T)) > 2.5:
            continue
        pos = ends[i].copy()
        d = tang[i].copy()
        own = end_lab[i]
        path = [pos.copy()]
        vals: list[float] = []
        last_good = 0
        for _ in range(int(max_len / step)):
            cand = []
            for a in angles:
                ca, sa = np.cos(a), np.sin(a)
                dd = np.array([d[0] * ca - d[1] * sa, d[0] * sa + d[1] * ca])
                p = pos + step * dd
                cand.append((sample(p) - 0.15 * tau * abs(a) / max(angles[-1], 1e-6), p, dd))
            score, newp, newd = max(cand, key=lambda t: t[0])
            if score < 0:                      # left the image
                break
            vals.append(sample(newp))
            pos = newp
            d = 0.6 * d + 0.4 * newd
            d /= max(np.linalg.norm(d), 1e-6)
            path.append(pos.copy())
            x, y = int(round(pos[0])), int(round(pos[1]))
            if 0 <= x < w and 0 <= y < h:
                hit = labels[y, x]
                if hit != 0 and hit != own:    # reached another fragment: merge and stop
                    last_good = len(path) - 1
                    break
            if len(vals) >= window and np.mean(vals[-window:]) >= tau:
                last_good = len(path) - 1
            elif len(vals) >= window and np.mean(vals[-window:]) < 0.7 * tau:
                break                          # clearly lost the crack
        if last_good > 0:
            pts = np.round(np.array(path[:last_good + 1])).astype(np.int32)
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(s, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, 1)
                cv2.line(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 1, 3)
            n_traced += 1
    return m.astype(bool), s.astype(bool), n_traced
