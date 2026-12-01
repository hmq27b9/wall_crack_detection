"""Pipeline: geometry -> grey -> (illumination) -> MAD segmentation -> noise
rejection -> edges/skeleton -> widths (+ calibration)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .crack_analysis import (compute_skeleton, draw_width_mask, drop_wide_components,
                             laplacian_edges, measure_widths, pixel_size_mm, prune_spurs)
from .geometry import rectify_plane, undistort_image, undistort_points
from .mad_segmentation import (hysteresis, normalise_illumination, segment_cracks,
                               to_greyscale)
from .linking import link_gaps, trace_extensions
from .line_detector import line_response, log_encode
from .noise_filter import filter_components


@dataclass
class DetectionParams:
    # --- detector
    detector: str = "intensity"       # "intensity" (paper), "line" (textured) or "lowcontrast" (faint cracks)
    line_length_sigma: float = 6.0    # along-line integration length of the line filters (px)
    line_orientations: int = 16
    line_max_width_px: float = 5.0    # widest crack expected (px); wider bands are rejected (line detector)
    # --- MAD segmentation
    k: float = 2.5                    # loose / single threshold factor (paper: 2.0-3.5)
    use_hysteresis: bool = True       # strict seeds + loose growth
    k_strict: float = 3.5
    double_mad: bool = True           # lower-side MAD for the dark tail
    tile_size: int = 224              # paper value
    tile_overlap: float = 0.5         # fraction; thresholds interpolated between tiles
    normalise_illumination: bool = True
    illumination_sigma_px: float = 150.0
    # --- noise rejection
    use_tile_gating: bool = True
    gate_k: float = 5.0
    gate_min_pixels: int = 15
    use_shape_filter: bool = True
    min_length_px: int = 20           # skeleton length
    min_elongation: float = 5.0       # L^2 / area
    max_tortuosity: float = 8.0       # L / bbox diagonal
    use_ridge_filter: bool = True
    ridge_min: float = 6.0            # grey levels
    # --- width
    prune_spur_px: int = 8            # remove skeleton branches shorter than this
    link_gap_px: float = 0.0          # bridge gaps between aligned fragments up to this length (0 = off)
    track_max_px: float = 0.0         # trace faint extensions from fragment ends up to this length (0 = off)
    track_percentile: float = 97.0    # response percentile the tracked path must sustain (higher = stricter)
    subpixel_width: bool = True
    min_profile_contrast: float = 8.0
    cal_a: float = 1.0                # width_mm_final = a * width_mm + b
    cal_b: float = 0.0
    # --- scale / geometry
    use_manual_pixel_size: bool = False
    manual_pixel_size_mm: float = 0.1
    distance_m: float = 1.0
    angle_of_view_deg: float = 40.4
    use_undistort: bool = False
    k1: float = 0.0
    k2: float = 0.0
    use_perspective: bool = False
    ref_width_mm: float = 0.0
    ref_height_mm: float = 0.0
    perspective_corners: list | None = None   # [(x,y)] TL, TR, BR, BL in the original image


@dataclass
class DetectionResult:
    processed_bgr: np.ndarray         # image the masks refer to (rectified if enabled)
    mask: np.ndarray
    edges: np.ndarray
    skeleton: np.ndarray
    points_xy: np.ndarray
    widths_px: np.ndarray             # final widths (sub-pixel or mask based)
    widths_px_mask: np.ndarray        # paper-style mask widths, for reference
    pixel_size_mm: float
    params: DetectionParams = field(default_factory=DetectionParams)
    info: dict = field(default_factory=dict)

    @property
    def widths_mm(self) -> np.ndarray:
        w = self.widths_px * self.pixel_size_mm
        return np.clip(self.params.cal_a * w + self.params.cal_b, 0.0, None)

    def summary(self) -> dict:
        w = self.widths_mm
        has = len(w) > 0
        return {
            "pixel_size_mm": self.pixel_size_mm,
            "crack_pixels": int(self.mask.sum()),
            "crack_area_mm2": float(self.mask.sum() * self.pixel_size_mm ** 2),
            "approx_length_mm": float(len(w) * self.pixel_size_mm),
            "mean_width_mm": float(w.mean()) if has else 0.0,
            "median_width_mm": float(np.median(w)) if has else 0.0,
            "max_width_mm": float(w.max()) if has else 0.0,
            "min_width_mm": float(w.min()) if has else 0.0,
        }


class CrackDetector:
    # ------------------------------------------------------------ geometry
    @staticmethod
    def _prepare_geometry(bgr: np.ndarray, p: DetectionParams):
        valid, mm_px, notes = None, None, []
        img = bgr
        if p.use_undistort and (p.k1 != 0 or p.k2 != 0):
            img = undistort_image(img, p.k1, p.k2)
            notes.append(f"lens undistortion (k1={p.k1:g}, k2={p.k2:g})")
        if p.use_perspective:
            if not p.perspective_corners or len(p.perspective_corners) != 4:
                raise ValueError("Perspective rectification needs 4 reference corners.")
            corners = np.array(p.perspective_corners, float)
            if p.use_undistort and (p.k1 != 0 or p.k2 != 0):
                corners = undistort_points(corners, bgr.shape[1], bgr.shape[0], p.k1, p.k2)
            img, valid, mm_px, _ = rectify_plane(img, corners, p.ref_width_mm, p.ref_height_mm)
            notes.append(f"perspective rectified ({img.shape[1]}x{img.shape[0]} px, {mm_px:.4f} mm/px)")
        return img, valid, mm_px, notes

    # ------------------------------------------------------------ detection
    def detect(self, bgr: np.ndarray, p: DetectionParams) -> DetectionResult:
        if p.use_hysteresis and p.k_strict < p.k:
            raise ValueError("k (strict) must be >= k (loose).")
        img, valid, geo_mm_px, notes = self._prepare_geometry(bgr, p)

        grey = to_greyscale(img)
        if valid is not None and valid.any() and not valid.all():
            grey[~valid] = np.uint8(np.median(grey[valid]))   # keep warp borders from skewing statistics
        line_mode = p.detector in ("line", "lowcontrast")
        if line_mode:
            # log domain handles shadows and shading, so no additive normalisation here;
            # `profile` is the image used for thresholding, width profiles and the ridge test
            profile = log_encode(grey)
            low = p.detector == "lowcontrast"
            # the low-contrast detector integrates over a longer stretch of the line: clutter (short,
            # randomly oriented) averages out much faster than a long smooth crack does
            length = max(p.line_length_sigma, 14.0) if low else p.line_length_sigma
            orient = max(p.line_orientations, 24) if low else p.line_orientations
            response = line_response(profile, p.line_max_width_px, orient, length_sigma=length)
            signal = -response
            notes.append("low-contrast line detector" if low else "line detector (log domain, two-sided)")
        else:
            response = None
            if p.normalise_illumination:
                grey = normalise_illumination(grey, p.illumination_sigma_px)
                notes.append("illumination normalised")
            profile = grey
            signal = grey
        seg = segment_cracks(
            signal, p.k, p.k_strict if p.use_hysteresis else None, p.tile_size, p.tile_overlap,
            p.double_mad, p.gate_k, p.gate_min_pixels, min_scale=0.5 if line_mode else 1.0)

        if p.use_hysteresis:
            seeds = seg.seeds & seg.gate if p.use_tile_gating else seg.seeds
            mask = hysteresis(seg.loose, seeds)
        else:
            mask = seg.loose & seg.gate if p.use_tile_gating else seg.loose
        if valid is not None:
            mask &= cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

        skeleton = prune_spurs(compute_skeleton(mask), p.prune_spur_px)
        info = {"tiles": seg.n_tiles, "gated_tiles": seg.n_gated_tiles, "notes": notes}
        if p.link_gap_px > 0:
            mask, skeleton, n_links = link_gaps(mask, skeleton, p.link_gap_px)
            info["links"] = n_links
        if p.track_max_px > 0 and response is not None:
            mask, skeleton, n_traced = trace_extensions(response, mask, skeleton, p.track_max_px, p.track_percentile)
            info["traced"] = n_traced
        if p.use_shape_filter or p.use_ridge_filter:
            mask, skeleton, finfo = filter_components(
                mask, skeleton, profile, use_shape=p.use_shape_filter, min_length_px=p.min_length_px,
                min_elongation=p.min_elongation, max_tortuosity=p.max_tortuosity,
                use_ridge=p.use_ridge_filter, ridge_min=p.ridge_min)
            info.update(finfo)

        pts, widths, widths_mask = measure_widths(
            mask, skeleton, profile, p.subpixel_width or line_mode, p.min_profile_contrast,
            assumed_width_px=p.line_max_width_px if line_mode else None)
        if line_mode:
            if len(pts):
                pts, widths, widths_mask, skeleton = drop_wide_components(
                    skeleton, pts, widths, widths_mask, p.line_max_width_px)
            mask = draw_width_mask(mask.shape, pts, widths)   # mask consistent with measured widths
        edges = laplacian_edges(mask)

        if geo_mm_px is not None:
            pw = geo_mm_px
        elif p.use_manual_pixel_size:
            pw = p.manual_pixel_size_mm
        else:
            pw = pixel_size_mm(p.distance_m * 1000.0, p.angle_of_view_deg, img.shape[1])
        return DetectionResult(img, mask, edges, skeleton, pts, widths, widths_mask, pw, p, info)
