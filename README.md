# Wall Crack Detector

Python/PyQt6 implementation of the MAD adaptive-threshold crack detector from
Avendaño, Leander & Karoumi, *Sensors* 2024, 24, 2736, plus extensions that
address the weaknesses the paper reports (noise, width overestimation, k trade-off).

    pip install -r requirements.txt
    python main.py

## Structure (MVC)
- `models/`      algorithm + state (no Qt)
    - `mad_segmentation.py`  greyscale, illumination normalisation, tile statistics, thresholds, hysteresis
    - `line_detector.py`     oriented line filter response map (textured surfaces)
    - `noise_filter.py`      shape descriptors + ridge (line-likeness) filter
    - `crack_analysis.py`    Laplacian edges, skeleton, spur pruning, mask / sub-pixel (FWHM) widths
    - `geometry.py`          lens-distortion correction, perspective rectification
    - `crack_detector.py`    the pipeline + parameter/result dataclasses
    - `image_model.py`, `visualization.py`  state, I/O, overlays
- `controllers/` wires view signals to models, runs detection in a QThread
- `views/`       PyQt6 widgets only

## Paper method (all still available)
Per-tile threshold T = median - k·MAD, Laplacian edges, skeleton, width along the
normal, pinhole pixel size. Disable the extensions below to reproduce it.

## Extensions
1. Noise: hysteresis (strict seeds + loose growth), tile gating, shape filter
   (length, elongation, tortuosity), ridge filter.
2. Width: sub-pixel FWHM of the cross-section profile, spur pruning, outlier
   rejection, linear calibration (a, b) from magnifier measurements.
3. Maths: Double MAD, illumination normalisation, thresholds interpolated between
   overlapping tiles (no seams).
4. Scale: lens-distortion correction and perspective rectification from 4 corners
   of a reference rectangle of known size (pick them on the Scale tab).

## Two detectors
- **Intensity** (paper): thresholds darkness. Best on smooth surfaces where cracks are clearly darker.
- **Line** (new): thresholds the response of elongated line filters (16 orientations). Use it on
  textured surfaces such as asphalt, where aggregate grains are as dark as the crack. On a
  CrackTree-style asphalt image it recovered the whole crack network where the intensity
  detector found fragments. Large images are analysed at reduced resolution, so very thin
  cracks (1-2 px at full resolution) are better handled by the intensity detector.
- Choosing a detector in the *Detect* tab loads suitable defaults (the two use different k scales).

## Notes
- k ≤ 2.5: best for 0.1 mm cracks; with hysteresis the extra noise is largely rejected.
- The reference rectangle must lie in the same plane as the crack.
- After rectification, coordinates in the CSV refer to the rectified image.
- Thresholds (gate, ridge contrast, elongation …) were tuned on synthetic walls;
  re-tune them on your own photos.
