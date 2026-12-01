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
    - `noise_filter.py`      shape descriptors, ridge filter, longest-path analysis
    - `linking.py`           gap bridging between fragments and tracking of faint extensions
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

## Three detectors
- **Intensity** (paper): thresholds darkness. Best on smooth surfaces where cracks are clearly darker.
- **Line** (new): thresholds the response of elongated line filters (16 orientations). Use it on
  textured surfaces such as asphalt, where aggregate grains are as dark as the crack. On a
  CrackTree-style asphalt image it recovered the whole crack network where the intensity
  detector found fragments. Large images are analysed at reduced resolution, so very thin
  cracks (1-2 px at full resolution) are better handled by the intensity detector.
- The line detector is shadow-robust: it requires the crack to be darker than *both* sides (a shadow
  edge is darker on one side only) and works on log-brightness (a crack inside a shadow keeps its
  relative contrast). Wide dark bands (e.g. a pole's shadow) are rejected using *Max. crack width*.
- **Low contrast** (new): for faint cracks that blend into the surface. It is the line detector with
  longer filters (clutter is short and randomly oriented, a crack is long and smooth) plus *tracking*:
  from the ends of the main path of each confident fragment it follows the line response while the
  response stays above the clutter level (default 97th percentile; lower reaches further but may follow
  texture). It joins faint stretches that plain line mode leaves broken.
- Choosing a detector in the *Detect* tab loads suitable defaults (the detectors use different k scales).
  Line defaults: k 3.0 / 5.0, gap bridging 40 px, ridge 4, min. length 50 px (scale the pixel
  values to your image size).
- The line response saturates extreme darkness (so black pits cannot dominate) and requires a
  single dominant orientation (so round pits give ~0). Fragments of one crack are joined when
  their ends are close and point at each other (*Gap bridging*).

## Notes
- k ≤ 2.5: best for 0.1 mm cracks; with hysteresis the extra noise is largely rejected.
- The reference rectangle must lie in the same plane as the crack.
- After rectification, coordinates in the CSV refer to the rectified image.
- Thresholds (gate, ridge contrast, elongation …) were tuned on synthetic walls;
  re-tune them on your own photos.
