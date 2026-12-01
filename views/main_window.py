"""Main window (PyQt6). Contains no detection logic: it only emits signals."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGroupBox, QLabel, QMainWindow,
                             QMessageBox, QPlainTextEdit, QProgressBar,
                             QPushButton, QSpinBox, QSplitter, QTabWidget,
                             QVBoxLayout, QWidget)

from models.visualization import MODES
from .image_viewer import ImageViewer


def _dspin(lo, hi, val, step=0.1, dec=2, suffix="", tip=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def _ispin(lo, hi, val, suffix="", tip=""):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    if tip:
        s.setToolTip(tip)
    return s


def _check(text, on=True, tip=""):
    c = QCheckBox(text)
    c.setChecked(on)
    if tip:
        c.setToolTip(tip)
    return c


class MainWindow(QMainWindow):
    open_requested = pyqtSignal(str, arguments=["path"])
    detect_requested = pyqtSignal(arguments=[])
    mode_changed = pyqtSignal(str, arguments=["mode"])
    export_overlay_requested = pyqtSignal(str, arguments=["path"])
    export_csv_requested = pyqtSignal(str, arguments=["path"])
    pick_corners_requested = pyqtSignal(arguments=[])
    corners_picked = pyqtSignal(list, arguments=["points"])
    pick_cancelled = pyqtSignal(arguments=[])

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Wall Crack Detector - MAD adaptive threshold")
        self.resize(1400, 860)

        self.viewer = ImageViewer()
        self.viewer.points_picked.connect(self.corners_picked.emit)
        self.viewer.pick_cancelled.connect(self.pick_cancelled.emit)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_side_panel())
        splitter.addWidget(self.viewer)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self._status("Open an image to begin.")
        self.set_actions_enabled(False, False)

    def _status(self, message: str) -> None:
        bar = self.statusBar()
        if bar is not None:
            bar.showMessage(message)

    # ------------------------------------------------------------ building
    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(420)
        lay = QVBoxLayout(panel)

        self.btn_open = QPushButton("Open image…")
        self.btn_open.clicked.connect(self._on_open)
        self.lbl_info = QLabel("No image loaded")
        self.lbl_info.setWordWrap(True)
        lay.addWidget(self.btn_open)
        lay.addWidget(self.lbl_info)

        tabs = QTabWidget()
        tabs.addTab(self._tab_segmentation(), "Detect")
        tabs.addTab(self._tab_noise(), "Noise")
        tabs.addTab(self._tab_width(), "Width")
        tabs.addTab(self._tab_scale(), "Scale")
        self.sp_linew.setEnabled(False)
        lay.addWidget(tabs)

        self.btn_detect = QPushButton("Detect cracks")
        self.btn_detect.clicked.connect(self.detect_requested.emit)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        lay.addWidget(self.btn_detect)
        lay.addWidget(self.progress)

        row = QWidget()
        rl = QFormLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(MODES)
        self.cmb_mode.currentTextChanged.connect(self.mode_changed.emit)
        self.btn_fit = QPushButton("Fit to window")
        self.btn_fit.clicked.connect(self.viewer.fit)
        rl.addRow("Display", self.cmb_mode)
        rl.addRow(self.btn_fit)
        lay.addWidget(row)

        self.txt_results = QPlainTextEdit()
        self.txt_results.setReadOnly(True)
        self.txt_results.setPlaceholderText("Results will appear here.")
        lay.addWidget(self.txt_results, 1)

        self.btn_png = QPushButton("Export overlay image…")
        self.btn_png.clicked.connect(self._on_export_png)
        self.btn_csv = QPushButton("Export widths (CSV)…")
        self.btn_csv.clicked.connect(self._on_export_csv)
        lay.addWidget(self.btn_png)
        lay.addWidget(self.btn_csv)
        return panel

    def _tab_segmentation(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.cmb_detector = QComboBox()
        self.cmb_detector.addItems(["Intensity (paper, smooth surfaces)", "Line (textured: asphalt, rough concrete)",
                                    "Low contrast (faint cracks that blend in)"])
        self.cmb_detector.setToolTip("Intensity: threshold darkness (the paper's method).\n"
                                     "Line: threshold the response of elongated line filters; use when the surface\n"
                                     "texture is as dark as the crack.\n"
                                     "Low contrast: line detector with longer filters plus tracking of faint\n"
                                     "extensions from confident stretches. Selecting a mode loads suitable defaults.")
        self.cmb_detector.currentIndexChanged.connect(self._on_detector_changed)
        self.sp_linew = _dspin(2.0, 60.0, 5.0, 1.0, 1, " px", "Widest crack expected, in pixels (line detector).\nComponents that are wider than this on average are rejected as bands\n(shadow of a pole, painted line). Large images are analysed at reduced resolution.")
        self.sp_k = _dspin(1.0, 12.0, 2.5, tip="Loose threshold: T = median - k·MAD.\nLow k = sensitive (finds 0.1 mm cracks), more noise.")
        self.chk_hyst = _check("Hysteresis (strict seeds + loose growth)", True,
                               "Keep loose-threshold regions only if they contain a pixel found with the strict k.\n"
                               "Lets you use a low k for continuity without the noise.")
        self.sp_kstrict = _dspin(1.0, 15.0, 3.5, tip="Strict threshold factor used for seeds (must be ≥ k).")
        self.chk_dmad = _check("Double MAD (dark-side scale)", True,
                               "Use the MAD of the below-median half only; robust to skewed concrete textures.")
        self.sp_tile = _ispin(32, 1024, 224, " px")
        self.sp_overlap = _ispin(0, 75, 50, " %", "Tile overlap. Thresholds are interpolated between tile centres, so there are no seams.")
        self.chk_illum = _check("Normalise illumination", True, "Remove shading and soft shadows before thresholding.\n(Intensity detector only; the line detector works in the log domain.)")
        self.sp_illum = _dspin(20, 1000, 150, 10, 0, " px", "Scale of the background estimate; larger than the widest crack.")
        f.addRow(self._section("Detector"))
        f.addRow(self.cmb_detector)
        f.addRow("Max. crack width", self.sp_linew)
        f.addRow(self._section("MAD threshold"))
        f.addRow("k (loose / single)", self.sp_k)
        f.addRow(self.chk_hyst)
        f.addRow("k (strict seeds)", self.sp_kstrict)
        f.addRow(self.chk_dmad)
        f.addRow("Sub-image size", self.sp_tile)
        f.addRow("Tile overlap", self.sp_overlap)
        f.addRow(self.chk_illum)
        f.addRow("Illumination scale", self.sp_illum)
        return w

    def _tab_noise(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.chk_gate = _check("Tile gating", True,
                               "Only accept detections in tiles that contain strongly dark pixels.\n"
                               "Removes false alarms from uniform, crack-free areas.")
        self.sp_gatek = _dspin(2.0, 12.0, 5.0, tip="A tile is 'active' if it has pixels darker than median - gate_k·MAD.")
        self.sp_gatepx = _ispin(1, 5000, 15, " px")
        self.chk_shape = _check("Shape filter", True, "Reject compact blobs and tangled webs.")
        self.sp_minlen = _ispin(2, 2000, 20, " px", "Minimum skeleton length (crack length).")
        self.sp_elong = _dspin(0.0, 100.0, 5.0, 0.5, 1, "", "Elongation = length² / area  (≈ length / mean width).")
        self.sp_tort = _dspin(1.0, 50.0, 8.0, 0.5, 1, "", "Tortuosity = skeleton length / bounding-box diagonal.")
        self.sp_link = _dspin(0.0, 200.0, 0.0, 5.0, 0, " px",
                              "Bridge gaps between crack fragments whose ends point at each other\n"
                              "(0 = off). Faint stretches otherwise break one crack into pieces that\n"
                              "are each too short to pass the length filter.")
        self.sp_track = _dspin(0.0, 600.0, 0.0, 10.0, 0, " px",
                               "Extend crack ends by following the line response while it stays above the\n"
                               "clutter level (0 = off). Finds faint continuations of confident stretches.")
        self.sp_trackpct = _dspin(80.0, 99.9, 97.0, 0.5, 1, " %",
                                  "Response percentile that the tracked path must sustain.\n"
                                  "Lower = reaches further but may follow texture.")
        self.chk_ridge = _check("Ridge (line-likeness) filter", True,
                                "Reject components whose centreline is not a dark line (Hessian-based).")
        self.sp_ridge = _dspin(0.0, 100.0, 6.0, 0.5, 1, " gl", "Minimum mean line contrast (grey levels) along the centreline.")
        f.addRow(self._section("Tile gating"))
        f.addRow(self.chk_gate)
        f.addRow("Gate k", self.sp_gatek)
        f.addRow("Min. dark pixels", self.sp_gatepx)
        f.addRow(self._section("Gap bridging"))
        f.addRow("Max. gap", self.sp_link)
        f.addRow(self._section("Tracking"))
        f.addRow("Max. extension", self.sp_track)
        f.addRow("Strictness", self.sp_trackpct)
        f.addRow(self._section("Shape descriptors"))
        f.addRow(self.chk_shape)
        f.addRow("Min. length", self.sp_minlen)
        f.addRow("Min. elongation", self.sp_elong)
        f.addRow("Max. tortuosity", self.sp_tort)
        f.addRow(self._section("Ridge filter"))
        f.addRow(self.chk_ridge)
        f.addRow("Min. contrast", self.sp_ridge)
        return w

    def _tab_width(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        self.chk_sub = _check("Sub-pixel width (FWHM of cross-section)", True,
                              "Width from the intensity profile across the crack instead of counting\n"
                              "thresholded pixels. Removes most of the overestimation of the paper's method.")
        self.sp_prune = _ispin(0, 50, 8, " px", "Remove skeleton spurs shorter than this before measuring widths (0 = off).")
        self.sp_contrast = _dspin(1.0, 100.0, 8.0, 1.0, 1, " gl", "Minimum depth of the crack profile; otherwise the mask width is used.")
        self.sp_cala = _dspin(0.1, 5.0, 1.0, 0.01, 3, "", "Linear calibration: width_final = a · width + b (mm).\nFit it from your magnifier measurements.")
        self.sp_calb = _dspin(-2.0, 2.0, 0.0, 0.01, 3, " mm")
        f.addRow(self._section("Measurement"))
        f.addRow("Spur pruning", self.sp_prune)
        f.addRow(self.chk_sub)
        f.addRow("Min. profile contrast", self.sp_contrast)
        f.addRow(self._section("Calibration"))
        f.addRow("a (gain)", self.sp_cala)
        f.addRow("b (offset)", self.sp_calb)
        return w

    def _tab_scale(self) -> QWidget:
        w = QWidget()
        f = QFormLayout(w)
        # pinhole
        self.sp_dist = _dspin(0.05, 50.0, 1.0, 0.1, 3, " m")
        self.sp_aov = _dspin(1.0, 180.0, 40.4, 0.1, 1, " °", "Horizontal angle of view of the lens.")
        self.chk_manual = _check("Enter mm/pixel manually", False)
        self.sp_mm = _dspin(0.001, 50.0, 0.1, 0.01, 4, " mm/px")
        self.chk_manual.toggled.connect(self._refresh_scale_enabled)
        f.addRow(self._section("Pinhole model (perpendicular camera)"))
        f.addRow("Distance u", self.sp_dist)
        f.addRow("Angle of view α", self.sp_aov)
        f.addRow(self.chk_manual)
        f.addRow(self.sp_mm)
        # lens
        self.chk_undist = _check("Correct lens distortion", False, "Radial distortion: barrel < 0, pincushion > 0 (typical |k1| < 0.2).")
        self.sp_k1 = _dspin(-1.0, 1.0, 0.0, 0.01, 4)
        self.sp_k2 = _dspin(-1.0, 1.0, 0.0, 0.01, 4)
        f.addRow(self._section("Lens distortion"))
        f.addRow(self.chk_undist)
        f.addRow("k1", self.sp_k1)
        f.addRow("k2", self.sp_k2)
        # perspective
        self.chk_persp = _check("Rectify perspective using a reference", False,
                                "Warps the image to a fronto-parallel view with uniform mm/pixel.\n"
                                "The reference must lie in the same plane as the crack.")
        self.btn_pick = QPushButton("Pick 4 reference corners…")
        self.btn_pick.setToolTip("Click TL, TR, BR, BL of a rectangle of known size (e.g. a scale card). Esc cancels.")
        self.btn_pick.clicked.connect(self.pick_corners_requested.emit)
        self.lbl_corners = QLabel("No corners set")
        self.sp_refw = _dspin(1.0, 20000.0, 100.0, 1.0, 1, " mm")
        self.sp_refh = _dspin(1.0, 20000.0, 100.0, 1.0, 1, " mm")
        f.addRow(self._section("Perspective"))
        f.addRow(self.chk_persp)
        f.addRow(self.btn_pick)
        f.addRow(self.lbl_corners)
        f.addRow("Reference width", self.sp_refw)
        f.addRow("Reference height", self.sp_refh)
        self._refresh_scale_enabled()
        return w

    @staticmethod
    def _section(text: str) -> QLabel:
        lbl = QLabel(f"<b>{text}</b>")
        lbl.setContentsMargins(0, 8, 0, 0)
        return lbl

    # ------------------------------------------------------------- slots
    def _on_detector_changed(self, index: int) -> None:
        line = index in (1, 2)
        low = index == 2
        self.sp_linew.setEnabled(line)
        # the line response has a different scale than raw intensity -> load matching defaults
        self.sp_k.setValue(3.0 if line else 2.5)
        self.sp_kstrict.setValue(5.0 if line else 3.5)
        self.sp_link.setValue(40.0 if line else 0.0)
        self.sp_track.setValue(150.0 if low else 0.0)
        self.sp_trackpct.setValue(97.0)
        self.sp_minlen.setValue(50 if line else 20)
        self.sp_ridge.setValue(4.0 if line else 6.0)
        self.sp_contrast.setValue(6.0 if line else 8.0)
        self.chk_illum.setEnabled(not line)      # the line detectors work in the log domain instead
        self.sp_illum.setEnabled(not line)
        names = ("Intensity detector: defaults loaded (k 2.5 / 3.5).",
                 "Line detector: defaults loaded (k 3.0 / 5.0, gap 40, ridge 4, min. length 50).",
                 "Low-contrast detector: defaults loaded (k 3.0 / 5.0, gap 40, tracking 150 px @ 97 %).")
        self._status(names[index])

    def _refresh_scale_enabled(self) -> None:
        manual = self.chk_manual.isChecked()
        self.sp_mm.setEnabled(manual)
        self.sp_dist.setEnabled(not manual)
        self.sp_aov.setEnabled(not manual)

    def _on_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            self.open_requested.emit(path)

    def _on_export_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save overlay", "overlay.png", "PNG (*.png);;JPEG (*.jpg)")
        if path:
            self.export_overlay_requested.emit(path)

    def _on_export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save widths", "widths.csv", "CSV (*.csv)")
        if path:
            self.export_csv_requested.emit(path)

    # ------------------------------------------------------- API for controller
    def get_params(self) -> dict:
        """Keys match DetectionParams fields (except perspective_corners)."""
        return dict(
            detector=("intensity", "line", "lowcontrast")[self.cmb_detector.currentIndex()],
            line_max_width_px=self.sp_linew.value(),
            k=self.sp_k.value(), use_hysteresis=self.chk_hyst.isChecked(),
            k_strict=self.sp_kstrict.value(), double_mad=self.chk_dmad.isChecked(),
            tile_size=self.sp_tile.value(), tile_overlap=self.sp_overlap.value() / 100.0,
            normalise_illumination=self.chk_illum.isChecked(),
            illumination_sigma_px=self.sp_illum.value(),
            use_tile_gating=self.chk_gate.isChecked(), gate_k=self.sp_gatek.value(),
            gate_min_pixels=self.sp_gatepx.value(),
            use_shape_filter=self.chk_shape.isChecked(), min_length_px=self.sp_minlen.value(),
            min_elongation=self.sp_elong.value(), max_tortuosity=self.sp_tort.value(),
            use_ridge_filter=self.chk_ridge.isChecked(), ridge_min=self.sp_ridge.value(),
            prune_spur_px=self.sp_prune.value(), link_gap_px=self.sp_link.value(),
            track_max_px=self.sp_track.value(), track_percentile=self.sp_trackpct.value(), subpixel_width=self.chk_sub.isChecked(), min_profile_contrast=self.sp_contrast.value(),
            cal_a=self.sp_cala.value(), cal_b=self.sp_calb.value(),
            use_manual_pixel_size=self.chk_manual.isChecked(), manual_pixel_size_mm=self.sp_mm.value(),
            distance_m=self.sp_dist.value(), angle_of_view_deg=self.sp_aov.value(),
            use_undistort=self.chk_undist.isChecked(), k1=self.sp_k1.value(), k2=self.sp_k2.value(),
            use_perspective=self.chk_persp.isChecked(),
            ref_width_mm=self.sp_refw.value(), ref_height_mm=self.sp_refh.value())

    def current_mode(self) -> str:
        return self.cmb_mode.currentText()

    def set_mode(self, mode: str) -> None:
        self.cmb_mode.blockSignals(True)
        self.cmb_mode.setCurrentText(mode)
        self.cmb_mode.blockSignals(False)

    def show_image(self, rgb, fit: bool = False) -> None:
        self.viewer.set_rgb(rgb, fit=fit)

    def begin_corner_pick(self) -> None:
        self._status("Click the reference corners in order: top-left, top-right, "
                                     "bottom-right, bottom-left (Esc to cancel).")
        self.viewer.begin_point_pick(4)

    def set_corners_status(self, text: str) -> None:
        self.lbl_corners.setText(text)
        self._status(text)

    def set_image_info(self, text: str) -> None:
        self.lbl_info.setText(text)
        self._status("Image loaded.")

    def set_results_text(self, text: str) -> None:
        self.txt_results.setPlainText(text)

    def set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.btn_detect.setEnabled(not busy)
        self._status("Detecting cracks…" if busy else "Done.")

    def set_actions_enabled(self, has_image: bool, has_result: bool) -> None:
        self.btn_detect.setEnabled(has_image)
        self.cmb_mode.setEnabled(has_image)
        self.btn_fit.setEnabled(has_image)
        self.btn_png.setEnabled(has_image)
        self.btn_csv.setEnabled(has_result)
        self.btn_pick.setEnabled(has_image)

    def show_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Error", msg)
