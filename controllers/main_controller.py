"""Connects the view to the models; detection runs in a worker thread."""
from __future__ import annotations

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from models.crack_detector import CrackDetector, DetectionParams
from models.image_model import ImageModel
from views.main_window import MainWindow


class DetectionWorker(QThread):
    succeeded = pyqtSignal(object, arguments=["result"])
    failed = pyqtSignal(str, arguments=["message"])

    def __init__(self, image, params: DetectionParams) -> None:
        super().__init__()
        self._image, self._params = image, params

    def run(self) -> None:
        try:
            self.succeeded.emit(CrackDetector().detect(self._image, self._params))
        except Exception as exc:  # report to UI instead of killing the thread
            self.failed.emit(str(exc))


class MainController(QObject):
    def __init__(self, model: ImageModel, view: MainWindow) -> None:
        super().__init__()
        self.model, self.view = model, view
        self._worker: DetectionWorker | None = None

        view.open_requested.connect(self.open_image)
        view.detect_requested.connect(self.run_detection)
        view.mode_changed.connect(self.refresh_view)
        view.export_overlay_requested.connect(self.export_overlay)
        view.export_csv_requested.connect(self.export_csv)
        view.pick_corners_requested.connect(self.start_corner_pick)
        view.corners_picked.connect(self.store_corners)
        view.pick_cancelled.connect(lambda: self.view.set_corners_status(self._corner_text()))

    # ------------------------------------------------------------- actions
    def open_image(self, path: str) -> None:
        try:
            self.model.load(path)
        except Exception as exc:
            self.view.show_error(str(exc))
            return
        image = self.model.image_bgr
        if image is None:  # load() succeeded, so this only satisfies the type checker
            return
        h, w = image.shape[:2]
        self.view.set_image_info(f"{path}\n{w} x {h} px")
        self.view.set_results_text("")
        self.view.set_corners_status(self._corner_text())
        self.view.set_mode("Original")
        self.view.show_image(self.model.render("Original"), fit=True)
        self.view.set_actions_enabled(has_image=True, has_result=False)

    def run_detection(self) -> None:
        image = self.model.image_bgr
        if image is None or self._worker is not None:
            return
        values = self.view.get_params()
        corners = self.model.ref_corners if values["use_perspective"] else None
        if values["use_perspective"] and corners is None:
            self.view.show_error("Perspective rectification is enabled, but the 4 reference corners "
                                 "are not set. Use 'Pick 4 reference corners…' on the Scale tab.")
            return
        params = DetectionParams(**values, perspective_corners=corners)
        self.view.set_busy(True)
        self._worker = DetectionWorker(image, params)
        self._worker.succeeded.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._cleanup)
        self._worker.start()

    def _on_done(self, result) -> None:
        self.model.result = result
        self.view.set_results_text(self._format(result))
        self.view.set_mode("Edges + skeleton")
        self.refresh_view("Edges + skeleton")
        self.view.set_actions_enabled(has_image=True, has_result=True)

    def _on_failed(self, msg: str) -> None:
        self.view.show_error(f"Detection failed:\n{msg}")

    def _cleanup(self) -> None:
        self._worker = None
        self.view.set_busy(False)

    # ---- perspective reference corners (always picked on the ORIGINAL image)
    def start_corner_pick(self) -> None:
        if not self.model.has_image:
            return
        self.view.show_image(self.model.render_raw())
        self.view.begin_corner_pick()

    def store_corners(self, points: list) -> None:
        self.model.ref_corners = [(float(x), float(y)) for x, y in points]
        self.view.set_corners_status(self._corner_text())

    def _corner_text(self) -> str:
        return "4 reference corners set" if self.model.ref_corners else "No corners set"

    def refresh_view(self, mode: str) -> None:
        if self.model.has_image:
            self.view.show_image(self.model.render(mode))

    def export_overlay(self, path: str) -> None:
        self._safe(lambda: self.model.save_overlay(path, self.view.current_mode()))

    def export_csv(self, path: str) -> None:
        self._safe(lambda: self.model.export_widths_csv(path))

    # ------------------------------------------------------------- helpers
    def _safe(self, fn) -> None:
        try:
            fn()
        except Exception as exc:
            self.view.show_error(str(exc))

    @staticmethod
    def _format(result) -> str:
        s, p, info = result.summary(), result.params, result.info
        if s["crack_pixels"] == 0:
            return "No crack pixels detected.\nTry a lower k or relax the noise filters."
        lines = [
            f"Pixel size:       {s['pixel_size_mm']:.4f} mm/px",
            f"Crack pixels:     {s['crack_pixels']}",
            f"Crack area:       {s['crack_area_mm2']:.1f} mm²",
            f"Approx. length:   {s['approx_length_mm']:.1f} mm",
            f"Mean width:       {s['mean_width_mm']:.3f} mm",
            f"Median width:     {s['median_width_mm']:.3f} mm",
            f"Max width:        {s['max_width_mm']:.3f} mm",
            f"Min width:        {s['min_width_mm']:.3f} mm",
            "",
            "Width method:     " + ("sub-pixel (FWHM)" if p.subpixel_width else "thresholded mask (paper)"),
        ]
        if "components_before" in info:
            lines.append(f"Components kept:  {info['components_after']} of {info['components_before']}")
        if "links" in info or "traced" in info:
            lines.append(f"Gap links:        {info.get('links', 0)}   traced extensions: {info.get('traced', 0)}")
        if info.get("tiles"):
            lines.append(f"Active tiles:     {info['gated_tiles']} of {info['tiles']}")
        for note in info.get("notes", []):
            lines.append(f"• {note}")
        return "\n".join(lines)
