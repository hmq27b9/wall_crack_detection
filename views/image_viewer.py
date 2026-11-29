"""Zoomable / pannable image widget with an optional "pick N points" mode."""
from __future__ import annotations

from typing import cast

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsPixmapItem,
                             QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView)


class ImageViewer(QGraphicsView):
    points_picked = pyqtSignal(list, arguments=["points"])   # [(x, y), ...] in image pixel coordinates
    pick_cancelled = pyqtSignal(arguments=[])

    def __init__(self) -> None:
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item: QGraphicsPixmapItem | None = None
        self._pick_n = 0
        self._picked: list[tuple[float, float]] = []
        self._markers: list[QGraphicsItem] = []
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------ image
    def set_rgb(self, rgb: np.ndarray, fit: bool = False) -> None:
        h, w, _ = rgb.shape
        rgb = np.ascontiguousarray(rgb)
        qimg = QImage(cast(bytes, rgb.data), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        self._clear_markers()
        item = self._item
        first = item is None
        if item is None:
            item = self._scene.addPixmap(pix)
            if item is None:
                return
            self._item = item
        else:
            item.setPixmap(pix)
        self._scene.setSceneRect(item.boundingRect())
        if first or fit:
            self.fit()

    def fit(self) -> None:
        if self._item:
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    # ------------------------------------------------------------ point picking
    def begin_point_pick(self, n: int = 4) -> None:
        if self._item is None:
            return
        self._clear_markers()
        self._pick_n, self._picked = n, []
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        vp = self.viewport()
        if vp is not None:
            vp.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocus()

    def _end_pick(self) -> None:
        self._pick_n = 0
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        vp = self.viewport()
        if vp is not None:
            vp.unsetCursor()

    def mousePressEvent(self, event) -> None:
        if self._pick_n and event.button() == Qt.MouseButton.LeftButton and self._item:
            p = self.mapToScene(event.position().toPoint())
            rect = self._item.boundingRect()
            x = min(max(p.x(), 0.0), rect.width() - 1)
            y = min(max(p.y(), 0.0), rect.height() - 1)
            self._picked.append((x, y))
            self._add_marker(x, y, len(self._picked))
            if len(self._picked) == self._pick_n:
                pts = list(self._picked)
                self._end_pick()
                self.points_picked.emit(pts)
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if self._pick_n and event.key() == Qt.Key.Key_Escape:
            self._end_pick()
            self._clear_markers()
            self.pick_cancelled.emit()
            return
        super().keyPressEvent(event)

    def _add_marker(self, x: float, y: float, number: int) -> None:
        dot = QGraphicsEllipseItem(-7, -7, 14, 14)
        dot.setPen(QPen(QColor("red"), 2))
        dot.setBrush(QBrush(QColor(255, 255, 0, 120)))
        dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        dot.setPos(x, y)
        label = QGraphicsSimpleTextItem(str(number), dot)
        label.setBrush(QBrush(QColor("red")))
        label.setPos(8, -20)
        self._scene.addItem(dot)
        self._markers.append(dot)

    def _clear_markers(self) -> None:
        for m in self._markers:
            self._scene.removeItem(m)
        self._markers = []
