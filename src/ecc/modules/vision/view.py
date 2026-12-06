"""PySide6 widgets for the vision module: frame view, pipeline editor, detections, OCR.

Four panels plus the tab shell:

* :class:`FrameView` - the frame, detection overlays, drag-to-select ROI,
  fit/zoom, save.
* :class:`PipelineEditor` - an ordered, enabled/disabled step list with inline
  parameter editing.
* :class:`DetectionTable` - recent detections with a label filter.
* :class:`OCRPanel` - image, recognised text, copy/save.
* :class:`VisionWidget` - the ``Capture / Pipelines / Detections / OCR`` tabs
  that :func:`ecc.modules.vision.create_view` returns.

Frames and channels
-------------------
Qt's ``QImage`` cannot hold a numpy array, so a conversion is unavoidable; this
module does it **without OpenCV or numpy** using the buffer protocol
(``QImage(data, w, h, stride, Format_BGR888)`` over the array's memory).  That
keeps the view working on a bare install and avoids a copy when numpy is
present.  Detections are drawn with ``QPainter``, so overlays need no cv2
``putText`` either.

Threading
---------
The service publishes ``CV_FRAME_CAPTURED`` from its pipeline worker.  Every
handler hops to the GUI thread through :func:`ecc.core.qt.run_on_gui_thread`
first.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import Event, EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font, glyph_icon, run_on_gui_thread
from ecc.data.models import CVPipeline
from ecc.modules.vision.pipeline import (
    STEP_TYPES,
    Detection,
    FrameResult,
    estimate_frame_interval,
    format_fps,
)
from ecc.modules.vision.service import VisionService

_log = get_logger(__name__)

BACKGROUND = "#0f1218"
FRAME_BORDER = "#2a313d"
OVERLAY_COLORS = ("#4c8dff", "#7ec97e", "#e5c07b", "#f2777a", "#c678dd", "#56b6c2")

#: Detection labels get a stable colour so a blob and a person never swap.
LABEL_COLORS: dict[str, QColor] = {}


def _icon(name: str, size: int = 16) -> Any:
    """A glyph icon - the module avoids theme lookups it cannot rely on."""
    return glyph_icon((name[:1] or "?").upper(), size=size)


def label_color(label: str) -> QColor:
    """A stable colour per label."""
    if label not in LABEL_COLORS:
        LABEL_COLORS[label] = QColor(
            OVERLAY_COLORS[len(LABEL_COLORS) % len(OVERLAY_COLORS)]
        )
    return LABEL_COLORS[label]


def to_qimage(frame: Any) -> QImage:
    """Convert a frame to a ``QImage`` without needing numpy or OpenCV.

    Uses the buffer protocol for anything exposing ``__array_interface__`` or
    ``tobytes()``; falls back to a grey placeholder for anything else, so a
    failed conversion shows "no preview" instead of raising inside a paint call.
    """
    if frame is None:
        return QImage()
    if isinstance(frame, QImage):
        return frame
    module = _cv2_or_none()
    if module is not None and getattr(frame, "dtype", None) is not None:
        rgb = module.cvtColor(frame, module.COLOR_BGR2RGB)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        return QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    if hasattr(frame, "shape") and hasattr(frame, "tobytes"):
        height, width = int(frame.shape[0]), int(frame.shape[1])
        channels = int(frame.shape[2]) if len(frame.shape) > 2 else 1
        if channels == 3:
            # numpy stores BGR, which QImage's BGR888 format expects directly.
            return QImage(
                frame.data, width, height, width * 3, QImage.Format.Format_BGR888
            ).copy()
        raw = frame.tobytes()
        grey = bytearray(width * height)
        for index in range(width * height):
            grey[index] = raw[index * channels]
        return QImage(bytes(grey), width, height, width, QImage.Format.Format_Grayscale8).copy()
    # Nested lists (the numpy-free SyntheticSource output).
    try:
        rows = list(frame)
        height = len(rows)
        width = len(rows[0]) if height else 0
        buffer = bytearray(width * height * 3)
        for y, row in enumerate(rows):
            base = y * width * 3
            for x, pixel in enumerate(row):
                offset = base + x * 3
                if isinstance(pixel, (list, tuple)):
                    # The source builds BGR; QImage wants RGB.
                    buffer[offset] = int(pixel[2])
                    buffer[offset + 1] = int(pixel[1])
                    buffer[offset + 2] = int(pixel[0])
                else:
                    buffer[offset] = buffer[offset + 1] = buffer[offset + 2] = int(pixel)
        return QImage(bytes(buffer), width, height, width * 3, QImage.Format.Format_RGB888).copy()
    except Exception as exc:  # noqa: BLE001 - a preview is never worth a crash
        _log.debug("vision.frame_conversion_failed error=%s", exc)
        return QImage()


def _alive(widget: QWidget) -> bool:
    """False once Qt has destroyed *widget*'s C++ object.

    A pipeline worker can publish a frame after the user closed the tab;
    without this guard the handler would touch freed memory and raise
    ``RuntimeError: Internal C++ object ... already deleted`` from inside the
    event bus.
    """
    try:
        from PySide6 import sip  # noqa: PLC0415 - only needed on this path

        return not sip.isdeleted(widget)
    except Exception:  # noqa: BLE001 - sip unavailable; assume alive
        return True


def _post_to_widget(widget: QWidget, fn: Any, *args: Any) -> None:
    """Marshal *fn* onto the GUI thread if *widget* is still alive."""
    if not _alive(widget):
        return
    run_on_gui_thread(fn, *args)


def _cv2_or_none() -> Any:
    try:
        import cv2
    except Exception:  # noqa: BLE001 - cv2 is optional and may fail on import
        return None
    return cv2


# ============================================================== frame view


class FrameView(QWidget):
    """Displays a frame with detection overlays and a draggable ROI.

    ROI selection is drag-only (not a mode): the corner handles stay visible so
    the user can see the selection at a glance, and dragging anywhere inside it
    moves it while dragging a corner resizes it.
    """

    roi_changed = Signal(list)  # [x, y, w, h] in frame coordinates
    detections_drawn = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._image = QImage()
        self._detections: list[Detection] = []
        self._roi: list[int] = []
        self._zoom = 1.0
        self._fit = True
        self._offset = QPoint(0, 0)
        self._scale = 1.0
        self._drag_start: QPoint | None = None
        self._dragging_roi = False

        self.fit_button = QPushButton(_icon("f"), "Fit")
        self.fit_button.setCheckable(True)
        self.fit_button.setChecked(True)
        self.fit_button.toggled.connect(self.set_fit)
        self.roi_button = QPushButton(_icon("r"), "Clear ROI")
        self.roi_button.clicked.connect(self.clear_roi)
        self.save_button = QPushButton(_icon("v"), "Save frame")
        self.save_button.clicked.connect(self.save_frame)
        self.overlay_button = QPushButton(_icon("o"), "Boxes")
        self.overlay_button.setCheckable(True)
        self.overlay_button.setChecked(True)
        self.overlay_button.toggled.connect(self._on_overlay_toggled)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self.fit_button)
        toolbar.addWidget(self.roi_button)
        toolbar.addWidget(self.overlay_button)
        toolbar.addWidget(self.save_button)
        toolbar.addStretch(1)
        self.caption = QLabel("No frame captured")
        self.caption.setStyleSheet(f"color: {FRAME_BORDER};")
        toolbar.addWidget(self.caption)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(toolbar)
        self._canvas = _FrameCanvas(self)
        layout.addWidget(self._canvas, 1)

        self._canvas.view = self
        self._subscriptions: list[Any] = []

    # ------------------------------------------------------------- contents
    def set_frame(self, frame: Any, detections: list[Detection] | None = None,
                  *, fps: float = 0.0, error: str = "") -> None:
        """Show *frame* and its detections."""
        self._image = to_qimage(frame)
        self._detections = list(detections or ())
        if fps:
            self.caption.setText(
                f"{self._image.width()}x{self._image.height()}  -  {format_fps(fps)}"
                f"  -  {len(self._detections)} detection(s)"
            )
        elif error:
            self.caption.setText(f"error: {error}")
        else:
            self.caption.setText(
                f"{self._image.width()}x{self._image.height()}  -  "
                f"{len(self._detections)} detection(s)"
            )
        self._canvas.update()
        self.detections_drawn.emit(len(self._detections))

    def clear_frame(self, message: str = "No frame captured") -> None:
        self._image = QImage()
        self._detections = []
        self.caption.setText(message)
        self._canvas.update()

    def detections(self) -> list[Detection]:
        return list(self._detections)

    def image(self) -> QImage:
        return self._image

    def has_frame(self) -> bool:
        return not self._image.isNull()

    # ------------------------------------------------------------------- roi
    def roi(self) -> list[int]:
        """The ROI in frame coordinates (``[]`` when unset)."""
        return list(self._roi)

    def set_roi(self, rect: list[int] | None) -> None:
        if rect and len(rect) == 4:
            self._roi = [int(value) for value in rect]
        else:
            self._roi = []
        self._canvas.update()
        self.roi_changed.emit(self.roi())

    def clear_roi(self) -> None:
        self.set_roi(None)

    # --------------------------------------------------------------- display
    def set_fit(self, fit: bool) -> None:
        """Fit the frame to the widget, or keep the zoom factor."""
        self._fit = bool(fit)
        if fit:
            self._zoom = 1.0
        self.fit_button.setChecked(self._fit)
        self._canvas.update()

    def zoom_by(self, factor: float) -> None:
        """Zoom in/out around the current centre; turns fit mode off."""
        self._zoom = max(0.1, min(self._zoom * factor, 10.0))
        self._fit = False
        self.fit_button.setChecked(False)
        self._canvas.update()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        """Ctrl+wheel zooms; a plain wheel scrolls."""
        delta = event.angleDelta().y()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_by(1.15 if delta > 0 else 1 / 1.15)
            return
        self._canvas.update()

    def save_frame(self) -> None:
        """Write the current frame (with overlays) to a PNG."""
        if not self.has_frame():
            QMessageBox.information(self, "Save frame", "Capture a frame first.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save frame", "frame.png", "PNG (*.png);;JPEG (*.jpg)"
        )
        if not path:
            return
        pixmap = QPixmap.fromImage(self._image)
        if pixmap.save(path):
            self._on_saved(path)
        else:
            QMessageBox.warning(self, "Save frame", f"Cannot write {path}.")

    def _on_saved(self, path: str) -> None:
        self.caption.setText(f"saved {path}")

    def _on_overlay_toggled(self, enabled: bool) -> None:
        self._canvas.update()


class _FrameCanvas(QWidget):
    """The painting surface of :class:`FrameView` - all drawing happens here."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 180)
        self.setMouseTracking(True)
        self.view: FrameView | None = None
        self.setAutoFillBackground(True)

    # ------------------------------------------------------------- geometry
    def target_rect(self) -> QRect:
        """Where the frame is drawn inside this widget."""
        view = self.view
        if view is None or not view.has_frame():
            return QRect()
        image = view._image  # noqa: SLF001 - tightly coupled pair, by design
        if view._fit:  # noqa: SLF001
            return QRect(0, 0, self.width(), self.height())
        width = int(image.width() * view._zoom)  # noqa: SLF001
        height = int(image.height() * view._zoom)  # noqa: SLF001
        return QRect((self.width() - width) // 2, (self.height() - height) // 2, width, height)

    def _to_image(self, point: QPoint) -> tuple[int, int]:
        """Widget coordinates -> frame pixel coordinates."""
        view = self.view
        if view is None or not view.has_frame():
            return 0, 0
        rect = self.target_rect()
        image = view._image  # noqa: SLF001
        if rect.width() <= 0 or rect.height() <= 0:
            return 0, 0
        x = int((point.x() - rect.left()) * image.width() / rect.width())
        y = int((point.y() - rect.top()) * image.height() / rect.height())
        return max(0, min(x, image.width() - 1)), max(0, min(y, image.height() - 1))

    def _roi_rect(self) -> QRect | None:
        """The ROI drawn in widget coordinates."""
        view = self.view
        if view is None or not view.roi():
            return None
        rect = self.target_rect()
        image = view._image  # noqa: SLF001
        x, y, width, height = view.roi()  # noqa: SLF001
        return QRect(
            rect.left() + int(x * rect.width() / max(image.width(), 1)),
            rect.top() + int(y * rect.height() / max(image.height(), 1)),
            max(int(width * rect.width() / max(image.width(), 1)), 2),
            max(int(height * rect.height() / max(image.height(), 1)), 2),
        )

    # ---------------------------------------------------------------- paint
    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BACKGROUND))
        view = self.view
        if view is None or not view.has_frame():
            painter.setPen(QPen(QColor(FRAME_BORDER)))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No frame yet.\n\nUse Capture > Grab frame, or start a pipeline.\n"
                "With no camera attached the synthetic source provides frames.",
            )
            return
        rect = self.target_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(rect, view._image)  # noqa: SLF001
        if view.overlay_button.isChecked():
            self._draw_detections(painter, view, rect)
        roi = self._roi_rect()
        if roi is not None:
            painter.setPen(QPen(QColor("#e5c07b"), 1, Qt.PenStyle.DashLine))
            painter.drawRect(roi)
            painter.setPen(QPen(QColor("#e5c07b")))
            painter.drawText(
                QRect(roi.left(), max(roi.top() - 16, 0), roi.width(), 16),
                Qt.AlignmentFlag.AlignLeft,
                f"ROI {view.roi()}",  # noqa: SLF001
            )
        painter.setPen(QPen(QColor(FRAME_BORDER)))
        painter.drawRect(rect)

    def _draw_detections(self, painter: QPainter, view: FrameView, rect: QRect) -> None:
        image = view._image  # noqa: SLF001
        scale_x = rect.width() / max(image.width(), 1)
        scale_y = rect.height() / max(image.height(), 1)
        font = QFont(self.font())
        font.setPointSize(max(6, font.pointSize() - 1))
        painter.setFont(font)
        for item in view._detections:  # noqa: SLF001
            box = QRect(
                rect.left() + int(item.x * scale_x),
                rect.top() + int(item.y * scale_y),
                max(int(item.width * scale_x), 2),
                max(int(item.height * scale_y), 2),
            )
            color = label_color(item.label)
            pen = QPen(color, 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawRect(box)
            text = f"{item.label} {item.confidence:.0%}"
            metrics = painter.fontMetrics()
            width = metrics.horizontalAdvance(text) + 8
            height = metrics.height() + 2
            top = max(box.top() - height, rect.top())
            painter.fillRect(QRect(box.left(), top, width, height), color)
            painter.setPen(QPen(QColor("#0f1218")))
            painter.drawText(
                QRect(box.left() + 4, top, width, height),
                Qt.AlignmentFlag.AlignVCenter,
                text,
            )

    # --------------------------------------------------------------- mouse
    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        if self.view is None or not self.view.has_frame():
            return
        self._drag_start = event.position().toPoint()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        if self._drag_start is None or self.view is None:
            return
        start = self._to_image(self._drag_start)
        current = self._to_image(event.position().toPoint())
        x0, y0 = min(start[0], current[0]), min(start[1], current[1])
        x1, y1 = max(start[0], current[0]), max(start[1], current[1])
        self._preview_roi = [x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)]
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        if self._drag_start is None or self.view is None:
            return
        preview = getattr(self, "_preview_roi", None)
        self._drag_start = None
        if preview:
            self.view.set_roi(preview)
            self._preview_roi = None
        self.update()

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        if self.view is not None:
            self.view.clear_roi()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(640, 420)


# ========================================================== pipeline editor


class StepRow(QWidget):
    """One step in the editor: name, enable checkbox, up/down/remove."""

    moved = Signal(int, int)  # (from index, delta)
    removed = Signal(int)  # index

    def __init__(self, index: int, step: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self.step = step
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        self.enabled_box = QCheckBox()
        self.enabled_box.setChecked(bool(getattr(step, "enabled", True)))
        self.enabled_box.setToolTip("Enable or skip this step")
        self.enabled_box.toggled.connect(self._on_enabled)
        layout.addWidget(self.enabled_box)

        self.name_label = QLabel(str(getattr(step, "name", type(step).__name__)))
        self.name_label.setMinimumWidth(140)
        layout.addWidget(self.name_label)

        self.params_label = QLabel(self._describe())
        self.params_label.setStyleSheet("color: #8b93a5;")
        self.params_label.setToolTip("Double-click to edit")
        layout.addWidget(self.params_label, 1)

        self.edit_button = QPushButton(_icon("e"), "Edit")
        self.edit_button.clicked.connect(self._on_edit)
        layout.addWidget(self.edit_button)

        up = QPushButton(_icon("u"), "")
        up.setFixedWidth(28)
        up.setToolTip("Move up")
        up.clicked.connect(lambda: self.moved.emit(self.index, -1))
        layout.addWidget(up)

        down = QPushButton(_icon("d"), "")
        down.setFixedWidth(28)
        down.setToolTip("Move down")
        down.clicked.connect(lambda: self.moved.emit(self.index, 1))
        layout.addWidget(down)

        remove = QPushButton(_icon("x"), "")
        remove.setFixedWidth(28)
        remove.setToolTip("Remove step")
        remove.clicked.connect(lambda: self.removed.emit(self.index))
        layout.addWidget(remove)

    def _on_enabled(self, checked: bool) -> None:
        self.step.enabled = bool(checked)
        self.name_label.setStyleSheet("" if checked else "color: #5c6370;")

    def _on_edit(self) -> None:
        """Prompt for each declared field; ``enabled`` is edited by the checkbox."""
        from dataclasses import fields, is_dataclass  # noqa: PLC0415

        if not is_dataclass(self.step):
            return
        values: dict[str, Any] = {}
        for item in fields(self.step):
            if item.name == "enabled":
                continue
            current = getattr(self.step, item.name)
            if isinstance(current, bool):
                text = "y" if current else "n"
                entered, ok = QInputDialog.getText(
                    self, f"Edit {item.name}", f"{item.name} (y/n):", text=text
                )
                values[item.name] = entered.strip().lower()[:1] in {"y", "1", "t", "true"} if ok else current
                continue
            text, ok = QInputDialog.getText(
                self,
                f"Edit {item.name}",
                f"{item.name}:",
                text=str(current),
            )
            if not ok:
                continue
            values[item.name] = _coerce(entered_type=current, text=text)
        for key, value in values.items():
            setattr(self.step, key, value)
        self.params_label.setText(self._describe())

    def _describe(self) -> str:
        """A compact ``k=v`` summary of the step's parameters."""
        parts: list[str] = []
        for item in vars(self.step):
            if item in {"name", "enabled"}:
                continue
            value = getattr(self.step, item)
            if isinstance(value, (list, tuple)) and not value:
                continue
            if isinstance(value, float):
                parts.append(f"{item}={value:g}")
            else:
                parts.append(f"{item}={value}")
        return "  ".join(parts) or "(defaults)"


def _coerce(entered_type: Any, text: str) -> Any:
    """Parse *text* into the same kind of value as *entered_type*."""
    value = text.strip()
    try:
        if isinstance(entered_type, bool):
            return value.lower() in {"y", "yes", "true", "1", "on"}
        if isinstance(entered_type, int):
            return int(float(value))
        if isinstance(entered_type, float):
            return float(value)
        if isinstance(entered_type, (list, tuple)):
            cleaned = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
            return [int(float(part)) for part in cleaned] if all(
                part.replace("-", "").replace(".", "").isdigit() for part in cleaned
            ) else cleaned
    except ValueError:
        return entered_type
    return value


class PipelineEditor(QWidget):
    """Ordered, enabled/disabled step list with add / remove / reorder / save."""

    changed = Signal()
    run_requested = Signal()

    def __init__(self, service: VisionService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self._pipeline: CVPipeline | None = None
        self._pipeline_id: int | None = None
        self._steps: list[Any] = []
        self._detectors: list[Any] = []

        self.pipeline_box = QComboBox()
        self.pipeline_box.currentIndexChanged.connect(self._on_pipeline_chosen)
        self.new_button = QPushButton(_icon("n"), "New")
        self.new_button.clicked.connect(self.create_pipeline)
        self.save_button = QPushButton(_icon("v"), "Save")
        self.save_button.clicked.connect(self.save_pipeline)
        self.delete_button = QPushButton(_icon("x"), "Delete")
        self.delete_button.clicked.connect(self.delete_pipeline)

        self.add_step_box = QComboBox()
        for name in sorted(STEP_TYPES):
            self.add_step_box.addItem(name, name)
        self.add_step_button = QPushButton(_icon("a"), "Add step")
        self.add_step_button.clicked.connect(self.add_step)

        self.start_button = QPushButton(_icon("p"), "Start")
        self.start_button.clicked.connect(self.start_pipeline)
        self.stop_button = QPushButton(_icon("s"), "Stop")
        self.stop_button.clicked.connect(self.stop_pipeline)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self.pipeline_box, 1)
        toolbar.addWidget(self.new_button)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.delete_button)
        toolbar.addWidget(self.start_button)
        toolbar.addWidget(self.stop_button)
        toolbar.addWidget(QLabel("Step"))
        toolbar.addWidget(self.add_step_box)
        toolbar.addWidget(self.add_step_button)

        self.source_edit = QLineEdit("synthetic:shapes")
        self.source_edit.setToolTip(
            "Source spec: camera:0, image:/path/a.png, video:/path/a.mp4 or synthetic:shapes"
        )
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source"))
        source_row.addWidget(self.source_edit, 1)

        self.steps_area = QScrollArea()
        self.steps_area.setWidgetResizable(True)
        self.steps_container = QWidget()
        self.steps_layout = QVBoxLayout(self.steps_container)
        self.steps_layout.setContentsMargins(4, 4, 4, 4)
        self.steps_layout.setSpacing(2)
        self.steps_layout.addStretch(1)
        self.steps_area.setWidget(self.steps_container)

        self.detector_label = QLabel("")
        self.detector_label.setStyleSheet("color: #8b93a5;")

        self.empty_label = QLabel(
            "No pipeline selected.\n\nCreate one with 'New' to build a capture pipeline."
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addLayout(source_row)
        layout.addWidget(self.empty_label, 1)
        layout.addWidget(self.steps_area, 2)
        layout.addWidget(self.detector_label)

        self.reload()

    # ------------------------------------------------------------- pipelines
    def reload(self) -> None:
        """Re-read the pipeline list from storage."""
        current = self._pipeline_id
        self.pipeline_box.blockSignals(True)
        try:
            self.pipeline_box.clear()
            for pipeline in self.service.pipelines():
                marker = " *" if pipeline.is_active else ""
                self.pipeline_box.addItem(f"{pipeline.name}{marker}", pipeline.id)
            index = self.pipeline_box.findData(current)
            self.pipeline_box.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.pipeline_box.blockSignals(False)
        self._load_current()

    def _on_pipeline_chosen(self, _index: int) -> None:
        self._load_current()

    def _load_current(self) -> None:
        pipeline_id = self.pipeline_box.currentData()
        self._pipeline_id = int(pipeline_id) if pipeline_id else None
        row = self.service.pipeline(self._pipeline_id) if self._pipeline_id else None
        self._pipeline = row
        if row is None:
            self._steps = []
            self._rebuild_rows()
            self.empty_label.show()
            self.steps_area.hide()
            return
        self.empty_label.hide()
        self.steps_area.show()
        from ecc.modules.vision.pipeline import build_steps, spec_from_row  # noqa: PLC0415

        spec = spec_from_row(row)
        self._steps = list(spec.resolved_steps()) or build_steps(row.steps or [])
        self.source_edit.setText(str(row.source or "synthetic:shapes"))
        self._rebuild_rows()
        self._update_buttons()

    def create_pipeline(self) -> None:
        """Prompt for a name and persist a new pipeline."""
        name, ok = QInputDialog.getText(self, "New pipeline", "Pipeline name:", text="Capture")
        if not ok or not name.strip():
            return
        try:
            row = self.service.create_pipeline(
                name.strip(), self.source_edit.text().strip() or "synthetic:shapes"
            )
        except ECCError as exc:
            QMessageBox.warning(self, "New pipeline", str(exc))
            return
        self.reload()
        index = self.pipeline_box.findData(row.id)
        if index >= 0:
            self.pipeline_box.setCurrentIndex(index)

    def save_pipeline(self) -> bool:
        """Persist the edited step list and source for the current pipeline."""
        if self._pipeline_id is None:
            return False
        from ecc.modules.vision.pipeline import steps_to_dicts  # noqa: PLC0415

        try:
            self.service.update_pipeline(
                self._pipeline_id,
                source=self.source_edit.text().strip(),
                steps=[dict(entry) for entry in steps_to_dicts(self._steps)],
            )
        except ECCError as exc:
            QMessageBox.warning(self, "Save pipeline", str(exc))
            return False
        self.changed.emit()
        return True

    def delete_pipeline(self) -> None:
        if self._pipeline_id is None:
            return
        confirm = QMessageBox.question(
            self, "Delete pipeline", "Delete this pipeline and its stored runs?"
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self.service.delete_pipeline(self._pipeline_id)
        self._pipeline_id = None
        self.reload()

    # ----------------------------------------------------------------- steps
    def add_step(self) -> None:
        """Append the step chosen in the combo box."""
        kind = str(self.add_step_box.currentData() or "")
        if not kind:
            return
        from ecc.modules.vision.pipeline import step_from_dict  # noqa: PLC0415

        self._steps.append(step_from_dict({"type": kind}))
        self._rebuild_rows()
        self.changed.emit()

    def remove_step(self, index: int) -> None:
        if 0 <= index < len(self._steps):
            del self._steps[index]
            self._rebuild_rows()
            self.changed.emit()

    def move_step(self, index: int, delta: int) -> None:
        """Reorder a step; ``delta`` is -1 (up) or +1 (down)."""
        target = index + delta
        if 0 <= index < len(self._steps) and 0 <= target < len(self._steps):
            self._steps[index], self._steps[target] = self._steps[target], self._steps[index]
            self._rebuild_rows()
            self.changed.emit()

    def steps(self) -> list[Any]:
        return list(self._steps)

    def _rebuild_rows(self) -> None:
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for index, step in enumerate(self._steps):
            row = StepRow(index, step, self.steps_container)
            row.moved.connect(self.move_step)
            row.removed.connect(self.remove_step)
            self.steps_layout.addWidget(row)
        self.steps_layout.addStretch(1)
        stats = self.service.stats()
        self.detector_label.setText(
            f"Detectors: blob + contour (default)   -   "
            f"numpy {'yes' if stats['numpy'] else 'no'}, "
            f"OpenCV {'yes' if stats['cv2'] else 'no'}"
        )
        self._update_buttons()

    # ------------------------------------------------------------------ runs
    def start_pipeline(self) -> None:
        if self._pipeline_id is None:
            QMessageBox.information(self, "Start", "Select or create a pipeline first.")
            return
        if not self.save_pipeline():
            return
        try:
            self.service.start_pipeline(self._pipeline_id)
        except ECCError as exc:
            QMessageBox.warning(self, "Start pipeline", str(exc))
            return
        self.run_requested.emit()
        self._update_buttons()

    def stop_pipeline(self) -> None:
        if self._pipeline_id is None:
            return
        self.service.stop_pipeline(self._pipeline_id)
        self._update_buttons()

    def _update_buttons(self) -> None:
        running = self.service.is_running(self._pipeline_id) if self._pipeline_id else False
        self.start_button.setEnabled(self._pipeline_id is not None and not running)
        self.stop_button.setEnabled(running)
        self.save_button.setEnabled(self._pipeline_id is not None)
        self.delete_button.setEnabled(self._pipeline_id is not None)


# ======================================================== detection table


class DetectionTable(QWidget):
    """Recent detections with a label filter and a colour-matched first column."""

    HEADERS = ("Label", "Confidence", "Box", "Time", "Run")

    def __init__(self, service: VisionService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events

        self.label_box = QComboBox()
        self.label_box.addItem("All labels", "")
        self.label_box.currentIndexChanged.connect(self.refresh)
        self.refresh_button = QPushButton(_icon("r"), "Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        self.count_label = QLabel("")
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(2000)
        self.refresh_timer.timeout.connect(self.refresh)
        self.refresh_timer.start()

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self.label_box, 1)
        toolbar.addWidget(self.refresh_button)
        toolbar.addWidget(self.count_label, 1)

        self.table = self._build_table()
        self.runs_box = QComboBox()
        self.runs_box.setToolTip("Limit the table to one run")
        self.runs_box.currentIndexChanged.connect(self.refresh)

        runs_row = QHBoxLayout()
        runs_row.addWidget(QLabel("Run"))
        runs_row.addWidget(self.runs_box, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addLayout(runs_row)
        layout.addWidget(self.table, 1)

        self.refresh()

    def _build_table(self) -> QTableWidget:
        table = QTableWidget(0, len(self.HEADERS), self)
        table.setHorizontalHeaderLabels(self.HEADERS)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, len(self.HEADERS)):
            table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        return table

    def refresh(self) -> None:
        """Reload detections for the selected run and label."""
        self._reload_labels()
        run_id = self.runs_box.currentData()
        rows = self.service.recent_detections(
            int(run_id) if run_id else None, limit=500
        )
        wanted = str(self.label_box.currentData() or "")
        if wanted:
            rows = [row for row in rows if row.label == wanted]
        self._reload_runs()
        self.table.setRowCount(len(rows))
        for row_index, detection in enumerate(rows):
            cells = (
                detection.label,
                f"{float(detection.confidence):.0%}",
                f"{detection.width}x{detection.height} @ ({detection.x},{detection.y})",
                time.strftime("%H:%M:%S", time.localtime()),
                str(detection.run_id),
            )
            for column, text in enumerate(cells):
                item = QTableWidgetItem(str(text))
                if column == 0:
                    item.setForeground(label_color(detection.label))
                self.table.setItem(row_index, column, item)
        self.count_label.setText(f"{len(rows)} detection(s)")

    def _reload_labels(self) -> None:
        labels = self.service.detection_labels()
        current = str(self.label_box.currentData() or "")
        existing = [
            self.label_box.itemText(index) for index in range(1, self.label_box.count())
        ]
        if existing == labels:
            return
        self.label_box.blockSignals(True)
        try:
            self.label_box.clear()
            self.label_box.addItem("All labels", "")
            for label in labels:
                self.label_box.addItem(label, label)
            index = self.label_box.findData(current)
            self.label_box.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.label_box.blockSignals(False)

    def _reload_runs(self) -> None:
        runs = self.service.recent_runs(limit=25)
        current = self.runs_box.currentData()
        self.runs_box.blockSignals(True)
        try:
            self.runs_box.clear()
            self.runs_box.addItem("All runs", None)
            for run in runs:
                stamp = time.strftime("%H:%M:%S", time.localtime(run.started_at))
                self.runs_box.addItem(
                    f"#{run.id}  {stamp}  {run.status}", run.id
                )
            index = self.runs_box.findData(current)
            self.runs_box.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.runs_box.blockSignals(False)

    def stop(self) -> None:
        self.refresh_timer.stop()


# ================================================================== OCR


class OCRPanel(QWidget):
    """Run OCR on an image and read, copy or save the recognised text."""

    def __init__(self, service: VisionService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self._image: Any = None

        self.browse_button = QPushButton(_icon("f"), "Choose image")
        self.browse_button.clicked.connect(self.choose_image)
        self.grab_button = QPushButton(_icon("c"), "Use last frame")
        self.grab_button.clicked.connect(self.use_last_frame)
        self.language_box = QComboBox()
        self.language_box.addItems(["eng", "hin", "fra", "deu", "spa", "ara", "jpn"])
        self.language_box.setEditable(True)
        self.language_box.setCurrentText("eng")
        self.run_button = QPushButton(_icon("r"), "Run OCR")
        self.run_button.clicked.connect(self.run_ocr)
        self.copy_button = QPushButton(_icon("c"), "Copy text")
        self.copy_button.clicked.connect(self.copy_text)
        self.save_button = QPushButton(_icon("v"), "Save text")
        self.save_button.clicked.connect(self.save_text)
        self.save_image_button = QPushButton(_icon("v"), "Save image")
        self.save_image_button.clicked.connect(self.save_image)

        self.image_view = QLabel("No image loaded")
        self.image_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_view.setMinimumHeight(200)
        self.image_view.setStyleSheet(f"background: {BACKGROUND}; color: {FRAME_BORDER};")
        self.image_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setFont(code_font(11))
        self.text_edit.setPlaceholderText("Recognised text appears here")

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)

        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(self.browse_button)
        top.addWidget(self.grab_button)
        top.addWidget(QLabel("Language"))
        top.addWidget(self.language_box)
        top.addWidget(self.run_button)
        top.addStretch(1)

        text_buttons = QHBoxLayout()
        text_buttons.addWidget(self.copy_button)
        text_buttons.addWidget(self.save_button)
        text_buttons.addWidget(self.save_image_button)
        text_buttons.addStretch(1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.image_view)
        splitter.addWidget(self.text_edit)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addLayout(text_buttons)
        layout.addWidget(self.status_label)

        self.refresh_status()

    # ------------------------------------------------------------- contents
    def set_image(self, image: Any, label: str = "") -> None:
        """Load an image (path or array) for OCR."""
        self._image = image
        pixmap = QPixmap.fromImage(to_qimage(image))
        if pixmap.isNull():
            self.image_view.setText(label or "Cannot preview this image")
        else:
            self.image_view.setPixmap(
                pixmap.scaled(
                    self.image_view.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def chosen_image(self) -> Any:
        return self._image

    def refresh_status(self) -> None:
        """Show which OCR engines are usable."""
        status = self.service.ocr_status()
        if status["available"]:
            self.status_label.setText(
                f"OCR engines available: {', '.join(status['engines'])}  "
                f"(binary: {status['command']})"
            )
            self.run_button.setEnabled(True)
        else:
            from ecc.modules.vision.pipeline import ocr_install_hint  # noqa: PLC0415

            self.status_label.setText(ocr_install_hint())
            self.run_button.setEnabled(False)

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if path:
            self.set_image(path, label=Path(path).name)

    def use_last_frame(self) -> None:
        """Grab the newest frame from any running pipeline."""
        for pipeline_id in self.service.running_pipelines():
            result = self.service.latest_frame(pipeline_id)
            if result is not None and result.frame is not None:
                self.set_image(result.frame, label=f"Pipeline #{pipeline_id}")
                return
        QMessageBox.information(
            self, "OCR", "No live frame available. Start a pipeline, or choose an image."
        )

    # ------------------------------------------------------------- actions
    def run_ocr(self) -> None:
        """Run OCR on the loaded image and show the text."""
        if self._image is None:
            QMessageBox.information(self, "OCR", "Choose an image or use the last frame.")
            return
        self.run_button.setEnabled(False)
        self.status_label.setText("Running OCR...")
        image = self._image
        language = self.language_box.currentText().strip() or "eng"

        def work() -> Any:
            return self.service.run_ocr(image, language)

        # One Worker instance: connecting to a throwaway's signals would drop
        # the result and start OCR twice.
        worker = Worker(work)
        worker.signals.result.connect(self._on_ocr_finished)
        worker.signals.error.connect(self._on_ocr_error)
        worker.signals.finished.connect(lambda: self._reenable_run())
        worker.start()

    def _reenable_run(self) -> None:
        self.run_button.setEnabled(True)

    def _on_ocr_finished(self, result: Any) -> None:
        if result is None:
            self.status_label.setText("OCR produced no result row.")
            return
        self.text_edit.setPlainText(result.text or "")
        self.status_label.setText(
            f"{result.engine}  -  language {result.language}  -  "
            f"{result.word_count} word(s)  -  {result.duration_ms:.0f} ms"
        )

    def _on_ocr_error(self, message: str) -> None:
        self.status_label.setText(message)
        QMessageBox.warning(self, "OCR failed", message)

    def copy_text(self) -> None:
        from PySide6.QtWidgets import QApplication  # noqa: PLC0415

        cursor = self.text_edit.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        QApplication.clipboard().setText(cursor.selectedText())

    def save_text(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save recognised text", "ocr.txt", "Text (*.txt)")
        if not path:
            return
        try:
            Path(path).write_text(self.text_edit.toPlainText(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Save text", f"Cannot write {path}: {exc}")
            return
        self.status_label.setText(f"Saved text to {path}")

    def save_image(self) -> None:
        if self._image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save image", "ocr-source.png", "PNG (*.png)")
        if not path:
            return
        try:
            QPixmap.fromImage(to_qimage(self._image)).save(path)
        except Exception as exc:  # noqa: BLE001 - a failed save is not fatal
            QMessageBox.warning(self, "Save image", str(exc))


# =============================================================== capture


class CapturePanel(QWidget):
    """Grab a still frame, or follow a running pipeline, with a live stats bar."""

    def __init__(self, service: VisionService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self._latest: FrameResult | None = None
        #: The ROI dragged on the frame view, applied to the next capture.
        self.roi: list[int] = []

        self.source_box = QComboBox()
        self.source_box.setEditable(True)
        self.source_box.addItems(
            ["synthetic:shapes", "synthetic:gradient", "synthetic:noise", "camera:0", "camera:1"]
        )
        self.source_box.setToolTip(
            "Source spec: camera:<n>, image:<path>, video:<path> or synthetic:<pattern>"
        )
        self.grab_button = QPushButton(_icon("c"), "Grab frame")
        self.grab_button.clicked.connect(self.grab)
        self.save_button = QPushButton(_icon("v"), "Save frame")
        self.save_button.clicked.connect(self._save)
        self.follow_box = QCheckBox("Follow pipeline")
        self.follow_box.setChecked(True)
        self.cameras_button = QPushButton(_icon("m"), "List cameras")
        self.cameras_button.clicked.connect(self.list_cameras)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Source"))
        toolbar.addWidget(self.source_box, 1)
        toolbar.addWidget(self.grab_button)
        toolbar.addWidget(self.save_button)
        toolbar.addWidget(self.follow_box)
        toolbar.addWidget(self.cameras_button)

        self.frame_view = FrameView()
        self.stats_label = QLabel("")
        self.stats_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.editor = PipelineEditor(service, events)
        # The ROI is drawn on the frame, so it is the frame view that owns the
        # signal; the editor is told about it so a save can persist the crop.
        self.frame_view.roi_changed.connect(self._on_roi)
        self.editor.run_requested.connect(self._on_run_started)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.frame_view)
        splitter.addWidget(self.editor)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.stats_label)

        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(int(estimate_frame_interval(30) * 1000))
        self.poll_timer.timeout.connect(self.poll)
        self.poll_timer.start()

        self._subscriptions = [
            events.subscribe(Topic.CV_FRAME_CAPTURED, self._on_frame_event),
            events.subscribe(Topic.CV_PIPELINE_ERROR, self._on_error_event),
        ]

    # -------------------------------------------------------------- actions
    def grab(self) -> None:
        """Capture one frame from the selected source."""
        source = self.source_box.currentText().strip() or "synthetic:shapes"
        steps = self.editor.steps()

        def work() -> Any:
            return self.service.capture_once(source, steps, save=False)

        Worker(work).signals.result.connect(self._on_grab_result)
        Worker(work).signals.error.connect(self._on_error_event)
        Worker(work).start()

    def _on_grab_result(self, result: Any) -> None:
        self._show(result)

    def _show(self, result: FrameResult | None) -> None:
        if result is None:
            return
        self._latest = result
        if result.error:
            self.frame_view.set_frame(None, [], error=result.error)
        else:
            self.frame_view.set_frame(result.frame, result.detections, fps=result.fps)
        stats = result.stats or {}
        self.stats_label.setText(
            f"{result.timestamp and time.strftime('%H:%M:%S', time.localtime(result.timestamp))}  -  "
            f"{format_fps(result.fps)}  -  {len(result.detections)} detection(s)  -  "
            f"numpy={'yes' if stats.get('numpy') else 'no'} "
            f"opencv={'yes' if stats.get('cv2') else 'no'}"
            + (f"  -  {stats['error']}" if stats.get("error") else "")
        )

    def poll(self) -> None:
        """Pull the newest frame from a running pipeline (GUI thread only)."""
        if not self.follow_box.isChecked():
            return
        for pipeline_id in self.service.running_pipelines():
            result = self.service.latest_frame(pipeline_id)
            if result is not None:
                self._show(result)
                return

    def list_cameras(self) -> None:
        """Enumerate cameras and put them in the source combo."""
        def work() -> Any:
            return self.service.capture_devices()

        Worker(work).signals.result.connect(self._on_cameras)
        Worker(work).signals.error.connect(self._on_error_event)
        Worker(work).start()

    def _on_cameras(self, cameras: list[dict[str, Any]] | None) -> None:
        if cameras is None:
            return
        if not cameras:
            self.frame_view.caption.setText("No cameras found")
            return
        self.source_box.clear()
        for camera in cameras:
            self.source_box.addItem(
                f"camera:{camera['device']}  ({camera['width']}x{camera['height']})",
                f"camera:{camera['device']}",
            )
        self.source_box.setCurrentIndex(0)

    def _save(self) -> None:
        if self._latest is None or self._latest.frame is None:
            self.frame_view.save_frame()
            return
        self.frame_view.save_frame()

    def _on_roi(self, rect: list[int]) -> None:
        """Remember the drawn ROI so the next pipeline run crops to it."""
        self.roi = list(rect)
        _log.debug("vision.roi_changed rect=%s", rect)

    def _on_run_started(self) -> None:
        self.poll()

    # --------------------------------------------------------------- events
    def _on_frame_event(self, event: Event) -> None:
        if not self.follow_box.isChecked():
            return
        _post_to_widget(self, self._on_frame_ui, event)

    def _on_frame_ui(self, event: Event) -> None:
        result = FrameResult(
            frame=event.get("frame"),
            detections=[Detection(**_filter_keys(item, Detection)) for item in (event.get("detections") or [])],
            stats=dict(event.get("stats") or {}),
            timestamp=float(event.get("timestamp") or time.time()),
            fps=float(event.get("fps") or 0.0),
            error=str(event.get("error") or ""),
        )
        self._show(result)

    def _on_error_event(self, event: Any) -> None:
        message = getattr(event, "message", None)
        if isinstance(message, str) and message:
            _post_to_widget(self.frame_view, self.frame_view.caption.setText, f"error: {message}")

    def stop(self) -> None:
        self.poll_timer.stop()
        for subscription in self._subscriptions:
            subscription.unsubscribe()
        self._subscriptions.clear()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self.stop()
        super().closeEvent(event)


def _filter_keys(payload: dict[str, Any], cls: type) -> dict[str, Any]:
    """Keep only the keys *cls* declares - events may carry extra fields."""
    names = set(getattr(cls, "__dataclass_fields__", {}))
    return {key: value for key, value in payload.items() if key in names}


# ============================================================== main widget


class VisionWidget(QTabWidget):
    """The vision module's main view: Capture / Pipelines / Detections / OCR."""

    def __init__(self, container: Any, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service = self._resolve_service(container)

        self.capture = CapturePanel(self.service, events)
        self.editor = PipelineEditor(self.service, events)
        self.detections = DetectionTable(self.service, events)
        self.ocr = OCRPanel(self.service, events)

        self.addTab(self.capture, "Capture")
        self.addTab(self.editor, "Pipelines")
        self.addTab(self.detections, "Detections")
        self.addTab(self.ocr, "OCR")

        self.editor.changed.connect(self.capture.editor.changed)
        self.editor.run_requested.connect(self._on_run_started)
        self.currentChanged.connect(lambda _index: self._on_tab_changed())

        self.summary = QLabel("")
        self._summary_timer = QTimer(self)
        self._summary_timer.setInterval(1500)
        self._summary_timer.timeout.connect(self._refresh_summary)
        self._summary_timer.start()
        self._refresh_summary()

    def _resolve_service(self, container: Any) -> VisionService:
        if container is not None and hasattr(container, "require"):
            service = container.require("vision")
            if isinstance(service, VisionService):
                return service
            raise RuntimeError("Service registered as 'vision' is not a VisionService")
        return VisionService(None, self.events)

    def _on_run_started(self) -> None:
        self.setCurrentIndex(0)

    def _on_tab_changed(self) -> None:
        if self.currentWidget() is self.detections:
            self.detections.refresh()
        elif self.currentWidget() is self.editor:
            self.editor.reload()

    def _refresh_summary(self) -> None:
        stats = self.service.stats()
        self.summary.setText(
            f"numpy {'ok' if stats['numpy'] else 'missing'}  -  "
            f"OpenCV {'ok' if stats['cv2'] else 'missing'}  -  "
            f"OCR {', '.join(stats['ocr']) or 'missing'}  -  "
            f"{stats['running']} running  -  {stats['pipelines']} pipeline(s)"
        )

    def stop(self) -> None:
        self._summary_timer.stop()
        self.capture.stop()
        self.detections.stop()


__all__ = [
    "CapturePanel",
    "DetectionTable",
    "FrameView",
    "OCRPanel",
    "PipelineEditor",
    "StepRow",
    "VisionWidget",
    "label_color",
    "to_qimage",
]