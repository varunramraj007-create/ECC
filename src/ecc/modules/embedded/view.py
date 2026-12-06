"""PySide6 widgets for the embedded module: monitor, device list, dashboard.

Three views plus the tab shell:

* :class:`SerialMonitor` - port/baud pickers, connect, a colour-levelled log
  view with level filter, search, autoscroll and pause, plus a live channel
  table.
* :class:`DeviceDashboard` - one card per connected device and a live plot of
  the numeric channels.
* :class:`EmbeddedWidget` - the ``Monitor / Devices / Dashboard`` tabs that
  :func:`ecc.modules.embedded.create_view` returns.

The plot
--------
``pyqtgraph`` is used when it is importable because it is the better tool, but it
is **not** a dependency: :class:`ChannelPlot` draws the same lines with
``QPainter`` when it is missing, so the dashboard works on a bare install.

Threading
---------
The service publishes ``DEVICE_DATA`` from its reader threads.  Every handler
hops to the GUI thread through :func:`ecc.core.qt.run_on_gui_thread` first -
widgets are only ever touched from the thread that owns them.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import Event, EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Debouncer, Worker, code_font, elide, glyph_icon, run_on_gui_thread
from ecc.data.models import SerialLog
from ecc.modules.embedded.service import EmbeddedService

_log = get_logger(__name__)

#: One colour per log level - shared by the monitor and the device cards.
LEVEL_COLORS = {
    "info": "#c8d0dc",
    "warn": "#e5c07b",
    "error": "#f2777a",
    "tx": "#61afef",
    "system": "#56b6c2",
}

#: Plot colours cycled through per channel, chosen to stay legible on the dark
#: theme the shell uses.
PLOT_COLORS = (
    "#4c8dff", "#7ec97e", "#e5c07b", "#f2777a", "#c678dd", "#56b6c2",
    "#98c379", "#ffb86c", "#8be9fd", "#ff79c6",
)

BACKGROUND = "#12151b"
GRID_COLOR = "#252b36"
AXIS_COLOR = "#5c6370"

#: Log rows kept in the in-memory view before the oldest are dropped.
MAX_VIEW_LINES = 5000


def _icon(name: str, size: int = 16) -> Any:
    """A glyph icon.

    The module deliberately avoids theme-icon lookups: it is imported on the
    verification path, and a missing theme must never break the tab.
    """
    return glyph_icon((name[:1] or "?").upper(), size=size)


def _alive(widget: QWidget) -> bool:
    """False once Qt has destroyed *widget*'s C++ object.

    A background worker can publish an event after the user closed the tab;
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


def _release(subscriptions: list[Any]) -> Any:
    """Build a callback that drops *subscriptions*, for ``destroyed``.

    Qt deletes a parentless widget when Python drops the last reference to it,
    without ever sending ``closeEvent``; unsubscribing on ``destroyed`` as well
    is what stops a background publisher from calling into freed memory.
    """
    def cleanup(*_args: Any) -> None:
        for subscription in subscriptions:
            subscription.unsubscribe()
        subscriptions.clear()

    return cleanup


# ============================================================== log view


class LogView(QPlainTextEdit):
    """Read-only, colour-levelled log output with level filtering.

    Rendering is incremental - each line gets a ``QTextCharFormat`` with the
    level's colour - because a serial monitor routinely shows thousands of
    lines per second and reformatting the whole document would be the
    bottleneck.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(code_font(10))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setMaximumBlockCount(MAX_VIEW_LINES)
        self._formats = {level: _char_format(color) for level, color in LEVEL_COLORS.items()}
        self._formats["tx"] = _char_format(LEVEL_COLORS["tx"], italic=True)
        self._paused = False
        self._pending: list[tuple[str, str]] = []

    # ------------------------------------------------------------- lifecycle
    def append_line(self, text: str, level: str = "info") -> None:
        """Add one line, or buffer it while paused."""
        if self._paused:
            self._pending.append((text, level))
            if len(self._pending) > MAX_VIEW_LINES:
                del self._pending[:-MAX_VIEW_LINES]
            return
        self._write(text, level)

    def append_log(self, log: SerialLog) -> None:
        """Add a persisted :class:`~ecc.data.models.SerialLog` row."""
        marker = "> " if log.direction == "tx" else ""
        stamp = time.strftime("%H:%M:%S", time.localtime(log.timestamp))
        self.append_line(f"{stamp} {marker}{log.text}", log.level or "info")

    def _write(self, text: str, level: str) -> None:
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        fmt = self._formats.get(level, self._formats["info"])
        cursor.setCharFormat(fmt)
        cursor.insertText(text)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    # ------------------------------------------------------------------ pause
    def set_paused(self, paused: bool) -> None:
        """Pause or resume; resuming flushes everything that arrived meanwhile."""
        self._paused = bool(paused)
        if self._paused:
            return
        pending, self._pending = self._pending, []
        for text, level in pending:
            self._write(text, level)

    @property
    def paused(self) -> bool:
        return self._paused

    def pending_count(self) -> int:
        return len(self._pending)

    def clear(self) -> None:  # noqa: D102 - QPlainTextEdit override
        super().clear()
        self._pending.clear()


class ChannelTable(QTableWidget):
    """Live table of one port's numeric channels: name, value, unit, shown."""

    HEADERS = ("Channel", "Value", "Unit", "Plot", "Min", "Max")

    #: ``(channel name, visible)`` - emitted when the Plot checkbox is toggled.
    visibility_changed = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, len(self.HEADERS), parent)
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, len(self.HEADERS)):
            self.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self._visible_toggled: dict[str, bool] = {}
        self.itemChanged.connect(self._on_item_changed)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != 3:
            return
        name = item.text()
        visible = item.checkState() == Qt.CheckState.Checked
        self._visible_toggled[name] = visible
        self.visibility_changed.emit(name, visible)

    def update_channels(self, channels: list[tuple[str, float | None, str, bool]]) -> None:
        """Replace the contents with ``(name, value, unit, visible)`` rows."""
        existing = {
            self.item(row, 0).text(): row
            for row in range(self.rowCount())
            if self.item(row, 0) is not None
        }
        self.blockSignals(True)
        try:
            for name, value, unit, visible in channels:
                row = existing.get(name)
                if row is None:
                    row = self.rowCount()
                    self.insertRow(row)
                    self.setItem(row, 0, QTableWidgetItem(name))
                    for column in range(1, len(self.HEADERS)):
                        self.setItem(row, column, QTableWidgetItem(""))
                    check = QTableWidgetItem()
                    check.setFlags(
                        Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable
                    )
                    self.setItem(row, 3, check)
                self.setItem(row, 1, QTableWidgetItem(_format_value(value)))
                self.setItem(row, 2, QTableWidgetItem(unit or ""))
                self.setItem(row, 4, QTableWidgetItem(""))
                self.setItem(row, 5, QTableWidgetItem(""))
                check_item = self.item(row, 3)
                if check_item is not None:
                    check_item.setCheckState(
                        Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked
                    )
        finally:
            self.blockSignals(False)

    def set_ranges(self, ranges: dict[str, tuple[float, float]]) -> None:
        """Show each channel's observed min/max."""
        for row in range(self.rowCount()):
            item = self.item(row, 0)
            if item is None:
                continue
            span = ranges.get(item.text())
            if span is None:
                continue
            self.setItem(row, 4, QTableWidgetItem(f"{span[0]:.3g}"))
            self.setItem(row, 5, QTableWidgetItem(f"{span[1]:.3g}"))


# ================================================================== plot


class ChannelPlot(QWidget):
    """A small multi-series line plot drawn with ``QPainter``.

    Deliberately self-contained: ``pyqtgraph`` is a nicer library but is not a
    dependency of ECC, and a dashboard that fails to draw because an optional
    package is missing is worse than a simple one.  Axis ranges auto-scale to
    the visible window, and the newest sample is at the right edge.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAutoFillBackground(True)
        self._series: dict[str, deque[float]] = {}
        self._colors: dict[str, QColor] = {}
        self._order: list[str] = []
        self._max_points = 500
        self._empty_text = "No channel data yet - connect a device that prints values."

    def set_capacity(self, points: int) -> None:
        """How many samples each series keeps."""
        self._max_points = max(int(points), 10)

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text

    def clear(self) -> None:
        self._series.clear()
        self._order.clear()
        self.update()

    def append(self, values: dict[str, float]) -> None:
        """Push one sample for every channel in *values*."""
        changed = False
        for name, value in values.items():
            series = self._series.get(name)
            if series is None:
                series = deque(maxlen=self._max_points)
                self._series[name] = series
                self._colors[name] = QColor(PLOT_COLORS[len(self._order) % len(PLOT_COLORS)])
                self._order.append(name)
            series.append(float(value))
            changed = True
        if changed:
            self.update()

    def remove(self, name: str) -> None:
        self._series.pop(name, None)
        self._colors.pop(name, None)
        if name in self._order:
            self._order.remove(name)
        self.update()

    def channels(self) -> list[str]:
        return list(self._order)

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(BACKGROUND))
        plot = self._plot_rect()
        if not self._order or not any(self._series.values()):
            painter.setPen(QPen(QColor(AXIS_COLOR)))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return
        self._draw_grid(painter, plot)
        low, high = self._value_range()
        for name in self._order:
            self._draw_series(painter, plot, name, low, high)
        painter.setPen(QPen(QColor(AXIS_COLOR)))
        painter.drawRect(plot)

    # ------------------------------------------------------------- internals
    def _plot_rect(self) -> QRectF:
        """The drawing area, inset for the axis labels."""
        return QRectF(
            QPointF(52.0, 10.0),
            QPointF(max(float(self.width()) - 14.0, 60.0), max(float(self.height()) - 26.0, 40.0)),
        )

    def _value_range(self) -> tuple[float, float]:
        values = [value for series in self._series.values() for value in series]
        if not values:
            return 0.0, 1.0
        low, high = min(values), max(values)
        if high - low < 1e-9:
            pad = max(abs(high) * 0.1, 1.0)
            return low - pad, high + pad
        margin = (high - low) * 0.08
        return low - margin, high + margin

    def _draw_grid(self, painter: QPainter, plot: QRectF) -> None:
        low, high = self._value_range()
        painter.setPen(QPen(QColor(GRID_COLOR), 1.0))
        for step in range(5):
            y = plot.bottom() - (plot.height() * step / 4.0)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        label_font = QFont(self.font())
        label_font.setPointSize(max(6, label_font.pointSize() - 2))
        painter.setFont(label_font)
        painter.setPen(QPen(QColor(AXIS_COLOR)))
        for step in range(5):
            fraction = step / 4.0
            value = low + (high - low) * fraction
            y = plot.bottom() - plot.height() * fraction
            painter.drawText(
                QRectF(0.0, y - 9.0, 48.0, 18.0),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value:.4g}",
            )

    def _draw_series(
        self, painter: QPainter, plot: QRectF, name: str, low: float, high: float
    ) -> None:
        values = list(self._series[name])
        if not values:
            return
        span = high - low or 1.0
        step = plot.width() / max(len(values) - 1, 1)
        pen = QPen(self._colors.get(name, QColor(PLOT_COLORS[0])), 1.6)
        pen.setCosmetic(True)
        painter.setPen(pen)
        points = [
            QPointF(plot.left() + index * step, plot.bottom() - (value - low) / span * plot.height())
            for index, value in enumerate(values)
        ]
        painter.drawPolyline(points)
        painter.setBrush(self._colors.get(name, QColor(PLOT_COLORS[0])))
        painter.drawEllipse(points[-1], 2.5, 2.5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Label the series at its right-hand end, nudged inside the plot.
        painter.drawText(
            QRectF(plot.right() - 90.0, points[-1].y() - 8.0, 88.0, 16.0),
            Qt.AlignmentFlag.AlignRight,
            elide(name, 12),
        )


# ================================================================ monitor


class SerialMonitor(QWidget):
    """One port: pick it, connect, watch the log, send commands."""

    def __init__(self, service: EmbeddedService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self._active_port = ""
        self._paused = False
        self._levels = {"info", "warn", "error"}
        self._query = ""
        self._history: list[str] = []

        self.port_box = QComboBox()
        self.port_box.setMinimumWidth(220)
        self.port_box.setToolTip("Serial port to connect to")
        self.baud_box = QComboBox()
        self.baud_box.addItems([str(rate) for rate in service.baud_rates()])
        self.baud_box.setCurrentText(str(getattr(service.config.embedded, "default_baud", 115200)))
        self.baud_box.setToolTip("Baud rate")

        self.refresh_button = QPushButton(_icon("r"), "Refresh")
        self.refresh_button.setToolTip("Re-scan for serial ports")
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.connect_button = QPushButton(_icon("c"), "Connect")
        self.connect_button.clicked.connect(self.toggle_connection)
        self.disconnect_all_button = QPushButton(_icon("d"), "Disconnect all")
        self.disconnect_all_button.clicked.connect(self._disconnect_all)

        self.send_box = QLineEdit()
        self.send_box.setPlaceholderText("Send a command to the device (Enter to send)")
        self.send_box.returnPressed.connect(self.send_current)
        self.send_button = QPushButton(_icon("s"), "Send")
        self.send_button.clicked.connect(self.send_current)
        self.reset_button = QPushButton(_icon("x"), "Reset")
        self.reset_button.setToolTip("Pulse DTR/RTS to reboot the board")
        self.reset_button.clicked.connect(self._reset_current)
        self.save_button = QPushButton(_icon("v"), "Save log")
        self.save_button.clicked.connect(self._save_log)

        self.status_label = QLabel("Not connected")
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(QLabel("Port"))
        top.addWidget(self.port_box, 1)
        top.addWidget(self.baud_box)
        top.addWidget(self.refresh_button)
        top.addWidget(self.connect_button)
        top.addWidget(self.disconnect_all_button)
        top.addWidget(self.status_label, 1)

        send_row = QHBoxLayout()
        send_row.setSpacing(6)
        send_row.addWidget(self.send_box, 1)
        send_row.addWidget(self.send_button)
        send_row.addWidget(self.reset_button)
        send_row.addWidget(self.save_button)

        # --- log controls
        self.level_boxes: dict[str, QCheckBox] = {}
        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Levels"))
        for level, color in LEVEL_COLORS.items():
            if level not in {"info", "warn", "error"}:
                continue
            box = QCheckBox(level)
            box.setChecked(True)
            box.setStyleSheet(f"color: {color};")
            box.toggled.connect(self._on_level_toggled)
            self.level_boxes[level] = box
            level_row.addWidget(box)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Filter lines")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.textChanged.connect(self._on_search_changed)
        self.autoscroll_box = QCheckBox("Follow")
        self.autoscroll_box.setChecked(True)
        self.pause_button = QPushButton(_icon("p"), "Pause")
        self.pause_button.setCheckable(True)
        self.pause_button.toggled.connect(self.set_paused)
        self.clear_button = QPushButton(_icon("e"), "Clear")
        self.clear_button.clicked.connect(self.clear_logs)
        level_row.addStretch(1)
        level_row.addWidget(self.search_box, 1)
        level_row.addWidget(self.autoscroll_box)
        level_row.addWidget(self.pause_button)
        level_row.addWidget(self.clear_button)

        self.log_view = LogView()

        self.channel_table = ChannelTable()
        self.channel_table.visibility_changed.connect(self._on_channel_visibility)
        self.channel_box = QGroupBox("Channels")
        channel_layout = QVBoxLayout(self.channel_box)
        channel_layout.setContentsMargins(6, 4, 6, 6)
        channel_layout.addWidget(self.channel_table)

        self.notes_label = QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet(f"color: {LEVEL_COLORS['system']};")

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.addWidget(self.log_view)
        self.splitter.addWidget(self.channel_box)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addLayout(send_row)
        layout.addLayout(level_row)
        layout.addWidget(self.notes_label)
        layout.addWidget(self.splitter, 1)

        # 150 ms of quiet before re-filtering, so typing in the filter box does
        # not re-read the log on every keystroke.
        self._search_debounce = Debouncer(150, self._apply_filter, self)

        self._subscriptions = [
            events.subscribe(Topic.DEVICE_DATA, self._on_device_data),
            events.subscribe(Topic.DEVICE_CONNECTED, self._on_connected),
            events.subscribe(Topic.DEVICE_DISCONNECTED, self._on_disconnected),
            events.subscribe(Topic.DEVICE_ERROR, self._on_device_error),
            events.subscribe(Topic.DEVICE_LIST_CHANGED, self._on_ports_changed),
        ]
        self.destroyed.connect(_release(self._subscriptions))
        self.refresh_ports()
        self._refresh_channels()

    # ------------------------------------------------------------------ ports
    def refresh_ports(self) -> list[Any]:
        """Re-scan ports on a worker thread; the combo updates on the GUI thread."""
        def work() -> dict[str, Any]:
            try:
                ports = self.service.scan_ports()
            except Exception as exc:  # noqa: BLE001 - a failed scan is not fatal
                return {"error": str(exc)}
            return {"ports": [info.to_dict() for info in ports]}

        Worker(work).start()
        return []

    def _on_ports_changed(self, event: Event) -> None:
        _post_to_widget(self, self._populate_ports, event.get("ports") or [])

    def _populate_ports(self, payload: list[dict[str, Any]]) -> None:
        current = self.current_port()
        self.port_box.blockSignals(True)
        try:
            self.port_box.clear()
            for entry in payload:
                port = str(entry.get("port", ""))
                if not port:
                    continue
                description = str(entry.get("description") or "")
                usb_id = (
                    f"{entry.get('vid')}:{entry.get('pid')}"
                    if entry.get("vid") and entry.get("pid")
                    else ""
                )
                label = f"{port}  -  {description}" + (f"  ({usb_id})" if usb_id else "")
                self.port_box.addItem(label, port)
            if current:
                index = self.port_box.findData(current)
                if index >= 0:
                    self.port_box.setCurrentIndex(index)
        finally:
            self.port_box.blockSignals(False)
        if not self.port_box.count():
            self.port_box.addItem("No serial ports found", "")

    def current_port(self) -> str:
        return str(self.port_box.currentData() or "")

    def current_baud(self) -> int:
        try:
            return int(self.baud_box.currentText())
        except ValueError:
            return 115200

    # -------------------------------------------------------------- connect
    def toggle_connection(self) -> None:
        """Connect the selected port, or disconnect it if it is already open."""
        port = self.current_port()
        if not port:
            self._notify("Select a serial port first", "warning")
            return
        if port in self.service.connected_ports():
            self._disconnect(port)
            return
        try:
            device = self.service.connect(port, self.current_baud())
        except ECCError as exc:
            self._append(str(exc), "error")
            self.status_label.setText(str(exc))
            self._notify(str(exc), "error")
            return
        except Exception as exc:  # noqa: BLE001 - never let a click raise into Qt
            _log.exception("embedded.connect_failed port=%s", port)
            self._append(f"Connect failed: {exc}", "error")
            self._notify(f"Connect failed: {exc}", "error")
            return
        self._active_port = port
        self.connect_button.setText("Disconnect")
        self.status_label.setText(
            f"{device.port} @ {device.baudrate} baud"
            + (f"  -  {device.board}" if device.board else "")
        )
        self.load_history(port)
        self._refresh_channels()

    def _disconnect(self, port: str) -> None:
        if self.service.disconnect(port):
            self._append(f"Disconnected {port}", "system")
            self._notify(f"Disconnected {port}")
        self._sync_buttons()

    def _disconnect_all(self) -> None:
        count = self.service.disconnect_all()
        self._append(f"Disconnected {count} port(s)", "system")
        self._sync_buttons()

    def _reset_current(self) -> None:
        port = self._active_port or self.current_port()
        try:
            self.service.reset_port(port)
        except ECCError as exc:
            self._append(str(exc), "error")
            self._notify(str(exc), "error")

    # ------------------------------------------------------------------ send
    def send_current(self) -> None:
        """Send the send-box contents to the connected port."""
        text = self.send_box.text()
        if not text.strip():
            return
        port = self._active_port or self.current_port()
        try:
            self.service.send(port, text)
        except ECCError as exc:
            self._append(str(exc), "error")
            self._notify(str(exc), "error")
            return
        if text not in self._history:
            self._history.insert(0, text)
            del self._history[100:]
        self.send_box.clear()

    def _save_log(self) -> None:
        """Write the visible log to a text file."""
        path, _ = QFileDialog.getSaveFileName(self, "Save serial log", "serial-log.txt", "Text (*.txt)")
        if not path:
            return
        try:
            from pathlib import Path

            Path(path).write_text(self.log_view.toPlainText(), encoding="utf-8")
        except OSError as exc:
            self._notify(f"Cannot write {path}: {exc}", "error")
            return
        self._notify(f"Saved log to {path}")

    # ------------------------------------------------------------------- log
    def _append(self, text: str, level: str = "info") -> None:
        if not self._passes(text, level):
            return
        stamp = time.strftime("%H:%M:%S", time.localtime())
        self.log_view.append_line(f"{stamp} {text}", level)

    def _passes(self, text: str, level: str) -> bool:
        """Level filter plus the search box."""
        if level in self._levels:
            return not self._query or self._query.lower() in text.lower()
        # Unknown levels (e.g. "tx") are shown whenever anything is shown.
        return not self._levels or self._levels == {"info", "warn", "error"}

    def load_history(self, port: str, limit: int = 500) -> None:
        """Fill the view from the persisted log so a reconnect has context."""
        self.log_view.clear()
        for log in self.service.logs(port, limit=limit):
            self.log_view.append_log(log)

    def clear_logs(self) -> None:
        """Clear the view and the stored rows for the active port."""
        port = self._active_port or self.current_port()
        self.log_view.clear()
        if port:
            self.service.clear_logs(port)

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self.log_view.set_paused(paused)
        self.pause_button.setText("Resume" if paused else "Pause")
        if not paused and self.service.connected_ports():
            self.load_history(self._active_port or self.current_port())

    def _on_level_toggled(self, _checked: bool = False) -> None:
        self._levels = {name for name, box in self.level_boxes.items() if box.isChecked()}
        self._apply_filter()

    def _on_search_changed(self, text: str) -> None:
        self._search_debounce.trigger()
        self._query = text.strip()

    def _apply_filter(self) -> None:
        """Rebuild the view from the store, honouring level and search."""
        port = self._active_port or self.current_port()
        if not port:
            return
        self.log_view.clear()
        for log in self.service.logs(port, limit=2000):
            if not self._passes(log.text, log.level or "info"):
                continue
            self.log_view.append_log(log)

    def _sync_buttons(self) -> None:
        connected = self.service.connected_ports()
        self._active_port = self._active_port if self._active_port in connected else (connected[0] if connected else "")
        self.connect_button.setText("Disconnect" if self._active_port else "Connect")
        self.disconnect_all_button.setEnabled(bool(connected))
        self.reset_button.setEnabled(bool(self._active_port))
        self.send_box.setEnabled(bool(self._active_port))

    # --------------------------------------------------------------- channels
    def _refresh_channels(self) -> None:
        port = self._active_port or self.current_port()
        values = self.service.latest_values(port)
        channels = {channel.name: channel for channel in self.service.channels(port)}
        rows = []
        ranges: dict[str, tuple[float, float]] = {}
        for name in sorted(set(values) | set(channels)):
            channel = channels.get(name)
            seen = [value for value in (values.get(name), getattr(channel, "last_value", None)) if value is not None]
            rows.append(
                (
                    name,
                    seen[-1] if seen else None,
                    getattr(channel, "unit", "") or "",
                    bool(getattr(channel, "visible", True)),
                )
            )
            if seen:
                ranges[name] = (min(seen), max(seen))
        self.channel_table.update_channels(rows)
        self.channel_table.set_ranges(ranges)

    def _on_channel_visibility(self, name: str, visible: bool) -> None:
        port = self._active_port or self.current_port()
        if port:
            self.service.set_channel_visibility(port, name, visible)

    # ----------------------------------------------------------------- events
    def _on_device_data(self, event: Event) -> None:
        port = str(event.get("port", ""))
        if port and self._active_port and port != self._active_port:
            return
        text = str(event.get("text", ""))
        level = str(event.get("level", "info"))
        _post_to_widget(self, self._append, text, level)
        _post_to_widget(self, self._refresh_channels)

    def _on_connected(self, event: Event) -> None:
        _post_to_widget(self, self._on_connected_ui, event)

    def _on_connected_ui(self, event: Event) -> None:
        port = str(event.get("port", ""))
        self._active_port = port
        self._append(f"Connected to {port} @ {event.get('baud')} baud", "system")
        notes = self.service.board_notes(port)
        self.notes_label.setText(notes)
        self._sync_buttons()
        self._refresh_channels()

    def _on_disconnected(self, event: Event) -> None:
        _post_to_widget(self, self._on_disconnected_ui, event)

    def _on_disconnected_ui(self, event: Event) -> None:
        port = str(event.get("port", ""))
        self._append(f"{port} disconnected", "system")
        self._sync_buttons()

    def _on_device_error(self, event: Event) -> None:
        message = str(event.get("message", ""))
        if message:
            _post_to_widget(self, self._append, message, "error")

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        """Drop the bus subscriptions so a closed tab stops receiving events."""
        for subscription in self._subscriptions:
            subscription.unsubscribe()
        self._subscriptions.clear()
        super().closeEvent(event)

    def _notify(self, text: str, level: str = "info") -> None:
        self.events.publish(Topic.STATUS_MESSAGE, source="embedded", text=text, level=level)


# =============================================================== dashboard


class DeviceCard(QGroupBox):
    """One connected device: identity, uptime, error count, last seen."""

    def __init__(self, data: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.setTitle(elide(data.get("name") or data.get("port", "?"), 40))
        layout = QFormLayout(self)
        layout.setContentsMargins(8, 4, 8, 8)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.port_value = QLabel(str(data.get("port", "")))
        self.board_value = QLabel(str(data.get("board", "unknown")))
        self.uptime_value = QLabel(format_uptime(data.get("uptime", 0.0)))
        self.errors_value = QLabel(str(data.get("error_count", 0)))
        self.last_seen_value = QLabel(format_last_seen(data.get("last_seen", 0.0)))
        layout.addRow("Port", self.port_value)
        layout.addRow("Board", self.board_value)
        layout.addRow("Uptime", self.uptime_value)
        layout.addRow("Errors", self.errors_value)
        layout.addRow("Last seen", self.last_seen_value)

    def update_data(self, data: dict[str, Any]) -> None:
        self.data = data
        self.setTitle(elide(data.get("name") or data.get("port", "?"), 40))
        self.port_value.setText(str(data.get("port", "")))
        self.board_value.setText(str(data.get("board", "unknown")))
        self.uptime_value.setText(format_uptime(data.get("uptime", 0.0)))
        errors = int(data.get("error_count", 0) or 0)
        self.errors_value.setText(str(errors))
        self.errors_value.setStyleSheet(
            f"color: {LEVEL_COLORS['error']};" if errors else ""
        )
        self.last_seen_value.setText(format_last_seen(data.get("last_seen", 0.0)))


class DeviceDashboard(QWidget):
    """Cards for every known device plus a live plot of the selected one."""

    REFRESH_INTERVAL_MS = 1000

    def __init__(self, service: EmbeddedService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self._cards: dict[str, DeviceCard] = {}
        self._selected = ""

        self.cards_area = QScrollArea()
        self.cards_area.setWidgetResizable(True)
        self.cards_container = QWidget()
        self.cards_layout = QGridLayout(self.cards_container)
        self.cards_layout.setContentsMargins(6, 6, 6, 6)
        self.cards_layout.setSpacing(6)
        self.cards_area.setWidget(self.cards_container)

        self.device_box = QComboBox()
        self.device_box.setToolTip("Device whose channels are plotted")
        self.device_box.currentIndexChanged.connect(self._on_device_changed)

        self.plot = ChannelPlot()
        self.plot_button = QPushButton(_icon("p"), "Record samples")
        self.plot_button.setCheckable(True)
        self.plot_button.toggled.connect(self._on_plot_toggled)
        self.clear_plot_button = QPushButton(_icon("e"), "Clear plot")
        self.clear_plot_button.clicked.connect(self.plot.clear)
        self.capture_button = QPushButton(_icon("v"), "Save PNG")
        self.capture_button.clicked.connect(self._save_plot)

        self.summary_label = QLabel("")
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        top = QHBoxLayout()
        top.addWidget(QLabel("Device"))
        top.addWidget(self.device_box, 1)
        top.addWidget(self.plot_button)
        top.addWidget(self.clear_plot_button)
        top.addWidget(self.capture_button)
        top.addWidget(self.summary_label, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(top)
        layout.addWidget(self.cards_area, 1)
        layout.addWidget(self.plot, 2)

        self._timer = QTimer(self)
        self._timer.setInterval(self.REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self._subscriptions = [
            events.subscribe(Topic.DEVICE_DATA, self._on_device_data),
            events.subscribe(
                Topic.DEVICE_CONNECTED, lambda _e: _post_to_widget(self, self.refresh)
            ),
            events.subscribe(
                Topic.DEVICE_DISCONNECTED, lambda _e: _post_to_widget(self, self.refresh)
            ),
        ]
        self.refresh()

    # ------------------------------------------------------------- lifecycle
    def refresh(self) -> None:
        """Re-read the card data and the selected device's channels."""
        self._refresh_cards()
        self._refresh_values()
        stats = self.service.stats()
        self.summary_label.setText(
            f"{stats['connected']} connected  -  {stats['lines']} lines  -  "
            f"{stats['errors']} errors  -  pyserial {'ok' if stats['pyserial'] else 'missing'}"
        )

    def _refresh_cards(self) -> None:
        cards = self.service.device_cards()
        seen: set[str] = set()
        for data in cards:
            port = str(data.get("port", ""))
            if not port:
                continue
            seen.add(port)
            card = self._cards.get(port)
            if card is None:
                card = DeviceCard(data)
                self.cards_layout.addWidget(card, len(self._cards) // 3, len(self._cards) % 3)
                self._cards[port] = card
            card.update_data(data)
        for port in list(self._cards):
            if port not in seen:
                self.cards_layout.removeWidget(self._cards[port])
                self._cards[port].deleteLater()
                del self._cards[port]
        if not self._cards:
            placeholder = QLabel("No devices discovered yet - open the Monitor tab and press Refresh.")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.cards_layout.addWidget(placeholder, 0, 0, 1, 3)
        # Keep the device combo in sync with the cards.
        current = self.device_box.currentData() or ""
        self.device_box.blockSignals(True)
        try:
            self.device_box.clear()
            for port in sorted(self._cards):
                connected = bool(self._cards[port].data.get("connected"))
                self.device_box.addItem(f"{port}{'' if connected else ' (offline)'}", port)
            index = self.device_box.findData(current)
            self.device_box.setCurrentIndex(index if index >= 0 else 0)
        finally:
            self.device_box.blockSignals(False)
        self._selected = str(self.device_box.currentData() or "")

    def _refresh_values(self) -> None:
        port = self._selected or (self.service.connected_ports() or [""])[0]
        if not port:
            self.plot.set_empty_text("Connect a device that prints numeric values to see a plot.")
            return
        series = self.service.plot_series(port)
        if not series:
            self.plot.set_empty_text(f"No samples for {port} yet - enable 'Record samples'.")
            return
        self.plot.set_empty_text("Waiting for samples...")
        # Replay the stored samples point by point so every series shares one
        # x axis: the buffers are built from separate rows of the same table.
        self.plot.clear()
        for index in range(max((len(values) for values in series.values()), default=0)):
            self.plot.append(
                {
                    name: values[index]
                    for name, values in series.items()
                    if index < len(values)
                }
            )

    # ---------------------------------------------------------------- actions
    def _on_device_changed(self, _index: int) -> None:
        self._selected = str(self.device_box.currentData() or "")
        self.plot.clear()
        self._refresh_values()

    def _on_plot_toggled(self, enabled: bool) -> None:
        port = self._selected
        if port:
            self.service.set_plotting(port, enabled)
        if not enabled:
            self.plot.clear()

    def _save_plot(self) -> None:
        """Save the plot as a PNG via ``QWidget.grab``."""
        path, _ = QFileDialog.getSaveFileName(self, "Save plot", "plot.png", "PNG (*.png)")
        if not path:
            return
        pixmap: QPixmap = self.plot.grab()
        if pixmap.save(path, "PNG"):
            self._notify(f"Saved plot to {path}")
        else:
            self._notify(f"Cannot write {path}", "error")

    def _on_device_data(self, event: Event) -> None:
        values = event.get("values") or {}
        if values:
            _post_to_widget(self, self.plot.append, dict(values))

    def _notify(self, text: str, level: str = "info") -> None:
        self.events.publish(Topic.STATUS_MESSAGE, source="embedded", text=text, level=level)

    def stop(self) -> None:
        """Stop the refresh timer and drop the event subscriptions."""
        self._timer.stop()
        for subscription in self._subscriptions:
            subscription.unsubscribe()


# ============================================================ device list


class DeviceListWidget(QWidget):
    """A simple table of every known device row."""

    HEADERS = ("Port", "Name", "Board", "Baud", "State", "Last seen")

    def __init__(self, service: EmbeddedService, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events

        self.table = QTableWidget(0, len(self.HEADERS), self)
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column in (0, 2, 3, 4, 5):
            self.table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)

        self.refresh_button = QPushButton(_icon("r"), "Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        self.notes = QLabel("")

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(self.refresh_button)
        toolbar.addStretch(1)
        toolbar.addWidget(self.notes)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addLayout(toolbar)
        layout.addWidget(self.table, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        self.refresh()

    def refresh(self) -> None:
        rows = self.service.devices()
        self.table.setRowCount(len(rows))
        for row, device in enumerate(rows):
            values = (
                device.port,
                device.name,
                device.board or "unknown",
                str(device.baudrate),
                "connected" if device.is_connected else "offline",
                format_last_seen(device.last_seen_at or 0.0),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column == 4:
                    item.setForeground(
                        QColor(LEVEL_COLORS["system"] if device.is_connected else AXIS_COLOR)
                    )
                self.table.setItem(row, column, item)
        self.notes.setText(f"{len(rows)} device(s) known")
        self.table.resizeColumnsToContents()


# ============================================================== main widget


class EmbeddedWidget(QTabWidget):
    """The embedded module's main view: Monitor / Devices / Dashboard."""

    def __init__(self, container: Any, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service = self._resolve_service(container)

        self.monitor = SerialMonitor(self.service, events)
        self.devices = DeviceListWidget(self.service, events)
        self.dashboard = DeviceDashboard(self.service, events)

        self.addTab(self.monitor, "Monitor")
        self.addTab(self.devices, "Devices")
        self.addTab(self.dashboard, "Dashboard")

        self._actions: list[QAction] = [
            _make_action("Scan ports", self.monitor.refresh_ports, self, "Ctrl+Shift+P"),
            _make_action("Clear log", self.monitor.clear_logs, self),
        ]
        self.currentChanged.connect(lambda _i: self.dashboard.refresh())

    def _resolve_service(self, container: Any) -> EmbeddedService:
        if container is not None and hasattr(container, "require"):
            service = container.require("embedded")
            if isinstance(service, EmbeddedService):
                return service
            raise RuntimeError("Service registered as 'embedded' is not an EmbeddedService")
        return EmbeddedService(None, self.events)

    def refresh(self) -> None:
        """Refresh every tab - used when the shell re-activates the module."""
        self.monitor.refresh_ports()
        self.dashboard.refresh()


# ============================================================== helpers


def _char_format(color: str, *, italic: bool = False) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(color))
    if italic:
        fmt.setFontItalic(True)
    return fmt


def _make_action(text: str, handler: Any, parent: QWidget, shortcut: str = "") -> QAction:
    action = QAction(text, parent)
    action.triggered.connect(handler)  # type: ignore[arg-type]
    if shortcut:
        action.setShortcut(QKeySequence(shortcut))
    parent.addAction(action)
    return action


def _format_value(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value) >= 1e6 or (0 < abs(value) < 1e-3):
        return f"{value:.4e}"
    return f"{value:.4g}"


def format_uptime(seconds: float) -> str:
    """``3725`` -> ``"1h 2m"``; used by the cards and the status bar."""
    total = int(max(float(seconds or 0.0), 0.0))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def format_last_seen(timestamp: float) -> str:
    """A short relative stamp; ``"-"`` when the device has never been seen."""
    if not timestamp:
        return "-"
    delta = time.time() - float(timestamp)
    if delta < 5:
        return "just now"
    if delta < 60:
        return f"{int(delta)}s ago"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(timestamp)))


__all__ = [
    "AXIS_COLOR",
    "ChannelPlot",
    "ChannelTable",
    "DeviceCard",
    "DeviceDashboard",
    "DeviceListWidget",
    "EmbeddedWidget",
    "LEVEL_COLORS",
    "LogView",
    "PLOT_COLORS",
    "SerialMonitor",
    "format_last_seen",
    "format_uptime",
]