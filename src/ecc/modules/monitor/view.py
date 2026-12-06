"""Monitor widgets: live gauges, history chart and process table."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker

_log = get_logger(__name__)


def _bar(value: float, width: int = 20) -> str:
    filled = int(min(max(value, 0.0), 100.0) / 100 * width)
    return "█" * filled + "░" * (width - filled)


class GaugeRow(QWidget):
    """Label + text bar + value for one metric."""

    def __init__(self, label: str, parent: Any = None) -> None:
        super().__init__(parent)
        self.label = QLabel(label)
        self.label.setMinimumWidth(90)
        self.bar = QLabel()
        self.bar.setStyleSheet("font-family: Consolas, monospace;")
        self.value = QLabel()
        self.value.setMinimumWidth(140)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.value)

    def set_value(self, percent: float, text: str) -> None:
        self.bar.setText(_bar(percent))
        self.value.setText(text)


class HistoryChart(QWidget):
    """CPU/RAM history painted with QPainter (no extra deps)."""

    def __init__(self, parent: Any = None, *, points: int = 120) -> None:
        super().__init__(parent)
        self._cpu: list[float] = []
        self._ram: list[float] = []
        self._points = points
        self.setMinimumHeight(180)

    def push(self, snapshot: dict[str, Any]) -> None:
        self._cpu.append(float(snapshot.get("cpu_percent", 0.0)))
        self._ram.append(float(snapshot.get("ram_percent", 0.0)))
        del self._cpu[: -self._points]
        del self._ram[: -self._points]
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e222b"))
        painter.setPen(QColor("#8b93a5"))
        painter.drawText(8, 16, "CPU (blue) / RAM (green) %")
        for series, color in ((self._cpu, "#4c8dff"), (self._ram, "#7ec97e")):
            if len(series) < 2:
                continue
            painter.setPen(QColor(color))
            width = max(self.width() - 16, 1)
            step = width / max(len(series) - 1, 1)
            height = max(self.height() - 30, 1)
            previous = None
            for index, value in enumerate(series):
                point = (8 + index * step, 24 + height * (1 - min(value, 100) / 100))
                if previous is not None:
                    painter.drawLine(int(previous[0]), int(previous[1]), int(point[0]), int(point[1]))
                previous = point
        painter.end()


class ProcessTable(QTableWidget):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["PID", "Name", "CPU %", "Mem %"])
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.verticalHeader().setVisible(False)

    def set_processes(self, rows: list[dict[str, Any]]) -> None:
        self.setRowCount(len(rows))
        for index, row in enumerate(rows):
            self.setItem(index, 0, QTableWidgetItem(str(row["pid"])))
            self.setItem(index, 1, QTableWidgetItem(row["name"]))
            self.setItem(index, 2, QTableWidgetItem(f"{row['cpu_percent']:.1f}"))
            self.setItem(index, 3, QTableWidgetItem(f"{row['memory_percent']:.1f}"))
        self.resizeColumnsToContents()

    def selected_pid(self) -> int | None:
        items = self.selectedItems()
        if not items:
            return None
        try:
            return int(self.item(items[0].row(), 0).text())
        except (ValueError, AttributeError):
            return None


class MonitorWidget(QWidget):
    """The module's main view."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.cpu = GaugeRow("CPU")
        self.ram = GaugeRow("RAM")
        self.swap = GaugeRow("Swap")
        self.disk = GaugeRow("Disk")
        self.chart = HistoryChart()
        self.net_label = QLabel("Network: —")
        self.temp_label = QLabel("Temp: —")
        self.proc_label = QLabel("")

        gauges = QVBoxLayout()
        gauges.addWidget(self.cpu)
        gauges.addWidget(self.ram)
        gauges.addWidget(self.swap)
        gauges.addWidget(self.disk)
        gauges.addWidget(self.net_label)
        gauges.addWidget(self.temp_label)
        gauges.addWidget(self.proc_label)
        gauges.addWidget(self.chart, 1)

        gauges_wrap = QWidget()
        gauges_wrap.setLayout(gauges)

        self.processes = ProcessTable()
        self.sort_by = QComboBox()
        self.sort_by.addItems(["CPU", "Memory"])
        self.sort_by.currentIndexChanged.connect(lambda _i: self._refresh_processes())
        self.kill_button = QPushButton("End process")
        self.kill_button.clicked.connect(self._kill)
        proc_bar = QHBoxLayout()
        proc_bar.addWidget(QLabel("Top processes"))
        proc_bar.addStretch(1)
        proc_bar.addWidget(self.sort_by)
        proc_bar.addWidget(self.kill_button)
        proc_wrap = QWidget()
        proc_layout = QVBoxLayout(proc_wrap)
        proc_layout.setContentsMargins(0, 0, 0, 0)
        proc_layout.addLayout(proc_bar)
        proc_layout.addWidget(self.processes, 1)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(gauges_wrap)
        split.addWidget(proc_wrap)
        split.setSizes([440, 440])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(split)

        self._proc_worker = None
        self._proc_tick = 0
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._tick)
        # The constructor does *not* sample: the first tick is deferred so
        # opening this module is instant.  psutil's process walk is the single
        # most expensive thing in the app (~3 s cold).
        QTimer.singleShot(0, self._tick)

    @property
    def _service(self) -> Any:
        return self.container.get("monitor") if self.container else None

    def _tick(self) -> None:
        """Sample metrics on a worker; the GUI thread never blocks on psutil."""
        service = self._service
        if service is None:
            self._timer.start()
            return
        worker = Worker(service.sample)
        worker.signals.result.connect(self._on_snapshot)
        worker.signals.finished.connect(lambda: self._timer.start())
        self._timer.stop()
        worker.start()

    def _on_snapshot(self, snapshot: dict[str, Any]) -> None:
        if not snapshot:
            return
        self.cpu.set_value(
            snapshot["cpu_percent"],
            f"{snapshot['cpu_percent']:.0f}% ({snapshot['cpu_count']} cores)",
        )
        self.ram.set_value(
            snapshot["ram_percent"],
            f"{snapshot['ram_percent']:.0f}% ({snapshot['ram_used_mb']:.0f}/"
            f"{snapshot['ram_total_mb']:.0f} MiB)",
        )
        self.swap.set_value(snapshot["swap_percent"], f"{snapshot['swap_percent']:.0f}%")
        self.disk.set_value(
            snapshot["disk_percent"],
            f"{snapshot['disk_percent']:.0f}% ({snapshot['disk_used_gb']:.1f}/"
            f"{snapshot['disk_total_gb']:.1f} GiB)",
        )
        self.net_label.setText(
            f"Network: ↓ {snapshot['net_recv_bps'] / 1024:.0f} KiB/s  "
            f"↑ {snapshot['net_sent_bps'] / 1024:.0f} KiB/s  "
            f"(total ↓ {snapshot['net_recv_mb']:.0f} MiB ↑ {snapshot['net_sent_mb']:.0f} MiB)"
        )
        temp = snapshot.get("temperature_c")
        self.temp_label.setText(f"Temp: {temp:.0f} °C" if temp else "Temp: n/a")
        self.proc_label.setText(
            f"ECC process: {snapshot['ecc_process_rss_mb']:.0f} MiB   "
            f"Processes: {snapshot['process_count']}"
        )
        self.chart.push(snapshot)
        # psutil already walked every process for the snapshot; doing it again
        # for the table doubles the cost, so refresh it on a slower cadence.
        self._proc_tick = getattr(self, "_proc_tick", 0) + 1
        if self._proc_tick % 3 == 0:
            self._refresh_processes()

    def _refresh_processes(self) -> None:
        service = self._service
        if service is None or self._proc_worker is not None:
            return
        worker = Worker(service.processes, sort_by="memory" if self.sort_by.currentIndex() else "cpu")
        self._proc_worker = worker
        worker.signals.result.connect(self.processes.set_processes)
        worker.signals.finished.connect(self._clear_proc_worker)
        worker.start()

    def _clear_proc_worker(self) -> None:
        self._proc_worker = None

    def _kill(self) -> None:
        service = self._service
        pid = self.processes.selected_pid()
        if service is None or pid is None:
            return
        answer = QMessageBox.question(
            self, "End process", f"Terminate PID {pid}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            service.kill(pid)
        except ECCError as exc:
            QMessageBox.warning(self, "End process", str(exc))

    def dispose(self) -> None:
        self._timer.stop()


__all__ = ["GaugeRow", "HistoryChart", "MonitorWidget", "ProcessTable"]
