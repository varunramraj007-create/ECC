"""Bottom panel: terminal, run output, serial monitor, logs and problems.

The bottom panel hosts second instances of module widgets that are useful
while working elsewhere - the sidebar keeps the full module views.  Services
are shared, so both instances always agree.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import code_font, drop_subscriptions

_log = get_logger(__name__)


class LogViewer(QPlainTextEdit):
    """Live ``log.record`` stream with level filtering and search."""

    MAX_BLOCKS = 5000

    def __init__(self, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(code_font(10))
        self.setMaximumBlockCount(self.MAX_BLOCKS)
        self._level = "DEBUG"
        self._subs = [events.subscribe("log.record", self._on_record)]

    def set_level(self, level: str) -> None:
        self._level = level.upper()

    def _on_record(self, event: Any) -> None:
        import logging

        threshold = logging.getLevelName(self._level)
        try:
            if int(event.get("levelno", 0)) < int(threshold):
                return
        except (TypeError, ValueError):
            pass
        line = f"{event.get('level', ''):8s} {event.get('logger', '')}  {event.get('message', '')}"
        self.appendPlainText(line[:2000])

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class ProblemsPanel(QPlainTextEdit):
    """Errors surfaced on the bus (app.error + failed runs)."""

    def __init__(self, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(code_font(10))
        self.setMaximumBlockCount(2000)
        self.setPlaceholderText("No problems. Errors and failed runs appear here.")
        self._subs = [
            events.subscribe(Topic.ERROR_RAISED, self._on_error),
            events.subscribe(Topic.CODE_RUN_FINISHED, self._on_run),
            events.subscribe(Topic.DEVICE_ERROR, self._on_device),
        ]

    def _on_error(self, event: Any) -> None:
        source = event.get("source", "")
        message = event.get("message", "")
        self.appendPlainText(f"[{source}] {message}"[:2000])

    def _on_run(self, event: Any) -> None:
        if event.get("status", "ok") not in ("ok",):
            stderr = (event.get("stderr", "") or "").strip().splitlines()
            first = next((line for line in stderr if line.strip()), event.get("status", "failed"))
            self.appendPlainText(f"[run:{event.get('language', '')}] {first}"[:2000])

    def _on_device(self, event: Any) -> None:
        self.appendPlainText(f"[device] {event.get('message', '')}"[:2000])

    def clear_problems(self) -> None:
        self.clear()

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class BottomPanel(QTabWidget):
    """Tab strip docked under the module stack.

    Tabs are built on first visit.  The Terminal tab is the expensive one
    (~1.8 s: it spawns a real shell session), and the sidebar may also show a
    Terminal view, so building both eagerly doubled that cost for nothing.
    """

    #: title -> zero-argument factory; called on first activation.
    FACTORIES: dict[str, str] = {
        "Terminal": "_terminal",
        "Output": "_output",
        "Serial": "_serial",
        "Problems": "_problems",
        "Logs": "_logs",
    }

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.setTabPosition(QTabWidget.TabPosition.South)
        self.setDocumentMode(True)
        self.setMovable(True)

        self._tabs: dict[str, QWidget] = {}
        self._built: set[str] = set()
        self._build()
        self.currentChanged.connect(self._on_tab_changed)

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        """Add one cheap placeholder per tab; contents build on demand."""
        for title in self.FACTORIES:
            placeholder = QWidget()
            layout = QVBoxLayout(placeholder)
            label = QLabel(f"Loading {title}…")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
            self._tabs[title] = placeholder
            self.addTab(placeholder, title)

    def _on_tab_changed(self, index: int) -> None:
        if index < 0:
            return
        self.ensure_tab(self.tabText(index))

    def ensure_tab(self, title: str) -> QWidget | None:
        """Build a tab's contents on first visit and return the widget."""
        if title in self._built:
            return self._tabs.get(title)
        factory = self.FACTORIES.get(title)
        if factory is None:
            return None
        self._built.add(title)
        widget = getattr(self, factory)()
        if widget is None:
            widget = self._unavailable()
        index = self.indexOf(self._tabs[title])
        icon = self.tabIcon(index)
        # Swap the placeholder for the real widget in place.  ``insertTab``
        # rather than a swap helper so the tab keeps its position, icon and
        # title without the strip flickering.
        self.insertTab(index, widget, icon, title)
        self.removeTab(index + 1)  # drop the placeholder
        self._tabs[title] = widget
        return widget

    @staticmethod
    def _unavailable() -> QWidget:
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        label = QLabel("Unavailable - see Logs for details.")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        return placeholder

    def _problems(self) -> QWidget | None:
        return ProblemsPanel(self.events)

    def _logs(self) -> QWidget | None:
        return LogViewer(self.events)

    def _terminal(self) -> QWidget | None:
        try:
            from ecc.modules.terminal.view import TerminalPanel

            return TerminalPanel(self.container, self.events)
        except Exception as exc:  # noqa: BLE001
            _log.warning("bottom.terminal_failed error=%s", exc)
            return None

    def _output(self) -> QWidget | None:
        try:
            from ecc.modules.execution.view import RunOutputPanel

            return RunOutputPanel(self.container, self.events)
        except Exception as exc:  # noqa: BLE001
            _log.warning("bottom.output_failed error=%s", exc)
            return None

    def _serial(self) -> QWidget | None:
        try:
            from ecc.modules.embedded.view import SerialMonitor

            service = self.container.get("embedded") if self.container else None
            if service is None:
                return None
            return SerialMonitor(service, self.events)
        except Exception as exc:  # noqa: BLE001
            _log.warning("bottom.serial_failed error=%s", exc)
            return None

    # ------------------------------------------------------------------ utils
    def show_tab(self, title: str) -> None:
        """Activate a tab, building its contents first if needed."""
        widget = self._tabs.get(title)
        if widget is None:
            return
        index = self.indexOf(widget)
        if index >= 0 and self.currentIndex() != index:
            self.setCurrentIndex(index)  # triggers _on_tab_changed
        elif title not in self._built:
            self.ensure_tab(title)
            index = self.indexOf(self._tabs[title])
            if index >= 0:
                self.setCurrentIndex(index)
        self.setVisible(True)

    def dispose(self) -> None:
        for widget in self._tabs.values():
            dispose = getattr(widget, "dispose", None)
            if callable(dispose):
                try:
                    dispose()
                except Exception as exc:  # noqa: BLE001 - teardown is best effort
                    _log.debug("bottom.dispose_failed error=%s", exc)


__all__ = ["BottomPanel", "LogViewer", "ProblemsPanel"]
