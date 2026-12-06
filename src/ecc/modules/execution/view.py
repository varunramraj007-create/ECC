"""Widgets for the execution engine: output panel, run toolbar, language picker."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.qt import code_font, icon
from ecc.modules.execution.engine import EXEC_LANGUAGES, Language, RunStatus

STATUS_COLOR = {
    RunStatus.OK: "#7ec97e",
    RunStatus.ERROR: "#f2777a",
    RunStatus.TIMEOUT: "#e5c07b",
    RunStatus.COMPILE_ERROR: "#f2777a",
    RunStatus.TOOL_MISSING: "#e5c07b",
    RunStatus.CANCELLED: "#8b93a5",
    RunStatus.REJECTED: "#e5c07b",
}


class OutputView(QPlainTextEdit):
    """Read-only, syntax-neutral console output."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(code_font(11))
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setMaximumBlockCount(20000)
        self._ansi = _AnsiParser(self)

    def append_lines(self, text: str, *, level: str = "stdout") -> None:
        if not text:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.setTextCursor(cursor)
        if not self.toPlainText().endswith("\n") and self.blockCount():
            self.insertPlainText("\n")
        self.insertPlainText(text if text.endswith("\n") else text + "\n")
        self.ensureCursorVisible()

    def append_ansi(self, text: str) -> None:
        """Render a chunk of ANSI-coloured terminal output."""
        if not text:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.setTextCursor(cursor)
        self._ansi.feed(cursor, text)
        self.ensureCursorVisible()

    def clear_output(self) -> None:
        self.clear()


class _AnsiParser:
    """Minimal SGR parser (16 colours + bold) for terminal-style output."""

    BASIC = [
        "#3b4048", "#f2777a", "#7ec97e", "#e5c07b", "#61afef", "#c678dd", "#56b6c2", "#abb2bf",
        "#5c6370", "#ff7b86", "#98c379", "#ffd68a", "#7fc0ff", "#d7a3ff", "#74d3de", "#ffffff",
    ]

    def __init__(self, view: OutputView) -> None:
        self.view = view
        self.color = "#c8d0dc"
        self.bold = False

    def feed(self, cursor: QTextCursor, text: str) -> None:
        buffer = ""
        i = 0
        while i < len(text):
            char = text[i]
            if char == "\x1b" and text[i : i + 2] == "\x1b[":
                end = text.find("m", i)
                if end == -1:
                    buffer += text[i:]
                    break
                if buffer:
                    self._emit(cursor, buffer)
                    buffer = ""
                self._apply_sgr(text[i + 2 : end])
                i = end + 1
                continue
            buffer += char
            i += 1
        if buffer:
            self._emit(cursor, buffer)

    def _apply_sgr(self, params: str) -> None:
        for raw in params.split(";"):
            code = int(raw or 0)
            if code == 0:
                self.color, self.bold = "#c8d0dc", False
            elif code == 1:
                self.bold = True
            elif code == 22:
                self.bold = False
            elif 30 <= code <= 37:
                self.color = self.BASIC[code - 30]
            elif 90 <= code <= 97:
                self.color = self.BASIC[code - 90 + 8]
            elif code == 39:
                self.color = "#c8d0dc"

    def _emit(self, cursor: QTextCursor, chunk: str) -> None:
        fmt = QTextCharFormat()
        fmt.setForeground(Qt.GlobalColor.white if self.color == "" else _qcolor(self.color))
        if self.bold:
            font = QFont(self.view.font())
            font.setBold(True)
            fmt.setFont(font)
        cursor.insertText(chunk, fmt)


def _qcolor(value: str):
    from PySide6.QtGui import QColor

    return QColor(value)


class RunOutputPanel(QWidget):
    """Tabs for stdout/stderr/problems plus a run toolbar."""

    run_requested = Signal()

    def __init__(self, container: Any, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self._service = container.get("execution") if container else None
        self._last: Any = None

        self.stdout = OutputView()
        self.stderr = OutputView()
        self.problems = QPlainTextEdit()
        self.problems.setReadOnly(True)
        self.problems.setFont(code_font(11))
        self.problems.setPlaceholderText("Syntax errors and lint findings appear here.")

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.stdout, "Output")
        self.tabs.addTab(self.stderr, "Problems")
        self.tabs.addTab(self.problems, "Diagnostics")

        self.language = QComboBox()
        for lang in sorted(EXEC_LANGUAGES | {Language.ARDUINO}, key=lambda item: item.value):
            self.language.addItem(lang.display, lang.value)

        self.timeout = QSpinBox()
        self.timeout.setRange(1, 600)
        self.timeout.setValue(30)
        self.timeout.setSuffix(" s")
        self.timeout.setToolTip("Wall-clock limit before the process is killed")

        self.run_button = QPushButton(icon("media-play"), " Run")
        self.run_button.clicked.connect(self.run_requested.emit)
        self.clear_button = QPushButton(icon("edit-clear"), " Clear")
        self.clear_button.clicked.connect(self.clear)

        self.status = QLabel("idle")
        self.status.setObjectName("runStatus")

        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        bar.setSpacing(6)
        bar.addWidget(QLabel("Language:"))
        bar.addWidget(self.language)
        bar.addWidget(QLabel("Timeout:"))
        bar.addWidget(self.timeout)
        bar.addWidget(self.run_button)
        bar.addWidget(self.clear_button)
        bar.addStretch(1)
        bar.addWidget(self.status)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.tabs, 1)

        events.subscribe(Topic.CODE_RUN_STARTED, self._on_started)
        events.subscribe(Topic.CODE_RUN_FINISHED, self._on_finished)

    # ------------------------------------------------------------- reactions
    def _on_started(self, event: Any) -> None:
        self.status.setText(f"running {event.get('language', '')}…")
        self.status.setStyleSheet("color: #e5c07b;")

    def _on_finished(self, event: Any) -> None:
        status = event.get("status", "ok")
        summary = _summary_from_event(event)
        color = STATUS_COLOR.get(RunStatus(status), "#c8d0dc")
        self.status.setText(summary)
        self.status.setStyleSheet(f"color: {color};")
        self.stdout.append_ansi(event.get("stdout", ""))
        if event.get("stderr"):
            self.stderr.append_ansi(event["stderr"])
        self._last = event

    def show_result(self, result: Any) -> None:
        """Display a synchronous :class:`ExecutionResult`."""
        self.stdout.append_ansi(result.stdout)
        if result.stderr:
            self.stderr.append_ansi(result.stderr)
        color = STATUS_COLOR.get(result.status, "#c8d0dc")
        self.status.setText(result.summary())
        self.status.setStyleSheet(f"color: {color};")
        if result.stderr:
            self.tabs.setCurrentWidget(self.stderr)
        else:
            self.tabs.setCurrentWidget(self.stdout)

    def clear(self) -> None:
        self.stdout.clear_output()
        self.stderr.clear_output()
        self.problems.clear()
        self.status.setText("idle")
        self.status.setStyleSheet("")

    @property
    def last_result(self) -> Any:
        return self._last


def _summary_from_event(event: Any) -> str:
    status = event.get("status", "ok")
    duration = event.get("duration_ms", 0.0)
    exit_code = event.get("exit_code")
    if status == "ok":
        return f"exited {exit_code} in {duration:.0f} ms"
    if status == "timeout":
        return f"timed out after {duration / 1000:.1f}s"
    if status == "tool_missing":
        return f"no toolchain for {event.get('language', '?')}"
    return f"failed ({exit_code}) in {duration:.0f} ms"


class LanguageBadge(QLabel):
    """Small label showing the detected language of the active file."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("languageBadge")
        self.setText("—")

    def set_language(self, language: str) -> None:
        self.setText(language or "—")