"""The editor status bar and the external-change diff dialog."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import code_font
from ecc.modules.ide.service import IDEService

_log = get_logger(__name__)


class EditorStatusBar(QWidget):
    """The strip under the editor: language, caret, indent, dirty, problems.

    Everything here is a *label* - the numbers come from the editor and the
    service, and this widget never formats a file or writes a buffer.  It owns
    its own bus subscriptions (file open/save, run finished) so the parent only
    has to hand it the cursor updates.
    """

    def __init__(
        self,
        service: IDEService | None = None,
        events: EventBus | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._subscriptions: list[Any] = []
        self._path = ""
        self._modified = False

        self.language = QLabel("—")
        self.language.setObjectName("statusLanguage")
        self.language.setMinimumWidth(72)

        self.position = QLabel("Ln 1, Col 1")
        self.position.setObjectName("statusPosition")
        self.position.setToolTip("Caret position")

        self.selection = QLabel("")
        self.selection.setObjectName("statusSelection")

        self.indent = QLabel("")
        self.indent.setObjectName("statusIndent")
        self.indent.setToolTip("Indentation used by Tab")

        self.modified = QLabel("Saved")
        self.modified.setObjectName("statusModified")

        self.problems = QLabel("")
        self.problems.setObjectName("statusProblems")
        self.problems.setToolTip("Problems found in this buffer")

        self.run_info = QLabel("")
        self.run_info.setObjectName("statusRun")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(12)
        layout.addWidget(self.language)
        layout.addWidget(self.position)
        layout.addWidget(self.selection)
        layout.addWidget(self.indent)
        layout.addStretch(1)
        layout.addWidget(self.run_info)
        layout.addWidget(self.problems)
        layout.addWidget(self.modified)

        if events is not None:
            self._connect_bus(events)

    # ------------------------------------------------------------------ service
    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    def _connect_bus(self, events: EventBus) -> None:
        self._subscriptions = [
            events.subscribe(Topic.FILE_OPENED, self._on_file_opened),
            events.subscribe(Topic.FILE_SAVED, self._on_file_saved),
            events.subscribe(Topic.CODE_RUN_FINISHED, self._on_run_finished),
        ]

    # ------------------------------------------------------------------ display
    def set_document(self, path: str, language: str = "", dirty: bool = False) -> None:
        """Bind the bar to a document (called on every tab switch)."""
        self._path = str(path or "")
        self.language.setText(language or (Path(self._path).suffix.lstrip(".") or "text"))
        self.selection.setText("")
        self.run_info.setText("")
        self.problems.setText("")
        self.set_modified(dirty)

    def update_cursor(
        self, line: int, column: int, selected: int = 0, *, modified: bool | None = None
    ) -> None:
        """Update the caret and selection fields.

        *selected* is :meth:`CodeEditor.selected_characters`, which counts the
        paragraph separators inside the selection - i.e. the number of *line
        breaks*, so it is 0 for a single line.  A non-zero value is rendered as
        ``selected + 1`` lines, which is what the user actually selected.
        """
        self.position.setText(f"Ln {max(int(line), 1)}, Col {max(int(column), 1)}")
        breaks = max(int(selected), 0)
        self.selection.setText(f"{breaks + 1} lines selected" if breaks else "")
        if modified is not None:
            self.set_modified(modified)

    def set_indent(self, indent_text: str, width: int) -> None:
        """``"Spaces: 4"`` / ``"Tabs: 4"`` - what Tab actually inserts."""
        kind = "Tabs" if "\t" in indent_text else "Spaces"
        self.indent.setText(f"{kind}: {max(int(width), 1)}")

    def set_modified(self, dirty: bool) -> None:
        self._modified = bool(dirty)
        self.modified.setText("Modified" if self._modified else "Saved")
        self.modified.setStyleSheet("color: #e5c07b;" if self._modified else "")

    def set_problems(self, diagnostics: list[Any]) -> None:
        """``2 errors, 1 warning`` - counts by severity, colour coded."""
        counts: dict[str, int] = {}
        for diagnostic in diagnostics or []:
            key = str(getattr(diagnostic, "severity", "error"))
            counts[key] = counts.get(key, 0) + 1
        if not counts:
            self.problems.setText("No problems")
            self.problems.setStyleSheet("color: #7ec97e;")
            self.problems.setToolTip("")
            return
        parts = []
        if counts.get("error"):
            parts.append(f"{counts['error']} error(s)")
        if counts.get("warning"):
            parts.append(f"{counts['warning']} warning(s)")
        if counts.get("info"):
            parts.append(f"{counts['info']} info")
        self.problems.setText(", ".join(parts))
        self.problems.setStyleSheet(
            "color: #f2777a;" if counts.get("error") else "color: #e5c07b;"
        )
        self.problems.setToolTip(
            "\n".join(
                f"line {getattr(d, 'line', '?')}: {getattr(d, 'message', '')}"
                for d in (diagnostics or [])
            )
        )

    def set_run_result(self, summary: str, colour: str = "") -> None:
        self.run_info.setText(summary)
        self.run_info.setStyleSheet(f"color: {colour};" if colour else "")

    # ------------------------------------------------------------------- events
    def _on_file_opened(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if path and path == self._path:
            self.set_document(path, str(event.get("language", "")), False)

    def _on_file_saved(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if not path or path == self._path:
            self.set_modified(False)

    def _on_run_finished(self, event: Any) -> None:
        status = str(event.get("status", "ok"))
        duration = float(event.get("duration_ms", 0.0) or 0.0)
        exit_code = event.get("exit_code")
        colour = "#7ec97e" if status == "ok" else "#f2777a"
        self.set_run_result(f"run: {status} (exit {exit_code}) {duration:.0f} ms", colour)

    def dispose(self) -> None:
        """Unsubscribe *this* widget's handlers only."""
        for subscription in self._subscriptions:
            try:
                subscription.unsubscribe()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                _log.debug("statusbar.unsubscribe_failed error=%s", exc)
        self._subscriptions = []


class _DiffDialog(QDialog):
    """A read-only unified diff between the buffer and the file on disk."""

    def __init__(self, path: str, buffer: str, disk: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Compare - {Path(path).name}")
        self.resize(880, 560)
        diff = difflib.unified_diff(
            disk.splitlines(),
            buffer.splitlines(),
            fromfile=f"on disk: {Path(path).name}",
            tofile="in editor",
            lineterm="",
            n=3,
        )
        body = QPlainTextEdit("\n".join(diff) or "No differences.")
        body.setReadOnly(True)
        body.setFont(code_font(11))
        body.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.addWidget(body, 1)
        layout.addWidget(buttons)
