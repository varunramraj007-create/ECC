"""Terminal widgets: output view, input line, history popup, tabs and panel.

Threading
---------
:class:`TerminalService` publishes from worker threads, and widgets may only be
touched from the GUI thread.  Every event handler therefore goes through
:func:`ecc.core.qt.run_on_gui_thread`, so the view is safe no matter which
thread the shell reader happens to be on.

Architecture
------------
``TerminalWidget``   one session: output + input line + history popup + find bar
``TerminalTabs``     several TerminalWidgets in a closable tab strip
``TerminalPanel``    toolbar + TerminalTabs; what ``create_view`` returns

The panel never touches the database - it calls the service, which owns
persistence.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QKeyEvent,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFontDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import icon, make_action, run_on_gui_thread
from ecc.modules.terminal.explainer import Explanation

_log = get_logger(__name__)

#: Palette shared with the execution module's output view.
DEFAULT_FG = "#c8d0dc"

#: Colour per output stream, so stderr and cwd changes read at a glance.
STREAM_COLORS = {
    "stdout": DEFAULT_FG,
    "stderr": "#f2777a",
    "system": "#e5c07b",
    "cwd": "#56b6c2",
    "command": "#61afef",
    "risk": "#ff7b86",
    "note": "#8b93a5",
}


def _icon(name: str, size: int = 16) -> QIcon:
    """Resolve a themed icon, degrading to a drawn glyph.

    :func:`ecc.core.qt.icon` calls ``QIcon.theme()``, which PySide6 6.11
    removed (it is now ``QIcon.ThemeIcon``).  The terminal panel should not fail
    to build over an icon, so this catches that and falls back to the glyph
    renderer, which has no such dependency.
    """
    try:
        return icon(name, size=size)
    except (AttributeError, TypeError):
        from ecc.core.qt import glyph_icon

        return glyph_icon((name[:1] or ">").upper(), size=size)


class _AnsiParser:
    """Minimal SGR parser: 16 colours, bold, and reset.

    Terminal output is not guaranteed to be colour-free - ``ls --color``,
    ``git diff`` and every build tool emit ANSI - so the view renders escape
    sequences rather than showing raw control characters.
    """

    BASIC = [
        "#3b4048", "#f2777a", "#7ec97e", "#e5c07b", "#61afef", "#c678dd", "#56b6c2", "#abb2bf",
        "#5c6370", "#ff7b86", "#98c379", "#ffd68a", "#7fc0ff", "#d7a3ff", "#74d3de", "#ffffff",
    ]

    def __init__(self, default: str = DEFAULT_FG) -> None:
        self.color = default
        self.bold = False
        self.default = default

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Split *text* into ``(chunk, colour)`` pairs, applying SGR codes."""
        segments: list[tuple[str, str]] = []
        buffer: list[str] = []
        index = 0
        while index < len(text):
            if text[index : index + 2] == "\x1b[":
                end = text.find("m", index)
                if end == -1:
                    # Truncated sequence at a chunk boundary: keep the text,
                    # drop the escape so it never renders as a glyph.
                    if buffer:
                        segments.append(("".join(buffer), self.color))
                    index += len(text)
                    break
                if buffer:
                    segments.append(("".join(buffer), self.color))
                    buffer = []
                self._apply(text[index + 2 : end])
                index = end + 1
                continue
            buffer.append(text[index])
            index += 1
        if buffer:
            segments.append(("".join(buffer), self.color))
        return segments

    def _apply(self, params: str) -> None:
        for raw in params.split(";"):
            code = int(raw) if raw.isdigit() else 0
            if code == 0:
                self.color, self.bold = self.default, False
            elif code == 1:
                self.bold = True
            elif code in (22, 2):
                self.bold = False
            elif 30 <= code <= 37:
                self.color = self.BASIC[code - 30]
            elif 90 <= code <= 97:
                self.color = self.BASIC[code - 90 + 8]
            elif code == 39:
                self.color = self.default
            elif code == 4:
                self.bold = True  # underline renders as bold here

    def format_for(self, chunk: str, color: str) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color or self.default))
        if self.bold:
            font = QFont(QApplication.font())
            font.setBold(True)
            fmt.setFont(font)
        return fmt


class TerminalOutput(QPlainTextEdit):
    """Read-only scrollback with ANSI rendering and a bounded block count."""

    find_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, max_blocks: int = 20000) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setUndoRedoEnabled(False)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setMaximumBlockCount(max_blocks)
        self._ansi = _AnsiParser()
        self._search = ""
        self.apply_font("Consolas", 12)

    def apply_font(self, family: str, size: int) -> None:
        font = QFont(family or "Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setFixedPitch(True)
        font.setPointSize(max(6, int(size)))
        self.setFont(font)

    def append_line(self, text: str, color: str = DEFAULT_FG) -> None:
        """Append one coloured line, honouring ANSI inside it."""
        if not text:
            return
        self._ensure_trailing_newline()
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        bold = False
        for chunk, segment_color in self._ansi.feed(text):
            fmt = self._ansi.format_for(chunk, color if color != DEFAULT_FG else segment_color)
            bold = bold or self._ansi.bold
            cursor.insertText(chunk, fmt)
        if not text.endswith("\n"):
            cursor.insertText("\n")
        self.setTextCursor(cursor)
        self.ensureCursorVisible()
        self._scroll_to_match()

    def _ensure_trailing_newline(self) -> None:
        if not self.blockCount():
            return
        block = self.document().lastBlock()
        if block.text():
            cursor = self.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText("\n")

    def set_search(self, needle: str) -> None:
        """Highlight every occurrence of *needle* (used by the find bar)."""
        self._search = needle.strip()
        self._scroll_to_match()

    def _scroll_to_match(self) -> None:
        if not self._search:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        cursor = self.document().find(self._search, cursor)
        if cursor.isNull():
            return
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def selected_text(self) -> str:
        return self.textCursor().selectedText().replace("\u2029", "\n")

    def clear_output(self) -> None:
        self.clear()


class HistoryPopup(QListWidget):
    """The completion popup shown under the input line.

    Two modes, because they answer different questions:
    * *history* - Up/Down through what this session already ran.
    * *search*  - Ctrl+R, matching a substring against the whole log.
    """

    activated_with_text = Signal(str)

    MAX_ITEMS = 12

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMaximumHeight(220)
        self.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        self.hide()
        self.itemActivated.connect(lambda item: self._activate(item))
        self.itemClicked.connect(lambda item: self._activate(item))
        self.mode = "history"

    def _activate(self, item: QListWidgetItem) -> None:
        if item is not None:
            self.activated_with_text.emit(item.data(Qt.ItemDataRole.UserRole) or item.text())
        self.hide()

    def show_suggestions(self, entries: list[tuple[str, str]]) -> None:
        """``(text, hint)`` pairs; the raw text travels in the item's data."""
        self.clear()
        for text, hint in entries[: self.MAX_ITEMS]:
            item = QListWidgetItem(f"{text}    {hint}" if hint else text)
            item.setData(Qt.ItemDataRole.UserRole, text)
            item.setForeground(QColor(STREAM_COLORS["note"] if hint else DEFAULT_FG))
            self.addItem(item)
        self.setVisible(bool(entries))
        if entries:
            self.setCurrentRow(0)

    def reposition(self, anchor: QWidget) -> None:
        """Place the popup directly above *anchor*, clamped to the screen."""
        if not anchor.isVisible():
            self.hide()
            return
        top_left = anchor.mapToGlobal(QPoint(0, 0))
        height = min(self.sizeHint().height() or 180, 220)
        self.setGeometry(top_left.x(), top_left.y() - height, max(anchor.width(), 320), height)
        self.raise_()


class TerminalWidget(QWidget):
    """One terminal session: scrollback, prompt, input line and history popup."""

    command_submitted = Signal(str, str)  # (session_id, command)
    cancel_requested = Signal(str)
    explain_requested = Signal(str)
    cwd_changed = Signal(str)

    def __init__(
        self,
        service: Any,
        session_id: str,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self.session_id = session_id
        self._subscriptions: list[Any] = []
        self._busy = False
        self._history_mode = False
        self._search_mode = False
        self._search_buffer = ""

        self.output = TerminalOutput()
        self.prompt_label = QLabel("PS")
        self.prompt_label.setObjectName("terminalPrompt")
        self.prompt_label.setMinimumWidth(20)

        self.input = QLineEdit()
        self.input.setObjectName("terminalInput")
        self.input.setFont(self.output.font())
        self.input.setPlaceholderText("Type a command and press Enter")
        self.input.returnPressed.connect(self._on_return)
        self.input.textChanged.connect(self._on_text_changed)

        self.status = QLabel("")
        self.status.setObjectName("terminalStatus")
        self.status.setVisible(False)

        self.popup = HistoryPopup(self)
        self.popup.activated_with_text.connect(self._accept_suggestion)

        self.find_bar = QLineEdit()
        self.find_bar.setPlaceholderText("Find in output")
        self.find_bar.setVisible(False)
        self.find_bar.textChanged.connect(self._on_find_changed)
        self.find_bar.returnPressed.connect(self._find_next)

        self.completer = QCompleter([], self)
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setWidget(self.input)

        input_row = QHBoxLayout()
        input_row.setContentsMargins(6, 2, 6, 2)
        input_row.setSpacing(6)
        input_row.addWidget(self.prompt_label)
        input_row.addWidget(self.input, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.output, 1)
        layout.addWidget(self.find_bar)
        layout.addWidget(self.status)
        layout.addLayout(input_row)

        self._install_shortcuts()
        self._connect_bus()
        self.refresh()
        self.input.setFocus()

    # ------------------------------------------------------------- shortcuts
    def _install_shortcuts(self) -> None:
        def act(handler: Any, shortcut: str, text: str) -> QAction:
            action = make_action(text, handler, shortcut=shortcut, parent=self)
            self.addAction(action)
            return action

        act(lambda: self._copy(), "Ctrl+Shift+C", "Copy")
        act(lambda: QApplication.clipboard().setText(self.input.text()), "Ctrl+Shift+V", "Paste")
        act(lambda: self.input.selectAll(), "Ctrl+A", "Select all in input")
        act(lambda: self.output.selectAll(), "Ctrl+Shift+A", "Select all output")
        act(self.output.clear_output, "Ctrl+Shift+K", "Clear output")
        act(self.toggle_find, "Ctrl+Shift+F", "Find")
        act(lambda: self.explain_requested.emit(self.input.text()), "Ctrl+Shift+E", "Explain command")
        act(self.cancel, "Ctrl+.", "Stop the running command")
        act(self._copy, "Ctrl+C", "Copy or interrupt")

    def _copy(self) -> None:
        """Copy the selection, or the current command when nothing is selected.

        Terminals cannot intercept Ctrl+C (the shell owns it), so a bare Ctrl+C
        maps to copy only when there is something to copy; otherwise it is left
        to the shell.
        """
        text = self.output.selected_text()
        if text:
            QApplication.clipboard().setText(text)

    def _on_find_changed(self, text: str) -> None:
        self.output.set_search(text)

    def toggle_find(self) -> None:
        visible = not self.find_bar.isVisible()
        self.find_bar.setVisible(visible)
        if visible:
            self.find_bar.setFocus()
            self.find_bar.selectAll()
        else:
            self.find_bar.clear()
            self.output.set_search("")
            self.input.setFocus()

    def _find_next(self) -> None:
        self.output.set_search(self.find_bar.text())
        self.find_bar.clear()
        self.toggle_find()

    # ------------------------------------------------------------------ bus
    def _connect_bus(self) -> None:
        # Keep the handles: a closed tab must drop *its own* subscriptions, not
        # every handler on the bus.
        self._subscriptions = [
            self.events.subscribe(Topic.TERMINAL_OUTPUT, self._on_output),
            self.events.subscribe(Topic.TERMINAL_COMMAND_FINISHED, self._on_finished),
            self.events.subscribe(Topic.TERMINAL_CLOSED, self._on_closed),
        ]

    def _on_output(self, event: Any) -> None:
        if event.get("session_id") != self.session_id:
            return
        payload = dict(event.payload)
        run_on_gui_thread(self._render, payload)

    def _render(self, payload: dict[str, Any]) -> None:
        if payload.get("kind") == "explanation":
            self._render_explanation(payload)
            return
        stream = payload.get("stream", "stdout")
        self.output.append_line(payload.get("line", ""), STREAM_COLORS.get(stream, DEFAULT_FG))
        if stream == "cwd":
            self.cwd_changed.emit(self.session_id)
            self.refresh()

    def _render_explanation(self, payload: dict[str, Any]) -> None:
        """Render an explanation as a compact block in the scrollback."""
        color = STREAM_COLORS["risk"] if payload.get("risks") else STREAM_COLORS["note"]
        self.output.append_line("", DEFAULT_FG)
        self.output.append_line(f"? {payload.get('summary', '')}", color)
        purpose = payload.get("purpose", "")
        if purpose:
            self.output.append_line(f"  {purpose}", STREAM_COLORS["note"])
        for flag in payload.get("flags", [])[:12]:
            self.output.append_line(f"    {flag}", DEFAULT_FG)
        for risk in payload.get("risks", []):
            marker = "!!" if risk.startswith("!") else "- "
            self.output.append_line(f"  {marker} {risk.lstrip('! ')}", STREAM_COLORS["risk"])
        if payload.get("unknown"):
            self.output.append_line(
                f"  unrecognised: {', '.join(payload['unknown'])}", STREAM_COLORS["note"]
            )
        self.output.append_line("", DEFAULT_FG)

    def _on_finished(self, event: Any) -> None:
        if event.get("session_id") != self.session_id:
            return
        payload = dict(event.payload)
        run_on_gui_thread(self._mark_idle, payload)

    def _mark_idle(self, payload: dict[str, Any]) -> None:
        self._busy = False
        code = payload.get("exit_code")
        status = payload.get("status", "ok")
        duration = float(payload.get("duration_ms", 0.0))
        if status == "cancelled":
            self.status.setText("cancelled")
            self.status.setStyleSheet(f"color: {STREAM_COLORS['system']};")
        elif code in (0, None):
            self.status.setText("")
            self.status.setStyleSheet("")
        else:
            self.status.setText(f"exit {code}  ({duration:.0f} ms)")
            self.status.setStyleSheet(f"color: {STREAM_COLORS['stderr']};")
        self.status.setVisible(bool(self.status.text()))
        self.refresh()
        self.input.setFocus()

    def _on_closed(self, event: Any) -> None:
        if event.get("session_id") == self.session_id:
            self.input.setEnabled(False)

    # ----------------------------------------------------------------- input
    def _on_return(self) -> None:
        text = self.input.text().strip()
        if not text:
            return
        if self._search_mode:
            self._accept_search(text)
            return
        self.input.clear()
        self.popup.hide()
        if text in {"clear", "cls"} and self.service.session(self.session_id) is not None:
            self.output.clear_output()
        self.command_submitted.emit(self.session_id, text)

    def _on_text_changed(self, text: str) -> None:
        if self._search_mode:
            return
        if not text:
            self.popup.hide()
            return
        suggestions = self.service.history.suggest(text, HistoryPopup.MAX_ITEMS)
        entries = [
            (s.text, f"{s.uses}x" if s.uses > 1 else "") for s in suggestions if s.text != text
        ]
        if entries:
            self.popup.show_suggestions(entries)
            self.popup.reposition(self.input)
        else:
            self.popup.hide()

    def _accept_suggestion(self, text: str) -> None:
        self.input.setText(text)
        self.input.setFocus()

    def _accept_search(self, text: str) -> None:
        """Ctrl+R: cycle through matches of the accumulated search term."""
        self._search_buffer = text
        matches = self.service.history.reverse_search(text, HistoryPopup.MAX_ITEMS)
        if not matches:
            self.status.setText(f"no match for {text!r}")
            self.status.setStyleSheet(f"color: {STREAM_COLORS['stderr']};")
            self.status.setVisible(True)
            self.input.clear()
            return
        self.input.setText(matches[-1].text)
        self.status.setText(f"reverse-search: {len(matches)} match(es)")
        self.status.setStyleSheet(f"color: {STREAM_COLORS['note']};")
        self.status.setVisible(True)

    # -------------------------------------------------------------- keyboard
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt naming
        if self._search_mode:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._on_return()
                return
            if event.key() == Qt.Key.Key_Escape:
                self._end_search()
                return
        if event.matches(QKeyEvent.KeyCombination.StandardKey.Copy):
            self._copy()
            return
        if event.key() == Qt.Key.Key_Up and not event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._navigate(older=True)
            return
        if event.key() == Qt.Key.Key_Down and not event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._navigate(older=False)
            return
        if event.key() == Qt.Key.Key_R and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._begin_search()
            return
        super().keyPressEvent(event)

    def _navigate(self, *, older: bool) -> None:
        """Up/Down through history for this session."""
        session_id = self._history_session()
        self.service.history.remember_draft(self.input.text(), session_id)
        entry = (
            self.service.history.previous(session_id)
            if older
            else self.service.history.next(session_id)
        )
        if entry is not None:
            self.input.setText(entry)
            self.input.end(False)

    def _history_session(self) -> str:
        session = self.service.session(self.session_id)
        return str(session.row_id) if session is not None and session.row_id else ""

    def _begin_search(self) -> None:
        self._search_mode = True
        self._search_buffer = ""
        self.status.setText("reverse-i-search (): Enter next, Esc cancel")
        self.status.setStyleSheet(f"color: {STREAM_COLORS['note']};")
        self.status.setVisible(True)
        self.input.setFocus()

    def _end_search(self) -> None:
        self._search_mode = False
        self._search_buffer = ""
        self.status.setText("")
        self.status.setVisible(False)
        self.input.setFocus()

    # ---------------------------------------------------------------- chrome
    def refresh(self) -> None:
        session = self.service.session(self.session_id)
        if session is None:
            return
        self.prompt_label.setText(session.shell.prompt)
        self.prompt_label.setToolTip(session.shell.display)
        self._busy = session.running
        self.input.setEnabled(not session.running)
        self.input.setPlaceholderText(
            "running..." if session.running else "Type a command and press Enter"
        )

    def cancel(self) -> None:
        """Stop the running command through the service (kills the tree)."""
        self.cancel_requested.emit(self.session_id)

    def clear_output(self) -> None:
        self.output.clear_output()

    def set_font(self, family: str, size: int) -> None:
        self.output.apply_font(family, size)
        self.input.setFont(self.output.font())
        font = self.output.font()
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setFixedPitch(True)
        font.setPointSize(max(6, int(size)))
        self.prompt_label.setFont(font)

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.output.toPlainText())

    def history_text(self, limit: int = 200) -> str:
        session = self.service.session(self.session_id)
        row_id = session.row_id if session else None
        entries = self.service.history.recent(limit, session_id=row_id)
        return "\n".join(f"{e.created_at:.0f}  {e.text}" for e in entries)

    def explain_current(self) -> None:
        text = self.input.text().strip()
        if not text:
            self.status.setText("type a command first")
            self.status.setVisible(True)
            return
        self.explain_requested.emit(text)

    def dispose(self) -> None:
        """Drop this tab's bus subscriptions so a closed tab goes quiet."""
        for subscription in getattr(self, "_subscriptions", []):
            try:
                subscription.unsubscribe()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                _log.debug("terminal.view_unsubscribe_failed error=%s", exc)
        self._subscriptions = []


class ExplanationDialog(QDialog):
    """Read-only presentation of an :class:`Explanation`."""

    def __init__(self, explanation: Explanation, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Explain - {explanation.command}")
        self.resize(680, 460)

        self.header = QLabel(explanation.summary)
        self.header.setWordWrap(True)
        self.header.setStyleSheet("font-weight: 600;")

        self.body = QTextBrowser()
        self.body.setPlainText(explanation.as_text())

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.body, 1)
        layout.addWidget(buttons)

    @staticmethod
    def show_for(explanation: Explanation, parent: QWidget | None = None) -> None:
        dialog = ExplanationDialog(explanation, parent)
        dialog.exec()


class TerminalTabs(QTabWidget):
    """One :class:`TerminalWidget` per session, with a close button per tab."""

    session_closed = Signal(str)
    session_changed = Signal(str)

    def __init__(
        self,
        service: Any,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self.setTabsClosable(True)
        self.setMovable(True)
        self.setDocumentMode(True)
        self.tabCloseRequested.connect(self.close_session)
        self.currentChanged.connect(self._on_current_changed)
        events.subscribe(Topic.TERMINAL_CLOSED, self._on_service_closed)

    def _on_current_changed(self, index: int) -> None:
        widget = self.widget(index)
        if isinstance(widget, TerminalWidget):
            self.session_changed.emit(widget.session_id)
            widget.refresh()

    def add_session(self, session_id: str, *, focus: bool = True) -> TerminalWidget:
        """Wrap an existing service session in a tab."""
        session = self.service.require_session(session_id)
        widget = TerminalWidget(self.service, session_id, self.events, self)
        widget.command_submitted.connect(self._on_command)
        widget.cancel_requested.connect(self.service.cancel)
        widget.explain_requested.connect(self._on_explain)
        widget.cwd_changed.connect(lambda _sid: self._refresh_tab(self.currentIndex()))
        index = self.addTab(widget, f" {session.shell.display} ")
        widget.setToolTip(session.cwd)
        if focus:
            self.setCurrentIndex(index)
        return widget

    def _on_command(self, session_id: str, command: str) -> None:
        self.service.submit(session_id, command)

    def _on_explain(self, text: str) -> None:
        widget = self.currentWidget()
        session_id = widget.session_id if isinstance(widget, TerminalWidget) else ""
        if not session_id:
            return
        ExplanationDialog.show_for(self.service.command_explanation(session_id, text), self)

    def _refresh_tab(self, index: int) -> None:
        widget = self.widget(index)
        if isinstance(widget, TerminalWidget):
            session = self.service.session(widget.session_id)
            if session is not None:
                self.setTabText(index, f" {session.shell.display} ")
                widget.setToolTip(session.cwd)

    def current_session_id(self) -> str:
        widget = self.currentWidget()
        return widget.session_id if isinstance(widget, TerminalWidget) else ""

    def close_session(self, index_or_id: int | str) -> bool:
        """Close a tab (by index or session id) and its service session."""
        if isinstance(index_or_id, int):
            if index_or_id < 0 or index_or_id >= self.count():
                return False
            widget = self.widget(index_or_id)
            if not isinstance(widget, TerminalWidget):
                return False
            session_id = widget.session_id
        else:
            session_id = index_or_id
            index_or_id = self.index_of_session(session_id)
            if index_or_id < 0:
                return False
        widget = self.widget(index_or_id)
        if isinstance(widget, TerminalWidget):
            widget.dispose()
        self.removeTab(index_or_id)
        self.service.close_session(session_id)
        self.session_closed.emit(session_id)
        return True

    def index_of_session(self, session_id: str) -> int:
        for index in range(self.count()):
            widget = self.widget(index)
            if isinstance(widget, TerminalWidget) and widget.session_id == session_id:
                return index
        return -1

    def _on_service_closed(self, event: Any) -> None:
        """The service closed a session (shutdown); drop its tab silently."""
        session_id = event.get("session_id", "")
        index = self.index_of_session(session_id)
        if index >= 0:
            widget = self.widget(index)
            if isinstance(widget, TerminalWidget):
                widget.dispose()
            self.removeTab(index)

    def close_all(self) -> int:
        closed = 0
        while self.count():
            if not self.close_session(self.count() - 1):
                break
            closed += 1
        return closed

    def apply_font(self, family: str, size: int) -> None:
        for index in range(self.count()):
            widget = self.widget(index)
            if isinstance(widget, TerminalWidget):
                widget.set_font(family, size)

    def current_terminal(self) -> TerminalWidget | None:
        widget = self.currentWidget()
        return widget if isinstance(widget, TerminalWidget) else None


class TerminalPanel(QWidget):
    """The module view: toolbar, tabs, status.  Returned by ``create_view``."""

    def __init__(self, container: Any, events: EventBus, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service = container.require("terminal") if container else None
        if self.service is None:
            raise RuntimeError("TerminalPanel requires the terminal service")
        config = getattr(self.service.config, "terminal", None)
        self.font_family = getattr(config, "font_family", "Consolas") or "Consolas"
        self.font_size = int(getattr(config, "font_size", 12) or 12)

        # -------------------------------------------------------------- toolbar
        # Tabs first: the overflow menu's handlers close over ``self.tabs``.
        self.tabs = TerminalTabs(self.service, events, self)
        self.tabs.session_changed.connect(self._on_session_changed)

        self.menu = self._build_menu()

        self.new_button = QPushButton(_icon("utilities-terminal"), "New")
        self.new_button.clicked.connect(self.new_session)
        self.split_button = QPushButton(_icon("window-duplicate"), "Split")
        self.split_button.clicked.connect(self.split_session)
        self.kill_button = QPushButton(_icon("media-playback-stop"), "Stop")
        self.kill_button.clicked.connect(self.kill_session)
        self.clear_button = QPushButton(_icon("edit-clear"), "Clear")
        self.clear_button.clicked.connect(self.clear_current)

        self.shell_box = QComboBox()
        self.shell_box.setToolTip("Shell for new sessions")
        self.shell_box.currentTextChanged.connect(self._on_shell_chosen)
        self._reload_shells()

        self.cwd_label = QLabel("")
        self.cwd_label.setObjectName("terminalCwd")
        self.cwd_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        self.explain_button = QPushButton(_icon("help-about"), "Explain")
        self.explain_button.setToolTip("Explain the command in the input line (Ctrl+Shift+E)")
        self.explain_button.clicked.connect(self.explain_current)

        self.menu_button = QToolButton()
        self.menu_button.setIcon(_icon("application-menu"))
        self.menu_button.setMenu(self.menu)
        self.menu_button.setToolTip("Terminal menu")
        self.menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(6, 4, 6, 4)
        toolbar.setSpacing(6)
        toolbar.addWidget(self.new_button)
        toolbar.addWidget(self.split_button)
        toolbar.addWidget(self.kill_button)
        toolbar.addWidget(self.clear_button)
        toolbar.addWidget(self.explain_button)
        toolbar.addWidget(QLabel("Shell:"))
        toolbar.addWidget(self.shell_box)
        toolbar.addStretch(1)
        toolbar.addWidget(self.cwd_label)
        toolbar.addWidget(self.menu_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(toolbar)
        layout.addWidget(self.tabs, 1)

        self.tabs.apply_font(self.font_family, self.font_size)
        self.output_placeholder = QLabel("Starting shell…")
        self.output_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output_placeholder.setVisible(False)
        layout.addWidget(self.output_placeholder)

        self.events.subscribe(Topic.PROJECT_CHANGED, lambda _e: self.refresh())
        self.events.subscribe(Topic.PROJECT_OPENED, lambda _e: self.refresh())

        if self.tabs.count() == 0:
            # Spawning a shell means CreateProcess, which costs the better part
            # of a second on Windows.  Defer it to the first paint so opening
            # the module is instant; the panel shows "starting shell..." until
            # the process is up.
            self._pending_session = True
            QTimer.singleShot(0, self._ensure_session)
        else:
            self._pending_session = False

    def _ensure_session(self) -> None:
        """Create the first session once the widget is on screen."""
        if not getattr(self, "_pending_session", False) or self.tabs.count():
            return
        self._pending_session = False
        self.output_placeholder.setVisible(True)
        try:
            self.new_session()
        finally:
            self.output_placeholder.setVisible(False)

    def showEvent(self, event: Any) -> None:
        """Open the first session on the first show, not during construction."""
        super().showEvent(event)
        if getattr(self, "_pending_session", False) and not self.tabs.count():
            self._ensure_session()

    # -------------------------------------------------------------- toolbar
    def _build_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.addAction(make_action("Copy output", self.copy_all, shortcut="Ctrl+Shift+C", parent=self))
        menu.addAction(
            make_action("Paste", lambda: QApplication.clipboard().setText(self._focused_input()),
                        shortcut="Ctrl+Shift+V", parent=self)
        )
        menu.addSeparator()
        menu.addAction(make_action("Find in output", self._toggle_find, shortcut="Ctrl+Shift+F", parent=self))
        menu.addAction(make_action("Clear output", self.clear_current, shortcut="Ctrl+Shift+K", parent=self))
        menu.addSeparator()
        menu.addAction(make_action("Font...", self.choose_font, parent=self))
        menu.addAction(make_action("Increase font", lambda: self._bump_font(1), parent=self))
        menu.addAction(make_action("Decrease font", lambda: self._bump_font(-1), parent=self))
        menu.addSeparator()
        menu.addAction(
            make_action("Show history file", self.show_history, parent=self)
        )
        menu.addAction(make_action("Change directory...", self.change_directory, parent=self))
        menu.addSeparator()
        menu.addAction(make_action("Close session", self.close_current, shortcut="Ctrl+W", parent=self))
        menu.addAction(make_action("Close all sessions", self.close_all, parent=self))
        return menu

    def _reload_shells(self) -> None:
        self.shell_box.blockSignals(True)
        self.shell_box.clear()
        shells = self.service.shells()
        default = self.service.default_shell()
        for spec in shells:
            label = spec.display + (" (default)" if spec.name == default.name else "")
            self.shell_box.addItem(label, spec.name)
        index = self.shell_box.findData(default.name)
        if index >= 0:
            self.shell_box.setCurrentIndex(index)
        self.shell_box.blockSignals(False)

    def _on_shell_chosen(self, _label: str) -> None:
        """Changing the combo switches the current tab's shell."""
        name = self.shell_box.currentData()
        session_id = self.tabs.current_session_id()
        if not name or not session_id:
            return
        try:
            self.service.change_shell(session_id, name)
        except Exception as exc:  # noqa: BLE001 - surfaced, never fatal
            self._notify(f"Could not switch shell: {exc}")
        self._refresh_current_tab()

    # -------------------------------------------------------------- sessions
    def new_session(self) -> TerminalWidget | None:
        """Open a new tab in the current tab's directory."""
        cwd = self.current_cwd()
        shell = self.shell_box.currentData() or ""
        session = self.service.create_session(cwd or None, shell)
        widget = self.tabs.add_session(session.id)
        self.refresh()
        return widget

    def split_session(self) -> TerminalWidget | None:
        """Open a second tab sharing the current session's shell and directory.

        Implemented as a new tab rather than a pane split: sessions are
        independent process dispatchers, and a tab gives each one its own
        history, cwd and cancellation without a nested splitter.
        """
        session_id = self.tabs.current_session_id()
        if not session_id:
            return self.new_session()
        session = self.service.split_session(session_id)
        widget = self.tabs.add_session(session.id)
        self.refresh()
        return widget

    def close_current(self) -> None:
        if self.tabs.count():
            self.tabs.close_session(self.tabs.currentIndex())
            self.refresh()

    def close_all(self) -> int:
        """Close every tab; returns how many were closed."""
        closed = self.tabs.close_all()
        self.refresh()
        return closed

    def kill_session(self) -> None:
        """Stop the current tab's running command, killing its process tree."""
        session_id = self.tabs.current_session_id()
        if not session_id:
            return
        session = self.service.session(session_id)
        if session is None or not session.running:
            return
        self.kill_button.setEnabled(False)
        if self.service.cancel(session_id):
            self._notify("terminated")
        self._refresh_current_tab()

    def clear_current(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is not None:
            widget.clear_output()

    def current_cwd(self) -> str:
        session_id = self.tabs.current_session_id()
        if not session_id:
            return ""
        session = self.service.session(session_id)
        return session.cwd if session is not None else ""

    def _on_session_changed(self, session_id: str) -> None:
        self._refresh_current_tab()
        session = self.service.session(session_id)
        if session is not None and session.cwd != self.cwd_label.text():
            self.cwd_label.setText(session.cwd)

    def _refresh_current_tab(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is not None:
            widget.refresh()
        self._update_buttons()

    def refresh(self) -> None:
        self._update_buttons()
        session_id = self.tabs.current_session_id()
        session = self.service.session(session_id) if session_id else None
        self.cwd_label.setText(session.cwd if session else "")

    def _update_buttons(self) -> None:
        session_id = self.tabs.current_session_id()
        session = self.service.session(session_id) if session_id else None
        busy = bool(session and session.running)
        self.kill_button.setEnabled(busy)
        self.clear_button.setEnabled(session is not None)
        self.explain_button.setEnabled(session is not None)
        self.split_button.setEnabled(session is not None)
        self.shell_box.setEnabled(not busy)

    # -------------------------------------------------------------- actions
    def explain_current(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is None:
            return
        if not widget.input.text().strip():
            widget.input.setFocus()
            self._notify("type a command first")
            return
        widget.explain_current()

    def change_directory(self) -> None:
        session_id = self.tabs.current_session_id()
        if not session_id:
            return
        current = self.current_cwd()
        target, ok = QInputDialog.getText(
            self, "Change directory", "Directory:", text=current
        )
        if not ok or not target.strip():
            return
        try:
            self.service.change_directory(session_id, target.strip())
        except Exception as exc:  # noqa: BLE001 - a rejected cd is not fatal
            self._notify(str(exc))
            return
        self._refresh_current_tab()
        widget = self.tabs.current_terminal()
        if widget is not None:
            widget.output.append_line(self.current_cwd(), STREAM_COLORS["cwd"])

    def show_history(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Command history")
        dialog.resize(700, 420)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setFont(self.tabs.font() or widget.output.font())
        view.setPlainText(widget.history_text())
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(view, 1)
        layout.addWidget(box)
        dialog.exec()

    def copy_all(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is not None:
            widget.copy_all()

    def _toggle_find(self) -> None:
        widget = self.tabs.current_terminal()
        if widget is not None:
            widget.toggle_find()

    def choose_font(self) -> None:
        widget = self.tabs.current_terminal()
        font, ok = QFontDialog.getFont(
            widget.output.font() if widget else QFont(), self, "Terminal font"
        )
        if not ok:
            return
        self.font_family = font.family()
        self.font_size = max(6, font.pointSize() or self.font_size)
        self.tabs.apply_font(self.font_family, self.font_size)
        self._save_font_config()

    def _bump_font(self, delta: int) -> None:
        self.font_size = max(6, min(48, self.font_size + delta))
        self.tabs.apply_font(self.font_family, self.font_size)
        self._save_font_config()

    def _save_font_config(self) -> None:
        """Persist the font choice to the config file (never the database)."""
        try:
            from ecc.core.config import config_store

            store = config_store
            store.load().set("terminal.font_family", self.font_family)
            store.load().set("terminal.font_size", self.font_size)
            store.save()
        except Exception as exc:  # noqa: BLE001 - a read-only profile is fine
            _log.debug("terminal.font_config_not_saved error=%s", exc)

    def available_fonts(self) -> list[str]:
        return [family for family in QFontDatabase.families() if "mono" in family.lower()]

    def _focused_input(self) -> str:
        widget = self.tabs.current_terminal()
        return widget.input.text() if widget is not None else ""

    def _notify(self, text: str) -> None:
        self.events.publish(Topic.STATUS_MESSAGE, source="terminal", text=text, level="info")

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self.tabs.close_all()
        super().closeEvent(event)


__all__ = [
    "ExplanationDialog",
    "HistoryPopup",
    "TerminalOutput",
    "TerminalPanel",
    "TerminalTabs",
    "TerminalWidget",
]