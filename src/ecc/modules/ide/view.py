"""PySide6 widgets for the IDE: editor, tabs, explorer, search, status bar.

Everything here is presentation.  No widget writes to the database and none of
them import another module's service - they go through :class:`IDEService`
obtained from the container, and communicate outward over the event bus.

Two Qt porting notes worth knowing before editing this file:

* PySide6 does not expose ``QPlainTextEdit.setLineNumberArea`` (protected in
  Qt), so the gutter is a child widget positioned by hand and the text viewport
  is inset with ``setViewportMargins``.
* ``QPlainTextEdit.foldAll``/``unfold`` are protected too, so folding is
  implemented here by hiding ``QTextBlock``s.  It is deliberately minimal -
  indent-based regions, no gutter markers - but it round-trips correctly.
"""

from __future__ import annotations

import difflib
import keyword as py_keyword
import re
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QKeyEvent,
    QPainter,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTextEdit,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ecc.core.command import Command, CommandRegistry
from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font, elide, icon, make_action
from ecc.modules.ide import symbols as symbol_extractor
from ecc.modules.ide.highlighter import CodeHighlighter, language_for
from ecc.modules.ide.service import IDEService, SearchHit

_log = get_logger(__name__)

#: Milliseconds between external-change polls.
WATCH_INTERVAL_MS = 2000
#: Character -> closing character for the auto-close pairs.
OPEN_PAIRS = {"(": ")", "[": "]", "{": "}", '"': '"', "'": "'", "`": "`"}
#: Trailing characters that earn an extra indent level on Return.
INDENT_TRIGGERS = (":", "{", "[", "(")
#: Paragraph separator Qt puts in ``QTextCursor.selectedText``.
PARAGRAPH_SEPARATOR = " "

GUTTER_BG = "#21252b"
GUTTER_FG = "#5c6370"
CURRENT_LINE_BG = "#2c313a"
BRACKET_FG = "#e5c07b"
MODIFIED_DOT = "#e5c07b"


def _qcolor(value: str, fallback: str = "#abb2bf") -> QColor:
    colour = QColor(value)
    return colour if colour.isValid() else QColor(fallback)


def _dot_icon(colour: str, size: int = 8) -> QIcon:
    """A small filled circle - the classic "this tab is dirty" marker."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_qcolor(colour))
    painter.drawEllipse(0, 0, size - 1, size - 1)
    painter.end()
    return QIcon(pixmap)


def _error(banner: str) -> None:
    """Surface a service failure without letting the exception reach Qt."""
    _log.error("ide.ui_error message=%s", banner)


# ================================================================== completion


class CompletionModel(QStandardItemModel):
    """Word/symbol completion data for :class:`CodeEditor`.

    Three sources, cheapest first:

    1. identifiers already in the buffer (works in every language);
    2. Python keywords and builtins (only for ``.py``);
    3. symbols from :meth:`IDEService.extract_symbols` / ``project_symbols``.

    A plain :class:`QStandardItemModel` rather than a hand-rolled
    ``QAbstractItemModel``: ``QCompleter`` only needs ``Qt.DisplayRole``.
    """

    MAX_ITEMS = 300

    def __init__(self, service: IDEService | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._service = service
        self._kinds: dict[str, str] = {}

    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    def service(self) -> IDEService | None:
        return self._service

    def refresh(
        self,
        prefix: str = "",
        *,
        path: str = "",
        language: str = "",
        text: str = "",
    ) -> int:
        """Rebuild the candidate list for *prefix*.  Returns the item count."""
        self.beginResetModel()
        self.clear()
        self._kinds.clear()
        needle = (prefix or "").strip().lower()
        seen: set[str] = set()

        def add(name: str, kind: str, detail: str = "") -> None:
            if not name or name in seen or len(seen) >= self.MAX_ITEMS:
                return
            if needle and not name.lower().startswith(needle):
                return
            seen.add(name)
            item = QStandardItem(name)
            item.setData(kind, Qt.ItemDataRole.UserRole)
            if detail:
                item.setToolTip(detail[:300])
            self.appendRow(item)
            self._kinds[name] = kind

        # 1. buffer words first - they are what the user is actually typing.
        for word in _buffer_words(text):
            add(word, "word")

        if language == "python":
            for word in list(py_keyword.kwlist) + list(py_keyword.softkwlist):
                add(word, "keyword")
            import builtins

            for word in dir(builtins):
                if not word.startswith("_"):
                    add(word, "builtin")

        # 2. symbols declared in the buffer being edited
        if self._service is not None and path and text:
            try:
                rows = self._service.extract_symbols(path, text)
            except ECCError as exc:
                _log.debug("completion.extract_failed path=%s error=%s", path, exc)
                rows = []
            for row in rows:
                add(row["name"], row["kind"], row.get("signature", ""))
                if row["qualified_name"].count(".") == 1:
                    add(row["qualified_name"], row["kind"])

        # 3. the project index - reached through the service, never the database
        if self._service is not None and needle:
            try:
                for row in self._service.project_symbols(prefix, limit=60):
                    add(row["qualified_name"] or row["name"], row["kind"], row.get("signature", ""))
            except ECCError as exc:
                _log.debug("completion.project_failed query=%s error=%s", prefix, exc)

        count = self.rowCount()
        self.endResetModel()
        self.sort(0)
        return count

    def kind_of(self, name: str) -> str:
        return self._kinds.get(name, "")


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def _buffer_words(text: str, sample: int = 120_000) -> list[str]:
    """Identifiers in *text*, most frequent first (a scan, not a parse)."""
    if not text:
        return []
    counts: dict[str, int] = {}
    for match in _WORD_RE.finditer(text[:sample]):
        word = match.group(0)
        counts[word] = counts.get(word, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [word for word, _count in ordered[:600]]


# =================================================================== line gutter


class LineNumberArea(QWidget):
    """The gutter widget that paints line numbers beside the editor."""

    def __init__(self, editor: CodeEditor) -> None:
        super().__init__(editor)
        self._editor = editor
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setToolTip("Click a number to select the line, Alt-click to fold")

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        self._editor.paint_line_numbers(event)

    def sizeHint(self) -> Any:  # noqa: N802 - Qt API name
        from PySide6.QtCore import QSize

        return QSize(self._editor.line_number_area_width(), 0)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        number = self._editor.block_number_at(int(event.position().y()))
        if number < 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._editor.toggle_fold_at(number + 1)
            return
        block = self._editor.document().findBlockByNumber(number)
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.select(QTextCursor.SelectionType.LineUnderCursor)
            self._editor.setTextCursor(cursor)


# ======================================================================= editor


class CodeEditor(QPlainTextEdit):
    """The code editor.

    Everything configurable comes from :class:`ecc.core.config.EditorConfig`:
    tab width, spaces-vs-tabs, auto indent, auto-closing brackets and quotes,
    bracket matching, current-line highlight, line numbers and word wrap.
    """

    cursorMoved = Signal(int, int)
    dirtyChanged = Signal(bool)
    statusMessage = Signal(str)
    runRequested = Signal()
    problemsChanged = Signal(int)

    BRACKETS = {"(": ")", "[": "]", "{": "}"}

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        config: Any = None,
        service: IDEService | None = None,
        path: str = "",
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._config = config
        self._file_path = str(path)
        self._tab_width = 4
        self._folded: set[int] = set()
        self._dirty = False
        self._problems = 0
        self._diagnostics: list[Any] = []
        self._line_number_area = LineNumberArea(self)
        self._line_number_area.setFixedWidth(self.line_number_area_width())
        self._line_number_area.show()

        self.apply_config(config)
        self.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
            if self.word_wrap_enabled
            else QPlainTextEdit.LineWrapMode.NoWrap
        )
        self._highlighter = CodeHighlighter(self.document(), self._file_path)
        self._completion = CompletionModel(service, self)
        self._completer = QCompleter(self._completion, self)
        self._completer.setWidget(self)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.activated.connect(self._on_completion_activated)

        self.blockCountChanged.connect(self._on_block_count_changed)
        self.updateRequest.connect(self._on_update_request)
        self.cursorPositionChanged.connect(self._on_cursor_moved)
        self.textChanged.connect(self._on_text_changed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.update_line_number_width()

    # ------------------------------------------------------------------- config
    @property
    def editor_config(self) -> Any:
        """The live ``editor`` config section (never cached, always current)."""
        if self._config is not None:
            return self._config
        from ecc.core.config import config_store

        return config_store.load().editor

    def apply_config(self, config: Any = None) -> None:
        """Re-apply an :class:`EditorConfig` after a settings change."""
        if config is not None:
            self._config = config
        section = self.editor_config
        self.setFont(
            code_font(
                max(int(getattr(section, "font_size", 13) or 13), 6),
                str(getattr(section, "font_family", "") or ""),
            )
        )
        self._tab_width = max(int(getattr(section, "tab_width", 4) or 4), 1)
        metrics = self.fontMetrics()
        self.setTabStopDistance(float(metrics.horizontalAdvance(" ") * self._tab_width))
        self.setLineWrapMode(
            QPlainTextEdit.LineWrapMode.WidgetWidth
            if self.word_wrap_enabled
            else QPlainTextEdit.LineWrapMode.NoWrap
        )
        self._line_number_area.setFixedWidth(self.line_number_area_width())
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)
        self._highlight_current_line()

    @property
    def word_wrap_enabled(self) -> bool:
        return bool(getattr(self.editor_config, "word_wrap", False))

    @property
    def tab_width(self) -> int:
        return self._tab_width

    @property
    def indent_text(self) -> str:
        """One indent level, honouring ``insert_spaces``."""
        if bool(getattr(self.editor_config, "insert_spaces", True)):
            return " " * self._tab_width
        return "\t"

    # -------------------------------------------------------------- file / state
    def set_file_path(self, path: str | Path) -> None:
        """Bind the editor to *path*: re-lex, reset folds, repaint the gutter."""
        self._file_path = str(path)
        self._folded.clear()
        self._highlighter.set_path(path)
        self._highlight_current_line()
        self._line_number_area.update()

    @property
    def file_path(self) -> str:
        return self._file_path

    @property
    def language(self) -> str:
        return language_for(self._file_path) if self._file_path else "text"

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    def set_dirty(self, dirty: bool) -> None:
        if dirty != self._dirty:
            self._dirty = dirty
            self.dirtyChanged.emit(dirty)

    @property
    def problem_count(self) -> int:
        return self._problems

    def set_problems(self, count: int) -> None:
        if count != self._problems:
            self._problems = count
            self.problemsChanged.emit(count)

    def line_number_area(self) -> LineNumberArea:
        return self._line_number_area

    # ------------------------------------------------------------- line numbers
    def line_number_area_width(self) -> int:
        if not bool(getattr(self.editor_config, "show_line_numbers", True)):
            return 0
        digits = max(len(str(max(self.blockCount(), 1))), 2)
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def update_line_number_width(self, _count: int = 0) -> None:
        width = self.line_number_area_width()
        self._line_number_area.setFixedWidth(width)
        self.setViewportMargins(width, 0, 0, 0)
        self._line_number_area.update()

    def _on_block_count_changed(self, count: int) -> None:
        self.update_line_number_width(count)
        self._highlight_current_line()

    def _on_update_request(self, rect: QRect, dy: int) -> None:
        area = self._line_number_area
        if dy:
            area.scroll(0, dy)
        else:
            area.update(0, rect.y(), area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self.update_line_number_width()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        contents = self.contentsRect()
        self._line_number_area.setGeometry(
            QRect(contents.left(), contents.top(), self.line_number_area_width(), contents.height())
        )

    def block_number_at(self, y: int) -> int:
        """Block number under gutter coordinate *y*, or ``-1``."""
        block = self.firstVisibleBlock()
        offset = self.contentOffset().y()
        while block.isValid():
            top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
            height = self.blockBoundingRect(block).height()
            if y < top + offset - self.blockBoundingGeometry(block).top() + height:
                return block.blockNumber()
            block = block.next()
        return -1

    def paint_line_numbers(self, event: Any) -> None:
        """Paint the gutter; called by :class:`LineNumberArea`."""
        painter = QPainter(self._line_number_area)
        painter.fillRect(event.rect(), _qcolor(GUTTER_BG))
        painter.setPen(_qcolor(GUTTER_FG))
        block = self.firstVisibleBlock()
        number = block.blockNumber()
        top = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        bottom = top + self.blockBoundingRect(block).height()
        current = self.textCursor().blockNumber()
        width = self._line_number_area.width() - 6
        height = self.fontMetrics().height()

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible():
                if number == current:
                    painter.setPen(_qcolor("#e5c07b"))
                painter.drawText(
                    0, int(top), width, height, Qt.AlignmentFlag.AlignRight, str(number + 1)
                )
                painter.setPen(_qcolor(GUTTER_FG))
            block = block.next()
            top = bottom
            bottom = top + self.blockBoundingRect(block).height()
            number += 1
        painter.end()

    # --------------------------------------------------------- extra selections
    def _current_line_format(self) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setBackground(_qcolor(CURRENT_LINE_BG))
        fmt.setProperty(QTextFormat.Property.FullWidthSelection, True)
        return fmt

    def _highlight_current_line(self) -> None:
        self.setExtraSelections(self._build_selections())

    def _build_selections(self) -> list[Any]:
        selections: list[Any] = []
        cursor = self.textCursor()
        if bool(getattr(self.editor_config, "highlight_current_line", True)):
            line = QTextEdit.ExtraSelection()
            line.format = self._current_line_format()
            line.cursor = QTextCursor(cursor.block())
            line.cursor.clearSelection()
            selections.append(line)
        selections.extend(self._diagnostic_selections())
        if bool(getattr(self.editor_config, "bracket_matching", True)):
            selections.extend(self._bracket_selections(cursor))
        return selections

    def _diagnostic_selections(self) -> list[Any]:
        selections: list[Any] = []
        for diagnostic in self._diagnostics:
            block = self.document().findBlockByNumber(max(int(diagnostic.line) - 1, 0))
            if not block.isValid():
                continue
            fmt = QTextCharFormat()
            fmt.setUnderlineStyle(QTextCharFormat.UnderlineStyle.WaveUnderline)
            fmt.setUnderlineColor(_qcolor("#f2777a" if str(diagnostic.severity).endswith("error") else "#e5c07b"))
            selection = QTextEdit.ExtraSelection()
            selection.format = fmt
            selection.cursor = QTextCursor(block)
            selection.cursor.clearSelection()
            selections.append(selection)
        return selections

    def _bracket_selections(self, cursor: QTextCursor) -> list[Any]:
        """Highlight the bracket pair around the caret, when there is one."""
        if cursor.hasSelection():
            return []
        position = cursor.position()
        for probe in (position, position - 1) if position > 0 else (position,):
            char = self.document().characterAt(probe)
            if char not in self.BRACKETS and char not in self.BRACKETS.values():
                continue
            match = self.find_matching_bracket(probe)
            if match < 0:
                continue
            fmt = QTextCharFormat()
            fmt.setForeground(_qcolor(BRACKET_FG))
            fmt.setFontWeight(QFont.Weight.Bold)
            selections = []
            for spot in (probe, match):
                selection = QTextEdit.ExtraSelection()
                selection.format = fmt
                selection.cursor = QTextCursor(self.document())
                selection.cursor.setPosition(spot)
                selection.cursor.setPosition(
                    spot + 1, QTextCursor.MoveMode.KeepAnchor
                )
                selections.append(selection)
            return selections
        return []

    def find_matching_bracket(self, position: int) -> int:
        """Position of the bracket matching the one at *position*, or ``-1``.

        Scans with a real cursor rather than doing string arithmetic so
        multi-line spans and nested pairs behave.
        """
        document = self.document()
        char = document.characterAt(position)
        if not char or char == PARAGRAPH_SEPARATOR:
            return -1
        forward = self.BRACKETS.get(char)
        if forward:
            return self._scan(position, char, forward, forward=True)
        for opener, closer in self.BRACKETS.items():
            if closer == char:
                return self._scan(position, opener, closer, forward=False)
        return -1

    def _scan(self, position: int, opener: str, closer: str, *, forward: bool) -> int:
        document = self.document()
        cursor = QTextCursor(document)
        cursor.setPosition(position)
        depth = 0
        step = (
            QTextCursor.MoveOperation.NextCharacter
            if forward
            else QTextCursor.MoveOperation.PreviousCharacter
        )
        while True:
            cursor.movePosition(step)
            if forward and cursor.atEnd():
                return -1
            if not forward and cursor.atStart():
                return -1
            char = document.characterAt(cursor.position())
            if char == closer:
                depth += 1
            elif char == opener:
                depth -= 1
                if depth == 0:
                    return cursor.position()
        return -1

    # --------------------------------------------------------------------- cursor
    def _on_cursor_moved(self) -> None:
        self._highlight_current_line()
        self._line_number_area.update()
        self.cursorMoved.emit(self.cursor_line(), self.cursor_column())

    def _on_text_changed(self) -> None:
        self.set_dirty(True)
        self._highlight_current_line()

    def cursor_line(self) -> int:
        return self.textCursor().blockNumber() + 1

    def cursor_column(self) -> int:
        return self.textCursor().positionInBlock() + 1

    def selected_characters(self) -> int:
        return self.textCursor().selectedText().count(PARAGRAPH_SEPARATOR)

    # --------------------------------------------------------------------- input
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API name
        modifiers = event.modifiers()
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        key = event.key()

        if ctrl and not alt and key in (Qt.Key.Key_Slash, Qt.Key.Key_Comma):
            if self.toggle_comment():
                event.accept()
                return
        elif ctrl and not alt and key == Qt.Key.Key_D:
            self.duplicate_line()
            event.accept()
            return
        elif ctrl and not alt and key == Qt.Key.Key_L:
            self.go_to_line_prompt()
            event.accept()
            return
        elif ctrl and alt and key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            self.move_lines(-1 if key == Qt.Key.Key_Up else 1)
            event.accept()
            return
        elif ctrl and shift and key == Qt.Key.Key_K:
            self.delete_current_line()
            event.accept()
            return
        elif ctrl and shift and key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            self.toggle_fold()
            event.accept()
            return
        elif ctrl and key == Qt.Key.Key_Return:
            self.runRequested.emit()
            event.accept()
            return
        elif ctrl and key == Qt.Key.Key_Space:
            self.show_completion()
            event.accept()
            return
        elif key == Qt.Key.Key_Tab:
            self._handle_tab(shift)
            event.accept()
            return
        elif key == Qt.Key.Key_Backtab:
            self.unindent_block()
            event.accept()
            return
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._handle_return():
                event.accept()
                return
        elif key == Qt.Key.Key_Backspace and self._handle_backspace():
            event.accept()
            return
        elif key == Qt.Key.Key_Escape:
            self._completer.popup().hide()
            event.accept()
            return

        text = event.text()
        if text and self._try_auto_close(text):
            event.accept()
            return
        super().keyPressEvent(event)

    def _handle_tab(self, shift: bool) -> None:
        cursor = self.textCursor()
        if cursor.hasSelection():
            self.unindent_block() if shift else self.indent_block()
            return
        if shift:
            self.unindent_block()
            return
        self.insertPlainText(self.indent_text)

    def _handle_return(self) -> bool:
        """Auto-indent on Return: keep the previous indentation, and add one
        level when the line ends with an opener."""
        cursor = self.textCursor()
        if cursor.hasSelection() or not bool(getattr(self.editor_config, "auto_indent", True)):
            return False
        block = cursor.block()
        line = block.text()
        prefix = re.match(r"[ \t]*", line).group(0)
        typed = line[: cursor.positionInBlock()].rstrip()
        opens = typed.endswith(INDENT_TRIGGERS)
        closer = OPEN_PAIRS.get(typed[-1:]) if typed else ""
        after = self.document().characterAt(cursor.position())

        if closer and after == closer:
            # Split ``{|}`` into three lines, matching every other editor.
            cursor.beginEditBlock()
            cursor.insertText("\n" + prefix + self.indent_text + "\n" + prefix)
            cursor.movePosition(QTextCursor.MoveOperation.PreviousBlock)
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock)
            self.setTextCursor(cursor)
            cursor.endEditBlock()
            return True

        if not typed.strip():
            # Blank line: start at column 0 so trailing whitespace never lands
            # in a diff.
            cursor.insertText("\n")
            self.setTextCursor(cursor)
            return True

        cursor.beginEditBlock()
        cursor.insertText("\n" + prefix + (self.indent_text if opens else ""))
        self.setTextCursor(cursor)
        cursor.endEditBlock()
        return True

    def _handle_backspace(self) -> bool:
        """Delete an auto-closed pair when the caret sits between the halves."""
        cursor = self.textCursor()
        if cursor.hasSelection() or cursor.position() < 1:
            return False
        before = self.document().characterAt(cursor.position() - 1)
        after = self.document().characterAt(cursor.position())
        if before not in OPEN_PAIRS or OPEN_PAIRS[before] != after:
            return False
        cursor.beginEditBlock()
        cursor.deletePreviousChar()
        cursor.deleteChar()
        self.setTextCursor(cursor)
        cursor.endEditBlock()
        return True

    def _try_auto_close(self, text: str) -> bool:
        """Insert the closing half of ``( [ { " ' ` ``.

        Skipped when the closing character is already there (just step over it)
        or when it would split a word - typing ``foo(`` then ``-`` should not
        produce ``foo(-)``.
        """
        closer = OPEN_PAIRS.get(text)
        if closer is None:
            return False
        if text in "([{" and not bool(
            getattr(self.editor_config, "auto_close_brackets", True)
        ):
            return False
        if text in "\"'" and not bool(
            getattr(self.editor_config, "auto_close_quotes", True)
        ):
            return False
        cursor = self.textCursor()
        if cursor.hasSelection():
            selected = cursor.selectedText().replace(PARAGRAPH_SEPARATOR, "\n")
            cursor.insertText(text + selected + closer)
            cursor.setPosition(
                cursor.position() - len(selected) - 1, QTextCursor.MoveMode.KeepAnchor
            )
            self.setTextCursor(cursor)
            return True
        after = self.document().characterAt(cursor.position())
        if after == closer:
            cursor.setPosition(cursor.position() + 1)
            self.setTextCursor(cursor)
            return True
        if after and (after.isalnum() or after == "_"):
            return False
        cursor.beginEditBlock()
        cursor.insertText(text + closer)
        cursor.setPosition(cursor.position() - 1)
        self.setTextCursor(cursor)
        cursor.endEditBlock()
        return True

    # ---------------------------------------------------------------- line edits
    def _selected_block_range(self) -> tuple[int, int]:
        cursor = self.textCursor()
        start = cursor.blockNumber()
        end = self.document().findBlock(cursor.selectionEnd()).blockNumber()
        return start, end

    def _reselect(self, start: int, end: int) -> None:
        """Keep the same *lines* selected after a block indent."""
        if not self.textCursor().hasSelection():
            return
        first = self.document().findBlockByNumber(start)
        last = self.document().findBlockByNumber(end)
        if not first.isValid() or not last.isValid():
            return
        cursor = QTextCursor(first)
        cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock)
        cursor.setPosition(last.position() + len(last.text()), QTextCursor.MoveMode.KeepAnchor)
        self.setTextCursor(cursor)

    def indent_block(self) -> None:
        start, end = self._selected_block_range()
        cursor = QTextCursor(self.textCursor())
        cursor.beginEditBlock()
        for number in range(start, end + 1):
            self.document().findBlockByNumber(number)
            edit = QTextCursor(self.document().findBlockByNumber(number))
            edit.insertText(self.indent_text)
        cursor.endEditBlock()
        self._reselect(start, end)

    def unindent_block(self) -> None:
        start, end = self._selected_block_range()
        unit = len(self.indent_text.expandtabs(self._tab_width))
        cursor = QTextCursor(self.textCursor())
        cursor.beginEditBlock()
        for number in range(start, end + 1):
            block = self.document().findBlockByNumber(number)
            if not block.isValid():
                continue
            text = block.text()
            strip = 0
            for char in text[:unit]:
                if char == " ":
                    strip += 1
                elif char == "\t":
                    strip = unit
                    break
                else:
                    break
            if strip:
                edit = QTextCursor(block)
                edit.setPosition(block.position())
                edit.setPosition(block.position() + strip, QTextCursor.MoveMode.KeepAnchor)
                edit.removeSelectedText()
        cursor.endEditBlock()
        self._reselect(start, end)

    def toggle_comment(self) -> bool:
        """Comment or uncomment the selected lines.  False when unsupported."""
        prefixes = symbol_extractor.line_comments(self.language)
        if not prefixes:
            return False
        prefix = prefixes[0]
        start, end = self._selected_block_range()
        texts = [
            self.document().findBlockByNumber(number).text() for number in range(start, end + 1)
        ]
        meaningful = [line for line in texts if line.strip()]
        if not meaningful:
            return True
        already = all(line.lstrip().startswith(prefix) for line in meaningful)
        if already:
            replacement = re.compile(rf"^(\s*){re.escape(prefix)}\s?")
            edits = [(line, replacement.sub(r"\1", line)) for line in texts]
        else:
            shortest = min(len(line) - len(line.lstrip()) for line in meaningful)
            edits = [
                (
                    line,
                    f"{line[:shortest]}{prefix} {line[shortest:]}" if line.strip() else line,
                )
                for line in texts
            ]
        self._replace_lines(start, edits)
        return True

    def _replace_lines(self, start: int, edits: list[tuple[str, str]]) -> None:
        """Replace the text of consecutive blocks starting at *start*."""
        guard = QTextCursor(self.document().findBlockByNumber(start))
        guard.beginEditBlock()
        for offset, (_original, replacement) in enumerate(edits):
            block = self.document().findBlockByNumber(start + offset)
            if not block.isValid():
                break
            edit = QTextCursor(block)
            edit.setPosition(block.position())
            edit.setPosition(block.position() + len(block.text()), QTextCursor.MoveMode.KeepAnchor)
            edit.insertText(replacement)
        guard.endEditBlock()

    def duplicate_line(self) -> None:
        """Copy the current line(s) below and land the caret on the copy."""
        start, end = self._selected_block_range()
        texts = [
            self.document().findBlockByNumber(number).text() for number in range(start, end + 1)
        ]
        insert = QTextCursor(self.document().findBlockByNumber(end))
        insert.movePosition(QTextCursor.MoveOperation.EndOfBlock)
        insert.insertText("\n" + "\n".join(texts))
        first = self.document().findBlockByNumber(start + len(texts))
        if first.isValid():
            self.setTextCursor(QTextCursor(first))

    def delete_current_line(self) -> None:
        cursor = self.textCursor()
        block = cursor.block()
        edit = QTextCursor(block)
        edit.select(QTextCursor.SelectionType.BlockUnderCursor)
        if cursor.position() > block.position():
            edit.deletePreviousChar()
        else:
            edit.deleteChar()

    def move_lines(self, delta: int) -> None:
        """Move the current line(s) up (-1) or down (+1)."""
        start, end = self._selected_block_range()
        texts = [
            self.document().findBlockByNumber(number).text() for number in range(start, end + 1)
        ]
        if delta < 0:
            if start == 0:
                return
            above = self.document().findBlockByNumber(start - 1).text()
            self._replace_lines(start - 1, [(above, above)] + [(t, t) for t in texts])
            new_first = start - 1
        else:
            if end >= self.blockCount() - 1:
                return
            below = self.document().findBlockByNumber(end + 1).text()
            self._replace_lines(start, [(t, t) for t in texts] + [(below, below)])
            new_first = start + 1
        first = self.document().findBlockByNumber(new_first)
        if first.isValid():
            self.setTextCursor(QTextCursor(first))

    # ----------------------------------------------------------------- go to line
    def go_to_line(self, number: int) -> None:
        """Move the caret to 1-based *number*, clamped to the document."""
        target = max(1, min(int(number), max(self.blockCount(), 1)))
        block = self.document().findBlockByNumber(target - 1)
        if not block.isValid():
            return
        cursor = QTextCursor(block)
        cursor.movePosition(QTextCursor.MoveOperation.StartOfBlock)
        self.setTextCursor(cursor)
        self.centerCursor()
        self.ensureCursorVisible()

    def go_to_line_prompt(self) -> None:
        number, ok = QInputDialog.getInt(
            self, "Go to line", "Line number:", self.cursor_line(), 1, max(self.blockCount(), 1)
        )
        if ok:
            self.go_to_line(number)

    # ---------------------------------------------------------------- completion
    def word_prefix(self) -> str:
        """The identifier fragment immediately before the caret."""
        cursor = self.textCursor()
        head = cursor.block().text()[: cursor.positionInBlock()]
        match = re.search(r"[A-Za-z_][A-Za-z0-9_]*$", head)
        return match.group(0) if match else ""

    def show_completion(self) -> None:
        """Pop the completer for the word under the caret."""
        prefix = self.word_prefix()
        count = self._completion.refresh(
            prefix,
            path=self._file_path,
            language=self.language,
            text=self.toPlainText(),
        )
        if count == 0:
            self.statusMessage.emit("No completions")
            return
        rect = self.cursorRect()
        rect.setWidth(
            self._completer.popup().sizeHintForColumn(0)
            + self.fontMetrics().horizontalAdvance("M") * 6
        )
        self._completer.complete(rect)

    def _on_completion_activated(self, completion: Any) -> None:
        """Replace the typed prefix with the chosen completion."""
        prefix = self.word_prefix()
        cursor = self.textCursor()
        cursor.setPosition(cursor.position() - len(prefix), QTextCursor.MoveMode.KeepAnchor)
        cursor.insertText(str(completion))
        self.setTextCursor(cursor)

    # --------------------------------------------------------------------- folding
    def fold_regions(self) -> list[tuple[int, int]]:
        """Indent-based foldable regions as 1-based inclusive ``(start, end)``."""
        regions: list[tuple[int, int]] = []
        indents = []
        for line in self.toPlainText().splitlines():
            indents.append(len(line) - len(line.lstrip()) if line.strip() else -1)
        for index, indent in enumerate(indents):
            if indent < 0:
                continue
            end = index
            for follow in range(index + 1, len(indents)):
                if indents[follow] < 0:
                    continue
                if indents[follow] <= indent:
                    break
                end = follow
            if end > index:
                regions.append((index + 1, end + 1))
        return regions

    def is_folded(self, line: int) -> bool:
        return line in self._folded

    def toggle_fold(self, line: int | None = None) -> bool:
        """Fold or unfold the region starting at *line* (default: the caret)."""
        target = int(line) if line is not None else self.cursor_line()
        if target in self._folded:
            self.unfold_region(target)
            return True
        for start, end in self.fold_regions():
            if start == target:
                self.fold_region(start, end)
                return True
        return False

    def toggle_fold_at(self, line: int) -> None:
        self.toggle_fold(line)

    def fold_region(self, start: int, end: int) -> None:
        """Hide the body of a region, keeping the head line visible."""
        for number in range(start, end):  # 1-based; the head line stays visible
            block = self.document().findBlockByNumber(number)
            if block.isValid():
                block.setVisible(False)
        self._folded.add(start)
        self._after_fold(start)

    def unfold_region(self, start: int) -> None:
        for region_start, end in self.fold_regions():
            if region_start != start:
                continue
            for number in range(start, end):
                block = self.document().findBlockByNumber(number)
                if block.isValid():
                    block.setVisible(True)
        self._folded.discard(start)
        self._after_fold(start)

    def fold_all(self) -> None:
        if self.blockCount() > 20_000:
            self.statusMessage.emit("Too many lines to fold everything")
            return
        for start, end in self.fold_regions():
            self.fold_region(start, end)
        self.statusMessage.emit("Folded all regions")

    def unfold_all(self) -> None:
        self._folded.clear()
        block: QTextBlock = self.document().firstBlock()
        while block.isValid():
            block.setVisible(True)
            block = block.next()
        self._line_number_area.update()
        self.viewport().update()

    def _after_fold(self, line: int) -> None:
        block = self.document().findBlockByNumber(line - 1)
        if block.isValid():
            self.setTextCursor(QTextCursor(block))
        self._line_number_area.update()
        self.viewport().update()

    # ------------------------------------------------------------------- buffers
    def set_diagnostics(self, diagnostics: list[Any]) -> None:
        """Show diagnostics as squiggles and update the status-bar count."""
        self._diagnostics = list(diagnostics)
        self.set_problems(len(self._diagnostics))
        self._highlight_current_line()

    def replace_all_text(self, text: str, *, dirty: bool = True) -> None:
        """Swap the whole buffer (format / reload) while keeping the caret sane."""
        cursor = self.textCursor()
        position = min(cursor.position(), max(len(text) - 1, 0))
        self.setPlainText(text)
        moved = self.textCursor()
        moved.setPosition(max(position, 0))
        self.setTextCursor(moved)
        if not dirty:
            self.set_dirty(False)

    def set_text_silently(self, text: str) -> None:
        """Load a buffer without marking it modified (file open / reload)."""
        previous = self.blockSignals(True)
        self.setPlainText(text)
        self.set_dirty(False)
        self.blockSignals(previous)


# ======================================================================= tabs


class EditorTabs(QTabBar):
    """Closable document tabs.

    Qt removes the tab itself as soon as its built-in close button is clicked,
    before the application can ask "save your unsaved changes?".  So the close
    button is installed per tab through :meth:`QTabBar.setTabButton` and this
    class stays in charge of when a tab really goes away.

    * dirty state is a coloured dot in place of the tab icon;
    * middle-click closes;
    * the right-click menu offers close / close others / close to the right.
    """

    closeRequested = Signal(int)
    reorderRequested = Signal(int, int)
    contextActionRequested = Signal(str, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTabsClosable(False)
        self.setMovable(True)
        self.setElideMode(Qt.TextElideMode.ElideMiddle)
        self.setUsesScrollButtons(True)
        self.setExpanding(False)
        self._modified: dict[int, bool] = {}
        self._paths: dict[int, str] = {}
        self.tabMoved.connect(self._on_tab_moved)

    # -------------------------------------------------------------------- adding
    def add_document(self, path: str, label: str = "", tooltip: str = "") -> int:
        """Add (or focus) a tab for *path*.  Returns its index."""
        existing = self.index_of(path)
        if existing >= 0:
            self.setCurrentIndex(existing)
            return existing
        index = self.addTab(label or Path(path).name)
        self._paths[index] = str(path)
        self._modified[index] = False
        self.setTabToolTip(index, tooltip or str(path))
        self.setTabIcon(index, icon("text-plain", "#8b93a5"))
        self._install_close_button(index)
        self.setCurrentIndex(index)
        return index

    def _install_close_button(self, index: int) -> None:
        button = QToolButton(self)
        button.setText("✕")
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.ArrowCursor)
        button.setFixedSize(18, 18)
        button.setToolTip("Close (Ctrl+W)")
        button.clicked.connect(lambda _checked=False, i=index: self.closeRequested.emit(i))
        self.setTabButton(index, QTabBar.ButtonPosition.RightSide, button)

    # ------------------------------------------------------------------- queries
    def index_of(self, path: str) -> int:
        for index, value in self._paths.items():
            if value == str(path):
                return index
        return -1

    def path_at(self, index: int) -> str:
        return self._paths.get(index, "")

    @property
    def paths(self) -> list[str]:
        return [self._paths.get(index, "") for index in range(self.count())]

    def index_for_widget(self, widget: QWidget) -> int:
        for index in range(self.count()):
            if self.tabButton(index, QTabBar.ButtonPosition.RightSide) is widget:
                return index
        return -1

    # ------------------------------------------------------------------- mutation
    def set_modified(self, index: int, modified: bool) -> None:
        if not 0 <= index < self.count():
            return
        self._modified[index] = modified
        self.setTabIcon(
            index, _dot_icon(MODIFIED_DOT) if modified else icon("text-plain", "#8b93a5")
        )

    def is_modified(self, index: int) -> bool:
        return self._modified.get(index, False)

    def reindex(self) -> None:
        """Rebuild the index-keyed maps after a tab move or removal."""
        paths = [self._paths.get(index, "") for index in range(self.count())]
        modified = [self._modified.get(index, False) for index in range(self.count())]
        self._paths = dict(enumerate(paths))
        self._modified = dict(enumerate(modified))

    def remove_document(self, index: int) -> None:
        if 0 <= index < self.count():
            self.removeTab(index)
            self.reindex()

    def rename_document(self, index: int, label: str, path: str = "") -> None:
        if not 0 <= index < self.count():
            return
        self.setTabText(index, label)
        if path:
            self._paths[index] = path
            self.setTabToolTip(index, path)

    def clear_documents(self) -> None:
        self.clear()
        self._paths.clear()
        self._modified.clear()

    # --------------------------------------------------------------------- events
    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.MiddleButton:
            index = self.tabAt(event.position().toPoint())
            if index >= 0:
                self.closeRequested.emit(index)
                event.accept()
                return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        index = self.tabAt(event.pos())
        menu = QMenu(self)
        if index >= 0:
            self.setCurrentIndex(index)
            menu.addAction("Close", lambda: self.closeRequested.emit(index))
            menu.addAction(
                "Close others", lambda: self.contextActionRequested.emit("others", index)
            )
            menu.addAction(
                "Close to the right", lambda: self.contextActionRequested.emit("right", index)
            )
            menu.addSeparator()
            menu.addAction("Copy path", lambda: self.contextActionRequested.emit("copy", index))
        menu.addAction("Close all", lambda: self.contextActionRequested.emit("all", index))
        menu.exec(event.globalPos())

    def _on_tab_moved(self, from_index: int, to_index: int) -> None:
        self.reindex()
        self.reorderRequested.emit(from_index, to_index)


# ===================================================================== explorer


class ExplorerPanel(QTreeWidget):
    """Folder tree for the active project, driven by ``FileRepository.tree()``.

    The class is a plain :class:`QTreeWidget`; the filter *box* lives in the
    parent :class:`EditorWidget` so it can sit above the splitter, and this
    widget only implements the matching (:meth:`set_filter`).

    Every mutation goes through :class:`IDEService` - the panel never touches
    the database.
    """

    openRequested = Signal(str)
    statusMessage = Signal(str)

    ROLE_PATH = Qt.ItemDataRole.UserRole
    ROLE_IS_DIR = Qt.ItemDataRole.UserRole + 1

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._root_path = ""
        self._filter = ""
        self.setHeaderHidden(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self.itemDoubleClicked.connect(self._on_double_click)
        self.setUniformRowHeights(True)

    # --------------------------------------------------------------------- model
    def refresh(self) -> None:
        """Rebuild the tree from the file index."""
        self.clear()
        if self._service is None:
            return
        self._root_path = str(self._service.project_root or "")
        tree = self._service.tree()
        root = QTreeWidgetItem([self._root_path or "No project open"])
        root.setData(0, self.ROLE_PATH, self._root_path)
        root.setData(0, self.ROLE_IS_DIR, True)
        self.addTopLevelItem(root)
        root.setExpanded(bool(self._root_path))
        self._populate(tree, root)
        self.apply_filter(self._filter)

    def _populate(self, node: dict[str, Any], parent: QTreeWidgetItem) -> None:
        children = node.get("children", {}) if isinstance(node, dict) else {}
        for name in sorted(children):
            child = children[name]
            path = str(child.get("path") or "")
            is_dir = not path
            if is_dir:
                path = str(Path(self._root_path) / name) if self._root_path else ""
            item = QTreeWidgetItem([name])
            item.setData(0, self.ROLE_PATH, path)
            item.setData(0, self.ROLE_IS_DIR, is_dir)
            item.setIcon(0, icon("folder" if is_dir else "text-plain", "#8b93a5"))
            item.setToolTip(0, path or name)
            parent.addChild(item)
            if is_dir:
                item.setExpanded(True)
                self._populate(child, item)

    def set_filter(self, text: str) -> None:
        """Show only items whose path contains *text* (case-insensitive)."""
        self._filter = text or ""
        self.apply_filter(self._filter)

    def apply_filter(self, text: str) -> None:
        """Recursively hide items that neither match nor contain a match."""
        needle = (text or "").strip().lower()
        roots = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        for item in roots:
            self._apply_filter_item(item, needle, force=True)

    def _apply_filter_item(self, item: QTreeWidgetItem, needle: str, force: bool = False) -> bool:
        name = item.text(0).lower()
        path = str(item.data(0, self.ROLE_PATH) or "").lower()
        own = not needle or needle in name or needle in path
        child_visible = False
        for index in range(item.childCount()):
            child_visible |= self._apply_filter_item(item.child(index), needle)
        visible = own or child_visible
        if item.parent() is None:
            visible = visible or (not needle and bool(item.data(0, self.ROLE_PATH)))
        item.setHidden(not visible)
        if needle and visible and own:
            item.setExpanded(True)
        return visible

    # ------------------------------------------------------------------ queries
    def selected_path(self) -> str:
        items = self.selectedItems()
        return str(items[0].data(0, self.ROLE_PATH) or "") if items else ""

    def set_current_path(self, path: str) -> None:
        """Select and reveal *path* if it is in the tree."""
        for item in self._walk():
            if str(item.data(0, self.ROLE_PATH) or "") == str(path):
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return

    def _walk(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if not item.isHidden():
                out.append(item)
            stack.extend(item.child(i) for i in range(item.childCount()))
        return out

    # -------------------------------------------------------------------- events
    def _on_double_click(self, item: QTreeWidgetItem, _column: int) -> None:
        if item is None or item.data(0, self.ROLE_IS_DIR):
            return
        path = str(item.data(0, self.ROLE_PATH) or "")
        if path:
            self.openRequested.emit(path)

    def _on_context_menu(self, position: Any) -> None:
        item = self.itemAt(position)
        menu = QMenu(self)
        if item is None:
            menu.addAction("New file…", lambda: self.new_file(self._root_path))
            menu.addAction("New folder…", lambda: self.new_folder(self._root_path))
            menu.addSeparator()
            menu.addAction("Refresh", self.refresh)
            menu.exec(self.viewport().mapToGlobal(position))
            return
        path = str(item.data(0, self.ROLE_PATH) or "")
        is_dir = bool(item.data(0, self.ROLE_IS_DIR))
        target_dir = path if is_dir else str(Path(path).parent)
        menu.addAction("Open", lambda: self.openRequested.emit(path) if not is_dir else None)
        menu.addSeparator()
        menu.addAction("New file…", lambda: self.new_file(target_dir))
        menu.addAction("New folder…", lambda: self.new_folder(target_dir))
        if path:
            menu.addSeparator()
            menu.addAction("Rename…", lambda: self.rename_path(path))
            menu.addAction("Delete…", lambda: self.delete_path(path, is_dir))
            menu.addAction("Copy path", lambda: self._service and self._service.clipboard_copy(path))
            menu.addAction(
                "Reveal in file manager", lambda: self._service and self._service.reveal_in_file_manager(path)
            )
        menu.exec(self.viewport().mapToGlobal(position))

    # ----------------------------------------------------------------- mutations
    def new_file(self, directory: str) -> str:
        """Prompt for a name and create the file through the service."""
        name, ok = QInputDialog.getText(self, "New file", "File name:", text="untitled.py")
        if not ok or not name.strip() or self._service is None:
            return ""
        path = Path(directory or self._root_path) / name.strip()
        try:
            self._service.new_file(path)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return ""
        self.refresh()
        self.set_current_path(str(path))
        self.openRequested.emit(str(path))
        return str(path)

    def new_folder(self, directory: str) -> str:
        name, ok = QInputDialog.getText(self, "New folder", "Folder name:", text="new_folder")
        if not ok or not name.strip() or self._service is None:
            return ""
        path = Path(directory or self._root_path) / name.strip()
        try:
            self._service.mkdir(path)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return ""
        self.refresh()
        return str(path)

    def rename_path(self, path: str) -> str:
        source = Path(path)
        name, ok = QInputDialog.getText(self, "Rename", "New name:", text=source.name)
        if not ok or not name.strip():
            return str(source)
        target = source.with_name(name.strip())
        if self._service is None:
            return str(source)
        try:
            self._service.rename(source, target, overwrite=True)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return str(source)
        self.refresh()
        return str(target)

    def delete_path(self, path: str, is_dir: bool = False) -> bool:
        target = Path(path)
        confirm = QMessageBox.question(
            self,
            "Delete",
            f"Delete {target.name}?\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes or self._service is None:
            return False
        try:
            self._service.delete(target, recursive=True)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        self.refresh()
        self.statusMessage.emit(f"Deleted {target.name}")
        return True


# ====================================================================== outline


#: Outline glyph + colour per symbol kind.  Falls back to a neutral dot so an
#: unknown kind is still readable instead of blank.
SYMBOL_STYLES: dict[str, tuple[str, str]] = {
    "class": ("C", "#e5c07b"),
    "struct": ("S", "#e5c07b"),
    "interface": ("I", "#e5c07b"),
    "trait": ("I", "#e5c07b"),
    "enum": ("E", "#e5c07b"),
    "impl": ("I", "#c678dd"),
    "module": ("M", "#c678dd"),
    "function": ("ƒ", "#61afef"),
    "method": ("m", "#56b6c2"),
    "constructor": ("ƒ", "#56b6c2"),
    "property": ("p", "#d19a66"),
    "field": ("f", "#d19a66"),
    "variable": ("v", "#d19a66"),
    "constant": ("C", "#d19a66"),
    "type": ("T", "#e5c07b"),
    "macro": ("#", "#c678dd"),
}
SYMBOL_FALLBACK = ("•", "#8b93a5")


class SymbolOutline(QTreeWidget):
    """Outline of the active file, from :meth:`IDEService.go_to_symbol`.

    Rows are grouped by *top level* symbol: a module-level ``def``/``class``
    becomes a root item and everything it encloses (methods, nested functions,
    constants) is nested underneath it, using the dotted ``qualified_name`` the
    extractor already produces.

    A click emits :attr:`navigateRequested`; the owning widget decides how to
    move the caret so this stays a pure presentation class.
    """

    navigateRequested = Signal(str, int)  # (path, line)

    ROLE_LINE = Qt.ItemDataRole.UserRole
    ROLE_KIND = Qt.ItemDataRole.UserRole + 1
    ROLE_QUALIFIED = Qt.ItemDataRole.UserRole + 2

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._path = ""
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setIndentation(12)
        self.itemActivated.connect(self._on_activated)
        self.itemClicked.connect(self._on_activated)
        self.setToolTip("Symbols in the active file - click one to jump to it")

    # ------------------------------------------------------------------ service
    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    @property
    def path(self) -> str:
        """Path the tree currently describes."""
        return self._path

    @property
    def symbol_count(self) -> int:
        return sum(1 + item.childCount() for item in self._walk())

    def _walk(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            out.append(item)
            stack.extend(item.child(i) for i in range(item.childCount()))
        return out

    # ------------------------------------------------------------------ display
    def show_path(self, path: str, *, refresh: bool = False) -> int:
        """Rebuild for *path*.  Returns the number of top-level symbols.

        ``refresh=True`` forces a re-extraction instead of trusting the cached
        index - used after a save, when the cache may be behind the buffer.
        """
        self._path = str(path or "")
        self.clear()
        if not self._path or self._service is None:
            return 0
        try:
            rows = self._service.go_to_symbol(self._path, refresh=refresh) or []
        except ECCError as exc:
            _log.debug("outline.symbols_failed path=%s error=%s", self._path, exc)
            _error(exc.message)
            rows = []
        except ValueError as exc:  # pragma: no cover - defensive
            _log.debug("outline.symbols_invalid path=%s error=%s", self._path, exc)
            rows = []
        self._populate(rows)
        return self.topLevelItemCount()

    def _populate(self, rows: list[dict[str, Any]]) -> None:
        """Group *rows* into a two-level tree keyed by qualified name."""
        tops: dict[str, QTreeWidgetItem] = {}
        for row in sorted(rows, key=lambda item: int(item.get("line") or 0)):
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            qualified = str(row.get("qualified_name") or name)
            line = int(row.get("line") or 1)
            item = self._make_item(row, name, line, qualified)
            parent_key, _, leaf = qualified.rpartition(".")
            parent = tops.get(parent_key) if parent_key else None
            if parent is None:
                # Top-level (or an orphan whose parent was not extracted).
                self.addTopLevelItem(item)
                tops[qualified] = item
                if parent_key:
                    # Remember it under its own key so a later child attaches.
                    tops[qualified] = item
            else:
                parent.addChild(item)
                if leaf and leaf not in tops:
                    tops[qualified] = item

    def _make_item(
        self, row: dict[str, Any], name: str, line: int, qualified: str
    ) -> QTreeWidgetItem:
        kind = str(row.get("kind") or "")
        glyph, colour = SYMBOL_STYLES.get(kind, SYMBOL_FALLBACK)
        item = QTreeWidgetItem([name])
        item.setIcon(0, icon(glyph, colour))
        item.setData(0, self.ROLE_LINE, line)
        item.setData(0, self.ROLE_KIND, kind)
        item.setData(0, self.ROLE_QUALIFIED, qualified)
        detail = str(row.get("signature") or "")
        tip = f"{qualified}  -  line {line}"
        if detail:
            tip += f"\n{detail}"
        item.setToolTip(0, elide(tip, 400))
        return item

    def clear_outline(self) -> None:
        self._path = ""
        self.clear()

    # ------------------------------------------------------------------- events
    def _on_activated(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        if item is None:
            return
        line = item.data(0, self.ROLE_LINE)
        path = str(item.data(0, self.ROLE_QUALIFIED) and self._path or "")
        if not path:
            path = self._path
        try:
            self.navigateRequested.emit(path, int(line or 1))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            _log.debug("outline.bad_line value=%r", line)

    def highlight_line(self, line: int) -> None:
        """Select and reveal the item starting at *line*, when there is one."""
        for item in self._walk():
            if int(item.data(0, self.ROLE_LINE) or 0) == int(line):
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return


# ======================================================================= search


class SearchPanel(QWidget):
    """Multi-file find & replace.

    The query widgets are deliberately dumb: every decision (which files, which
    matches, how many) belongs to :meth:`IDEService.search_in_files` and
    :meth:`IDEService.replace_all`, which are bounded and headless.

    Searching and replacing run through :class:`ecc.core.qt.Worker` so a search
    across a large tree never freezes the shell; the busy bar and the elapsed
    label are the only feedback the user needs.
    """

    openRequested = Signal(str, int)  # (path, line)
    replacedAll = Signal(object)  # ReplaceSummary
    #: (path, new_text) after a single-file replace touched a live buffer.
    bufferChanged = Signal(str, str)
    statusMessage = Signal(str)

    ROLE_HIT = Qt.ItemDataRole.UserRole

    #: Hard ceiling handed to the service; the panel shows "N of M".
    MAX_RESULTS = 1000

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._roots: list[str] = []
        self._worker: Worker | None = None
        self._busy = False
        self._hits: list[SearchHit] = []
        self.current_file = ""

        # -- query row
        self.query = QLineEdit()
        self.query.setPlaceholderText("Find…")
        self.query.setClearButtonEnabled(True)
        self.query.returnPressed.connect(lambda: self.find())

        self.case_box = QCheckBox("Match case")
        self.word_box = QCheckBox("Whole word")
        self.regex_box = QCheckBox("Regex")
        self.regex_box.setToolTip("Treat the query as a regular expression")

        self.glob = QLineEdit()
        self.glob.setPlaceholderText("Include, e.g. *.py")
        self.glob.setClearButtonEnabled(True)
        self.glob.setToolTip("Restrict the search to matching file names")

        self.mode_button = QToolButton()
        self.mode_button.setText("Replace")
        self.mode_button.setCheckable(True)
        self.mode_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mode_button.setIcon(icon("edit-find-replace"))
        self.mode_button.toggled.connect(self.set_replace_mode)

        self.find_button = QPushButton(icon("edit-find"), " Find All")
        self.find_button.clicked.connect(lambda: self.find())

        self.replace_field = QLineEdit()
        self.replace_field.setPlaceholderText("Replace with…")
        self.replace_field.returnPressed.connect(lambda: self.replace_all())
        self.replace_field.setVisible(False)

        self.replace_button = QPushButton(icon("edit-undo"), " Replace All")
        self.replace_button.clicked.connect(lambda: self.replace_all())
        self.replace_button.setVisible(False)

        self.file_button = QPushButton(icon("document-save"), " Replace in File")
        self.file_button.clicked.connect(lambda: self.replace_in_file())
        self.file_button.setVisible(False)
        self.file_button.setToolTip("Replace only inside the active editor")

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.setFixedWidth(120)
        self.busy.setVisible(False)

        self.summary = QLabel("No search yet")
        self.summary.setObjectName("searchSummary")

        self.results = QTreeWidget()
        self.results.setColumnCount(2)
        self.results.setHeaderLabels(["File", "Match"])
        self.results.setUniformRowHeights(True)
        self.results.setRootIsDecorated(True)
        self.results.setAlternatingRowColors(False)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results.itemActivated.connect(self._on_result_activated)
        self.results.itemClicked.connect(self._on_result_activated)

        query_row = QHBoxLayout()
        query_row.setContentsMargins(0, 0, 0, 0)
        query_row.setSpacing(4)
        query_row.addWidget(self.query, 1)
        query_row.addWidget(self.case_box)
        query_row.addWidget(self.word_box)
        query_row.addWidget(self.regex_box)
        query_row.addWidget(self.glob)
        query_row.addWidget(self.mode_button)
        query_row.addWidget(self.find_button)

        replace_row = QHBoxLayout()
        replace_row.setContentsMargins(0, 0, 0, 0)
        replace_row.setSpacing(4)
        replace_row.addWidget(self.replace_field, 1)
        replace_row.addWidget(self.replace_button)
        replace_row.addWidget(self.file_button)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(6)
        footer.addWidget(self.summary, 1)
        footer.addWidget(self.busy)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addLayout(query_row)
        layout.addLayout(replace_row)
        layout.addWidget(self.results, 1)
        layout.addLayout(footer)

    # ------------------------------------------------------------------ service
    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    def set_roots(self, roots: str | Path | list[str] | None) -> None:
        """Point the search at *roots* (defaults to the project root)."""
        if roots is None:
            root = self._service.project_root if self._service else None
            self._roots = [str(root)] if root else []
        elif isinstance(roots, (str, Path)):
            self._roots = [str(roots)]
        else:
            self._roots = [str(item) for item in roots]

    @property
    def roots(self) -> list[str]:
        return list(self._roots)

    @property
    def hits(self) -> list[SearchHit]:
        """The most recent result set."""
        return list(self._hits)

    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_replace_mode(self, enabled: bool) -> None:
        """Show/hide the replace widgets; ``Find`` also works in replace mode."""
        self.replace_field.setVisible(bool(enabled))
        self.replace_button.setVisible(bool(enabled))
        self.file_button.setVisible(bool(enabled))
        self.mode_button.setChecked(bool(enabled))
        if enabled:
            self.replace_field.setFocus()
        else:
            self.query.setFocus()

    def focus_query(self, prefill: str = "") -> None:
        """Raise the panel and put the caret in the query field."""
        if prefill:
            self.query.setText(prefill)
        self.show()
        self.query.setFocus()
        self.query.selectAll()

    # ------------------------------------------------------------------ searching
    def _options(self) -> dict[str, Any]:
        include = self.glob.text().strip()
        return {
            "regex": self.regex_box.isChecked(),
            "case_sensitive": self.case_box.isChecked(),
            "whole_word": self.word_box.isChecked(),
            "include_glob": include or None,
            "max_results": self.MAX_RESULTS,
        }

    def _search_roots(self) -> list[str]:
        """Directories to search, or ``[]`` when there is nowhere safe to look.

        Deliberately **never** falls back to ``Path.cwd()``: a project-wide
        *replace* writes to disk, and "the process happened to be started in
        the user's home directory" is not consent to rewrite it.  With no roots
        the panel refuses instead.
        """
        if self._roots:
            return [root for root in self._roots if root]
        if self._service is not None and self._service.project_root:
            return [str(self._service.project_root)]
        return []

    def _search_task(
        self, roots: list[str], query: str, options: dict[str, Any]
    ) -> tuple[list[SearchHit], float]:
        """Runs on a worker thread: time the service call, return the hits."""
        started = time.perf_counter()
        assert self._service is not None  # guarded by find()
        hits = self._service.search_in_files(roots, query, **options)
        return hits, time.perf_counter() - started

    def find(self) -> None:
        """Run the search off the GUI thread and render the result tree."""
        if self._service is None:
            self.statusMessage.emit("No IDE service available")
            return
        query = self.query.text()
        if not query.strip():
            self.summary.setText("Type something to search for")
            self.statusMessage.emit("Type something to search for")
            return
        if self._busy:
            self.summary.setText("A search is already running…")
            return
        roots = self._search_roots()
        if not roots:
            self.summary.setText("Open a project (or a file) to search in")
            self.statusMessage.emit("No project open - nothing to search")
            return
        self._set_busy(True, "Searching…")
        worker = Worker(self._search_task, roots, query, self._options())
        worker.signals.result.connect(self._on_search_result)
        worker.signals.error.connect(self._on_search_error)
        worker.signals.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        worker.start()

    @Slot(object)
    def _on_search_result(self, payload: object) -> None:
        hits, elapsed = payload if isinstance(payload, tuple) else ([], 0.0)
        self._hits = list(hits)
        self._render_hits(self._hits)
        files = len({hit.path for hit in self._hits})
        suffix = " (limit reached)" if len(self._hits) >= self.MAX_RESULTS else ""
        self.summary.setText(
            f"{len(self._hits)} match(es) in {files} file(s)  -  {elapsed:.2f}s{suffix}"
        )
        self.statusMessage.emit(self.summary.text())

    @Slot(str)
    def _on_search_error(self, message: str) -> None:
        _error(message)
        self.summary.setText(message)
        self.statusMessage.emit(message)

    def _render_hits(self, hits: list[SearchHit]) -> None:
        self.results.clear()
        if not hits:
            return
        grouped: dict[str, list[SearchHit]] = {}
        for hit in hits:
            grouped.setdefault(hit.path, []).append(hit)
        self.results.setColumnWidth(0, 240)
        for path in sorted(grouped):
            rows = grouped[path]
            parent = QTreeWidgetItem([f"{Path(path).name} ({len(rows)})"])
            parent.setIcon(0, icon("text-plain", "#8b93a5"))
            parent.setToolTip(0, path)
            self.results.addTopLevelItem(parent)
            for hit in rows:
                child = QTreeWidgetItem([str(hit.line), hit.preview or hit.text])
                child.setData(0, self.ROLE_HIT, hit)
                child.setIcon(1, icon("edit-find", "#e5c07b"))
                child.setToolTip(1, elide(f"{path}:{hit.line}:{hit.column}", 400))
                parent.addChild(child)
            parent.setExpanded(True)

    # ------------------------------------------------------------------ replacing
    def replace_all(self) -> None:
        """Replace across every root through :meth:`IDEService.replace_all`."""
        if self._service is None:
            return
        find_text = self.query.text()
        if not find_text.strip():
            self.statusMessage.emit("Type something to replace first")
            return
        roots = self._search_roots()
        if not roots:
            self.summary.setText("Open a project (or a file) to replace in")
            self.statusMessage.emit("No project open - refusing to replace")
            return
        replace_text = self.replace_field.text()
        confirm = QMessageBox.question(
            self,
            "Replace all",
            f"Replace “{find_text}” with “{replace_text}” in "
            f"{len(roots)} location(s)?\n\nFiles are written to disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self._set_busy(True, "Replacing…")
        worker = Worker(
            self._replace_task,
            roots,
            find_text,
            replace_text,
            self._options(),
        )
        worker.signals.result.connect(self._on_replace_result)
        worker.signals.error.connect(self._on_search_error)
        worker.signals.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        worker.start()

    def _replace_task(
        self,
        roots: list[str],
        find_text: str,
        replace_text: str,
        options: dict[str, Any],
    ) -> Any:
        """Runs on a worker thread; returns a ``ReplaceSummary``."""
        assert self._service is not None
        return self._service.replace_all(
            roots,
            find_text,
            replace_text,
            regex=options.get("regex", False),
            case_sensitive=options.get("case_sensitive", False),
            whole_word=options.get("whole_word", False),
            include_glob=options.get("include_glob"),
            max_files=self.MAX_RESULTS,
            save=True,
        )

    @Slot(object)
    def _on_replace_result(self, summary: Any) -> None:
        """Render a :class:`ReplaceSummary` - counts plus the changed files."""
        replacements = int(getattr(summary, "replacements", 0) or 0)
        files = list(getattr(summary, "files", []) or [])
        scanned = int(getattr(summary, "scanned", 0) or 0)
        skipped = int(getattr(summary, "skipped", 0) or 0)
        truncated = bool(getattr(summary, "truncated", False))
        text = f"Replaced {replacements} occurrence(s) in {len(files)} file(s) of {scanned}"
        if skipped:
            text += f" (skipped {skipped} too large/unreadable)"
        if truncated:
            text += " - stopped early"
        self.summary.setText(text)
        self.statusMessage.emit(text)

        self.results.clear()
        for item in files:
            path = str(getattr(item, "path", ""))
            count = int(getattr(item, "replacements", 0) or 0)
            error = str(getattr(item, "error", "") or "")
            node = QTreeWidgetItem([f"{Path(path).name} ({count})", error or "replaced"])
            node.setIcon(0, icon("emblem-ok-symbolic" if not error else "dialog-error", "#7ec97e"))
            node.setToolTip(0, path)
            self.results.addTopLevelItem(node)
        self.replacedAll.emit(summary)

    def replace_in_file(self, path: str = "") -> bool:
        """Replace inside one file via :meth:`IDEService.replace_in_file`.

        *path* defaults to :attr:`current_file`, which the owning widget keeps
        pointed at the active tab.  The buffer is **not** saved - the editor
        keeps the result as an unsaved change so the user can inspect it.
        """
        target = path or self.current_file
        if self._service is None or not target:
            self.statusMessage.emit("No file selected to replace in")
            return False
        find_text = self.query.text()
        if not find_text.strip():
            self.statusMessage.emit("Type something to replace first")
            return False
        result = self._service.replace_in_file(
            target,
            find_text,
            self.replace_field.text(),
            regex=self.regex_box.isChecked(),
            case_sensitive=self.case_box.isChecked(),
            whole_word=self.word_box.isChecked(),
            save=False,
        )
        count = int(getattr(result, "replacements", 0) or 0)
        error = str(getattr(result, "error", "") or "")
        text = f"Replaced {count} occurrence(s) in {Path(target).name}"
        if error:
            text = error
        self.summary.setText(text)
        self.statusMessage.emit(text)
        if count and not error:
            self.bufferChanged.emit(target, str(getattr(result, "text", "") or ""))
        return not error and count > 0

    # ------------------------------------------------------------------- helpers
    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = bool(busy)
        self.busy.setVisible(self._busy)
        self.find_button.setEnabled(not self._busy)
        self.replace_button.setEnabled(not self._busy)
        self.file_button.setEnabled(not self._busy)
        if self._busy:
            self.summary.setText(message)
        else:
            # Hold the Worker object until the next run: a QRunnable is
            # auto-deleted by the pool, and its signals must outlive ``run()``.
            self._worker = None

    def _on_result_activated(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        if item is None:
            return
        hit = item.data(0, self.ROLE_HIT)
        if hit is None:
            return
        self.openRequested.emit(hit.path, int(hit.line or 1))

    def dispose(self) -> None:
        """Drop the worker reference; a running search just stops updating."""
        self._worker = None
        self._busy = False
        self._hits = []


# =================================================================== status bar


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


# ============================================================== diff / compare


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


# ============================================================== main widget


class EditorWidget(QWidget):
    """The IDE module view - what ``create_view`` returns.

    Layout::

        toolbar (New File … Run, breadcrumb)
        ┌───────────────┬───────────────────────────────┐
        │ ExplorerPanel │ EditorTabs (tab bar)          │
        │ SymbolOutline │ QStackedWidget of CodeEditor  │
        │ (collapsible) │ SearchPanel (toggleable)      │
        │               │ EditorStatusBar               │
        └───────────────┴───────────────────────────────┘

    Design notes worth keeping in mind before editing:

    * **One :class:`CodeEditor` per open document**, keyed by path, each in its
      own slot of the stacked widget.  Swapping a tab swaps the stack index -
      the editors are never re-created, so folds, undo stacks and the caret
      survive a tab switch.
    * **Buffers live in the service, not the widget.**  Typing is pushed into
      :meth:`IDEService.set_text` on a debounce (a snapshot per keystroke would
      blow the bounded undo stack), and the buffer is always flushed before a
      save, a tab switch or a close.
    * **Tab / Shift+Tab / Ctrl+/ / Ctrl+D** are handled inside
      :meth:`CodeEditor.keyPressEvent` (indent, toggle comment, duplicate
      line).  :meth:`_editor_event_filter` adds only the keys ``CodeEditor``
      does not cover - plain ``Alt+Up/Down`` and ``Alt+Shift+Tab``.
    * **Search never blocks.**  :class:`SearchPanel` runs the service call on a
      :class:`ecc.core.qt.Worker` and only touches widgets from its signals.
    """

    #: How long typing is collected before the buffer reaches the service.
    SYNC_DEBOUNCE_MS = 400

    statusMessage = Signal(str)
    fileOpened = Signal(str)

    def __init__(
        self,
        container: Any,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service: IDEService = (
            container.require("ide") if container is not None else IDEService(None, events)
        )
        self._subscriptions: list[Any] = []
        self._editors: dict[str, CodeEditor] = {}
        self._diagnostics: dict[str, list[Any]] = {}
        self._active = ""
        self._opening = False
        self._disposed = False

        # ------------------------------------------------------------- toolbar
        self.toolbar = QToolBar(self)
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toolbar.addAction(self._action("New File", self.new_file, "document-new"))
        self.toolbar.addAction(self._action("New Folder", self.new_folder, "folder-new"))
        self.toolbar.addSeparator()
        self.toolbar.addAction(self._action("Save", self.save_current, "document-save", "Ctrl+S"))
        self.toolbar.addAction(
            self._action("Save All", self.save_all, "document-save-all", "Ctrl+Shift+S")
        )
        self.toolbar.addAction(self._action("Close", self.close_current, "window-close", "Ctrl+W"))
        self.toolbar.addSeparator()
        self.toolbar.addAction(self._action("Find", self.find_in_file, "edit-find", "Ctrl+F"))
        self.toolbar.addAction(
            self._action("Find in Files", self.find_in_files, "edit-find", "Ctrl+Shift+F")
        )
        self.toolbar.addAction(self._action("Go to Line", self.go_to_line, "go-down", "Ctrl+G"))
        self.toolbar.addAction(self._action("Format", self.format_current, "preferences-desktop"))
        self.toolbar.addAction(self._action("Run", self.run_current, "media-play", "Ctrl+Return"))

        self.sidebar_toggle = QAction("Explorer", self)
        self.sidebar_toggle.setCheckable(True)
        self.sidebar_toggle.setChecked(True)
        self.sidebar_toggle.setIcon(icon("view-list", "#8b93a5"))
        self.sidebar_toggle.toggled.connect(self._on_sidebar_toggled)
        self.toolbar.addAction(self.sidebar_toggle)

        self.recent_button = QToolButton(self)
        self.recent_button.setText("Recent")
        self.recent_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.recent_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.recent_button.setIcon(icon("document-open-recent"))
        self.recent_menu = QMenu(self.recent_button)
        self.recent_button.setMenu(self.recent_menu)
        self.recent_menu.aboutToShow.connect(self.refresh_recent)
        self.toolbar.addWidget(self.recent_button)

        self.breadcrumb = QLabel("")
        self.breadcrumb.setObjectName("ideBreadcrumb")
        self.breadcrumb.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        # ------------------------------------------------------------- sidebar
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter files…")
        self.filter_edit.setClearButtonEnabled(True)

        self.explorer = ExplorerPanel(self.service, self)
        self.outline = SymbolOutline(self.service, self)

        self.filter_edit.textChanged.connect(self.explorer.set_filter)
        self.explorer.openRequested.connect(self.open_path)
        self.explorer.statusMessage.connect(self.statusMessage)
        self.outline.navigateRequested.connect(self.goto_path_line)

        sidebar = QWidget(self)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(2)
        sidebar_layout.addWidget(self.filter_edit)
        sidebar_layout.addWidget(self.explorer, 1)
        sidebar_layout.addWidget(self.outline, 1)
        self._sidebar = sidebar

        # --------------------------------------------------------------- right
        self.tabs = EditorTabs(self)
        self.stack = QStackedWidget(self)

        self.search = SearchPanel(self.service, self)
        self.search.setVisible(False)
        self.search.openRequested.connect(self._open_hit)
        self.search.statusMessage.connect(self.statusMessage)
        self.search.replacedAll.connect(self._on_replaced_all)
        self.search.bufferChanged.connect(self._on_buffer_changed)

        self.status_bar = EditorStatusBar(self.service, events, self)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.tabs)
        right_layout.addWidget(self.stack, 1)
        right_layout.addWidget(self.search)
        right_layout.addWidget(self.status_bar)
        self._right = right

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(sidebar)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.setSizes([280, 900])

        # -------------------------------------------------------------- banner
        self.banner = QFrame(self)
        self.banner.setObjectName("ideConflictBanner")
        self.banner.setVisible(False)
        self.banner_label = QLabel("", self.banner)
        self.banner_reload = QPushButton("Reload", self.banner)
        self.banner_keep = QPushButton("Keep mine", self.banner)
        self.banner_compare = QPushButton("Compare", self.banner)
        self.banner_dismiss = QPushButton("Dismiss", self.banner)
        self.banner_reload.clicked.connect(lambda: self._resolve_conflict("disk"))
        self.banner_keep.clicked.connect(lambda: self._resolve_conflict("buffer"))
        self.banner_compare.clicked.connect(self._compare_conflict)
        self.banner_dismiss.clicked.connect(lambda: self.banner.setVisible(False))
        banner_layout = QHBoxLayout(self.banner)
        banner_layout.setContentsMargins(8, 2, 8, 2)
        banner_layout.setSpacing(6)
        banner_layout.addWidget(self.banner_label, 1)
        for button in (self.banner_reload, self.banner_keep, self.banner_compare):
            banner_layout.addWidget(button)
        banner_layout.addWidget(self.banner_dismiss)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.banner)
        layout.addWidget(self.splitter, 1)

        # ----------------------------------------------------------- wiring
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs.closeRequested.connect(self._on_tab_close_requested)
        self.tabs.contextActionRequested.connect(self._on_tab_context_action)

        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(self.SYNC_DEBOUNCE_MS)
        self._sync_timer.timeout.connect(self._flush_buffer)

        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(WATCH_INTERVAL_MS)
        self._watch_timer.timeout.connect(self._poll_watches)
        self._watch_timer.start()

        self._install_shortcuts()
        self._connect_bus(events)
        self._register_commands()
        self.explorer.refresh()
        self.refresh_recent()
        self.search.set_roots(None)

    # ============================================================== small parts

    def _action(
        self,
        text: str,
        handler: Any,
        icon_name: str = "",
        shortcut: str = "",
        tip: str = "",
    ) -> QAction:
        action = make_action(
            text,
            handler,
            shortcut=shortcut,
            icon_name=icon_name,
            parent=self,
            tip=tip or text,
        )
        # WidgetWithChildren keeps the shortcut working while the caret is in
        # the editor, without stealing it from a sibling module's view.
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.addAction(action)
        return action

    def _install_shortcuts(self) -> None:
        """Editor-scoped keys that :class:`CodeEditor` does not handle itself."""
        for name, shortcut, delta in (
            ("Move line up", "Alt+Up", -1),
            ("Move line down", "Alt+Down", 1),
        ):
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.triggered.connect(lambda _checked=False, d=delta: self._move_lines(d))
            self.addAction(action)

    def _connect_bus(self, events: EventBus) -> None:
        # Handles are kept so dispose() can drop *only* this widget's listeners.
        self._subscriptions = [
            events.subscribe(Topic.FILE_OPENED, self._on_file_opened),
            events.subscribe(Topic.FILE_CLOSED, self._on_file_closed),
            events.subscribe(Topic.FILE_CHANGED_ON_DISK, self._on_disk_change),
            events.subscribe(Topic.CODE_RUN_FINISHED, self._on_run_finished),
            events.subscribe(Topic.PROJECT_CHANGED, self._on_project_changed),
        ]

    def _register_commands(self) -> None:
        """Offer the main editor actions in the command palette."""
        registry = self.container.get("commands") if self.container is not None else None
        if not isinstance(registry, CommandRegistry):
            return
        entries = (
            ("ide.file.new", "File: New", self.new_file, "Ctrl+N"),
            ("ide.file.save", "File: Save", self.save_current, "Ctrl+S"),
            ("ide.file.save_all", "File: Save all", self.save_all, "Ctrl+Shift+S"),
            ("ide.file.close", "File: Close", self.close_current, "Ctrl+W"),
            ("ide.search.files", "Search: in files", self.find_in_files, "Ctrl+Shift+F"),
            ("ide.editor.format", "Editor: Format", self.format_current, ""),
            ("ide.editor.run", "Editor: Run", self.run_current, "Ctrl+Return"),
        )
        for command_id, title, handler, shortcut in entries:
            registry.register(
                Command(
                    id=command_id,
                    title=title,
                    handler=handler,
                    category="IDE",
                    shortcut=shortcut,
                    icon="✎",
                )
            )

    # ============================================================== documents

    @property
    def current_editor(self) -> CodeEditor | None:
        """The editor of the active tab, or ``None``."""
        return self._editors.get(self._active)

    @property
    def current_path(self) -> str:
        return self._active

    @property
    def open_paths(self) -> list[str]:
        return [path for path in self.tabs.paths if path]

    def editor_for(self, path: str) -> CodeEditor | None:
        return self._editors.get(str(path))

    def open_path(self, path: str, *, line: int = 0) -> bool:
        """Open *path* in a tab (via the service) and focus it."""
        if not path:
            return False
        key = str(Path(path).expanduser())
        if self._opening:  # guard against our own FILE_OPENED re-entry
            return key in self._editors
        existing = self._editors.get(key)
        if existing is not None:
            self.activate_path(key)
            if line:
                existing.go_to_line(line)
            return True

        self._opening = True
        try:
            document = self.service.read(key)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        finally:
            self._opening = False

        editor = CodeEditor(
            self.stack,
            config=config_or_none(self.service),
            service=self.service,
            path=document.key,
        )
        editor.set_text_silently(document.text)
        editor.installEventFilter(self)
        editor.cursorMoved.connect(
            lambda line_no, column, key=document.key: self._on_cursor_moved(key, line_no, column)
        )
        # ``cursorPositionChanged`` does not fire when only the *selection*
        # grows around a stationary caret, so the status bar needs this too.
        editor.selectionChanged.connect(
            lambda key=document.key: self._on_selection_changed(key)
        )
        editor.dirtyChanged.connect(
            lambda dirty, key=document.key: self._on_dirty_changed(key, dirty)
        )
        editor.textChanged.connect(lambda key=document.key: self._on_text_changed(key))
        editor.statusMessage.connect(self.statusMessage)
        editor.runRequested.connect(self.run_current)
        editor.problemsChanged.connect(
            lambda _count, key=document.key: self._refresh_status_problems(key)
        )
        self._editors[document.key] = editor
        self.stack.addWidget(editor)

        index = self.tabs.add_document(document.key, document.name, document.key)
        self.tabs.set_modified(index, document.dirty)
        self.service.watch(document.key)
        self.activate_path(document.key)
        if line:
            editor.go_to_line(line)
        self._refresh_diagnostics(document.key)
        self.statusMessage.emit(f"Opened {document.name}")
        self.fileOpened.emit(document.key)
        return True

    def activate_path(self, path: str) -> bool:
        """Bring the tab for *path* to the front without reloading it."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        self._flush_buffer()
        self._active = key
        index = self.tabs.index_of(key)
        if index >= 0 and index != self.tabs.currentIndex():
            self.tabs.setCurrentIndex(index)
        self.stack.setCurrentWidget(editor)
        document = self.service.peek(key)
        self.status_bar.set_document(key, document.language, document.dirty)
        self.status_bar.set_indent(editor.indent_text, editor.tab_width)
        self.status_bar.set_problems(self._diagnostics.get(key, []))
        self.status_bar.update_cursor(
            editor.cursor_line(), editor.cursor_column(), editor.selected_characters()
        )
        self.outline.show_path(key)
        self._set_breadcrumb(key)
        self.explorer.set_current_path(key)
        self.search.current_file = key
        return True

    def goto_path_line(self, path: str, line: int) -> bool:
        """Outline navigation: open *path* (if needed) and jump to *line*."""
        if not self.open_path(path):
            return False
        editor = self.current_editor
        if editor is None:
            return False
        editor.go_to_line(line)
        editor.setFocus()
        return True

    def close_path(self, path: str, *, force: bool = False) -> bool:
        """Close a tab.  A dirty buffer asks first unless *force*."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        if editor.is_dirty and not force:
            choice = self._confirm_discard(key)
            if choice is None:
                return False
            if choice == "save" and not self.save_path(key):
                return False
        self._flush_buffer(path=key)
        index = self.tabs.index_of(key)
        if index >= 0:
            self.tabs.remove_document(index)
        self.stack.removeWidget(editor)
        editor.removeEventFilter(self)
        editor.setParent(None)
        editor.deleteLater()
        self._editors.pop(key, None)
        self._diagnostics.pop(key, None)
        self.service.close(key, force=True)
        if self._active == key:
            self._active = ""
            remaining = self.open_paths
            if remaining:
                self.activate_path(remaining[-1])
            else:
                self.outline.clear_outline()
                self.status_bar.set_document("", "")
                self._set_breadcrumb("")
        self.statusMessage.emit(f"Closed {Path(key).name}")
        return True

    def close_current(self) -> bool:
        if not self._active:
            return False
        return self.close_path(self._active)

    def save_path(self, path: str) -> bool:
        """Write one buffer through :meth:`IDEService.save`."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        text = editor.toPlainText()
        try:
            document = self.service.save(key, text)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            if exc.context.get("conflict"):
                self._show_conflict_banner(key, "modified")
            return False
        # Re-lex only when the path actually changed: ``rehighlight()`` emits
        # ``textChanged``, which would immediately re-dirty a buffer we just
        # cleaned.  The order here matters - clear the flag *after* re-lexing.
        if editor.file_path != document.key:
            editor.set_file_path(document.key)
        editor.set_dirty(False)
        index = self.tabs.index_of(key)
        if index >= 0:
            self.tabs.set_modified(index, False)
        if self._active == key:
            self.status_bar.set_modified(False)
        self.outline.show_path(key, refresh=True)
        self._refresh_diagnostics(key, refresh=True)
        self.statusMessage.emit(f"Saved {document.name}")
        return True

    def save_current(self) -> bool:
        if not self._active:
            return False
        return self.save_path(self._active)

    def save_all(self) -> int:
        """Save every dirty tab; returns how many were written."""
        saved = 0
        for path in self.open_paths:
            editor = self._editors.get(path)
            if editor is None or not editor.is_dirty:
                continue
            if self.save_path(path):
                saved += 1
        if not saved:
            self.statusMessage.emit("Nothing to save")
        return saved

    # ============================================================ file commands

    def new_file(self) -> str:
        """Create a file next to the active one (or in the project root)."""
        directory = str(self.service.project_root or "")
        if self._active:
            directory = str(Path(self._active).parent)
        path = self.explorer.new_file(directory)
        if path:
            self.open_path(path)
        return path

    def new_folder(self) -> str:
        directory = str(self.service.project_root or "")
        if self._active:
            directory = str(Path(self._active).parent)
        return self.explorer.new_folder(directory)

    def refresh_recent(self) -> None:
        """Rebuild the recent-files list from the service."""
        self.recent_menu.clear()
        try:
            rows = self.service.recent_files(15)
        except ECCError as exc:
            _log.debug("ide.recent_failed error=%s", exc)
            rows = []
        if not rows:
            action = self.recent_menu.addAction("No recent files")
            action.setEnabled(False)
            return
        for row in rows:
            path = str(row.get("path", ""))
            if not path:
                continue
            exists = bool(row.get("exists", True))
            label = str(row.get("name") or Path(path).name)
            action = self.recent_menu.addAction(label if exists else f"{label} (missing)")
            action.setToolTip(path)
            action.setEnabled(exists)
            action.triggered.connect(lambda _checked=False, p=path: self.open_path(p))

    def refresh_explorer(self) -> None:
        self.explorer.refresh()

    # =========================================================== edit commands

    def find_in_file(self) -> None:
        """``Ctrl+F`` - scope the search panel to the active file."""
        self.search.set_roots(self._active or None)
        selection = self.current_editor.textCursor().selectedText() if self.current_editor else ""
        prefill = "" if PARAGRAPH_SEPARATOR in selection else selection
        self.search.focus_query(prefill)

    def find_in_files(self) -> None:
        """``Ctrl+Shift+F`` - search the whole project."""
        self.search.set_roots(None)
        self.search.focus_query()

    def toggle_search(self, visible: bool | None = None) -> None:
        show = not self.search.isVisible() if visible is None else bool(visible)
        self.search.setVisible(show)
        if show:
            self.search.query.setFocus()

    def go_to_line(self) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.go_to_line_prompt()

    def format_current(self) -> bool:
        """Format through :meth:`IDEService.format_code`."""
        editor = self.current_editor
        if editor is None or not self._active:
            return False
        try:
            result = self.service.format_code(self._active, editor.toPlainText())
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        if getattr(result, "changed", False):
            swap_editor_text(editor, result.text, dirty=True)
            self.service.set_text(self._active, result.text, dirty=True)
            self._on_dirty_changed(self._active, True)
        tool = getattr(result, "tool", "none")
        reason = str(getattr(result, "reason", "") or "")
        self.statusMessage.emit(
            f"Formatted with {tool}" if not reason else f"{tool}: {reason}"
        )
        self.outline.show_path(self._active, refresh=True)
        return bool(getattr(result, "changed", False))

    def run_current(self) -> None:
        """Run the active file through the execution service, off-thread.

        The execution module owns running; the IDE only asks for it through the
        container so the two never import each other.  When no execution
        service is registered the request goes out on the bus instead.
        """
        editor = self.current_editor
        path = self._active
        if editor is None or not path:
            self.statusMessage.emit("Open a file before running")
            return
        self._flush_buffer()
        execution = self.container.get("execution") if self.container is not None else None
        if execution is None:
            self.events.publish(Topic.COMMAND_REQUESTED, command="ide.run", path=path)
            return
        worker = Worker(self._run_job, execution, path)
        worker.signals.error.connect(self._on_run_error)
        worker.signals.finished.connect(lambda: self._refresh_diagnostics(path))
        worker.start()

    @staticmethod
    def _run_job(execution: Any, path: str) -> Any:
        """Runs on a worker thread - ``run_file`` blocks on a subprocess."""
        return execution.run_file(path)

    # ================================================================ keyboard

    def eventFilter(self, obj: QObject, event: Any) -> bool:  # noqa: N802 - Qt API
        """Add the line-movement keys ``CodeEditor`` does not implement.

        ``CodeEditor`` maps ``Ctrl+Alt+Up/Down``; the muscle memory key in every
        other editor is plain ``Alt+Up/Down``, so it is handled here instead of
        duplicating that code.  Everything else falls through untouched.
        """
        if obj not in self._editors.values():
            return False
        if event.type() != QEvent.Type.KeyPress:
            return False
        key = event.key()
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if not alt or ctrl:
            return False
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            obj.move_lines(-1 if key == Qt.Key.Key_Up else 1)
            return True
        if key in (Qt.Key.Key_Backtab, Qt.Key.Key_Tab):
            obj.unindent_block()
            return True
        return False

    def _move_lines(self, delta: int) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.move_lines(delta)

    # ================================================================= signals

    def _on_text_changed(self, path: str) -> None:
        """Keystroke: repaint the tab dot now, push text to the service soon."""
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, True)
        if path == self._active:
            self.status_bar.set_modified(True)
        self._sync_timer.start()

    def _on_dirty_changed(self, path: str, dirty: bool) -> None:
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, dirty)
        if path == self._active:
            self.status_bar.set_modified(dirty)
        try:
            self.service.mark_dirty(path, dirty)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.mark_dirty_failed path=%s error=%s", path, exc)

    def _on_cursor_moved(self, path: str, line: int, column: int) -> None:
        if path != self._active:
            return
        editor = self.current_editor
        selected = editor.selected_characters() if editor is not None else 0
        self.status_bar.update_cursor(
            line, column, selected, modified=bool(editor and editor.is_dirty)
        )
        try:
            self.service.set_cursor(path, line, column)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.set_cursor_failed path=%s error=%s", path, exc)

    def _on_selection_changed(self, path: str) -> None:
        """Refresh only the selection-size field of the status bar."""
        if path != self._active:
            return
        editor = self.current_editor
        if editor is None:
            return
        self.status_bar.update_cursor(
            editor.cursor_line(),
            editor.cursor_column(),
            editor.selected_characters(),
            modified=editor.is_dirty,
        )

    def _on_tab_changed(self, index: int) -> None:
        path = self.tabs.path_at(index)
        if path and path != self._active:
            self.activate_path(path)

    def _on_tab_close_requested(self, index: int) -> None:
        path = self.tabs.path_at(index)
        if path:
            self.close_path(path)

    def _on_tab_context_action(self, action: str, index: int) -> None:
        if action == "copy":
            path = self.tabs.path_at(index)
            if path:
                self.service.clipboard_copy(path)
            return
        targets: list[str]
        if action == "all":
            targets = self.open_paths
        elif action == "others":
            keep = self.tabs.path_at(index)
            targets = [path for path in self.open_paths if path != keep]
        elif action == "right":
            targets = self.tabs.paths[index + 1 :]
        else:
            return
        for path in list(targets):
            if not self.close_path(path):
                break

    def _on_sidebar_toggled(self, visible: bool) -> None:
        self._sidebar.setVisible(bool(visible))
        if visible:
            self.splitter.setSizes([280, max(self.width() - 280, 200)])

    def _open_hit(self, path: str, line: int) -> None:
        """A search result was clicked: open the file and select the line."""
        if not self.open_path(path):
            return
        editor = self.current_editor
        if editor is None:
            return
        editor.go_to_line(line)
        block = editor.document().findBlockByNumber(max(int(line) - 1, 0))
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.select(QTextCursor.SelectionType.LineUnderCursor)
            editor.setTextCursor(cursor)
        editor.setFocus()

    def _on_replaced_all(self, summary: Any) -> None:
        """A project-wide replace rewrote files - refresh what we have open."""
        for item in getattr(summary, "files", []) or []:
            path = str(getattr(item, "path", ""))
            editor = self._editors.get(path)
            if editor is None:
                continue
            text = str(getattr(item, "text", "") or "")
            saved = bool(getattr(item, "saved", False))
            if text:
                swap_editor_text(editor, text, dirty=not saved)
                self.service.set_text(path, text, dirty=not saved)
            if saved and self.service.has_conflict(path):
                # The replace wrote this file through the service, but the
                # service's disk watch still holds the pre-replace checksum.
                # Re-baseline it, otherwise the next poll reports *our own*
                # write as an external change and shows a bogus banner.
                try:
                    self.service.resolve_conflict(path, keep="disk")
                except ECCError as exc:  # pragma: no cover - buffer is open
                    _log.debug("ide.rebaseline_failed path=%s error=%s", path, exc)

    def _on_buffer_changed(self, path: str, text: str) -> None:
        """A single-file replace rewrote an open buffer - repaint it."""
        editor = self._editors.get(path)
        if editor is None or not text:
            return
        swap_editor_text(editor, text, dirty=True)
        self.service.set_text(path, text, dirty=True)
        self._on_dirty_changed(path, True)

    def _on_disk_change(self, event: Any) -> None:
        """``poll_watches`` noticed the file moving under us.

        A *clean* buffer has already been reloaded from disk by the service, so
        the editor only needs repainting.  A *dirty* buffer is left alone and
        the user gets the Reload / Keep mine / Compare banner instead - their
        typing always wins.
        """
        path = str(event.get("path", ""))
        editor = self._editors.get(path)
        if editor is None:
            return
        if event.get("conflict"):
            self._show_conflict_banner(path, str(event.get("kind", "modified")))
            return
        document = self.service.peek(path)
        if document.text != editor.toPlainText():
            swap_editor_text(editor, document.text, dirty=False)
            editor.set_dirty(False)
            index = self.tabs.index_of(path)
            if index >= 0:
                self.tabs.set_modified(index, False)
            self.outline.show_path(path)
            if path == self._active:
                self.status_bar.set_modified(False)
                self.statusMessage.emit(f"{Path(path).name} reloaded from disk")

    def _on_file_opened(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if path and path not in self._editors and not self._disposed:
            self.open_path(path)

    def _on_file_closed(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if path and path in self._editors:
            self.close_path(path, force=True)

    def _on_run_error(self, message: str) -> None:
        """A run worker failed (no toolchain, sandbox refusal, crash)."""
        _error(f"run failed: {message}")
        self.statusMessage.emit(f"Run failed: {message}")
        self.status_bar.set_run_result(f"run failed: {message}", "#f2777a")

    def _on_run_finished(self, event: Any) -> None:
        """Refresh diagnostics after a run - a syntax error is the point."""
        path = self._active
        status = str(event.get("status", "ok"))
        if status != "ok":
            self.statusMessage.emit(f"Run finished: {event.get('message') or status}")
        if path:
            self._refresh_diagnostics(path)

    def _on_project_changed(self, _event: Any = None) -> None:
        self.explorer.refresh()
        self.search.set_roots(None)
        self.refresh_recent()
        if not self._active:
            self.status_bar.set_document("", "")

    # ================================================================ services

    def _flush_buffer(self, path: str = "") -> None:
        """Push the editor text of *path* (default: the active one) to the service."""
        self._sync_timer.stop()
        key = path or self._active
        editor = self._editors.get(key)
        if editor is None:
            return
        try:
            self.service.set_text(key, editor.toPlainText(), dirty=editor.is_dirty)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.sync_failed path=%s error=%s", key, exc)

    def _refresh_diagnostics(
        self, path: str, *, refresh: bool = False
    ) -> None:
        """Syntax-check a buffer on a worker and paint the squiggles."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return
        if refresh:
            self.outline.show_path(key, refresh=True)
        worker = Worker(self._check_job, self.service, key, editor.toPlainText())
        worker.signals.result.connect(lambda items, k=key: self._apply_diagnostics(k, items))
        worker.signals.error.connect(lambda message: _error(f"check failed: {message}"))
        worker.start()

    @staticmethod
    def _check_job(service: IDEService, path: str, text: str) -> list[Any]:
        """Runs on a worker thread - ``py_compile`` spawns a subprocess."""
        return service.check_file(path, text)

    def _apply_diagnostics(self, path: str, diagnostics: Any) -> None:
        items = list(diagnostics or [])
        self._diagnostics[path] = items
        editor = self._editors.get(path)
        if editor is not None:
            editor.set_diagnostics(items)
        self._refresh_status_problems(path)

    def _refresh_status_problems(self, path: str) -> None:
        if path == self._active:
            self.status_bar.set_problems(self._diagnostics.get(path, []))

    def _poll_watches(self) -> None:
        """Ask the service whether any open file changed under us."""
        if self._disposed:
            return
        try:
            self.service.poll_watches()
        except ECCError as exc:  # pragma: no cover - defensive
            _log.debug("ide.poll_failed error=%s", exc)

    # =============================================================== conflicts

    def _show_conflict_banner(self, path: str, kind: str = "modified") -> None:
        """Offer Reload / Keep mine / Compare for an externally changed file."""
        editor = self._editors.get(str(path))
        self.banner_label.setText(
            f"{Path(str(path)).name} changed on disk ({kind})."
            " Reload to take the file, or keep your buffer."
        )
        self.banner_reload.setEnabled(editor is not None)
        self.banner_compare.setEnabled(editor is not None)
        self.banner.setProperty("conflictPath", str(path))
        self.banner.setVisible(True)

    def _resolve_conflict(self, keep: str) -> None:
        """``keep="disk"`` reloads, ``keep="buffer"`` keeps the unsaved work."""
        path = str(self.banner.property("conflictPath") or "")
        self.banner.setVisible(False)
        if not path:
            return
        try:
            document = self.service.resolve_conflict(path, keep=keep)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return
        editor = self._editors.get(path)
        if editor is not None:
            swap_editor_text(editor, document.text, dirty=document.dirty)
            editor.set_dirty(document.dirty)
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, document.dirty)
        if path == self._active:
            self.status_bar.set_modified(document.dirty)
        self.statusMessage.emit(
            f"Reloaded {document.name} from disk"
            if keep == "disk"
            else f"Kept your buffer for {document.name}"
        )

    def _compare_conflict(self) -> None:
        """Show a unified diff of the buffer against the file on disk."""
        path = str(self.banner.property("conflictPath") or "")
        editor = self._editors.get(path)
        if not path or editor is None:
            self.statusMessage.emit("Nothing to compare")
            return
        preview = self.service.preview_path(path, max_lines=20000, max_bytes=4 * 1024 * 1024)
        _DiffDialog(path, editor.toPlainText(), preview.text, self).exec()

    # ================================================================= helpers

    def _confirm_discard(self, path: str) -> str | None:
        """Ask about unsaved work.  ``"save"`` / ``"discard"`` / ``None``."""
        choice = QMessageBox.question(
            self,
            "Unsaved changes",
            f"{Path(path).name} has unsaved changes.\n\nSave before closing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Save:
            return "save"
        if choice == QMessageBox.StandardButton.Discard:
            return "discard"
        return None

    def _set_breadcrumb(self, path: str) -> None:
        """Show the active file relative to the project root."""
        root = self.service.project_root
        if not path:
            self.breadcrumb.setText("")
            self.breadcrumb.setToolTip("")
            return
        target = Path(path)
        text = str(target)
        if root is not None:
            try:
                text = str(target.relative_to(root))
            except ValueError:
                text = str(target)
        self.breadcrumb.setText(text)
        self.breadcrumb.setToolTip(str(target))

    # ================================================================= cleanup

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        """Prompt for every dirty tab before the window goes away."""
        for path in self.open_paths:
            editor = self._editors.get(path)
            if editor is None or not editor.is_dirty:
                continue
            choice = self._confirm_discard(path)
            if choice is None:
                event.ignore()
                return
            if choice == "save":
                self.save_path(path)
        event.accept()

    def dispose(self) -> None:
        """Release timers, workers and *this widget's* bus subscriptions."""
        if self._disposed:
            return
        self._disposed = True
        self._sync_timer.stop()
        self._watch_timer.stop()
        self._flush_buffer()
        for subscription in self._subscriptions:
            try:
                subscription.unsubscribe()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                _log.debug("ide.view_unsubscribe_failed error=%s", exc)
        self._subscriptions = []
        self.status_bar.dispose()
        self.search.dispose()


def config_or_none(service: IDEService | None) -> Any:
    """The live ``editor`` config section for *service*, or ``None``."""
    if service is None:
        return None
    return getattr(service, "editor_config", None)


def swap_editor_text(editor: CodeEditor, text: str, *, dirty: bool = True) -> None:
    """Replace a whole buffer without tripping the editor's repaint path.

    ``QPlainTextEdit.setPlainText`` emits ``blockCountChanged`` *while* the old
    document is still being torn down.  :meth:`CodeEditor._on_block_count_changed`
    answers that by rebuilding the extra selections, and
    :meth:`CodeEditor._build_selections` then constructs a ``QTextCursor`` from
    a half-built ``QTextBlock`` - which hard-crashes the process on PySide6 6.x
    (verified against 6.11 on Python 3.14).

    Blocking the editor's signals for the duration of the swap sidesteps it, and
    re-applying the diagnostics afterwards rebuilds the selections once the
    document is whole again.  :meth:`CodeEditor.set_text_silently` blocks signals
    for the same reason; this extends that protection to reload / format /
    replace.  Typing never goes through here, so the per-keystroke path is
    untouched.
    """
    previous = editor.blockSignals(True)
    try:
        editor.replace_all_text(text, dirty=dirty)
    finally:
        editor.blockSignals(previous)
    editor.set_diagnostics(getattr(editor, "_diagnostics", []) or [])
    # Blocking signals also suppressed the ``textChanged`` -> ``set_dirty(True)``
    # chain, and ``replace_all_text`` only clears the flag explicitly, so set it
    # here or a programmatic edit would look saved.
    editor.set_dirty(bool(dirty))


__all__ = [
    "BRACKET_FG",
    "CURRENT_LINE_BG",
    "GUTTER_BG",
    "GUTTER_FG",
    "INDENT_TRIGGERS",
    "MODIFIED_DOT",
    "OPEN_PAIRS",
    "PARAGRAPH_SEPARATOR",
    "SYMBOL_STYLES",
    "WATCH_INTERVAL_MS",
    "CodeEditor",
    "CompletionModel",
    "EditorStatusBar",
    "EditorTabs",
    "EditorWidget",
    "ExplorerPanel",
    "LineNumberArea",
    "SearchPanel",
    "SymbolOutline",
    "config_or_none",
    "swap_editor_text",
]