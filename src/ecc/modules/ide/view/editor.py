"""The code editor widget: gutter, folding, bracket matching and word completion."""

from __future__ import annotations

import keyword as py_keyword
import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import (
    QFont,
    QKeyEvent,
    QPainter,
    QStandardItem,
    QStandardItemModel,
    QTextBlock,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QCompleter,
    QInputDialog,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.logging_setup import get_logger
from ecc.core.qt import code_font
from ecc.modules.ide import symbols as symbol_extractor
from ecc.modules.ide.highlighter import CodeHighlighter, language_for
from ecc.modules.ide.service import IDEService

from ._common import (
    BRACKET_FG,
    CURRENT_LINE_BG,
    GUTTER_BG,
    GUTTER_FG,
    INDENT_TRIGGERS,
    OPEN_PAIRS,
    PARAGRAPH_SEPARATOR,
    _qcolor,
)

_log = get_logger(__name__)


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
