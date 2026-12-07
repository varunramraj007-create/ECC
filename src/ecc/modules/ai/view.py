"""Widgets for the AI assistant: chat, context panel, prompt gallery, usage.

Rendering
---------
Markdown is rendered with ``markdown-it-py``; fenced code blocks are split out
*before* rendering and shown as a :class:`CodeBlock` - a Pygments-highlighted
label with its own copy button.  Letting the HTML renderer emit ``<pre>`` would
give highlighting but no copy affordance, and Qt's rich-text engine has no
clipboard hook, so a widget is the only way to get both.

Streaming renders as plain text and is re-rendered as markdown once, at the
end: re-parsing on every chunk would make a long answer flicker and burn CPU
for nothing.

Threading
---------
Network calls never touch the GUI thread.  Each runs in an
:class:`~ecc.core.qt.Worker`; results arrive as bus events which
:func:`ecc.core.qt.run_on_gui_thread` marshals back.  The composer is disabled
while a request is in flight and a Stop button appears instead of Send, because
two concurrent requests on one conversation would interleave two transcripts.

Slot naming
-----------
Handlers are named ``handle_*``, never ``_on_*``: Qt's auto-connect convention
resolves ``_on_<signal>`` by name and would call them with the wrong signature.

The view never writes to the database - everything goes through
:class:`~ecc.modules.ai.service.AIService`.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import (
    Debouncer,
    Worker,
    code_font,
    icon,
    make_action,
    run_on_gui_thread,
)
from ecc.modules.ai.context import (
    SOURCE_LABELS,
    ContextBuilder,
    ContextRequest,
)
from ecc.modules.ai.prompts import PromptSpec, all_prompts, get_prompt
from ecc.modules.ai.service import AIService

_log = get_logger(__name__)

USER_ACCENT = "#4c8dff"
MUTED = "#8b93a5"
OK_COLOR = "#7ec97e"
WARN_COLOR = "#e5c07b"
ERROR_COLOR = "#f2777a"

#: Source label per ``ContextRequest`` flag, in :data:`SOURCE_ORDER` order.
PANEL_SOURCES: tuple[tuple[str, str], ...] = (
    ("include_file", "Active file"),
    ("include_selection", "Selection"),
    ("include_error", "Last error"),
    ("include_git", "Git status + diff"),
    ("include_terminal", "Terminal output"),
    ("include_serial", "Serial log"),
    ("include_cv", "CV detections"),
    ("include_dsa", "DSA problem"),
    ("include_learning", "Learning material"),
)

#: Source id -> human label, reused for the meter tooltip and status line.
KIND_LABELS = SOURCE_LABELS

ELLIPSIS = "\u2026"
MIDDOT = "\u00b7"
COPY_DELAY_MS = 1200


# ==================================================================== markdown


def _markdown() -> Any:
    """A configured ``markdown-it-py`` instance, or ``None`` if unavailable."""
    try:
        from markdown_it import MarkdownIt
    except ImportError:  # pragma: no cover - declared dependency
        _log.warning("ai.markdown_it_missing")
        return None
    parser = MarkdownIt("commonmark").enable("strikethrough")
    parser.options.update({"html": False, "linkify": True, "breaks": True})
    return parser


def _highlight(code: str, language: str) -> str:
    """Pygments-highlight *code* as inline-styled HTML for Qt's rich text."""
    try:
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import get_lexer_by_name, guess_lexer
        from pygments.util import ClassNotFound
    except ImportError:  # pragma: no cover - declared dependency
        return code
    lexer = None
    if language.strip():
        try:
            lexer = get_lexer_by_name(language.strip().lower())
        except ClassNotFound:
            lexer = None
    if lexer is None:
        try:
            lexer = guess_lexer(code)
        except ClassNotFound:  # pragma: no cover - pygments always has TextLexer
            return code
    formatter = HtmlFormatter(nowrap=True, noclasses=True, style="monokai", linenos=False)
    try:
        return str(highlight(code, lexer, formatter)).rstrip("\n")
    except Exception as exc:  # noqa: BLE001 - highlighting must never break the view
        _log.debug("ai.highlight_failed language=%s error=%s", language, exc)
        return code


def split_code_blocks(text: str) -> list[tuple[str, str, str]]:
    """Split markdown into ``("text"|"code", content, language)`` segments.

    Fences are extracted before HTML rendering so each code block can become a
    widget with a copy button.  An unterminated fence still renders as code -
    models truncate mid-block constantly and showing the partial snippet is more
    useful than swallowing it.
    """
    text = text or ""
    segments: list[tuple[str, str, str]] = []
    buffer: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        fence = text.find("```", index)
        if fence < 0:
            buffer.append(text[index:])
            break
        buffer.append(text[index:fence])
        newline = text.find("\n", fence)
        if newline < 0:  # unterminated fence
            buffer.append(text[fence:])
            break
        opening = text[fence + 3 : newline].strip()
        language = opening.split()[0] if opening else ""
        body_start = newline + 1
        closer = text.find("```", body_start)
        if closer < 0:
            body = text[body_start:]
            index = length
        else:
            body = text[body_start:closer]
            index = closer + 3
        leading = "".join(buffer)
        if leading.strip():
            segments.append(("text", leading, ""))
        buffer.clear()
        segments.append(("code", body, language))
    trailing = "".join(buffer)
    if trailing.strip() or not segments:
        segments.append(("text", trailing, ""))
    return segments


def _expanding(policy: QSizePolicy.Policy, vertical: QSizePolicy.Policy) -> QSizePolicy:
    return QSizePolicy(policy, vertical)


def _prime_gui_dispatcher() -> None:
    """No-op that forces :func:`run_on_gui_thread` to create its dispatcher."""
    return None


# ==================================================================== widgets


class CodeBlock(QFrame):
    """A highlighted code snippet with a copy button."""

    copy_requested = Signal(str)

    def __init__(self, code: str, language: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.code = code
        self.setObjectName("aiCodeBlock")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame#aiCodeBlock { background: #1b1e23; border: 1px solid #2c313a; border-radius: 4px; }"
            "QFrame#aiCodeBlock QLabel { background: transparent; }"
        )

        self.code_label = QLabel()
        self.code_label.setFont(code_font(12))
        self.code_label.setWordWrap(False)
        self.code_label.setTextFormat(Qt.TextFormat.RichText)
        self.code_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.code_label.setText(_highlight(code, language))
        self.code_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.code_label.setSizePolicy(
            _expanding(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        )

        self.copy_button = QToolButton()
        self.copy_button.setIcon(icon("edit-copy"))
        self.copy_button.setToolTip("Copy this snippet")
        self.copy_button.setAutoRaise(True)
        self.copy_button.clicked.connect(self.copy_code)

        header = QHBoxLayout()
        header.setContentsMargins(6, 2, 4, 2)
        header.addWidget(QLanguageTag(language or "code"))
        header.addStretch(1)
        header.addWidget(self.copy_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.code_label, 1)

        self._update_size()

    def _update_size(self) -> None:
        """Size the block to its content without forcing the transcript wide."""
        metrics = self.code_label.fontMetrics()
        lines = self.code.splitlines()
        longest = max((len(line) for line in lines), default=1)
        width = min(max(320, metrics.horizontalAdvance("0") * (longest + 2) + 24), 1400)
        height = min(metrics.height() * max(1, len(lines)) + 28, 900)
        self.setMinimumSize(QSize(width, height))
        self.setMaximumHeight(height)

    def copy_code(self) -> None:
        """Put the snippet on the clipboard and confirm for a moment."""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.code)
        self.copy_button.setIcon(icon("dialog-ok"))
        self.copy_button.setToolTip("Copied")
        QTimer.singleShot(COPY_DELAY_MS, self._restore_copy_icon)

    def _restore_copy_icon(self) -> None:
        self.copy_button.setIcon(icon("edit-copy"))
        self.copy_button.setToolTip("Copy this snippet")


class QLanguageTag(QLabel):
    """The little language label above a code block."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("aiCodeLang")
        self.setStyleSheet(f"color: {MUTED}; background: transparent;")


class MessageBubble(QFrame):
    """One transcript entry: role header, rendered body, footer actions."""

    copy_requested = Signal(str)
    edit_requested = Signal(str)
    retry_requested = Signal()

    def __init__(self, role: str, content: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.role = role
        self.content = content
        accent = USER_ACCENT if role == "user" else MUTED
        self.setObjectName(f"aiBubble{role.capitalize()}")
        self.setSizePolicy(
            _expanding(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        )
        self.setStyleSheet(
            f"""
            QFrame#{self.objectName()} {{
                background: {accent};
                border-radius: 6px;
            }}
            QFrame#{self.objectName()} QLabel {{ background: transparent; }}
            QFrame#{self.objectName()} QToolButton {{ background: transparent; }}
            """
        )

        self.header = QLabel(role.capitalize())
        self.header.setStyleSheet("color: #e6e9ef; font-weight: 600; background: transparent;")

        self.body_host = QWidget()
        self.body_host.setStyleSheet("background: transparent;")
        self.body_layout = QVBoxLayout(self.body_host)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 6)
        layout.setSpacing(2)
        layout.addWidget(self.header)
        layout.addWidget(self.body_host, 1)
        layout.addLayout(self._build_actions())

        self.set_markdown(content)

    # ------------------------------------------------------------- structure
    def _build_actions(self) -> QHBoxLayout:
        """Per-message actions.  Editing only makes sense on a user turn."""
        self.copy_button = QToolButton()
        self.copy_button.setIcon(icon("edit-copy"))
        self.copy_button.setToolTip("Copy this message")
        self.copy_button.setAutoRaise(True)
        self.copy_button.clicked.connect(lambda: self.copy_requested.emit(self.content))

        self.edit_button = QToolButton()
        self.edit_button.setIcon(icon("document-edit"))
        self.edit_button.setToolTip("Edit this message and send it again")
        self.edit_button.setAutoRaise(True)
        self.edit_button.setVisible(self.role == "user")
        self.edit_button.clicked.connect(lambda: self.edit_requested.emit(self.content))

        self.retry_button = QToolButton()
        self.retry_button.setIcon(icon("view-refresh"))
        self.retry_button.setToolTip("Regenerate this answer")
        self.retry_button.setAutoRaise(True)
        self.retry_button.setVisible(self.role == "assistant")
        self.retry_button.clicked.connect(self.retry_requested.emit)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        row.addStretch(1)
        row.addWidget(self.copy_button)
        row.addWidget(self.edit_button)
        row.addWidget(self.retry_button)
        return row

    # ------------------------------------------------------------- rendering
    def set_markdown(self, markdown: str) -> None:
        """Render *markdown*, replacing any code block widgets."""
        self._clear_body()
        parser = _markdown()
        for kind, content, language in split_code_blocks(markdown or ""):
            if kind == "code":
                block = CodeBlock(content, language)
                self.body_layout.addWidget(block)
            elif parser is not None:
                self.body_layout.addWidget(self._html_widget(parser.render(content)))
            else:
                label = QLabel(content)
                label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                self.body_layout.addWidget(label)

    def append_text(self, text: str) -> None:
        """Fast path used while streaming: raw text, no markdown re-parse."""
        label = self.body_host.findChild(QLabel, "aiStreamingRaw")
        if label is None:
            self._clear_body()
            label = QLabel()
            label.setObjectName("aiStreamingRaw")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.body_layout.addWidget(label)
        label.setText((label.text() or "") + text)

    def finalize(self, markdown: str) -> None:
        """Swap the streaming label for the real markdown rendering."""
        self.set_markdown(markdown)

    def _clear_body(self) -> None:
        """Drop every rendered child: ``takeAt`` removes the layout item too."""
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    @staticmethod
    def _html_widget(html: str) -> QTextBrowser:
        view = QTextBrowser()
        view.setOpenExternalLinks(False)
        view.setFrameShape(QFrame.Shape.NoFrame)
        view.setStyleSheet("background: transparent;")
        view.setHtml(html)
        view.setMinimumHeight(int(view.document().size().height()))
        return view

    def handle_link(self, url: Any) -> None:
        """Open a rendered link externally; the transcript never navigates itself."""
        QDesktopServices.openUrl(url)


class TranscriptView(QScrollArea):
    """The scrolling conversation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.host = QWidget()
        self.host.setObjectName("aiTranscriptHost")
        self.layout = QVBoxLayout(self.host)
        self.layout.setContentsMargins(8, 8, 8, 8)
        self.layout.setSpacing(8)
        self.layout.addStretch(1)
        self.setWidget(self.host)

        self._streaming: MessageBubble | None = None
        #: Set by :class:`ChatView` so every bubble can be wired to an action.
        self.on_copy: Any = None
        self.on_edit: Any = None
        self.on_retry: Any = None
        self._empty: QLabel | None = self._make_empty_state()
        self.layout.addStretch(1)
        self.layout.insertWidget(0, self._empty)

    # ---------------------------------------------------------------- state
    def add_message(self, role: str, content: str) -> MessageBubble:
        """Append a finished message."""
        self._clear_empty()
        return self._insert(self._wire(MessageBubble(role, content)))

    def add_widget(self, widget: QWidget) -> QWidget:
        """Append any widget (a note, a proposed change) to the conversation."""
        self._clear_empty()
        self._insert(widget)  # type: ignore[arg-type] - any widget fits the layout
        return widget

    def start_stream(self) -> MessageBubble:
        """Append the placeholder the stream will fill in."""
        self._clear_empty()
        bubble = self._wire(MessageBubble("assistant", ""))
        bubble.append_text("")
        self._insert(bubble)
        self._streaming = bubble
        return bubble

    def append_chunk(self, text: str) -> None:
        """Add streamed text to the open bubble, if there is one."""
        if self._streaming is None:
            return
        self._streaming.append_text(text)
        self.scroll_to_bottom()

    def finish_stream(self, markdown: str) -> None:
        """Render the completed answer and clear the streaming placeholder."""
        if self._streaming is None:
            self.add_message("assistant", markdown)
            return
        self._streaming.finalize(markdown)
        self._streaming = None
        self.scroll_to_bottom()

    def clear(self) -> None:
        """Remove every bubble and show the empty state again."""
        while self.layout.count():
            item = self.layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._streaming = None
        self.layout.addStretch(1)
        self._empty = self._make_empty_state()
        self.layout.insertWidget(0, self._empty)

    def bubbles(self) -> list[MessageBubble]:
        """Every rendered message, oldest first."""
        found: list[MessageBubble] = []
        for index in range(self.layout.count()):
            widget = self.layout.itemAt(index).widget()
            if isinstance(widget, MessageBubble):
                found.append(widget)
        return found

    def scroll_to_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ------------------------------------------------------------- internals
    def _wire(self, bubble: MessageBubble) -> MessageBubble:
        """Attach this view's action handlers to a bubble."""
        if callable(self.on_copy):
            bubble.copy_requested.connect(self.on_copy)
        if callable(self.on_edit):
            bubble.edit_requested.connect(self.on_edit)
        if callable(self.on_retry):
            bubble.retry_requested.connect(self.on_retry)
        return bubble

    def _insert(self, bubble: MessageBubble) -> MessageBubble:
        """Insert before the trailing stretch so the list stays bottom-aligned."""
        stretch = self._stretch_index()
        if stretch < 0:
            self.layout.addWidget(bubble)
            self.layout.addStretch(1)
        else:
            self.layout.insertWidget(stretch, bubble)
        self.scroll_to_bottom()
        return bubble

    def _stretch_index(self) -> int:
        """Layout index of the trailing spacer, or ``-1`` when there is none.

        ``count() - 1`` is *not* a safe substitute: a layout with no spacer would
        yield ``-1``, which Qt silently reads as "append" and which therefore
        reverses the transcript.
        """
        for index in range(self.layout.count()):
            if self.layout.itemAt(index).spacerItem() is not None:
                return index
        return -1

    @staticmethod
    def _make_empty_state() -> QLabel:
        label = QLabel("Ask about the code, the error, the board or the algorithm.")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setObjectName("aiEmptyState")
        return label

    def _clear_empty(self) -> None:
        """Remove the empty-state label from the layout *and* the widget tree."""
        if self._empty is None:
            return
        widget, self._empty = self._empty, None
        self.layout.removeWidget(widget)
        widget.setParent(None)
        widget.deleteLater()


class ContextPanel(QFrame):
    """Per-source toggles plus the token budget meter."""

    changed = Signal(object)

    def __init__(
        self,
        request: ContextRequest | None = None,
        builder: ContextBuilder | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("aiContextPanel")
        self.request = request or ContextRequest()
        self.builder = builder or ContextBuilder()
        #: Model window used for the meter; set by :class:`ChatView`.
        self.context_window = 0
        self._toggles: dict[str, QCheckBox] = {}

        header = QLabel("Context")
        header.setObjectName("aiPanelHeader")

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        for row, (flag, label) in enumerate(PANEL_SOURCES):
            box = QCheckBox(label)
            box.setObjectName(f"aiCtx_{flag}")
            box.setChecked(bool(getattr(self.request, flag, False)))
            box.setToolTip(KIND_LABELS.get(flag.removeprefix("include_"), label))
            box.toggled.connect(lambda checked, f=flag: self.handle_toggled(f, checked))
            self._toggles[flag] = box
            grid.addWidget(box, row, 0)

        self._limit_edit = QLineEdit()
        self._limit_edit.setObjectName("aiCtxBudget")
        self._limit_edit.setPlaceholderText("auto (model window)")
        self._limit_edit.setToolTip(
            "Total tokens the assembled context may use. "
            "Empty means the model window minus a reply reserve."
        )
        self._limit_edit.textChanged.connect(self.handle_limit_changed)
        grid.addWidget(QLabel("Budget"), len(PANEL_SOURCES), 0)
        grid.addWidget(self._limit_edit, len(PANEL_SOURCES), 1)
        grid.setColumnStretch(1, 1)

        self.meter = QProgressBar()
        self.meter.setObjectName("aiContextMeter")
        self.meter.setFormat("%v / %m tokens")
        self.meter.setValue(0)

        self.detail = QLabel("No context attached")
        self.detail.setObjectName("aiContextDetail")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addWidget(header)
        layout.addLayout(grid)
        layout.addWidget(self.meter)
        layout.addWidget(self.detail, 1)
        self.refresh()

    # ------------------------------------------------------------- behaviour
    def handle_toggled(self, flag: str, checked: bool) -> None:
        """A source switch flipped: update the request and re-measure."""
        setattr(self.request, flag, checked)
        self.refresh()
        self.changed.emit(self.request)

    def handle_limit_changed(self, text: str) -> None:
        """The manual budget field changed."""
        raw = text.strip().replace(",", "")
        self.request.max_tokens = int(raw) if raw.isdigit() else 0
        self.refresh()
        self.changed.emit(self.request)

    def set_request(self, request: ContextRequest) -> None:
        """Swap in a new request (used when the active conversation changes)."""
        self.request = request
        for flag, box in self._toggles.items():
            box.blockSignals(True)
            box.setChecked(bool(getattr(request, flag, False)))
            box.blockSignals(False)
        self._limit_edit.blockSignals(True)
        self._limit_edit.setText(str(request.max_tokens) if request.max_tokens else "")
        self._limit_edit.blockSignals(False)
        self.refresh()

    def enabled_sources(self) -> list[str]:
        """The source ids currently switched on."""
        return self.request.enabled_sources()

    def refresh(self, context_window: int = 0) -> Any:
        """Recompute the meter.  Returns the assembled context."""
        if context_window:
            self.context_window = context_window
        window = self.context_window or 8192
        assembled = self.builder.build(self.request, context_window=window)
        limit = max(assembled.limit, 1)
        self.meter.setRange(0, limit)
        self.meter.setValue(min(assembled.tokens, limit))
        parts = [
            f"{KIND_LABELS.get(kind, kind)}: {item.tokens}"
            for kind, item in zip(assembled.kinds, assembled.items, strict=False)
        ]
        if assembled.dropped:
            parts.append(f"dropped: {', '.join(assembled.dropped)}")
        self.detail.setText(f" {MIDDOT} ".join(parts) if parts else "No context attached")
        self.meter.setToolTip(
            f"{assembled.tokens:,} of {limit:,} tokens used by {len(assembled.items)} source(s)"
        )
        return assembled


class Composer(QWidget):
    """Multi-line input plus send / stop / regenerate."""

    submitted = Signal(str)
    stop_requested = Signal()
    regenerate_requested = Signal()
    context_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        #: Set by the view once a conversation has an exchange to regenerate.
        self._has_history = False

        self.input = QPlainTextEdit()
        self.input.setObjectName("aiComposerInput")
        self.input.setPlaceholderText(
            "Ask about the code, the error, the board"
            + ELLIPSIS
            + "  (Ctrl+Enter to send)"
        )
        self.input.setFont(code_font(12))
        self.input.setMinimumHeight(72)
        self.input.setMaximumHeight(180)
        # QPlainTextEdit.textChanged() carries no argument, unlike
        # QLineEdit.textChanged(str), so the text is read back explicitly.
        self.input.textChanged.connect(
            lambda: self.handle_text_changed(self.input.toPlainText())
        )

        self.send_button = QPushButton(icon("mail-send"), "Send")
        self.send_button.setObjectName("aiSendButton")
        self.send_button.setEnabled(False)
        self.send_button.setDefault(False)
        self.send_button.clicked.connect(self.submit)

        self.stop_button = QPushButton(icon("media-playback-stop"), "Stop")
        self.stop_button.setObjectName("aiStopButton")
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self.stop_requested.emit)

        self.regenerate_button = QPushButton(icon("view-refresh"), "Regenerate")
        self.regenerate_button.setObjectName("aiRegenerateButton")
        self.regenerate_button.setToolTip("Delete the last exchange and ask again (Ctrl+R)")
        self.regenerate_button.setEnabled(False)
        self.regenerate_button.clicked.connect(self.regenerate_requested.emit)

        self.context_button = QToolButton()
        self.context_button.setObjectName("aiContextButton")
        self.context_button.setIcon(icon("view-pane"))
        self.context_button.setCheckable(True)
        self.context_button.setToolTip("Show or hide the context panel")
        self.context_button.toggled.connect(self.context_toggled.emit)

        buttons = QVBoxLayout()
        buttons.setSpacing(4)
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.stop_button)

        row = QHBoxLayout()
        row.setContentsMargins(6, 4, 6, 4)
        row.addWidget(self.input, 1)
        row.addLayout(buttons)

        tools = QHBoxLayout()
        tools.setContentsMargins(6, 0, 6, 4)
        tools.addWidget(self.context_button)
        tools.addWidget(self.regenerate_button)
        tools.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(row)
        layout.addLayout(tools)

    # ------------------------------------------------------------- behaviour
    def text(self) -> str:
        return self.input.toPlainText().strip()

    def set_text(self, text: str) -> None:
        self.input.setPlainText(text)
        self.input.setFocus()

    def clear(self) -> None:
        self.input.clear()

    def submit(self) -> None:
        text = self.text()
        if not text or not self.send_button.isEnabled():
            return
        self.submitted.emit(text)

    def set_busy(self, busy: bool) -> None:
        """Swap Send for Stop and lock the input while a request is running."""
        self.send_button.setVisible(not busy)
        self.stop_button.setVisible(busy)
        self.input.setReadOnly(busy)
        self.regenerate_button.setEnabled(bool(self._has_history) and not busy)
        if not busy:
            self.handle_text_changed(self.input.toPlainText())
            self.input.setFocus()

    @property
    def has_history(self) -> bool:
        """True when the transcript has at least one exchange to regenerate."""
        return bool(self._has_history)

    @has_history.setter
    def has_history(self, value: bool) -> None:
        self._has_history = bool(value)
        self.regenerate_button.setEnabled(bool(value) and not self.stop_button.isVisible())

    def handle_text_changed(self, text: str) -> None:
        """Enable Send only when there is something to send and nothing running."""
        if not self.stop_button.isVisible():
            self.send_button.setEnabled(bool(text.strip()))


class PromptGallery(QWidget):
    """Browse the shipped prompt library, fill its variables, insert it."""

    insert_requested = Signal(str)
    run_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._specs: dict[str, PromptSpec] = {spec.key: spec for spec in all_prompts()}
        self._current: str = ""
        self._fields: dict[str, QLineEdit] = {}
        self._fields_host = QWidget()

        self.list = QListWidget()
        self.list.setObjectName("aiPromptList")
        for spec in self._specs.values():
            item = QListWidgetItem(spec.title)
            item.setData(Qt.ItemDataRole.UserRole, spec.key)
            item.setToolTip(f"{spec.key}  |  {spec.category}")
            self.list.addItem(item)
        self.list.currentRowChanged.connect(self.handle_selected)

        self.title = QLabel("Select a prompt")
        self.title.setObjectName("aiPromptTitle")

        self.preview = QTextBrowser()
        self.preview.setObjectName("aiPromptPreview")
        self.preview.setOpenExternalLinks(False)

        self.form = QFormLayout(self._fields_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.insert_button = QPushButton(icon("edit-paste"), "Insert into composer")
        self.insert_button.setObjectName("aiPromptInsert")
        self.insert_button.setEnabled(False)
        self.insert_button.clicked.connect(self.handle_insert)

        self.run_button = QPushButton(icon("media-playback-start"), "Run now")
        self.run_button.setObjectName("aiPromptRun")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.handle_run)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._fields_host)

        buttons = QHBoxLayout()
        buttons.addWidget(self.insert_button)
        buttons.addWidget(self.run_button)
        buttons.addStretch(1)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)
        right.addWidget(self.title)
        right.addWidget(scroll, 1)
        right.addLayout(buttons)
        right_host = QWidget()
        right_host.setLayout(right)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.list)
        splitter.addWidget(right_host)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 640])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.preview)

        if self.list.count():
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------- behaviour
    def current_key(self) -> str:
        """The selected prompt key, or ``""``."""
        return self._current

    def select(self, key: str) -> bool:
        """Focus the row for *key*.  Returns ``False`` when it is not in the library."""
        for row in range(self.list.count()):
            item = self.list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == key:
                self.list.setCurrentRow(row)
                return True
        return False

    def values(self) -> dict[str, str]:
        """Current variable values, keyed by variable name."""
        return {name: field.text() for name, field in self._fields.items()}

    def handle_selected(self, row: int) -> None:
        """A row was activated: rebuild the variable form and the preview."""
        item = self.list.item(row) if row >= 0 else None
        if item is None:
            return
        self._current = str(item.data(Qt.ItemDataRole.UserRole))
        spec = self._specs.get(self._current)
        if spec is None:
            return
        self.title.setText(f"{spec.title}  |  {spec.key}")
        self._rebuild_fields(spec)
        self.refresh_preview()
        self.insert_button.setEnabled(True)
        self.run_button.setEnabled(True)

    def _rebuild_fields(self, spec: PromptSpec) -> None:
        while self.form.count():
            item = self.form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._fields.clear()
        for name in spec.effective_variables:
            field = QLineEdit()
            field.setObjectName(f"aiVar_{name}")
            field.setPlaceholderText(f"{name}{ELLIPSIS}")
            field.textChanged.connect(lambda _text: self.refresh_preview())
            self._fields[name] = field
            self.form.addRow(f"{name}:", field)
        if not spec.effective_variables:
            label = QLabel("This prompt takes no variables.")
            label.setObjectName("aiPromptNoVars")
            self.form.addRow(label)

    def refresh_preview(self) -> None:
        """Render the template with the current values, tolerating blanks."""
        spec = self._specs.get(self._current)
        if spec is None:
            return
        missing = spec.missing(self.values())
        try:
            body = spec.render(self.values(), strict=False)
        except Exception as exc:  # noqa: BLE001 - preview must never raise
            _log.debug("ai.prompt_preview_failed key=%s error=%s", spec.key, exc)
            return
        system = spec.system_role or ""
        header = f"### system\n{system}\n\n" if system else ""
        footer = ("\n\n---\nMissing: " + ", ".join(missing)) if missing else ""
        parser = _markdown()
        if parser is None:
            self.preview.setPlainText(header + body + footer)
            return
        segments = [
            f"<pre>{_highlight(content, language)}</pre>"
            if kind == "code"
            else parser.render(content)
            for kind, content, language in split_code_blocks(body)
        ]
        self.preview.setHtml(header + "".join(segments) + f"<p><i>{footer}</i></p>")

    def handle_insert(self) -> None:
        """Drop the rendered prompt into the composer.

        A half-filled prompt is inserted with its blanks marked, because the
        user often wants the skeleton rather than a finished prompt.
        """
        spec = self._specs.get(self._current)
        if spec is None:
            return
        missing = spec.missing(self.values())
        if missing:
            _log.debug("ai.prompt_insert_partial key=%s missing=%s", spec.key, missing)
        body = spec.render(self.values(), strict=False)
        text = f"**{spec.title}**\n\n{body}"
        if spec.system_role:
            text = f"{text}\n\n_(persona: {spec.system_role})_"
        self.insert_requested.emit(text)

    def handle_run(self) -> None:
        """Ask the view to run this prompt as a task."""
        if self._current:
            self.run_requested.emit(self._current)


class UsagePanel(QWidget):
    """The token ledger: totals, and where the tokens went."""

    refresh_requested = Signal()

    #: (tab title, object name, column headers) for each breakdown table.
    TABLES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("Recent requests", "aiUsageRecent", ("When", "Feature", "Model", "In", "Out", "Seconds", "Result")),
        ("By feature", "aiUsageFeatures", ("Feature", "Requests", "In", "Out", "Failed")),
        ("By model", "aiUsageTable", ("Model", "Requests", "In", "Out", "Cost (USD)")),
        ("By folder", "aiUsageFolders", ("Folder", "Requests", "In", "Out")),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.totals = QLabel("-")
        self.totals.setObjectName("aiUsageTotals")
        self.totals.setTextFormat(Qt.TextFormat.RichText)
        self.totals.setWordWrap(True)

        self.note = QLabel(
            "Input is everything sent with a request: your question, attached code, "
            "earlier messages and any instructions your router adds."
        )
        self.note.setObjectName("aiUsageNote")
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {MUTED};")

        self.tabs = QTabWidget()
        self.tables: dict[str, QTableWidget] = {}
        for title, name, headers in self.TABLES:
            table = QTableWidget(0, len(headers))
            table.setObjectName(name)
            table.setHorizontalHeaderLabels(list(headers))
            header = table.horizontalHeader()
            for column in range(len(headers)):
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
            header.setStretchLastSection(True)
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            self.tables[name] = table
            self.tabs.addTab(table, title)
        #: Kept under its old name: the per-model table.
        self.table = self.tables["aiUsageTable"]

        refresh = QPushButton(icon("view-refresh"), "Refresh")
        refresh.clicked.connect(self.refresh_requested.emit)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.totals)
        layout.addWidget(self.note)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(refresh, 0, Qt.AlignmentFlag.AlignRight)

    def update_usage(self, usage: dict[str, Any]) -> None:
        """Fill the panel from :meth:`AIService.token_usage` output."""
        today = usage.get("today") or {}
        failed = int(usage.get("failed", 0) or 0)
        cost = (
            f"estimated spend ${float(usage.get('cost_usd', 0.0) or 0.0):.4f}"
            if usage.get("priced")
            else "cost: not priced (ECC has no price list for router or local models)"
        )
        self.totals.setText(
            f"<b>Today</b>: {int(today.get('requests', 0)):,} requests {MIDDOT} "
            f"{int(today.get('tokens_in', 0)):,} in {MIDDOT} {int(today.get('tokens_out', 0)):,} out<br>"
            f"<b>All time</b>: {int(usage.get('requests', 0)):,} requests"
            + (f" ({failed:,} failed)" if failed else "")
            + f" {MIDDOT} {int(usage.get('tokens_in', 0)):,} in {MIDDOT} "
            f"{int(usage.get('tokens_out', 0)):,} out {MIDDOT} "
            f"average input {int(usage.get('avg_in', 0)):,} per request<br>{cost}"
        )
        self._fill("aiUsageRecent", [_recent_row(entry) for entry in usage.get("recent") or []])
        self._fill(
            "aiUsageFeatures",
            [
                (name, row["requests"], row["tokens_in"], row["tokens_out"], row["failed"])
                for name, row in (usage.get("by_feature") or {}).items()
            ],
        )
        self._fill(
            "aiUsageTable",
            [
                (
                    name, row["requests"], row["tokens_in"], row["tokens_out"],
                    f"${row['cost_usd']:.4f}" if row.get("cost_usd") is not None else "not priced",
                )
                for name, row in (usage.get("by_model") or {}).items()
            ],
        )
        self._fill(
            "aiUsageFolders",
            [
                (name, row["requests"], row["tokens_in"], row["tokens_out"])
                for name, row in (usage.get("by_project") or {}).items()
            ],
        )

    def _fill(self, name: str, rows: list[tuple[Any, ...]]) -> None:
        table = self.tables[name]
        table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                text = f"{value:,}" if isinstance(value, int) else str(value)
                item = QTableWidgetItem(text)
                if isinstance(value, int):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(r, c, item)


def _recent_row(entry: dict[str, Any]) -> tuple[Any, ...]:
    """One ledger entry as a row of the "Recent requests" table."""
    when = time.strftime("%d %b %H:%M", time.localtime(float(entry.get("at", 0.0) or 0.0)))
    result = {"error": "failed", "cancelled": "stopped"}.get(str(entry.get("status")), "ok")
    return (
        when,
        str(entry.get("feature", "")),
        str(entry.get("model", "")) or "-",
        int(entry.get("tokens_in", 0) or 0),
        int(entry.get("tokens_out", 0) or 0),
        f"{float(entry.get('latency_ms', 0.0) or 0.0) / 1000:.1f}",
        result,
    )


class ChatView(QWidget):
    """Conversation list, transcript, composer and context panel."""

    def __init__(
        self,
        service: AIService,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.service = service
        self.events = events
        self.conversation: Any = None
        self.context = ContextRequest()
        self._busy = False
        #: Holds the running :class:`Worker` so its signals are not swallowed.
        self._worker: Any = None

        # ------------------------------------------------------------ sidebar
        self.search = QLineEdit()
        self.search.setObjectName("aiConversationSearch")
        self.search.setPlaceholderText(f"Search conversations{ELLIPSIS}")
        # Debounced: every keystroke would otherwise run a LIKE query against
        # every message body.
        self._search_debounce = Debouncer(250, self.reload_conversations, self)
        self.search.textChanged.connect(lambda _text: self._search_debounce.trigger())

        self.new_button = QPushButton(icon("list-add"), "New")
        self.new_button.setObjectName("aiNewConversation")
        self.new_button.clicked.connect(self.new_conversation)

        self.rename_button = QPushButton(icon("document-edit"), "Rename")
        self.rename_button.setObjectName("aiRenameConversation")
        self.rename_button.setEnabled(False)
        self.rename_button.clicked.connect(self.rename_conversation)

        self.delete_button = QPushButton(icon("edit-delete"), "Delete")
        self.delete_button.setObjectName("aiDeleteConversation")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self.delete_conversation)

        self.export_button = QToolButton()
        self.export_button.setObjectName("aiExportConversation")
        self.export_button.setIcon(icon("document-save"))
        self.export_button.setToolTip("Export the transcript")
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.export_button.setMenu(self._build_export_menu())

        self.conversations = QListWidget()
        self.conversations.setObjectName("aiConversationList")
        self.conversations.currentRowChanged.connect(self.handle_conversation_selected)

        sidebar = QVBoxLayout()
        sidebar.setContentsMargins(4, 4, 4, 4)
        sidebar.setSpacing(4)
        sidebar.addWidget(self.search)
        sidebar_buttons = QHBoxLayout()
        sidebar_buttons.addWidget(self.new_button)
        sidebar_buttons.addWidget(self.rename_button)
        sidebar_buttons.addWidget(self.delete_button)
        sidebar_buttons.addWidget(self.export_button)
        sidebar_buttons.addStretch(1)
        sidebar.addLayout(sidebar_buttons)
        sidebar.addWidget(self.conversations, 1)

        # -------------------------------------------------------------- main
        self.provider_box = QComboBox()
        self.provider_box.setObjectName("aiProviderBox")
        self.provider_box.setToolTip("Provider for the next request")
        self.provider_box.currentTextChanged.connect(self.handle_provider_changed)
        #: id -> available, so a keyless provider is greyed out, not hidden.
        self._provider_available: dict[str, bool] = {}

        self.model_box = QComboBox()
        self.model_box.setObjectName("aiModelBox")
        self.model_box.setToolTip("Model for the next request")
        self.model_box.currentTextChanged.connect(self.handle_model_changed)

        self.status = QLabel("")
        self.status.setObjectName("aiStatus")
        self.status.setTextFormat(Qt.TextFormat.PlainText)

        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(6, 4, 6, 4)
        toolbar.addWidget(QLabel("Provider:"))
        toolbar.addWidget(self.provider_box)
        toolbar.addWidget(QLabel("Model:"))
        toolbar.addWidget(self.model_box, 1)
        toolbar.addWidget(self.status)

        self.transcript = TranscriptView()
        self.transcript.on_copy = self.copy_code
        self.transcript.on_edit = self.edit_and_resend
        self.transcript.on_retry = self.regenerate

        self.composer = Composer()
        self.composer.submitted.connect(self.send_message)
        self.composer.stop_requested.connect(self.stop_generation)
        self.composer.regenerate_requested.connect(self.regenerate)
        self.composer.context_toggled.connect(self.handle_context_toggled)

        self.context_panel = ContextPanel(self.context)
        self.context_panel.setVisible(False)

        self.body_stack = QStackedWidget()
        self.body_stack.addWidget(self.transcript)
        self.body_stack.addWidget(self.context_panel)

        main = QVBoxLayout()
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        main.addLayout(toolbar)
        main.addWidget(self.body_stack, 1)
        main.addWidget(self.composer)
        right = QWidget()
        right.setLayout(main)

        left = QWidget()
        left.setLayout(sidebar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 900])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        self._wire_events()
        self._status_worker: Any = None
        self.reload_conversations()
        self.reload_providers()

    # ------------------------------------------------------------- provider
    def reload_providers(self) -> None:
        """Repopulate the provider and model choosers, off the GUI thread.

        Deciding which providers are usable can require a network round-trip
        (a local Ollama server is probed over HTTP), and an unanswered probe on
        a closed port costs seconds.  Doing that inline froze the whole window
        while the chat panel was being constructed, so the widget is built and
        shown first and the choosers fill in when the answer arrives.
        """
        service = self.service
        if getattr(self, "_status_worker", None) is not None:
            return
        self.provider_box.blockSignals(True)
        self.provider_box.clear()
        self.provider_box.addItem("Detecting providers…")
        self.provider_box.blockSignals(False)
        self.model_box.clear()

        worker = Worker(service.provider_status)
        self._status_worker = worker
        worker.signals.result.connect(self._on_provider_status)
        worker.signals.finished.connect(self._clear_status_worker)
        worker.start()

    def _clear_status_worker(self) -> None:
        self._status_worker = None

    def _on_provider_status(self, rows: list[dict[str, Any]] | None) -> None:
        """Populate the choosers once the background probe has answered."""
        service = self.service
        try:
            current = service.default_provider_name()
        except Exception as exc:  # noqa: BLE001 - a provider must never block the panel
            _log.debug("ai.default_provider_failed error=%s", exc)
            current = ""
        self.provider_box.blockSignals(True)
        self.provider_box.clear()
        self._provider_available.clear()
        for row in rows or []:
            available = bool(row["available"])
            label = row["label"] if available else f"{row['label']}  (no key)"
            self.provider_box.addItem(label, row["id"])
            self._provider_available[row["id"]] = available
            if not available:
                # Greyed out rather than hidden: the user must be able to see
                # that OpenAI exists and that it is waiting on a credential.
                index = self.provider_box.count() - 1
                self.provider_box.setItemData(
                    index, QColor(MUTED), Qt.ItemDataRole.ForegroundRole
                )
        if self.provider_box.count():
            index = self.provider_box.findData(current)
            self.provider_box.setCurrentIndex(index if index >= 0 else 0)
        self.provider_box.blockSignals(False)
        self._reload_models()

    def _reload_models(self) -> None:
        provider = str(self.provider_box.currentData() or self.service.default_provider_name())
        try:
            models = self.service.models(provider)
        except Exception as exc:  # noqa: BLE001 - an empty chooser beats a crash
            _log.warning("ai.models_unavailable provider=%s error=%s", provider, exc)
            models = []
        self.model_box.blockSignals(True)
        self.model_box.clear()
        for info in models:
            label = info.label
            if info.context_window:
                label += f"  ({info.context_window // 1000}k)"
            if info.input_cost_per_1k:
                label += f"  ${info.input_cost_per_1k:.2f}/1k in"
            self.model_box.addItem(label, info.id)
        current_model = str(getattr(self.service.ai_config, "default_model", "") or "")
        index = self.model_box.findData(current_model)
        self.model_box.setCurrentIndex(index if index >= 0 else 0)
        self.model_box.blockSignals(False)
        self._refresh_context_meter()

    def selected_model(self) -> str:
        """The model id the next request will use."""
        return str(self.model_box.currentData() or "")

    def handle_provider_changed(self, _text: str) -> None:
        """A different provider was chosen: reload its model list."""
        self._reload_models()

    def handle_model_changed(self, _text: str) -> None:
        """A different model was chosen: remember it and re-measure context."""
        model = self.selected_model()
        if model:
            try:
                self.service.ai_config.default_model = model
            except Exception as exc:  # noqa: BLE001 - a read-only config is not fatal
                _log.debug("ai.model_not_persisted model=%s error=%s", model, exc)
        self._refresh_context_meter()

    def handle_context_toggled(self, visible: bool) -> None:
        """Show either the transcript or the context panel."""
        self.body_stack.setCurrentWidget(self.context_panel if visible else self.transcript)
        if visible:
            self._refresh_context_meter()

    def _refresh_context_meter(self) -> None:
        try:
            window = self.service.context_window(self.selected_model())
        except Exception as exc:  # noqa: BLE001 - the meter is cosmetic
            _log.debug("ai.context_window_unavailable error=%s", exc)
            window = 0
        self.context_panel.refresh(window)

    # -------------------------------------------------------- conversations
    def reload_conversations(self) -> list[Any]:
        """Refresh the conversation list from the service."""
        query = self.search.text().strip()
        rows = (
            self.service.search_conversations(query) if query else self.service.list_conversations()
        )
        current_id = getattr(self.conversation, "id", None)
        self.conversations.blockSignals(True)
        self.conversations.clear()
        for row in rows:
            count = int(row.message_count or 0)
            label = f"{row.title or 'Untitled'}\n{count} message(s)" if count else (row.title or "Untitled")
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, row.id)
            item.setToolTip(
                f"id={row.id} | {row.provider or 'no provider'} | {row.model or 'no model'}"
            )
            self.conversations.addItem(item)
            if current_id is not None and row.id == current_id:
                self.conversations.setCurrentItem(item)
        self.conversations.blockSignals(False)
        if self.conversations.currentRow() < 0 and self.conversations.count():
            self.conversations.setCurrentRow(0)
        return rows

    def handle_conversation_selected(self, row: int) -> None:
        """The selected row changed: show that transcript."""
        item = self.conversations.item(row) if row >= 0 else None
        if item is None:
            return
        self.load_conversation(int(item.data(Qt.ItemDataRole.UserRole)))

    def load_conversation(self, conversation_id: int) -> None:
        """Render one conversation's transcript."""
        try:
            self.conversation = self.service.require_conversation(conversation_id)
            messages = self.service.messages(self.conversation)
        except Exception as exc:  # noqa: BLE001 - a missing row must not kill the panel
            _log.warning("ai.conversation_load_failed id=%s error=%s", conversation_id, exc)
            self.set_status(f"Could not open conversation: {exc}", "error")
            return
        self.transcript.clear()
        for message in messages:
            self.transcript.add_message(message.role, message.content)
        self.composer.has_history = bool(messages)
        self.rename_button.setEnabled(True)
        self.delete_button.setEnabled(True)
        self._set_status_from_conversation()

    def new_conversation(self) -> Any:
        """Create a conversation and open it."""
        conversation = self.service.create_conversation()
        self.reload_conversations()
        self.load_conversation(conversation.id)
        self.composer.input.setFocus()
        return conversation

    def rename_conversation(self) -> None:
        """Ask for a new title and persist it through the service."""
        if self.conversation is None:
            return
        current = str(getattr(self.conversation, "title", ""))
        title, ok = QInputDialog.getText(self, "Rename conversation", "Title:", text=current)
        if not ok or not title.strip():
            return
        conversation_id = self.conversation.id
        self.service.rename_conversation(conversation_id, title.strip())
        self.reload_conversations()
        self.load_conversation(conversation_id)

    def delete_conversation(self) -> None:
        """Delete the current conversation after an explicit confirmation."""
        if self.conversation is None:
            return
        title = str(getattr(self.conversation, "title", ""))
        confirm = QMessageBox.question(
            self,
            "Delete conversation",
            f"Delete '{title}' and all of its messages?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        conversation_id = self.conversation.id
        self.service.delete_conversation(conversation_id)
        self.conversation = None
        self.transcript.clear()
        self.composer.has_history = False
        self.rename_button.setEnabled(False)
        self.delete_button.setEnabled(False)
        self.reload_conversations()
        if self.conversations.count():
            self.conversations.setCurrentRow(0)

    # --------------------------------------------------------------- export
    def _build_export_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.addAction(make_action("Copy as markdown", self.copy_markdown, parent=self))
        menu.addAction(
            make_action(
                "Copy as JSON",
                lambda: self._copy_text(
                    self.service.export_conversation(self.conversation, fmt="json")
                ),
                parent=self,
            )
        )
        menu.addSeparator()
        menu.addAction(
            make_action(
                "Save markdown...",
                lambda: self.save_export("markdown"),
                shortcut="Ctrl+Shift+S",
                parent=self,
            )
        )
        menu.addAction(
            make_action("Save JSON...", lambda: self.save_export("json"), parent=self)
        )
        return menu

    def copy_markdown(self) -> None:
        """Copy the transcript as markdown."""
        if self.conversation is None:
            return
        self._copy_text(self.service.export_conversation(self.conversation, fmt="markdown"))

    def save_export(self, fmt: str) -> None:
        """Write the transcript to a file chosen by the user."""
        if self.conversation is None:
            return
        suffix = "md" if fmt == "markdown" else "json"
        raw = str(getattr(self.conversation, "title", "conversation"))
        safe = "".join(c for c in raw if c.isalnum() or c in " -_").strip() or "conversation"
        path, _filter = QFileDialog.getSaveFileName(
            self, "Export conversation", f"{safe}.{suffix}", f"Text (*.{suffix})"
        )
        if not path:
            return
        try:
            self.service.export_conversation(self.conversation, fmt=fmt, path=path)
        except Exception as exc:  # noqa: BLE001 - report, never crash
            _log.warning("ai.export_failed fmt=%s error=%s", fmt, exc)
            self.set_status(f"Export failed: {exc}", "error")
            return
        self.set_status(f"Saved {path}", "ok")

    def copy_code(self, text: str) -> None:
        """Put *text* on the clipboard (per-message copy)."""
        self._copy_text(text)

    def _copy_text(self, text: str) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.set_status("Copied to clipboard", "ok")

    # ------------------------------------------------------------ messaging
    def send_message(self, text: str) -> None:
        """Send the composer text, running the provider on a worker thread."""
        if self._busy or not text.strip():
            return
        if self.conversation is None and self.new_conversation() is None:
            return
        self.transcript.add_message("user", text)
        self.composer.clear()
        self._set_busy(True)
        self.set_status("Thinking...", "busy")
        conversation_id = self.conversation.id
        request = self._context_request()
        model = self.selected_model()
        self._run(
            lambda: self.service.send(
                conversation_id, text, context=request, model=model, stream=True
            )
        )

    def regenerate(self) -> None:
        """Ask the last question again, replacing its answer."""
        if self._busy or self.conversation is None:
            return
        self._set_busy(True)
        self.set_status("Regenerating...", "busy")
        conversation_id = self.conversation.id
        self._run(
            lambda: self.service.regenerate(
                conversation_id, model=self.selected_model(), stream=True
            )
        )

    def stop_generation(self) -> None:
        """Ask the service to cancel the in-flight request."""
        if self.conversation is None:
            return
        if self.service.stop_request(self.conversation.id):
            self.set_status("Stopping...", "busy")

    def edit_and_resend(self, content: str) -> None:
        """Load a user turn back into the composer for editing."""
        self.composer.set_text(content)
        self.set_status("Editing the previous message - edit and send", "ok")

    def _finish_send(self, result: Any) -> None:
        self._set_busy(False)
        if self.conversation is not None:
            self.load_conversation(self.conversation.id)
        self.reload_conversations()
        finish = str(getattr(result, "finish_reason", "stop"))
        if finish == "error":
            self.set_status(str(getattr(result, "error", "")) or "Request failed", "error")
        elif finish == "cancelled":
            self.set_status("Cancelled", "warn")
        else:
            cost = float(getattr(result, "cost_usd", 0.0) or 0.0)
            tokens = int(getattr(result, "tokens_in", 0) or 0) + int(
                getattr(result, "tokens_out", 0) or 0
            )
            self.set_status(f"{tokens:,} tokens {MIDDOT} ${cost:.4f}", "ok")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.composer.set_busy(busy)

    def _context_request(self) -> ContextRequest:
        """A copy of the panel's request, so the service cannot mutate the UI's."""
        return replace(self.context)

    # --------------------------------------------------------------- events
    def _wire_events(self) -> None:
        """Subscribe to the bus topics this view reacts to.

        ``run_on_gui_thread`` builds its process-wide dispatcher on first use
        *from the GUI thread*; priming it here means a chunk published from a
        worker thread before any other call is still marshalled rather than run
        inline on the wrong thread.
        """
        run_on_gui_thread(_prime_gui_dispatcher)
        self.events.subscribe(Topic.AI_STREAM_CHUNK, self.handle_stream_chunk)
        self.events.subscribe(Topic.AI_REQUEST_FINISHED, self.handle_request_finished)

    def handle_stream_chunk(self, event: Any) -> None:
        """Append streamed text to the open bubble, on the GUI thread."""
        run_on_gui_thread(self.transcript.append_chunk, str(event.get("text", "")))

    def handle_request_finished(self, event: Any) -> None:
        """A background request finished; only a non-ok status is worth showing."""
        if event.get("status") != "ok":
            run_on_gui_thread(
                self.set_status, str(event.get("finish_reason", "")) or "finished", "warn"
            )

    # --------------------------------------------------------------- status
    def set_status(self, text: str, level: str = "info") -> None:
        """Show a short status line, coloured by level."""
        color = {
            "ok": OK_COLOR,
            "error": ERROR_COLOR,
            "warn": WARN_COLOR,
            "busy": MUTED,
        }.get(level, MUTED)
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {color};")

    def _set_status_from_conversation(self) -> None:
        if self.conversation is None:
            return
        provider = str(getattr(self.conversation, "provider", "") or "no provider")
        model = str(getattr(self.conversation, "model", "") or "no model")
        self.set_status(f"{getattr(self.conversation, 'title', '')} {MIDDOT} {provider} / {model}", "info")

    # --------------------------------------------------------------- worker
    def _run(self, fn: Any) -> None:
        """Run *fn* off the GUI thread and refresh the view when it returns.

        The worker is kept on ``self`` for the duration: :class:`Worker` is
        auto-deleted by the thread pool, so dropping the last Python reference
        while it is still running silently swallows its signals.
        """
        self._worker = Worker(fn)
        self._worker.signals.result.connect(self.handle_worker_result)
        self._worker.signals.error.connect(self.handle_worker_error)
        self._worker.start()

    @Slot(object)
    def handle_worker_result(self, result: Any) -> None:
        """The provider call returned.  Delivered on the GUI thread by Qt."""
        self._worker = None
        self._finish_send(result)

    @Slot(str)
    def handle_worker_error(self, message: str) -> None:
        """The worker itself raised - report it instead of leaving the UI busy."""
        _log.error("ai.worker_failed error=%s", message)
        self._worker = None
        self._set_busy(False)
        self.set_status(message, "error")


class AIWidget(QTabWidget):
    """The module's main view: Chat / Prompts / Usage."""

    def __init__(
        self,
        container: Any,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service = self._resolve_service(container)

        self.chat = ChatView(self.service, events)
        self.gallery = PromptGallery()
        self.usage = UsagePanel()

        self.addTab(self.chat, "Chat")
        self.addTab(self.gallery, "Prompts")
        self.addTab(self.usage, "Usage")

        # The gallery drops a rendered prompt straight into the composer.
        self.gallery.insert_requested.connect(self.chat.composer.set_text)
        self.gallery.run_requested.connect(self.handle_prompt_run)
        self.usage.refresh_requested.connect(self.refresh_usage)

        self.events.subscribe(
            Topic.AI_REQUEST_FINISHED, lambda _e: run_on_gui_thread(self.refresh_usage)
        )
        self.refresh_usage()

    def _resolve_service(self, container: Any) -> AIService:
        """Fetch the registered :class:`AIService`; fail loudly if it is wrong."""
        if container is not None and hasattr(container, "require"):
            service = container.require("ai")
            if isinstance(service, AIService):
                return service
            raise RuntimeError("Service registered as 'ai' is not an AIService")
        raise RuntimeError("AIWidget requires a container with a registered 'ai' service")

    def handle_prompt_run(self, key: str) -> None:
        """Switch to the chat tab and seed it with the gallery's prompt."""
        try:
            spec = get_prompt(key)
        except Exception as exc:  # noqa: BLE001 - a bad key must not crash the tab
            _log.warning("ai.prompt_run_failed key=%s error=%s", key, exc)
            return
        body = spec.render(self.gallery.values(), strict=False)
        self.chat.composer.set_text(f"**{spec.title}**\n\n{body}")
        self.setCurrentIndex(0)
        self.chat.composer.input.setFocus()

    def refresh_usage(self) -> None:
        """Recompute the usage panel from the service."""
        try:
            usage = self.service.token_usage()
        except Exception as exc:  # noqa: BLE001 - usage is informational
            _log.warning("ai.usage_failed error=%s", exc)
            return
        self.usage.update_usage(usage)

    def show_chat(self) -> None:
        """Focus the chat tab."""
        self.setCurrentIndex(0)


__all__ = [
    "ERROR_COLOR",
    "KIND_LABELS",
    "MIDDOT",
    "MUTED",
    "OK_COLOR",
    "PANEL_SOURCES",
    "USER_ACCENT",
    "WARN_COLOR",
    "AIWidget",
    "ChatView",
    "CodeBlock",
    "Composer",
    "ContextPanel",
    "MessageBubble",
    "PromptGallery",
    "TranscriptView",
    "UsagePanel",
    "split_code_blocks",
]