"""PySide6 widgets for the IDE: editor, tabs, explorer, search, status bar.

Everything here is presentation.  No widget writes to the database and none of
them import another module's service - they go through :class:`IDEService`
obtained from the container, and communicate outward over the event bus.

Layout:

* :mod:`._common` - colours, editor constants and small Qt helpers
* :mod:`.editor`  - :class:`CodeEditor`, its gutter and word completion
* :mod:`.panels`  - editor tabs, file explorer, symbol outline
* :mod:`.search`  - workspace search and replace
* :mod:`.status`  - the editor status bar and the diff dialog
* :mod:`.widget`  - :class:`EditorWidget`, which assembles all of the above

Two Qt porting notes worth knowing before editing the editor:

* PySide6 does not expose ``QPlainTextEdit.setLineNumberArea`` (protected in
  Qt), so the gutter is a child widget positioned by hand and the text viewport
  is inset with ``setViewportMargins``.
* ``QPlainTextEdit.foldAll``/``unfold`` are protected too, so folding is
  implemented by hiding ``QTextBlock``s.  It is deliberately minimal -
  indent-based regions, no gutter markers - but it round-trips correctly.
"""

from __future__ import annotations

from ._common import (
    BRACKET_FG,
    CURRENT_LINE_BG,
    GUTTER_BG,
    GUTTER_FG,
    INDENT_TRIGGERS,
    MODIFIED_DOT,
    OPEN_PAIRS,
    PARAGRAPH_SEPARATOR,
    WATCH_INTERVAL_MS,
)
from .editor import CodeEditor, CompletionModel, LineNumberArea
from .panels import SYMBOL_STYLES, EditorTabs, ExplorerPanel, SymbolOutline
from .search import SearchPanel
from .status import EditorStatusBar
from .widget import EditorWidget, config_or_none, swap_editor_text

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
