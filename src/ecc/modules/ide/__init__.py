"""IDE module: editor, explorer, outline, search and status.

The module is split the way the rest of ECC is:

* :mod:`.service` - :class:`~ecc.modules.ide.service.IDEService`, the headless
  backend (buffers, files, search, symbols, formatting).  No Qt imports.
* :mod:`.symbols` / :mod:`.highlighter` - symbol extraction and Pygments
  highlighting, both usable without a widget.
* :mod:`.view` - the PySide6 widgets, including :class:`EditorWidget`.

:func:`register` creates the service; :func:`create_view` builds the widget the
shell embeds.  The widget classes are resolved lazily (PEP 562) because
``view`` imports PySide6 and this package must stay importable in a headless
process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ecc.core.events import EventBus

from .service import (
    Diagnostic,
    EditorDocument,
    EditorSession,
    ExternalChange,
    FilePreview,
    FormatResult,
    IDEService,
    ReplaceResult,
    ReplaceSummary,
    SearchHit,
    Severity,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .view import (
        CodeEditor,
        EditorStatusBar,
        EditorTabs,
        EditorWidget,
        ExplorerPanel,
        LineNumberArea,
        SearchPanel,
        SymbolOutline,
    )


def register(container: Any, events: EventBus) -> IDEService:
    """Create the IDE service and register it under ``"ide"``."""
    service = IDEService(container, events)
    container.register(service, "ide", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> EditorWidget:
    """Create the module's main widget (:class:`~.view.EditorWidget`)."""
    from .view import EditorWidget

    return EditorWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the widget classes lazily (PEP 562).

    ``view`` pulls in PySide6, so importing ``ecc.modules.ide`` must not
    require a Qt display - only ``create_view`` (or an explicit attribute
    access) touches the widgets.
    """
    widgets = {
        "CodeEditor",
        "EditorStatusBar",
        "EditorTabs",
        "EditorWidget",
        "ExplorerPanel",
        "LineNumberArea",
        "SearchPanel",
        "SymbolOutline",
    }
    if name in widgets:
        from . import view

        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CodeEditor",
    "Diagnostic",
    "EditorDocument",
    "EditorSession",
    "EditorStatusBar",
    "EditorTabs",
    "EditorWidget",
    "ExplorerPanel",
    "ExternalChange",
    "FilePreview",
    "FormatResult",
    "IDEService",
    "LineNumberArea",
    "ReplaceResult",
    "ReplaceSummary",
    "SearchHit",
    "SearchPanel",
    "Severity",
    "SymbolOutline",
    "create_view",
    "register",
]