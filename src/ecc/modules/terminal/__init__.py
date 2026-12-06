"""Terminal module: real shell sessions with history and explanations.

The module is a dispatcher, not an emulator.  Each command is handed to a real
shell (``powershell``, ``cmd``, ``bash``, ``wsl`` ...) in non-interactive mode,
so behaviour matches what the user already knows and every command has a real
exit code.  Three pieces:

* :mod:`.shells` - detect and drive the platform shells.
* :mod:`.history` - command log, search, completion and navigation.
* :mod:`.explainer` - an offline knowledge base that explains a command line.
* :mod:`.service` - the headless :class:`TerminalService` (no Qt).
* :mod:`.view` - the PySide6 widgets.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .explainer import (
    CommandDoc,
    Explanation,
    FlagDoc,
    commands_in_category,
    explain,
    explain_many,
    known_command,
    search,
)
from .history import CommandHistoryService, HistoryEntry, Suggestion
from .service import TerminalService, TerminalSessionState
from .shells import (
    PROFILES,
    ShellSpec,
    available_shells,
    build_env,
    default_shell,
    get_shell,
    history_file,
    require_shell,
)


def register(container: Any, events: EventBus) -> TerminalService:
    """Create the service and register it under ``"terminal"``."""
    service = TerminalService(container, events)
    container.register(service, "terminal", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.TerminalPanel`)."""
    from .view import TerminalPanel

    return TerminalPanel(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve :class:`~.view.TerminalPanel` lazily (PEP 562).

    ``view`` imports PySide6, and this package must stay importable - and the
    service usable - in a headless process that has no Qt display.
    """
    if name == "TerminalPanel":
        from .view import TerminalPanel

        return TerminalPanel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PROFILES",
    "CommandDoc",
    "CommandHistoryService",
    "Explanation",
    "FlagDoc",
    "HistoryEntry",
    "ShellSpec",
    "Suggestion",
    "TerminalPanel",
    "TerminalService",
    "TerminalSessionState",
    "available_shells",
    "build_env",
    "commands_in_category",
    "create_view",
    "default_shell",
    "explain",
    "explain_many",
    "get_shell",
    "history_file",
    "known_command",
    "register",
    "require_shell",
    "search",
]