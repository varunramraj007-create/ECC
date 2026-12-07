"""Journal module: the open folder's ``JOURNAL.md``.

Two layers:

* :mod:`.service` - :class:`~.service.JournalService` and the file format.
  No Qt.
* :mod:`.panel` - :class:`~.panel.JournalPanel`, shown beside the IDE editor.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import Journal, JournalEntry, JournalError, JournalService


def register(container: Any, events: EventBus) -> JournalService:
    """Create the service and register it under ``"journal"``.

    The container starts it, which subscribes it to the build and AI-edit events.
    """
    service = JournalService(container, events)
    container.register(service, "journal", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """The Journal panel for the open folder."""
    from .panel import JournalPanel

    service = container.get("journal") if container is not None else None
    return JournalPanel(service or JournalService(container, events), events, parent=parent)


def __getattr__(name: str) -> Any:
    """Resolve the panel lazily (PEP 562) - importing the package must not need Qt."""
    if name == "JournalPanel":
        from .panel import JournalPanel

        return JournalPanel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Journal",
    "JournalEntry",
    "JournalError",
    "JournalPanel",
    "JournalService",
    "create_view",
    "register",
]
