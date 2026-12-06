"""Notes module: markdown notes with search, pins and backlinks.

Two layers:

* :mod:`.service` - :class:`~.service.NotesService`, the headless backend.
  No Qt.
* :mod:`.view` - :class:`~.view.NotesWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import NotesService


def register(container: Any, events: EventBus) -> NotesService:
    """Create the service and register it under ``"notes"``."""
    service = NotesService(container, events)
    container.register(service, "notes", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.NotesWidget`)."""
    from .view import NotesWidget

    return NotesWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "NotesWidget":
        from .view import NotesWidget

        return NotesWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["NotesService", "NotesWidget", "create_view", "register"]
