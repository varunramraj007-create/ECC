"""Database module: schema browser, read-only SQL, health and backups.

Two layers:

* :mod:`.service` - :class:`~.service.DatabaseService`, the headless backend.
  No Qt.
* :mod:`.view` - :class:`~.view.DatabaseWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import DatabaseService


def register(container: Any, events: EventBus) -> DatabaseService:
    """Create the service and register it under ``"database"``.

    Whatever raw :class:`~ecc.data.db.Database` the bootstrap registered
    first is handed to the service, so ``service.database`` keeps working
    after this registration shadows it.
    """
    previous = container.get("database") if container else None
    service = DatabaseService(container, events)
    if isinstance(previous, DatabaseService):
        # Re-registration (e.g. the shell builds its own registry): keep the
        # original raw handle instead of falling back to the default file.
        service._raw = previous._raw
    elif previous is not None:
        service._raw = previous
    container.register(service, "database", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.DatabaseWidget`)."""
    from .view import DatabaseWidget

    return DatabaseWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "DatabaseWidget":
        from .view import DatabaseWidget

        return DatabaseWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["DatabaseService", "DatabaseWidget", "create_view", "register"]
