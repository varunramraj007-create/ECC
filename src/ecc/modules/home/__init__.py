"""Home module: the personal dashboard.

Two layers:

* :mod:`.service` - :class:`~.service.HomeService`, which aggregates every
  other module's summary into one dict.  No Qt, no tables of its own.
* :mod:`.view` - :class:`~.view.HomeWidget`, rearrangeable cards.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import HomeService


def register(container: Any, events: EventBus) -> HomeService:
    """Create the service and register it under ``"home"``."""
    service = HomeService(container, events)
    container.register(service, "home", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.HomeWidget`)."""
    from .view import HomeWidget

    return HomeWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "HomeWidget":
        from .view import HomeWidget

        return HomeWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["HomeService", "HomeWidget", "create_view", "register"]
