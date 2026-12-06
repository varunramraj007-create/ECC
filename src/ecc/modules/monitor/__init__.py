"""Monitor module: CPU, RAM, disk, network and process snapshots.

Two layers:

* :mod:`.service` - :class:`~.service.MonitorService`, the headless psutil
  backend with metric persistence.  No Qt.
* :mod:`.view` - :class:`~.view.MonitorWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import MonitorService


def register(container: Any, events: EventBus) -> MonitorService:
    """Create the service and register it under ``"monitor"``."""
    service = MonitorService(container, events)
    container.register(service, "monitor", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.MonitorWidget`)."""
    from .view import MonitorWidget

    return MonitorWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "MonitorWidget":
        from .view import MonitorWidget

        return MonitorWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["MonitorService", "MonitorWidget", "create_view", "register"]
