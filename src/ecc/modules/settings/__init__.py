"""Settings module: configuration, credentials and tool detection.

Two layers:

* :mod:`.service` - :class:`~.service.SettingsService`, the headless backend.
  No Qt.
* :mod:`.view` - :class:`~.view.SettingsWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import CREDENTIALS, SECTIONS, SettingsService


def register(container: Any, events: EventBus) -> SettingsService:
    """Create the service and register it under ``"settings"``."""
    service = SettingsService(container, events)
    container.register(service, "settings", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.SettingsWidget`)."""
    from .view import SettingsWidget

    return SettingsWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "SettingsWidget":
        from .view import SettingsWidget

        return SettingsWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["CREDENTIALS", "SECTIONS", "SettingsService", "SettingsWidget", "create_view", "register"]
