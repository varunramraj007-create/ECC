"""Tasks module: kanban board, deadlines and time tracking.

Two layers:

* :mod:`.service` - :class:`~.service.TasksService`, the headless backend.
  No Qt.
* :mod:`.view` - :class:`~.view.TasksWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import STATUSES, TasksService


def register(container: Any, events: EventBus) -> TasksService:
    """Create the service and register it under ``"tasks"``."""
    service = TasksService(container, events)
    container.register(service, "tasks", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.TasksWidget`)."""
    from .view import TasksWidget

    return TasksWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "TasksWidget":
        from .view import TasksWidget

        return TasksWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["STATUSES", "TasksService", "TasksWidget", "create_view", "register"]
