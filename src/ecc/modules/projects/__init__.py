"""Projects module: registry, statistics and lifecycle for project folders.

Two layers:

* :mod:`.service` - :class:`~.service.ProjectsService`, the headless backend.
  No Qt.
* :mod:`.view` - :class:`~.view.ProjectsWidget` and friends.

Opening/closing the *active* project is delegated to
:class:`~ecc.modules.workspace.service.WorkspaceService` so there is exactly
one owner of session state.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import ProjectsService


def register(container: Any, events: EventBus) -> ProjectsService:
    """Create the service and register it under ``"projects"``."""
    service = ProjectsService(container, events)
    container.register(service, "projects", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.ProjectsWidget`)."""
    from .view import ProjectsWidget

    return ProjectsWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "ProjectsWidget":
        from .view import ProjectsWidget

        return ProjectsWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ProjectsService", "ProjectsWidget", "create_view", "register"]
