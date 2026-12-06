"""Learning module: subjects, study timer, goals, achievements and progress.

Two layers:

* :mod:`.service` - :class:`~.service.LearningService`, the headless backend:
  subject/topic CRUD, study sessions, streaks, goals, the achievement catalogue
  with its predicates.  No Qt.
* :mod:`.view` - :class:`~.view.LearningWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import LearningService


def register(container: Any, events: EventBus) -> LearningService:
    """Create the service and register it under ``"learning"``."""
    service = LearningService(container, events)
    container.register(service, "learning", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.LearningWidget`)."""
    from .view import LearningWidget

    return LearningWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "LearningWidget":
        from .view import LearningWidget

        return LearningWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LearningService", "LearningWidget", "create_view", "register"]
