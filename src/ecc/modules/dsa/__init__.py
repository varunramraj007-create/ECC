"""DSA module: problem bank, sandboxed judge and progress tracking.

Three layers:

* :mod:`.problem_bank` - seeded problems, topics, import/export.  No Qt.
* :mod:`.judge` - :class:`~.judge.SubmissionHarness` runs code against cases.
  No Qt.
* :mod:`.service` - :class:`~.service.DSAService`, the headless backend that
  ties the bank, the judge, persistence and events together.  No Qt.
* :mod:`.view` - :class:`~.view.DSAWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .judge import JudgeResult, SubmissionHarness, TestCaseSpec, TestOutcome
from .problem_bank import ProblemSpec, all_specs, seed, spec_for
from .service import DSAService


def register(container: Any, events: EventBus) -> DSAService:
    """Create the service and register it under ``"dsa"``."""
    service = DSAService(container, events)
    container.register(service, "dsa", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.DSAWidget`)."""
    from .view import DSAWidget

    return DSAWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "DSAWidget":
        from .view import DSAWidget

        return DSAWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DSAService",
    "DSAWidget",
    "JudgeResult",
    "ProblemSpec",
    "SubmissionHarness",
    "TestCaseSpec",
    "TestOutcome",
    "all_specs",
    "create_view",
    "register",
    "seed",
    "spec_for",
]
