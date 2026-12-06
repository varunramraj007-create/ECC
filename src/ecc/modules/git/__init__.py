"""Git module: repository client with cached history and a full GUI.

Two layers:

* :mod:`.client` - :class:`~.client.GitClient`, a thin safe wrapper around the
  ``git`` binary (list argv, no shell, credentials redacted).
* :mod:`.service` - :class:`~.service.GitService`, the headless backend: active
  repository, cached status, history persistence, event publication.  No Qt.
* :mod:`.view` - :class:`~.view.GitWidget` and friends.
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .client import (
    BranchInfo,
    CommitInfo,
    FileStatus,
    FileStatusEntry,
    GitClient,
    GitResult,
    RemoteInfo,
    detect_languages,
    generate_gitignore,
)
from .service import ActiveRepository, GitService


def register(container: Any, events: EventBus) -> GitService:
    """Create the service and register it under ``"git"``."""
    service = GitService(container, events)
    container.register(service, "git", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.GitWidget`)."""
    from .view import GitWidget

    return GitWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562) - importing the package must not need Qt."""
    if name == "GitWidget":
        from .view import GitWidget

        return GitWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ActiveRepository",
    "BranchInfo",
    "CommitInfo",
    "FileStatus",
    "FileStatusEntry",
    "GitClient",
    "GitResult",
    "GitService",
    "GitWidget",
    "RemoteInfo",
    "create_view",
    "detect_languages",
    "generate_gitignore",
    "register",
]
