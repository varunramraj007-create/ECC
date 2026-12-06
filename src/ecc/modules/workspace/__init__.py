"""Workspace module: session state shared by every other module."""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .service import OpenFile, WorkspaceService


def register(container: Any, events: EventBus) -> WorkspaceService:
    service = WorkspaceService(container, events)
    container.register(service, "workspace", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    from .view import WorkspaceStatusBar

    return WorkspaceStatusBar(container, events, parent)


__all__ = ["OpenFile", "WorkspaceService", "register", "create_view"]