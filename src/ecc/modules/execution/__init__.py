"""Code execution module."""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .engine import (
    EXEC_LANGUAGES,
    ExecutionEngine,
    ExecutionRequest,
    ExecutionResult,
    ExecutionService,
    Language,
    RunStatus,
    ToolchainLocator,
    detect_language,
)


def register(container: Any, events: EventBus) -> ExecutionService:
    service = ExecutionService(container, events)
    container.register(service, "execution", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    from .view import RunOutputPanel

    return RunOutputPanel(container, events, parent)


__all__ = [
    "EXEC_LANGUAGES",
    "ExecutionEngine",
    "ExecutionRequest",
    "ExecutionResult",
    "ExecutionService",
    "Language",
    "RunStatus",
    "ToolchainLocator",
    "create_view",
    "detect_language",
    "register",
]