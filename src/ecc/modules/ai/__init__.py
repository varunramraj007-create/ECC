"""AI assistant module.

Four layers, each usable on its own:

* :mod:`.providers` - transport, credentials, model catalogue, retries
* :mod:`.context`   - assembles editor/terminal/git/device context for a prompt
* :mod:`.prompts`   - renders the shipped prompt library
* :mod:`.service`   - :class:`AIService`, the headless brain (no Qt)
* :mod:`.view`      - :class:`AIWidget`, the PySide6 panels
"""

from __future__ import annotations

from typing import Any

from ecc.core.events import EventBus

from .context import (
    AssembledContext,
    ContextBuilder,
    ContextItem,
    ContextRequest,
    estimate_tokens,
)
from .prompts import (
    PromptSpec,
    all_prompts,
    build_task_prompt,
    categories,
    get_prompt,
    render,
)
from .providers import (
    MODEL_CATALOG,
    AIProvider,
    AnthropicProvider,
    CancellationToken,
    ChatMessage,
    CompletionChunk,
    CompletionRequest,
    CompletionResult,
    EchoProvider,
    GeminiProvider,
    ModelInfo,
    OllamaProvider,
    OpenAIProvider,
    ProviderRegistry,
    estimate_cost,
)
from .service import AIService


def register(container: Any, events: EventBus) -> AIService:
    """Create the service and register it under ``"ai"``."""
    service = AIService(container, events)
    container.register(service, "ai", replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (:class:`~.view.AIWidget`)."""
    from .view import AIWidget

    return AIWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the view lazily (PEP 562).

    ``view`` imports PySide6, and this package must stay importable - and the
    service usable - in a headless process with no Qt display.
    """
    if name in ("AIWidget", "ChatView", "ContextPanel", "PromptGallery"):
        from . import view

        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AIProvider",
    "AIService",
    "AIWidget",
    "AnthropicProvider",
    "AssembledContext",
    "CancellationToken",
    "ChatMessage",
    "ChatView",
    "CompletionChunk",
    "CompletionRequest",
    "CompletionResult",
    "ContextBuilder",
    "ContextItem",
    "ContextPanel",
    "ContextRequest",
    "EchoProvider",
    "GeminiProvider",
    "MODEL_CATALOG",
    "ModelInfo",
    "OllamaProvider",
    "OpenAIProvider",
    "PromptGallery",
    "PromptSpec",
    "ProviderRegistry",
    "all_prompts",
    "build_task_prompt",
    "categories",
    "create_view",
    "estimate_cost",
    "estimate_tokens",
    "get_prompt",
    "register",
    "render",
]