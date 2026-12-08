"""Headless AI service: conversations, streaming, task helpers, usage.

Registered as ``"ai"``.  This is the whole assistant minus the pixels - it runs
on a worker thread, in a script or in a test with no Qt anywhere.

Invariants
----------
* **Nothing raises out of a network call.**  Every provider failure is caught,
  published as a status message plus a notification, and returned as a
  :class:`~ecc.modules.ai.providers.CompletionResult` whose ``finish_reason`` is
  ``"error"``.  A dropped Wi-Fi connection must not take the UI thread with it.
* **Cancellation is cooperative and per conversation.**  Each in-flight
  request owns a :class:`~ecc.modules.ai.providers.CancellationToken`; ``stop``
  flips it, the stream loop notices between chunks and returns.  Aborting a
  thread mid-``httpx`` call would leak the socket instead.
* **Storage is reached only through repositories**, obtained from the session
  handed over by the ``database`` service, and every transaction is opened and
  committed around the work so a cancelled request leaves no half-written row.
* **Secrets never pass through here.**  The service hands the
  :class:`~ecc.core.security.CredentialService` to the provider registry and
  never reads a key itself.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ecc.core.errors import ECCError, ProviderError, StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger, redact
from ecc.data.models import Conversation
from ecc.data.repositories.ai import (
    ConversationRepository,
    MessageRepository,
    PromptRepository,
)

from . import prompts as prompt_lib
from . import router as router_lib
from .context import ContextBuilder, ContextRequest, estimate_tokens
from .providers import (
    MODEL_CATALOG,
    CancellationToken,
    ChatMessage,
    CompletionChunk,
    CompletionRequest,
    CompletionResult,
    ProviderRegistry,
    estimate_cost,
    model_info,
    until_cancelled,
)

_log = get_logger(__name__)

#: Largest slice of the context window used when replaying history.
HISTORY_RESERVE = 2_048

#: Default reply cap, so a runaway generation cannot bill for 100k tokens.
DEFAULT_MAX_TOKENS = 2_048

#: Characters of a diff or log handed to a task helper before truncating.
TASK_INPUT_CHARS = 20_000

#: Messages fetched for the conversation list.
CONVERSATION_PAGE = 50

#: Requests listed in the usage ledger's "recent" table.
LEDGER_RECENT = 50

#: Which part of ECC sent a request, for the usage ledger.  Anything not listed
#: (a task prompt such as ``commit_message``) is shown title-cased.
PURPOSE_LABELS: dict[str, str] = {
    "chat": "Chat",
    "regenerate": "Chat (regenerate)",
    "editor": "Editor assistant",
    "agent": "Folder agent",
    "task": "Task",
}


def purpose_label(purpose: str) -> str:
    """Human name of the feature that sent a request."""
    key = (purpose or "").strip()
    return PURPOSE_LABELS.get(key) or (key.replace("_", " ").capitalize() if key else "Other")


def is_priced(model: str) -> bool:
    """True when ECC knows what *model* costs (router and local models it does not)."""
    info = model_info(model)
    return bool(info.input_cost_per_1k or info.output_cost_per_1k)


class AIService:
    """Conversations, streaming completions and prompt-driven task helpers."""

    name = "ai"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
        credentials: Any = None,
        registry: ProviderRegistry | None = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self.ai_config = getattr(self.config, "ai", self.config)
        self.credentials = credentials if credentials is not None else self._credentials()
        self.registry = registry or ProviderRegistry(self.credentials)
        self.builder = ContextBuilder()
        #: Live cancellation tokens keyed by conversation id.
        self._tokens: dict[int, CancellationToken] = {}
        self._providers: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._started = False
        self._subs = [
            self.events.subscribe(Topic.AI_CREDENTIALS_CHANGED, self.on_credentials_changed)
        ]

    def on_credentials_changed(self, _event: Any = None) -> None:
        """Drop cached provider verdicts and instances after a credential or endpoint change.

        Instances go too: a provider reads its address and key once, so a
        cached one would keep talking to the old router.
        """
        self.registry.invalidate()
        with self._lock:
            stale, self._providers = list(self._providers.values()), {}
        for provider in stale:
            close = getattr(provider, "close", None)
            if callable(close):
                close()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Seed the prompt library so the gallery and task helpers are usable."""
        if self._started:
            return
        self._started = True
        try:
            created = self.seed_prompts()
            _log.info(
                "ai.started prompts_seeded=%d providers=%s", created, self.providers()
            )
        except StorageError as exc:
            # A missing database must not stop the module loading; the panel
            # renders with whatever is already stored.
            _log.warning("ai.start_seed_failed error=%s", exc)

    def stop(self) -> None:
        """Cancel every in-flight request and release pooled connections."""
        for _sub in self._subs:
            _sub.unsubscribe()
        self._subs.clear()
        with self._lock:
            conversations = list(self._tokens)
            providers = list(self._providers.values())
            self._providers.clear()
        for conversation_id in conversations:
            self.stop_request(conversation_id, reason="ECC was closed before the reply arrived")
        for provider in providers:
            try:
                provider.close()
            except Exception as exc:  # noqa: BLE001 - shutdown must not raise
                _log.debug("ai.provider_close_failed error=%s", exc)
        self._started = False

    # -------------------------------------------------------------- providers
    def providers(self) -> list[str]:
        """Every registered provider id."""
        return self.registry.names()

    def available_providers(self) -> list[str]:
        """Provider ids that could serve a request right now."""
        return self.registry.available_providers(self.credentials)

    def provider_status(self) -> list[dict[str, Any]]:
        """One row per provider for the model chooser's tooltip and settings."""
        return self.registry.describe(self.credentials)

    # ---------------------------------------------------------------- router
    def secret_values(self) -> list[str]:
        """Saved credential values, so callers can strip them from text they send out."""
        if not self.credentials:
            return []
        found: list[str] = []
        names = (
            router_lib.ROUTER_KEY_NAME,
            "openai_api_key",
            "anthropic_api_key",
            "gemini_api_key",
            "github_token",
        )
        for name in names:
            value = (self.credentials.get(name) or "").strip()
            if value:
                found.append(value)
        return found

    def router_settings(self) -> dict[str, Any]:
        """What the router dialog and the folder gate need to know."""
        key = (self.credentials.get(router_lib.ROUTER_KEY_NAME) or "") if self.credentials else ""
        url = str(getattr(self.ai_config, "router_url", "") or "")
        return {
            "url": url,
            "has_key": bool(key.strip()),
            "configured": bool(url and key.strip()),
            "required": bool(getattr(self.ai_config, "router_required", True)),
            "model": str(getattr(self.ai_config, "default_model", "") or ""),
        }

    def check_router(self, url: str | None = None, key: str | None = None) -> router_lib.RouterCheck:
        """Test a router connection.  A missing address or key means the saved one."""
        url = url if url is not None else self.router_settings()["url"]
        return router_lib.check_connection(url, self._router_key(key))

    def _router_key(self, typed: str | None) -> str:
        """The key to use: what was typed, else the one already saved."""
        return (typed or "").strip() or (self.credentials.get(router_lib.ROUTER_KEY_NAME) or "")

    def configure_router(
        self, url: str, key: str | None = None, *, model: str = ""
    ) -> router_lib.RouterCheck:
        """Check, then save, the router's address and key and make it the default provider.

        Nothing is saved when the check fails, so a typo cannot replace a
        working setup.  The key goes to the credential store, never to the
        settings file.
        """
        from ecc.core.config import config_store

        key = self._router_key(key)
        check = router_lib.check_connection(url, key)
        if not check.ok:
            return check
        self.credentials.set(router_lib.ROUTER_KEY_NAME, key)
        self.ai_config.router_url = router_lib.normalise_router_url(url)
        self.ai_config.default_provider = "router"
        # A leftover default such as a vendor model may not exist on the router.
        current = str(getattr(self.ai_config, "default_model", "") or "")
        chosen = model or (current if current in check.models else "")
        if not chosen and check.models:
            chosen = check.models[0]
        if chosen:
            self.ai_config.default_model = chosen
        config_store.save(self.config)
        if self.events is not None:
            self.events.publish(Topic.AI_CREDENTIALS_CHANGED, credential=router_lib.ROUTER_KEY_NAME)
        else:  # pragma: no cover - the bus is always present
            self.on_credentials_changed()
        # The address is the user's own: it stays out of the log, like the key.
        _log.info("ai.router_configured models=%d model=%s", len(check.models), self.ai_config.default_model)
        return check

    def default_provider_name(self) -> str:
        """The configured provider, resolved to something that actually works."""
        return self.registry.default_provider(self.config, self.credentials).name

    def provider(
        self,
        name: str = "",
        *,
        model: str = "",
        cached: bool = True,
    ) -> Any:
        """Return a provider instance.

        A cached instance is reused so the HTTP connection pool survives between
        requests; a different model does not need a different provider, so the
        cache is keyed on the provider id alone.
        """
        key = self.registry.resolve(name or self.ai_config.default_provider or "")
        if not key:
            key = self.registry.default_provider(self.config, self.credentials).name
        with self._lock:
            existing = self._providers.get(key)
        if existing is not None and cached:
            return existing
        instance = self.registry.create(key, self.credentials)
        if not cached:
            return instance
        with self._lock:
            self._providers[key] = instance
            stale = self._providers.get(key)
        _log.debug("ai.provider_ready name=%s cached=%s", key, stale is existing)
        return instance

    def models(self, provider: str = "") -> list[Any]:
        """Model catalogue for the chooser, cheapest-but-good first as declared."""
        instance = self.provider(provider)
        return instance.model_list()

    def resolve_model(self, model: str = "", provider: str = "") -> str:
        """The model id a request will actually use."""
        if model:
            return model
        configured = str(getattr(self.ai_config, "default_model", "") or "")
        if configured:
            return configured
        return self.provider(provider).default_model

    def context_window(self, model: str = "", provider: str = "") -> int:
        """Context window of the model a request would use.

        A router model ECC has no data on gets ``ai.router_context_window``
        rather than the generic 8k fallback.
        """
        resolved = self.resolve_model(model, provider)
        info = model_info(resolved)
        if info not in MODEL_CATALOG.values() and self._uses_router(provider):
            return int(getattr(self.ai_config, "router_context_window", 0) or 32_768)
        return info.context_window

    def _uses_router(self, provider: str = "") -> bool:
        name = provider or str(getattr(self.ai_config, "default_provider", "") or "")
        return self.registry.resolve(name) == "router"

    def estimate(self, model: str, tokens_in: int, tokens_out: int) -> float:
        """USD estimate for a call - the same maths the usage panel uses."""
        return estimate_cost(model or self.resolve_model(), tokens_in, tokens_out)

    # ---------------------------------------------------------- conversations
    def create_conversation(
        self,
        title: str = "",
        *,
        project_id: int | None = None,
        kind: str = "chat",
    ) -> Conversation:
        """Create a conversation row.  Returns the ORM object; it is detached after the call."""
        with self._db_session() as session:
            conversation = ConversationRepository(session).create(
                title=title or "New conversation", project_id=project_id, kind=kind
            )
            conversation_id = conversation.id
        _log.info("ai.conversation_created id=%s kind=%s", conversation_id, kind)
        self.events.publish(Topic.AI_CONTEXT_CHANGED, conversation_id=conversation_id, reason="created")
        return self.require_conversation(conversation_id)

    def list_conversations(
        self, limit: int = CONVERSATION_PAGE, *, project_id: int | None = None
    ) -> list[Conversation]:
        """Recent conversations, pinned first."""
        with self._db_session() as session:
            found = ConversationRepository(session).recent(limit, project_id)
            return [self._detach_conversation(conversation) for conversation in found]

    def require_conversation(self, conversation_id: int) -> Conversation:
        """Load one conversation or raise :class:`StorageError`."""
        with self._db_session() as session:
            conversation = ConversationRepository(session).get(int(conversation_id))
            if conversation is None:
                raise StorageError(
                    f"No such conversation: {conversation_id}", conversation_id=conversation_id
                )
            return self._detach_conversation(conversation)

    def rename_conversation(self, conversation: Any, title: str) -> Conversation:
        """Rename a conversation, deriving a title from *auto_title* when asked."""
        conversation_id = self._conversation_id(conversation)
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            repo.rename(row, title.strip() or "Untitled")
        _log.info("ai.conversation_renamed id=%s", conversation_id)
        self.events.publish(Topic.AI_CONTEXT_CHANGED, conversation_id=conversation_id, reason="renamed")
        return self.require_conversation(conversation_id)

    def delete_conversation(self, conversation: Any) -> bool:
        """Delete a conversation and every message in it."""
        conversation_id = self._conversation_id(conversation)
        self.stop_request(conversation_id, reason="conversation deleted")
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = repo.get(conversation_id)
            if row is None:
                return False
            repo.delete(row)
        _log.info("ai.conversation_deleted id=%s", conversation_id)
        self.events.publish(Topic.AI_CONTEXT_CHANGED, conversation_id=conversation_id, reason="deleted")
        return True

    def search_conversations(self, query: str, limit: int = CONVERSATION_PAGE) -> list[Conversation]:
        """Search titles and message bodies."""
        if not (query or "").strip():
            return []
        with self._db_session() as session:
            hits = ConversationRepository(session).search(query, limit)
            return [self._detach_conversation(conversation) for conversation, _snippet in hits]

    def messages(self, conversation: Any) -> list[Any]:
        """Every message in a conversation, oldest first, detached."""
        conversation_id = self._conversation_id(conversation)
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            return [
                self._detach_message(message)
                for message in sorted(row.messages, key=lambda m: m.sequence)
            ]

    def export_conversation(
        self, conversation: Any, *, fmt: str = "markdown", path: str | Path | None = None
    ) -> str:
        """Render a transcript as markdown or JSON, optionally writing it to *path*.

        Returns the rendered text.  Raises :class:`StorageError` for an unknown
        format rather than guessing, because a silently mislabelled export is
        worse than an error message.
        """
        conversation_id = self._conversation_id(conversation)
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            data = repo.export(row)
            markdown = repo.to_markdown(row)
        kind = (fmt or "markdown").strip().lower()
        if kind in ("md", "markdown"):
            text = markdown
        elif kind == "json":
            text = json.dumps(data, indent=2, default=str)
        else:
            raise StorageError(
                f"Unknown export format: {fmt!r}", supported=("markdown", "json")
            )
        if path:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, "utf-8")
            _log.info("ai.conversation_exported id=%s path=%s format=%s", conversation_id, target, kind)
        return text

    # ------------------------------------------------------------- messaging
    def send(
        self,
        conversation: Any,
        text: str,
        *,
        context: ContextRequest | None = None,
        model: str = "",
        stream: bool = True,
        purpose: str = "chat",
        system: str = "",
    ) -> CompletionResult:
        """Send one message and return the assistant's reply.

        This is the blocking form: with ``stream=True`` the chunks are still
        published on :attr:`Topic.AI_STREAM_CHUNK` as they arrive, so a view can
        render progressively while the caller simply waits for the result.  Use
        :meth:`stream` directly to consume the iterator yourself.
        """
        sink: dict[str, Any] = {}
        for _chunk in self._run(
            conversation, text, context=context, model=model, stream=stream,
            purpose=purpose, system=system, sink=sink,
        ):
            pass
        result = sink.get("result")
        if result is None:  # pragma: no cover - _run always sets it
            result = self._error_result("No provider produced a result", model)
        return result

    def stream(
        self,
        conversation: Any,
        text: str,
        *,
        context: ContextRequest | None = None,
        model: str = "",
        purpose: str = "chat",
        system: str = "",
    ) -> Iterator[CompletionChunk]:
        """Stream the reply, publishing each chunk on :attr:`Topic.AI_STREAM_CHUNK`.

        The generator persists the assistant message and publishes
        :attr:`Topic.AI_REQUEST_FINISHED` when it is exhausted.  Abandoning it
        early means the reply is not stored, which is the correct outcome for a
        cancelled request.
        """
        return self._run(
            conversation, text, context=context, model=model, stream=True,
            purpose=purpose, system=system, sink={},
        )

    def regenerate(
        self,
        conversation: Any,
        *,
        context: ContextRequest | None = None,
        model: str = "",
        stream: bool = True,
    ) -> CompletionResult:
        """Delete the last exchange and ask the same question again.

        Uses :meth:`MessageRepository.delete_last_exchange`, so the user turn is
        removed together with its reply and the sequence numbers stay dense.
        """
        conversation_id = self._conversation_id(conversation)
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            last_user = next(
                (m for m in reversed(row.messages) if m.role == "user"), None
            )
            prompt_text = last_user.content if last_user is not None else ""
            removed = MessageRepository(session).delete_last_exchange(row)
        if not prompt_text:
            _log.info("ai.regenerate_no_prompt id=%s", conversation_id)
            return self._error_result("There is no earlier question to regenerate", model)
        _log.info("ai.regenerated id=%s removed=%d", conversation_id, removed)
        return self.send(
            conversation_id, prompt_text, context=context, model=model, stream=stream,
            purpose="regenerate",
        )

    def stop_request(self, conversation_id: int, *, reason: str = "cancelled by user") -> bool:
        """Cancel the in-flight request for a conversation.

        Named ``stop_request`` and not ``stop`` because ``stop`` is the container
        lifecycle hook mandated by the module contract; overloading it would make
        shutdown cancel a request with an argument list it cannot accept.
        Cooperative: the token is flipped and the stream loop notices between
        chunks.  Returns ``True`` when a request was actually running.
        """
        with self._lock:
            token = self._tokens.get(int(conversation_id))
        if token is None:
            return False
        token.cancel(reason)
        _log.info("ai.request_cancelled id=%s reason=%s", conversation_id, reason)
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source="ai",
            text=f"Stopping AI request… ({reason})",
            level="warning",
        )
        return True

    #: Reads better at the call site for the "stop generating" action.
    stop_generation = stop_request

    def is_running(self, conversation_id: int) -> bool:
        """True while a request for this conversation is in flight."""
        with self._lock:
            token = self._tokens.get(int(conversation_id))
        return token is not None and not token.cancelled

    # ---------------------------------------------------------------- prompts
    def seed_prompts(self) -> int:
        """Insert the shipped prompt library.  Idempotent; returns rows created."""
        with self._db_session() as session:
            created = PromptRepository(session).seed_builtins()
        if created:
            _log.info("ai.prompts_seeded created=%d", created)
        return created

    def prompts(self, category: str = "") -> list[Any]:
        """Stored prompt templates, detached, for the gallery."""
        with self._db_session() as session:
            repo = PromptRepository(session)
            rows = repo.search("") if not category else repo.find_all(category=category)
            return [
                prompt_lib.PromptSpec(
                    key=row.key,
                    title=row.title,
                    template=row.template,
                    variables=tuple(row.variables or ()),
                    category=row.category,
                    system_role=row.system_role or "",
                    builtin=bool(row.builtin),
                )
                for row in rows
            ]

    def render_prompt(self, key: str, values: dict[str, Any] | None = None) -> str:
        """Render a shipped prompt by key, for the gallery's preview."""
        return prompt_lib.render(key, values)

    # ------------------------------------------------------------ task helpers
    def explain_code(self, language: str, code: str) -> CompletionResult:
        """Line-by-line explanation of *code*."""
        return self._task("explain_code", {"language": language, "code": _clip(code)})

    def find_bugs(
        self, language: str, code: str, *, focus: str = "", conversation: Any = None
    ) -> CompletionResult:
        """Bug hunt; *focus* narrows it to one area (concurrency, memory, ...)."""
        values = {"language": language, "code": _clip(code)}
        if focus:
            values["code"] = f"{values['code']}\n\n<!-- Review focus: {focus} -->"
        return self._task("find_bugs", values, conversation=conversation)

    def refactor(
        self, language: str, code: str, *, goal: str = "", conversation: Any = None
    ) -> CompletionResult:
        """Behaviour-preserving refactor towards *goal*."""
        values = {"language": language, "code": _clip(code)}
        if goal:
            values["code"] = f"{values['code']}\n\n<!-- Refactoring goal: {goal} -->"
        return self._task("refactor", values, conversation=conversation)

    def write_tests(
        self, language: str, code: str, *, framework: str = "", conversation: Any = None
    ) -> CompletionResult:
        """Unit tests for *code*."""
        values = {"language": language, "code": _clip(code)}
        if framework:
            values["code"] = f"{values['code']}\n\n<!-- Preferred test framework: {framework} -->"
        return self._task("write_tests", values, conversation=conversation)

    def explain_error(
        self, language: str, error: str, code: str = "", *, conversation: Any = None
    ) -> CompletionResult:
        """Diagnose an error or traceback, with the surrounding code when known."""
        return self._task(
            "explain_error",
            {"language": language, "error": _clip(error), "code": _clip(code)},
            conversation=conversation,
        )

    def explain_terminal_error(
        self, shell: str, command: str, output: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Explain what a failing shell command did."""
        return self._task(
            "explain_terminal_error",
            {"shell": shell, "command": command, "output": _clip(output)},
            conversation=conversation,
        )

    def explain_git_error(
        self, state: str, command: str, output: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Explain a git failure and give the recovery steps."""
        return self._task(
            "explain_git_error",
            {"state": state, "command": command, "output": _clip(output)},
            conversation=conversation,
        )

    def commit_message(
        self, branch: str, diff: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Conventional Commits message for a diff."""
        return self._task(
            "commit_message", {"branch": branch, "diff": _clip(diff)}, conversation=conversation
        )

    def review_pull_request(
        self, title: str, description: str, diff: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Demanding senior review of a pull request."""
        return self._task(
            "review_pull_request",
            {"title": title, "description": description, "diff": _clip(diff)},
            conversation=conversation,
        )

    def generate_readme(
        self, name: str, description: str, files: str | list[str], *, conversation: Any = None
    ) -> CompletionResult:
        """README.md draft from a project name, blurb and file listing."""
        listing = files if isinstance(files, str) else "\n".join(str(f) for f in files)
        return self._task(
            "generate_readme",
            {"name": name, "description": description, "files": _clip(listing)},
            conversation=conversation,
        )

    def write_docstrings(
        self, language: str, code: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Documentation comments for *code*."""
        return self._task("write_docstrings", {"language": language, "code": _clip(code)}, conversation=conversation)

    def suggest_algorithm(
        self, problem: str, constraints: str = "", *, conversation: Any = None
    ) -> CompletionResult:
        """Three algorithms, easy to hard, with complexity analysis."""
        return self._task(
            "suggest_algorithm",
            {"problem": problem, "constraints": constraints or "none stated"},
            conversation=conversation,
        )

    def explain_concept(self, concept: str, *, conversation: Any = None) -> CompletionResult:
        """Teach a DSA concept from intuition to complexity."""
        return self._task("explain_concept", {"concept": concept}, conversation=conversation)

    def build_study_plan(
        self, weeks: int | str, subject: str, goal: str, hours: int | str, *, conversation: Any = None
    ) -> CompletionResult:
        """Week-by-week study plan with milestones and self-checks."""
        return self._task(
            "build_study_plan",
            {"weeks": weeks, "subject": subject, "goal": goal, "hours": hours},
            conversation=conversation,
        )

    def explain_serial_log(
        self, board: str, firmware: str, log: str, *, conversation: Any = None
    ) -> CompletionResult:
        """Diagnose embedded serial output."""
        return self._task(
            "explain_serial_log",
            {"board": board, "firmware": firmware, "log": _clip(log)},
            conversation=conversation,
        )

    def interpret_detections(
        self, pipeline: str, detections: str, stats: str = "", *, conversation: Any = None
    ) -> CompletionResult:
        """Interpret CV results and suggest pipeline improvements."""
        return self._task(
            "interpret_detections",
            {"pipeline": pipeline, "detections": _clip(detections), "stats": stats or "none"},
            conversation=conversation,
        )

    # ------------------------------------------------------------------ usage
    def ledger(
        self, limit: int | None = LEDGER_RECENT, *, since: float | None = None,
        project_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """One entry per AI request, newest first: what sent it and what it used.

        Each entry has ``at`` (epoch seconds), ``purpose`` and ``feature``,
        ``model``, ``provider``, ``tokens_in``, ``tokens_out``, ``latency_ms``,
        ``status`` (``ok``, ``error`` or ``cancelled``), ``cost_usd`` (``None``
        when ECC has no price for the model), ``project_id`` and ``project``.
        """
        with self._db_session() as session:
            rows = MessageRepository(session).ledger_rows(since=since, project_id=project_id)
            entries = [_ledger_entry(*row) for row in rows]
        return entries if limit is None else entries[: max(int(limit), 0)]

    def token_usage(
        self, *, since: float | None = None, project_id: int | None = None
    ) -> dict[str, Any]:
        """Totals for the usage panel, from the ledger.

        ``tokens_in`` / ``tokens_out`` are what the requests sent and received;
        ``requests``, ``failed`` and ``cancelled`` count them; ``today`` repeats
        the totals since local midnight; ``avg_in`` is the average input per
        request (a router that adds its own instructions shows up here).
        ``cost_usd`` adds up only priced models - ``priced`` says whether any
        were.  ``by_feature``, ``by_model``, ``by_project`` break the totals
        down and ``recent`` lists the latest requests.
        """
        entries = self.ledger(None, since=since, project_id=project_id)
        midnight = time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1))

        def totals(items: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "requests": len(items),
                "tokens_in": sum(e["tokens_in"] for e in items),
                "tokens_out": sum(e["tokens_out"] for e in items),
                "failed": sum(1 for e in items if e["status"] == "error"),
            }

        def grouped(key: str) -> dict[str, dict[str, Any]]:
            groups: dict[str, list[dict[str, Any]]] = {}
            for entry in entries:
                groups.setdefault(str(entry[key] or "-"), []).append(entry)
            summary = {name: totals(items) for name, items in groups.items()}
            for name, items in groups.items():
                priced = [e["cost_usd"] for e in items if e["cost_usd"] is not None]
                summary[name]["cost_usd"] = round(sum(priced), 6) if priced else None
            return dict(
                sorted(summary.items(), key=lambda kv: -(kv[1]["tokens_in"] + kv[1]["tokens_out"]))
            )

        overall = totals(entries)
        priced = [e["cost_usd"] for e in entries if e["cost_usd"] is not None]
        answered = [e for e in entries if e["status"] == "ok"]
        by_model = grouped("model")
        return {
            **overall,
            "tokens_total": overall["tokens_in"] + overall["tokens_out"],
            "cancelled": sum(1 for e in entries if e["status"] == "cancelled"),
            "messages": overall["requests"],
            "avg_in": round(sum(e["tokens_in"] for e in answered) / len(answered)) if answered else 0,
            "cost_usd": round(sum(priced), 4),
            "priced": bool(priced),
            "today": totals([e for e in entries if e["at"] >= midnight]),
            "by_feature": grouped("feature"),
            "by_model": by_model,
            "by_model_cost": {name: row["cost_usd"] for name, row in by_model.items()},
            "by_project": grouped("project"),
            "recent": entries[:LEDGER_RECENT],
        }

    def conversation_usage(self, conversation: Any) -> dict[str, Any]:
        """Per-conversation token and cost totals."""
        conversation_id = self._conversation_id(conversation)
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            messages = list(row.messages)
        tokens_in = sum(int(m.tokens_in or 0) for m in messages)
        tokens_out = sum(int(m.tokens_out or 0) for m in messages)
        return {
            "conversation_id": conversation_id,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_total": tokens_in + tokens_out,
            "cost_usd": round(sum(float(m.cost_usd or 0.0) for m in messages), 4),
            "messages": len(messages),
        }

    # ============================================================ internals

    def _run(
        self,
        conversation: Any,
        text: str,
        *,
        context: ContextRequest | None,
        model: str,
        stream: bool,
        purpose: str,
        system: str,
        sink: dict[str, Any],
    ) -> Iterator[CompletionChunk]:
        """The one path every send goes through.

        Ordered deliberately: build context first (so a bad context is reported
        before anything is stored), then persist the user turn, then call the
        provider, then persist the reply.  The assistant row is written in a
        ``finally`` so a cancelled or failed request still leaves an auditable
        transcript rather than a silent gap.
        """
        conversation_id = self._conversation_id(conversation)
        prompt_text = (text or "").strip()
        request_context = context or ContextRequest()

        if not prompt_text and request_context.is_empty():
            sink["result"] = self._error_result("Nothing to send", model)
            return

        try:
            assembled = self._assemble(request_context, model)
        except ECCError as exc:
            sink["result"] = self._error_result(str(exc), model)
            self._publish_error(conversation_id, exc)
            return

        resolved_model = self.resolve_model(model)
        provider_name = ""
        started = time.perf_counter()
        token = CancellationToken()
        with self._lock:
            self._tokens[conversation_id] = token

        self.events.publish(
            Topic.AI_REQUEST_STARTED,
            conversation_id=conversation_id,
            purpose=purpose,
            model=resolved_model,
            stream=bool(stream),
            context=assembled.to_dict(),
        )
        self.events.publish(
            Topic.AI_CONTEXT_CHANGED,
            conversation_id=conversation_id,
            tokens=assembled.tokens,
            limit=assembled.limit,
            sources=assembled.kinds,
            dropped=assembled.dropped,
        )

        history = self._append_user(conversation_id, prompt_text, assembled)
        result: CompletionResult | None = None
        try:
            messages = self._build_messages(conversation_id, history, system, assembled, prompt_text)
            request = CompletionRequest(
                messages=messages,
                model=resolved_model,
                temperature=float(getattr(self.ai_config, "temperature", 0.2) or 0.0),
                max_tokens=self._max_tokens(resolved_model, purpose),
                stream=bool(stream),
                extra={"context_items": [item.label for item in assembled.items]},
            )
            provider = self.provider(provider_name)
            provider_name = provider.name
            if stream:
                chunks: list[str] = []
                usage: dict[str, Any] = {}
                # until_cancelled: Stop must not wait for the server's next word.
                for chunk in until_cancelled(provider.stream(request, cancel=token), token):
                    if chunk.done:
                        usage = dict(chunk.usage or {})
                    if chunk.text:
                        chunks.append(chunk.text)
                        self.events.publish(
                            Topic.AI_STREAM_CHUNK,
                            conversation_id=conversation_id,
                            text=chunk.text,
                            done=bool(chunk.done),
                        )
                        # Yielded as well as published: a caller iterating the
                        # generator must see exactly what a bus subscriber sees,
                        # otherwise the transcript only fills in at the very end.
                        yield chunk
                result = self._result_from_usage(
                    "".join(chunks), request, provider_name, usage,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
            else:
                result = provider.complete(request, cancel=token)
        except ProviderError as exc:
            result = self._error_result(exc.message, resolved_model, provider_name, exc)
            self._publish_error(conversation_id, exc)
        except ECCError as exc:
            result = self._error_result(str(exc), resolved_model, provider_name)
            self._publish_error(conversation_id, exc)
        except Exception as exc:  # noqa: BLE001 - no provider bug may reach the UI thread
            _log.exception("ai.unexpected_error id=%s", conversation_id, exc_info=exc)
            result = self._error_result(f"{type(exc).__name__}: {exc}", resolved_model, provider_name)
            self._publish_error(conversation_id, StorageError(str(exc)))
        finally:
            with self._lock:
                self._tokens.pop(conversation_id, None)

        if token.cancelled and result is not None and result.finish_reason != "error":
            result.finish_reason = "cancelled"
            result.error = token.reason

        stored = self._append_assistant(conversation_id, result, purpose)
        sink["result"] = stored
        self.events.publish(
            Topic.AI_REQUEST_FINISHED,
            conversation_id=conversation_id,
            purpose=purpose,
            model=stored.model,
            provider=stored.provider,
            status="ok" if stored.finish_reason != "error" else "error",
            finish_reason=stored.finish_reason,
            tokens_in=stored.tokens_in,
            tokens_out=stored.tokens_out,
            cost_usd=stored.cost_usd,
            latency_ms=round(stored.latency_ms, 2),
        )
        yield CompletionChunk(
            text="",
            done=True,
            usage={"tokens_in": stored.tokens_in, "tokens_out": stored.tokens_out},
        )

    # ---------------------------------------------------------- request build
    def _assemble(self, context: ContextRequest, model: str) -> Any:
        """Build the context block for the model this request will use."""
        window = self.context_window(model)
        return self.builder.build(context, context_window=window)

    def _max_tokens(self, model: str, purpose: str = "chat") -> int:
        """Reply cap: never more than a slice of the window the context left free.

        The folder agent writes whole edit blocks and new files, so it may use
        ``ai.agent_max_tokens`` instead of the chat default.
        """
        window = self.context_window(model)
        cap = DEFAULT_MAX_TOKENS
        if purpose == "agent":
            cap = int(getattr(self.ai_config, "agent_max_tokens", 0) or DEFAULT_MAX_TOKENS)
        return max(256, min(cap, window // 4))

    def _build_messages(
        self,
        conversation_id: int,
        history: list[dict[str, str]],
        system: str,
        assembled: Any,
        prompt_text: str,
    ) -> list[ChatMessage]:
        """System turn (if any) + recent history + the final user message."""
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage("system", system))
        elif assembled.items:
            messages.append(ChatMessage("system", prompt_lib.DEFAULT_SYSTEM_ROLE))

        window = self.context_window()
        budget = max(assembled.limit, 512)
        for entry in self._fit_history(history, window - budget - HISTORY_RESERVE):
            messages.append(ChatMessage(entry["role"], entry["content"]))
        # The context block rides on the final turn rather than a separate one:
        # one user message is what every provider here expects as "now".
        content = self.builder.prompt(
            ContextRequest(extra={}), question=prompt_text, context_window=window
        )
        if assembled.text:
            content = f"{prompt_text}\n\n---\n\nContext captured by the Engineering Command Center:\n\n{assembled.text}"
        messages.append(ChatMessage("user", content))
        return messages

    def _fit_history(self, history: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
        """Most recent turns that fit in *limit* tokens, oldest first.

        Never starts on a reply: a model shown an answer without its question
        is more confused than one shown neither.
        """
        budget = max(int(limit), 256)
        used = 0
        kept: list[dict[str, str]] = []
        for entry in reversed(history):
            cost = estimate_tokens(entry.get("content", "")) + 4
            if kept and used + cost > budget:
                break
            kept.append(entry)
            used += cost
        kept.reverse()
        while kept and kept[0].get("role") != "user":
            kept.pop(0)
        return kept

    @staticmethod
    def _answered_turns(messages: list[Any]) -> list[dict[str, str]]:
        """The earlier exchanges worth showing the model: each question with its real answer.

        Left out, with the question they answered: failed requests ("AI request
        failed ..."), the offline stub's canned replies, and empty replies. Sent
        as history they are not context but noise, and a model asked "hi" after
        them answers the noise - it copied the stub's "configure a provider"
        advice back to the user. A question that never got a reply is left out too.
        """
        turns: list[dict[str, str]] = []
        question: Any = None
        for message in messages:
            if message.role == "user":
                question = message
            elif message.role == "assistant" and question is not None:
                failed = (message.finish_reason or "") == "error"
                stub = (message.provider or "") == "echo"
                if not failed and not stub and (message.content or "").strip():
                    turns.append({"role": "user", "content": question.content})
                    turns.append({"role": "assistant", "content": message.content})
                question = None
        return turns

    def _append_user(self, conversation_id: int, text: str, assembled: Any) -> list[dict[str, str]]:
        """Persist the user turn and return the earlier exchanges to send as history.

        The new turn itself is not part of the history: :meth:`_build_messages`
        sends it last, with its context, exactly once.
        """
        snapshot = {"sources": assembled.kinds, "tokens": assembled.tokens, "limit": assembled.limit}
        if assembled.dropped:
            snapshot["dropped"] = assembled.dropped
        with self._db_session() as session:
            repo = ConversationRepository(session)
            row = self._require_row(repo, conversation_id)
            earlier = sorted(row.messages, key=lambda m: m.sequence)
            history = self._answered_turns(earlier)
            MessageRepository(session).append(
                row, "user", redact(text), provider="", model="",
                context=snapshot, finish_reason="submitted",
            )
        return history

    def _append_assistant(
        self, conversation_id: int, result: CompletionResult, purpose: str = "chat"
    ) -> CompletionResult:
        """Persist the reply (including failures) so the transcript stays honest.

        The reply doubles as the usage ledger's record of the request, so it also
        notes which feature sent it.
        """
        try:
            with self._db_session() as session:
                repo = ConversationRepository(session)
                row = self._require_row(repo, conversation_id)
                if result.provider:
                    row.provider = result.provider
                if result.model:
                    row.model = result.model
                MessageRepository(session).append(
                    row,
                    "assistant",
                    result.text,
                    provider=result.provider,
                    model=result.model,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                    cost_usd=result.cost_usd,
                    latency_ms=result.latency_ms,
                    finish_reason=result.finish_reason,
                    meta={"purpose": purpose},
                )
                repo.touch(row)
        except StorageError as exc:
            _log.warning("ai.persist_failed id=%s error=%s", conversation_id, exc)
        self.events.publish(
            Topic.AI_MESSAGE,
            conversation_id=conversation_id,
            role="assistant",
            content=result.text,
            model=result.model,
            provider=result.provider,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            cost_usd=result.cost_usd,
            finish_reason=result.finish_reason,
            ok=result.ok,
        )
        return result

    # ---------------------------------------------------------- task dispatch
    def _task(
        self,
        task: str,
        values: dict[str, Any],
        *,
        conversation: Any = None,
        stream: bool = False,
    ) -> CompletionResult:
        """Render a builtin prompt and run it, in a task conversation by default.

        The result is stored like any other reply, so the usage panel and the
        transcript stay consistent, but the caller only has to handle the
        :class:`CompletionResult`.
        """
        try:
            system, body = prompt_lib.build_task_prompt(task, values)
        except ECCError as exc:
            _log.warning("ai.task_prompt_invalid task=%s error=%s", task, exc)
            self._publish_error(None, exc)
            return self._error_result(str(exc), "")
        if conversation is None:
            conversation = self.create_conversation(
                title=_title_from(body, task), kind="task"
            )
        return self.send(
            conversation, body, stream=stream, purpose=task, system=system
        )

    # ------------------------------------------------------------- utilities
    def _result_from_usage(
        self,
        text: str,
        request: CompletionRequest,
        provider: str,
        usage: dict[str, Any],
        *,
        latency_ms: float,
    ) -> CompletionResult:
        tokens_in = int(usage.get("tokens_in") or 0) or request.prompt_tokens_estimate()
        tokens_out = int(usage.get("tokens_out") or 0) or max(estimate_tokens(text), 1)
        if usage.get("cancelled"):
            return CompletionResult(
                text=text,
                model=request.model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                finish_reason="cancelled",
                latency_ms=latency_ms,
                provider=provider,
                error="cancelled",
            )
        return CompletionResult(
            text=text,
            model=request.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            finish_reason=str(usage.get("finish_reason") or "stop"),
            latency_ms=latency_ms,
            cost_usd=estimate_cost(request.model, tokens_in, tokens_out),
            provider=provider,
        )

    def _error_result(
        self,
        message: str,
        model: str,
        provider: str = "",
        exc: BaseException | None = None,
    ) -> CompletionResult:
        """A failed completion, shaped like a successful one.

        Returning rather than raising is deliberate: a view that has to guard
        every call site with ``try`` will eventually miss one, and a widget that
        throws inside a slot takes the whole app down with it.
        """
        code = getattr(exc, "code", "provider.failed") if exc is not None else "provider.failed"
        return CompletionResult(
            text=f"**AI request failed** (`{code}`)\n\n{redact(message)}",
            model=model,
            tokens_in=0,
            tokens_out=0,
            finish_reason="error",
            latency_ms=0.0,
            cost_usd=0.0,
            provider=provider,
            error=message,
        )

    def _publish_error(self, conversation_id: int | None, exc: BaseException) -> None:
        """Surface a failure on the bus; handlers must never see an exception."""
        message = redact(getattr(exc, "message", None) or str(exc))
        severity = getattr(exc, "severity", "error")
        code = getattr(exc, "code", "error")
        retryable = bool(getattr(exc, "retryable", False))
        hint = exc.context.get("hint") if hasattr(exc, "context") else ""
        _log.warning("ai.request_failed code=%s retryable=%s error=%s", code, retryable, message)
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source="ai",
            text=message[:200],
            level="error" if severity == "error" else "warning",
        )
        self.events.publish(
            Topic.NOTIFY,
            source="ai",
            title="AI request failed",
            message=message[:600],
            level=severity,
            code=code,
            conversation_id=conversation_id,
            hint=str(hint or ""),
        )
        self.events.publish(
            Topic.ERROR_RAISED,
            source="ai",
            message=message,
            code=code,
            conversation_id=conversation_id,
        )

    # -------------------------------------------------------------- database
    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            database = self.container.get("database")
            if database is not None:
                return database
        from ecc.data.db import db as default_db

        return default_db

    def _db_session(self) -> Any:
        database = self._db()
        if database is None:
            raise StorageError("No database service is registered")
        return database.session()

    def _credentials(self) -> Any:
        """The credential service, from the container when available."""
        if self.container is not None and hasattr(self.container, "get"):
            service = self.container.get("credentials")
            if service is not None:
                return service
        from ecc.core.security import CredentialService

        return CredentialService()

    @staticmethod
    def _require_row(repo: ConversationRepository, conversation_id: int) -> Conversation:
        row = repo.get(conversation_id)
        if row is None:
            raise StorageError(
                f"No such conversation: {conversation_id}", conversation_id=conversation_id
            )
        return row

    @staticmethod
    def _conversation_id(conversation: Any) -> int:
        """Accept a row, an id or anything with an ``id``."""
        if isinstance(conversation, bool):
            raise StorageError("Invalid conversation reference")
        if isinstance(conversation, int):
            return conversation
        identifier = getattr(conversation, "id", None)
        if isinstance(identifier, int):
            return identifier
        raise StorageError(
            f"Not a conversation reference: {type(conversation).__name__}",
            conversation_id=str(conversation),
        )

    @staticmethod
    def _detach_conversation(conversation: Conversation) -> Conversation:
        """Snapshot a row's scalar fields so it survives the session closing.

        The view holds these across edits and a later save; a live ORM instance
        would raise ``DetachedInstanceError`` the moment the session closed.
        """
        return Conversation(
            id=conversation.id,
            project_id=conversation.project_id,
            title=conversation.title,
            provider=conversation.provider,
            model=conversation.model,
            kind=conversation.kind,
            is_pinned=conversation.is_pinned,
            message_count=conversation.message_count,
            total_tokens=conversation.total_tokens,
            meta=dict(conversation.meta or {}),
        )

    @staticmethod
    def _detach_message(message: Any) -> Any:
        return type(message)(
            id=message.id,
            conversation_id=message.conversation_id,
            sequence=message.sequence,
            role=message.role,
            content=message.content,
            reasoning=message.reasoning or "",
            provider=message.provider or "",
            model=message.model or "",
            tokens_in=message.tokens_in or 0,
            tokens_out=message.tokens_out or 0,
            cost_usd=message.cost_usd or 0.0,
            latency_ms=message.latency_ms or 0.0,
            finish_reason=message.finish_reason or "",
            is_cached=bool(message.is_cached),
            context_snapshot=dict(message.context_snapshot or {}),
            created_at=message.created_at,
        )


# ==================================================================== helpers


def _clip(text: str, limit: int = TASK_INPUT_CHARS) -> str:
    """Cap a task input, saying so at the cut.

    A truncated diff without a marker makes the model confidently review code
    that is not there.
    """
    body = (text or "").strip()
    if len(body) <= limit:
        return body
    dropped = len(body) - limit
    return f"{body[:limit]}\n\n... [{dropped:,} characters truncated by ECC before sending] ..."


def _title_from(body: str, task: str) -> str:
    """A conversation title for a task run, derived from the prompt."""
    first = next((line.strip() for line in body.splitlines() if line.strip()), "")
    label = prompt_lib.TASK_PROMPTS.get(task, task).replace("_", " ")
    if first:
        return f"{label}: {first[:60]}"
    return label.title()



def _ledger_entry(message: Any, kind: str, project_id: int | None, project: str) -> dict[str, Any]:
    """A stored reply as a ledger entry (see :meth:`AIService.ledger`)."""
    meta = message.meta if isinstance(message.meta, dict) else {}
    purpose = str(meta.get("purpose") or kind or "chat")
    finish = str(message.finish_reason or "")
    model = str(message.model or "")
    return {
        "id": message.id,
        "at": float(message.created_at or 0.0),
        "purpose": purpose,
        "feature": purpose_label(purpose),
        "model": model,
        "provider": str(message.provider or ""),
        "tokens_in": int(message.tokens_in or 0),
        "tokens_out": int(message.tokens_out or 0),
        "latency_ms": float(message.latency_ms or 0.0),
        "status": "error" if finish == "error" else "cancelled" if finish == "cancelled" else "ok",
        "cost_usd": float(message.cost_usd or 0.0) if is_priced(model) else None,
        "conversation_id": message.conversation_id,
        "project_id": project_id,
        "project": project or ("No folder" if project_id is None else f"Project {project_id}"),
    }

__all__ = [
    "CONVERSATION_PAGE",
    "DEFAULT_MAX_TOKENS",
    "HISTORY_RESERVE",
    "LEDGER_RECENT",
    "PURPOSE_LABELS",
    "TASK_INPUT_CHARS",
    "AIService",
    "is_priced",
    "purpose_label",
]