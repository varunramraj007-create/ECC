"""Chat provider abstraction - transport, credentials, pricing, retries.

Design
------
One tiny, provider-agnostic request/response shape (:class:`CompletionRequest`
in, :class:`CompletionResult` out) plus a per-provider translation layer.  The
service above never learns that Anthropic calls it ``max_tokens`` while Gemini
calls it ``generationConfig.maxOutputTokens``.

Transport
    ``httpx`` is used when importable, ``requests`` otherwise, and a missing
    backend becomes a :class:`~ecc.core.errors.ProviderError` rather than an
    ``ImportError`` escaping into the UI.  One :class:`HttpClient` per provider
    instance is reused for every call, so connection pooling and keep-alive
    work exactly as they do in the user's own tooling.

Secrets
    A provider never accepts a key from the caller.  It reads it from
    :class:`~ecc.core.security.CredentialService` (whose env store means
    ``ECC_SECRET_OPENAI_API_KEY`` always wins), keeps it in a private attribute
    and never logs, echoes or serialises it.  Every outbound message that might
    echo a credential goes through
    :func:`ecc.core.logging_setup.redact` first.

Error mapping
    ``401``/``403`` -> :class:`ProviderAuthError`, ``429`` ->
    :class:`ProviderRateLimit` (carrying ``retry_after``), ``5xx``, ``408`` and
    timeouts -> a *retryable* :class:`ProviderError`.  Anything else is a
    non-retryable :class:`ProviderError` carrying a redacted body excerpt.

Cancellation
    :func:`retry` and every stream loop honour a :class:`CancellationToken`, so
    a UI "stop" never waits out a full request timeout.
"""

from __future__ import annotations

import json
import os
import queue
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ecc.core.errors import ProviderAuthError, ProviderError, ProviderRateLimit
from ecc.core.logging_setup import get_logger, redact

_log = get_logger(__name__)

try:  # pragma: no cover - depends on the environment
    import httpx as _httpx
except ImportError:  # pragma: no cover
    _httpx = None  # type: ignore[assignment]

try:  # pragma: no cover - depends on the environment
    import requests as _requests
except ImportError:  # pragma: no cover
    _requests = None  # type: ignore[assignment]

#: Which transport is actually in use: ``"httpx"``, ``"requests"`` or ``""``.
HTTP_BACKEND = "httpx" if _httpx is not None else ("requests" if _requests is not None else "")

#: Characters kept from an error body when reporting it to the user.
BODY_EXCERPT = 800

#: Backoff schedule for :func:`retry` (seconds, before jitter).
RETRY_BASE_DELAY = 0.5
RETRY_MAX_DELAY = 12.0
RETRY_JITTER = 0.3
#: Default for ``ai.reply_silence_timeout``: how long a streamed reply may send
#: nothing before that try is given up and retried.
REPLY_SILENCE_TIMEOUT = 45.0
#: Longest "retry after" a rate limit is waited out.  A server that asks for
#: more (one router asked for 1m 28s) gets an error the user can act on now,
#: instead of a chat that looks frozen.
RATE_LIMIT_MAX_WAIT = 20.0
#: A 429 whose message says this is out of quota or credit: waiting won't help.
_QUOTA_WORDS = re.compile(r"quota|insufficient[_ ]credit|billing|credit balance", re.IGNORECASE)

#: Streaming granularity of the offline stub, so the UI code path is exercised.
ECHO_CHUNK_CHARS = 24
ECHO_CHUNK_DELAY = 0.01

#: Connection probe timeout for keyless (local) providers.  Loopback either
#: answers in single-digit milliseconds or is not there at all, so this only
#: needs to be long enough to survive a busy machine.
LOCAL_PROBE_TIMEOUT = 0.75

#: How long a probe verdict is trusted before the provider is re-checked.
USABLE_CACHE_TTL = 30.0


# ====================================================================== models


@dataclass
class ChatMessage:
    """One turn in a conversation."""

    role: str
    content: str
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.name:
            payload["name"] = self.name
        return payload


@dataclass
class CompletionRequest:
    """A provider-agnostic completion request."""

    messages: list[ChatMessage] = field(default_factory=list)
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 2048
    stream: bool = False
    stop: list[str] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def system_prompt(self) -> str:
        """Concatenated ``system`` turns, which several APIs take separately."""
        return "\n\n".join(m.content for m in self.messages if m.role == "system")

    @property
    def conversation(self) -> list[ChatMessage]:
        """Every non-system turn."""
        return [m for m in self.messages if m.role != "system"]

    def prompt_tokens_estimate(self) -> int:
        """Cheap 4-chars-per-token estimate, used when a vendor omits usage."""
        return sum(len(m.content) // 4 + 4 for m in self.messages)


@dataclass
class CompletionChunk:
    """One streamed fragment.  ``done`` marks the terminal chunk."""

    text: str = ""
    done: bool = False
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class CompletionResult:
    """A finished completion, with the numbers the usage panel shows."""

    text: str = ""
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    provider: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.finish_reason != "error"

    @property
    def total_tokens(self) -> int:
        return int(self.tokens_in) + int(self.tokens_out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "provider": self.provider,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 2),
            "finish_reason": self.finish_reason,
            "error": self.error,
        }


@dataclass(frozen=True)
class ModelInfo:
    """Static facts about one model: window size and price."""

    id: str
    name: str = ""
    context_window: int = 8192
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0
    supports_streaming: bool = True
    vision: bool = False

    @property
    def label(self) -> str:
        return self.name or self.id

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "context_window": self.context_window,
            "input_cost_per_1k": self.input_cost_per_1k,
            "output_cost_per_1k": self.output_cost_per_1k,
            "supports_streaming": self.supports_streaming,
            "vision": self.vision,
        }


#: Used for any model id we have no price for (custom endpoints, proxies).
UNKNOWN_MODEL = ModelInfo(id="unknown", name="Unknown model", context_window=8192, vision=False)


# ====================================================================== catalog

#: Prices are USD per 1,000 tokens.  They are a planning aid only - they are
#: what the vendors publish for standard (non-batch) tiers and they drift.
MODEL_CATALOG: dict[str, ModelInfo] = {
    # ---- OpenAI -----------------------------------------------------------
    "gpt-5.1": ModelInfo("gpt-5.1", "GPT-5.1", 400_000, 1.25, 10.00, True, True),
    "gpt-5.1-mini": ModelInfo("gpt-5.1-mini", "GPT-5.1 mini", 400_000, 0.25, 2.00, True, True),
    "gpt-5": ModelInfo("gpt-5", "GPT-5", 400_000, 1.25, 10.00, True, True),
    "gpt-5-mini": ModelInfo("gpt-5-mini", "GPT-5 mini", 400_000, 0.25, 2.00, True, True),
    "gpt-5-nano": ModelInfo("gpt-5-nano", "GPT-5 nano", 400_000, 0.05, 0.40, True, True),
    "o4-mini": ModelInfo("o4-mini", "o4-mini (reasoning)", 200_000, 1.10, 4.40, True, True),
    "gpt-4.1": ModelInfo("gpt-4.1", "GPT-4.1", 1_047_576, 2.00, 8.00, True, True),
    "gpt-4.1-mini": ModelInfo("gpt-4.1-mini", "GPT-4.1 mini", 1_047_576, 0.40, 1.60, True, True),
    "gpt-4.1-nano": ModelInfo("gpt-4.1-nano", "GPT-4.1 nano", 1_047_576, 0.10, 0.40, True, True),
    "gpt-4o": ModelInfo("gpt-4o", "GPT-4o", 128_000, 2.50, 10.00, True, True),
    "gpt-4o-mini": ModelInfo("gpt-4o-mini", "GPT-4o mini", 128_000, 0.15, 0.60, True, True),
    # ---- Anthropic --------------------------------------------------------
    "claude-opus-4-5": ModelInfo("claude-opus-4-5", "Claude Opus 4.5", 200_000, 5.00, 25.00, True, True),
    "claude-sonnet-4-5": ModelInfo(
        "claude-sonnet-4-5", "Claude Sonnet 4.5", 200_000, 3.00, 15.00, True, True
    ),
    "claude-haiku-4-5": ModelInfo(
        "claude-haiku-4-5", "Claude Haiku 4.5", 200_000, 1.00, 5.00, True, True
    ),
    "claude-3-7-sonnet-latest": ModelInfo(
        "claude-3-7-sonnet-latest", "Claude Sonnet 3.7", 200_000, 3.00, 15.00, True, True
    ),
    "claude-3-5-haiku-latest": ModelInfo(
        "claude-3-5-haiku-latest", "Claude Haiku 3.5", 200_000, 0.80, 4.00, True, True
    ),
    # ---- Google -----------------------------------------------------------
    # Confirmed against GET /v1beta/models on 2026-10: the 2.x family is closed
    # to *new* API keys, so offering it as the default produced an
    # "no longer available to new users" error on the very first request.
    "gemini-3.8-flash": ModelInfo(
        "gemini-3.8-flash", "Gemini 3.8 Flash", 1_048_576, 0.30, 2.50, True, True
    ),
    "gemini-3.7-flash": ModelInfo(
        "gemini-3.7-flash", "Gemini 3.7 Flash", 1_048_576, 0.30, 2.50, True, True
    ),
    "gemini-3.6-flash": ModelInfo(
        "gemini-3.6-flash", "Gemini 3.6 Flash", 1_048_576, 0.30, 2.50, True, True
    ),
    "gemini-3.5-flash": ModelInfo(
        "gemini-3.5-flash", "Gemini 3.5 Flash", 1_048_576, 0.30, 2.50, True, True
    ),
    "gemini-3.5-flash-lite": ModelInfo(
        "gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite", 1_048_576, 0.10, 0.40, True, True
    ),
    "gemini-3.1-flash-lite": ModelInfo(
        "gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite", 1_048_576, 0.10, 0.40, True, True
    ),
    # ``-latest`` aliases track the newest point release without a code change.
    "gemini-flash-latest": ModelInfo(
        "gemini-flash-latest", "Gemini Flash (latest)", 1_048_576, 0.30, 2.50, True, True
    ),
    "gemini-flash-lite-latest": ModelInfo(
        "gemini-flash-lite-latest", "Gemini Flash Lite (latest)", 1_048_576, 0.10, 0.40, True, True
    ),
    # ---- Ollama (local; free, because the user's electricity is not a token) -
    "llama3.1:8b": ModelInfo("llama3.1:8b", "Llama 3.1 8B (local)", 131_072, 0.0, 0.0, True, True),
    "qwen2.5-coder:7b": ModelInfo(
        "qwen2.5-coder:7b", "Qwen2.5 Coder 7B (local)", 32_768, 0.0, 0.0, True, False
    ),
    "codellama:13b": ModelInfo("codellama:13b", "Code Llama 13B (local)", 16_384, 0.0, 0.0, True, False),
    "mistral:7b": ModelInfo("mistral:7b", "Mistral 7B (local)", 32_768, 0.0, 0.0, True, False),
    "gemma3:4b": ModelInfo("gemma3:4b", "Gemma 3 4B (local)", 128_000, 0.0, 0.0, True, True),
    # ---- Offline stub -----------------------------------------------------
    "echo": ModelInfo("echo", "Echo (offline stub)", 8_192, 0.0, 0.0, True, False),
}


def model_info(model: str) -> ModelInfo:
    """Look up *model*, falling back to a safe unknown entry.

    Matching is exact first, then case-insensitive, then by prefix, so a dated
    snapshot such as ``gpt-4o-2024-08-06`` still resolves to ``gpt-4o`` and
    keeps both a real context window and a real price.
    """
    key = (model or "").strip()
    if key in MODEL_CATALOG:
        return MODEL_CATALOG[key]
    lowered = key.lower()
    for candidate, info in MODEL_CATALOG.items():
        if lowered == candidate.lower():
            return info
    for candidate, info in MODEL_CATALOG.items():
        if lowered.startswith(candidate.lower()):
            return info
    if not key:
        return UNKNOWN_MODEL
    return ModelInfo(id=key, name=key, context_window=UNKNOWN_MODEL.context_window)


def estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    """USD estimate for one call, from :data:`MODEL_CATALOG`.

    Local and unknown models cost nothing as far as the ledger is concerned.
    """
    info = model_info(model)
    return round(
        (max(int(tokens_in), 0) / 1000.0) * info.input_cost_per_1k
        + (max(int(tokens_out), 0) / 1000.0) * info.output_cost_per_1k,
        6,
    )


# ================================================================ cancellation


class CancellationToken:
    """Cooperative cancellation shared by the service and a provider call."""

    __slots__ = ("_event", "reason")

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason = ""

    def cancel(self, reason: str = "cancelled by user") -> None:
        self.reason = reason or "cancelled by user"
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        """Sleep up to *timeout* seconds; returns ``True`` if cancelled."""
        return self._event.wait(max(0.0, float(timeout)))

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise ProviderError(
                self.reason or "Request cancelled",
                provider="",
                retryable=False,
                cancelled=True,
            )


#: How often :func:`until_cancelled` looks at the token while the server is silent.
CANCEL_POLL = 0.05

_END = object()


def until_cancelled[T](
    items: Iterable[T], cancel: CancellationToken | None, *, poll: float = CANCEL_POLL
) -> Iterator[T]:
    """Yield from *items*, ending the moment *cancel* is set.

    A provider's stream blocks while the server says nothing, and a router can
    say nothing for 20 seconds while a slow model starts, so a token checked
    between chunks leaves Stop doing nothing until the first word arrives.
    Here the stream is read on a helper thread and the token is looked at every
    *poll* seconds, so a cancel ends the wait at once: the iterator just stops,
    as it does when Stop lands between chunks.

    The helper thread is left to finish: it closes the stream as soon as the
    server sends anything (or the request times out), and what it reads is
    dropped.  Errors from *items* are raised here, in the caller's thread.
    """
    if cancel is None:
        yield from items
        return
    handoff: queue.Queue[tuple[bool, Any]] = queue.Queue()

    def pump() -> None:
        try:
            for item in items:
                handoff.put((True, item))
                if cancel.cancelled:
                    break
        except BaseException as exc:  # noqa: BLE001 - handed to the caller's thread
            handoff.put((False, exc))
        else:
            handoff.put((True, _END))

    threading.Thread(target=pump, name="ecc-ai-stream", daemon=True).start()
    while True:
        try:
            ok, item = handoff.get(timeout=poll)
        except queue.Empty:
            if cancel.cancelled:
                return
            continue
        if not ok:
            raise item
        if item is _END or cancel.cancelled:
            return
        yield item


# ======================================================================= retry


def retry(
    func: Callable[[], Any],
    *,
    max_retries: int = 2,
    base_delay: float = RETRY_BASE_DELAY,
    max_delay: float = RETRY_MAX_DELAY,
    jitter: float = RETRY_JITTER,
    cancel: CancellationToken | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: Callable[[], float] = random.random,
) -> Any:
    """Call *func*, retrying retryable provider errors with backoff + jitter.

    Only :class:`ProviderError` with ``retryable=True`` is retried: an auth
    failure or a ``400`` is permanent and is re-raised immediately.  A
    :class:`ProviderRateLimit` waits for its ``retry_after`` when the server
    said how long.  Cancellation short-circuits the wait, so "stop" is instant.
    """
    attempt = 0
    while True:
        if cancel is not None and cancel.cancelled:
            cancel.raise_if_cancelled()
        try:
            return func()
        except ProviderRateLimit as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            if float(exc.retry_after or 0) > RATE_LIMIT_MAX_WAIT:
                raise
            attempt += 1
            delay = float(exc.retry_after or 0) or _backoff(attempt, base_delay, max_delay, jitter, rng)
            _log.warning(
                "provider.rate_limited attempt=%d delay=%.2fs provider=%s", attempt, delay, exc.provider
            )
        except ProviderError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            attempt += 1
            delay = _backoff(attempt, base_delay, max_delay, jitter, rng)
            _log.warning(
                "provider.retry attempt=%d delay=%.2fs provider=%s error=%s",
                attempt, delay, exc.provider, exc.message,
            )
        if cancel is not None and cancel.wait(delay):
            cancel.raise_if_cancelled()
        else:
            sleep(delay)


def _backoff(
    attempt: int, base: float, ceiling: float, jitter: float, rng: Callable[[], float]
) -> float:
    """Full-jitter exponential backoff, capped at *ceiling*."""
    raw = min(base * (2 ** (attempt - 1)), ceiling)
    return max(0.0, raw * (1.0 - jitter * rng()))


# ======================================================================== HTTP


@dataclass
class HttpResponse:
    """The subset of a response every provider here needs."""

    status_code: int
    text: str
    headers: dict[str, str] = field(default_factory=dict)

    def json(self, *, provider: str = "") -> Any:
        try:
            return json.loads(self.text or "{}")
        except (json.JSONDecodeError, TypeError) as exc:
            raise ProviderError(
                f"{provider or 'Provider'} returned a non-JSON response",
                provider=provider,
                status_code=self.status_code,
                body=excerpt(self.text),
            ) from exc


def excerpt(text: str, limit: int = BODY_EXCERPT) -> str:
    """A redacted, length-capped body, safe for logs and notifications."""
    cleaned = redact(text or "")
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "…"


def _timeout_errors() -> tuple[type[BaseException], ...]:
    if _httpx is not None:
        return (_httpx.TimeoutException,)
    if _requests is not None:
        return (_requests.exceptions.Timeout,)
    return ()


def _network_errors() -> tuple[type[BaseException], ...]:
    if _httpx is not None:
        return (_httpx.TransportError,)
    if _requests is not None:
        return (_requests.exceptions.RequestException,)
    return ()


class HttpClient:
    """Thin, pooled, synchronous HTTP client.

    One instance per :class:`AIProvider`, so keep-alive and connection pooling
    survive across requests.  With no HTTP library installed every call fails
    with a clear, non-retryable :class:`ProviderError` rather than an
    ``ImportError`` reaching the UI.
    """

    def __init__(self, *, timeout: float = 120.0, headers: dict[str, str] | None = None) -> None:
        self.timeout = float(timeout or 120.0)
        self._headers = dict(headers or {})
        self._client: Any = None
        self._lock = threading.RLock()

    @property
    def backend(self) -> str:
        return HTTP_BACKEND

    def _ensure(self) -> Any:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                if _httpx is not None:
                    self._client = _httpx.Client(
                        timeout=self.timeout, headers=self._headers, follow_redirects=True
                    )
                elif _requests is not None:
                    client = _requests.Session()
                    client.headers.update(self._headers)
                    self._client = client
                else:
                    raise ProviderError(
                        "No HTTP backend available - install httpx or requests",
                        retryable=False,
                        hint="pip install httpx",
                    )
        return self._client

    def close(self) -> None:
        """Release the pooled connection.  Never raises."""
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001 - closing must never raise
                _log.debug("http.close_failed error=%s", exc)

    # ------------------------------------------------------------- buffered
    def request(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        provider: str = "",
    ) -> HttpResponse:
        """Perform one buffered request."""
        client = self._ensure()
        deadline = float(timeout or self.timeout)
        merged = {**self._headers, **(headers or {})}
        try:
            if _httpx is not None:
                response = client.request(
                    method, url, json=json_body, params=params, headers=merged, timeout=deadline
                )
                return HttpResponse(response.status_code, response.text, dict(response.headers))
            response = client.request(
                method, url, json=json_body, params=params, headers=merged, timeout=deadline
            )
            return HttpResponse(response.status_code, response.text, dict(response.headers))
        except _timeout_errors() as exc:
            raise ProviderError(
                f"Request timed out after {deadline:g}s",
                provider=provider,
                retryable=True,
                timeout=True,
            ) from exc
        except _network_errors() as exc:
            raise ProviderError(
                f"Cannot reach the provider: {type(exc).__name__}",
                provider=provider,
                retryable=True,
            ) from exc

    def post(self, url: str, **kwargs: Any) -> HttpResponse:
        return self.request("POST", url, **kwargs)

    def get(self, url: str, **kwargs: Any) -> HttpResponse:
        return self.request("GET", url, **kwargs)

    # ------------------------------------------------------------- streaming
    def stream_lines(
        self,
        method: str,
        url: str,
        *,
        json_body: Any = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
        silence: float = 0.0,
        provider: str = "",
    ) -> Iterator[str]:
        """Yield decoded response lines.

        A status of ``400`` or worse raises the matching
        :class:`ProviderError` *before* the first line is yielded, which is what
        lets :func:`retry` replay a failed stream open.

        *silence*, when set, is the longest the server may send nothing at all
        (no headers, no line, no keep-alive) before a retryable timeout is
        raised; *timeout* still bounds connecting.
        """
        client = self._ensure()
        deadline = float(timeout or self.timeout)
        quiet = min(float(silence), deadline) if silence and silence > 0 else deadline
        merged = {**self._headers, **(headers or {})}
        try:
            if _httpx is not None:
                limits = _httpx.Timeout(deadline, read=quiet)
                with client.stream(
                    method, url, json=json_body, params=params, headers=merged, timeout=limits
                ) as response:
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", "replace")
                        raise status_error(response.status_code, body, dict(response.headers), provider)
                    for line in response.iter_lines():
                        if line:
                            yield line
                return
            response = client.request(
                method, url, json=json_body, params=params, headers=merged,
                timeout=(deadline, quiet), stream=True,
            )
            try:
                if response.status_code >= 400:
                    raise status_error(
                        response.status_code, response.text or "", dict(response.headers), provider
                    )
                for raw in response.iter_lines(decode_unicode=True):
                    if raw:
                        yield raw
            finally:
                response.close()
        except ProviderError:
            raise
        except _timeout_errors() as exc:
            went_quiet = quiet < deadline and "read" in type(exc).__name__.lower()
            raise ProviderError(
                f"No reply for {quiet:g}s" if went_quiet else f"Stream timed out after {deadline:g}s",
                provider=provider,
                retryable=True,
                timeout=True,
            ) from exc
        except _network_errors() as exc:
            raise ProviderError(
                f"Cannot reach the provider: {type(exc).__name__}",
                provider=provider,
                retryable=True,
            ) from exc


def status_error(
    status: int, body: str, headers: dict[str, str] | None, provider: str, *, suffix: str = ""
) -> ProviderError:
    """Translate an HTTP status into the matching typed error."""
    hdrs = {str(key).lower(): str(value) for key, value in (headers or {}).items()}
    message = f"{_api_message(body)}{suffix}"
    if status in (401, 403):
        return ProviderAuthError(
            f"{provider}: authentication failed - {message}",
            provider=provider,
            status_code=status,
            hint="Add the API key in Settings > AI, or set ECC_SECRET_<NAME> in the environment.",
        )
    if status == 429:
        out_of_quota = bool(_QUOTA_WORDS.search(message))
        return ProviderRateLimit(
            f"{provider}: {'out of quota' if out_of_quota else 'rate limited'} - {message}",
            retry_after=_retry_after(hdrs),
            provider=provider,
            status_code=status,
            retryable=not out_of_quota,
            hint="Pick another model in the chat's Model box." if out_of_quota else "",
        )
    if status in (408, 504):
        return ProviderError(
            f"{provider}: upstream timeout - {message}",
            provider=provider, status_code=status, retryable=True, timeout=True,
        )
    if status >= 500:
        return ProviderError(
            f"{provider}: server error - {message}",
            provider=provider, status_code=status, retryable=True,
        )
    return ProviderError(
        f"{provider}: request failed - {message}",
        provider=provider, status_code=status, retryable=False,
    )


def _api_message(body: str) -> str:
    """Pull ``error.message`` out of an API body, redacted."""
    try:
        payload = json.loads(body or "{}")
    except (json.JSONDecodeError, TypeError):
        return excerpt(body, 200)
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return redact(str(error["message"])[:300])
        if isinstance(error, str) and error:
            return redact(error[:300])
        for key in ("message", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value:
                return redact(value[:300])
    return excerpt(body, 200)


def _retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except (TypeError, ValueError):
        return None


def _rate_limit_hint(payload: Any) -> str:
    """Extract a "try again in ~20s" hint from a rate-limit body, if present."""
    if not isinstance(payload, dict):
        return ""
    for container in (payload, payload.get("rate_limit"), payload.get("usage")):
        if not isinstance(container, dict):
            continue
        for key in ("retry_after", "reset_requests", "resets_in_seconds"):
            value = container.get(key)
            if isinstance(value, (int, float)) and value > 0:
                return f" Retry in ~{int(value)}s."
    return ""


def _safe_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


# ===================================================================== base API


class AIProvider(ABC):
    """Base class for every chat backend.

    Subclasses implement :meth:`_build_payload`, the two URL hooks and
    :meth:`_parse_completion`.  The public :meth:`complete` / :meth:`stream` add
    retries, credential checks, timing, usage accounting and cancellation
    identically for every vendor.
    """

    #: Registry id, e.g. ``"openai"``.
    name: str = ""
    #: Human label for the model chooser.
    display_name: str = ""
    #: Credential key in :class:`~ecc.core.security.CredentialService`.
    key_name: str = ""
    #: ``False`` for local / offline providers.
    requires_key: bool = True
    #: Model used when the caller does not name one.
    default_model: str = ""
    #: Base URL; also the base of :meth:`probe_url`.
    base_url: str = ""

    def __init__(
        self,
        credentials: Any = None,
        *,
        config: Any = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        http: HttpClient | None = None,
    ) -> None:
        self.credentials = credentials
        self.config = config
        ai_config = getattr(config, "ai", config)
        self.timeout = float(
            timeout if timeout is not None else getattr(ai_config, "request_timeout", 120.0) or 120.0
        )
        self.max_retries = int(
            max_retries if max_retries is not None else getattr(ai_config, "max_retries", 2) or 0
        )
        #: Longest a streamed reply may send nothing before the try is retried.
        self.silence_timeout = float(
            getattr(ai_config, "reply_silence_timeout", REPLY_SILENCE_TIMEOUT) or 0.0
        )
        self._http = http or HttpClient(timeout=self.timeout)
        self._key: str | None = None
        self._key_loaded = False

    # ---------------------------------------------------------------- models
    @property
    def models(self) -> tuple[ModelInfo, ...]:
        """Models this provider can serve, in chooser order."""
        return (model_info(self.default_model),) if self.default_model else ()

    def model_list(self) -> list[ModelInfo]:
        """List form of :attr:`models` for the UI."""
        return list(self.models)

    def context_window(self, model: str = "") -> int:
        return model_info(model or self.default_model).context_window

    # ----------------------------------------------------------- credentials
    def api_key(self) -> str:
        """The credential for this provider, or ``""``.

        ``ECC_SECRET_<NAME>`` wins because that is what
        :class:`~ecc.core.security.CredentialService`'s env store exposes.  The
        value is cached in memory only and is never logged.
        """
        if not self._key_loaded:
            self._key = self._read_key()
            self._key_loaded = True
            if self._key:
                _log.debug(
                    "provider.key_loaded provider=%s backend=%s", self.name, self._credential_backend()
                )
        return self._key or ""

    def _read_key(self) -> str:
        if not self.key_name:
            return ""
        service = self.credentials or _default_credentials()
        getter = getattr(service, "get", None)
        if not callable(getter):
            return ""
        try:
            value = getter(self.key_name)
        except Exception as exc:  # noqa: BLE001 - a broken keyring must not crash the UI
            _log.warning("provider.key_unavailable provider=%s error=%s", self.name, exc)
            return ""
        return str(value or "").strip()

    def _credential_backend(self) -> str:
        return str(getattr(self.credentials, "backend", "none") or "none")

    def require_key(self) -> str:
        """Return the key, or raise :class:`ProviderAuthError`."""
        if not self.requires_key:
            return ""
        key = self.api_key()
        if not key:
            raise ProviderAuthError(
                f"No API key configured for {self.display_name or self.name}",
                provider=self.name,
                credential=self.key_name,
                hint=f"Add it in Settings > AI, or set ECC_SECRET_{self.key_name.upper()}",
            )
        return key

    def available(self) -> bool:
        """True when this provider could serve a request right now.

        Cheap and offline: credential presence only (plus "do we have an HTTP
        backend").  Use :meth:`validate_key` when you want to touch the network.
        """
        if self.requires_key:
            return bool(HTTP_BACKEND) and bool(self.api_key())
        return True

    def validate_key(self) -> bool:
        """Credential probe.  Never raises, never blocks for long."""
        if not self.requires_key:
            return True
        if not self.api_key() or not HTTP_BACKEND:
            return False
        try:
            response = self._http.get(
                self.probe_url(),
                headers=self.auth_headers(),
                timeout=min(self.timeout, 20.0),
                provider=self.name,
            )
        except ProviderError as exc:
            _log.debug("provider.validate_failed provider=%s error=%s", self.name, exc.message)
            return False
        if response.status_code in (401, 403):
            return False
        if response.status_code >= 500:
            # The credential may well be fine - the server is unwell.  Do not lie.
            return True
        return response.status_code < 500

    def probe_url(self) -> str:
        """Cheapest authenticated endpoint used by :meth:`validate_key`."""
        return self.base_url.rstrip("/") + "/models"

    def auth_headers(self) -> dict[str, str]:
        """Headers carrying the credential (empty for local providers)."""
        return {}

    def close(self) -> None:
        """Release the pooled connection."""
        self._http.close()

    # --------------------------------------------------------------- hooks
    @abstractmethod
    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        """Translate *request* into this vendor's JSON body."""

    @abstractmethod
    def _completion_url(self, request: CompletionRequest) -> str:
        """Endpoint for a non-streaming completion of *request*."""

    @abstractmethod
    def _stream_url(self, request: CompletionRequest) -> str:
        """Endpoint for a streaming completion of *request*."""

    @abstractmethod
    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        """Return ``(text, tokens_in, tokens_out, finish_reason)``."""

    def _stream_chunks(
        self, lines: Iterator[str], request: CompletionRequest
    ) -> Iterator[CompletionChunk]:
        """Turn raw response lines into :class:`CompletionChunk` values."""
        raise NotImplementedError

    # -------------------------------------------------------------- public API
    def complete(
        self,
        request: CompletionRequest,
        *,
        cancel: CancellationToken | None = None,
    ) -> CompletionResult:
        """One non-streaming completion, with retries and usage accounting."""
        if not request.model:
            request.model = self.default_model
        started = time.perf_counter()
        if cancel is not None:
            cancel.raise_if_cancelled()
        self.require_key()
        payload = self._build_payload(request)
        body = retry(
            lambda: self._post(self._completion_url(request), payload, request),
            max_retries=self.max_retries,
            cancel=cancel,
        )
        text, tokens_in, tokens_out, finish = self._parse_completion(body, request)
        tokens_in = int(tokens_in or request.prompt_tokens_estimate())
        tokens_out = int(tokens_out or max(len(text) // 4, 1))
        return CompletionResult(
            text=text,
            model=request.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            finish_reason=finish or "stop",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cost_usd=estimate_cost(request.model, tokens_in, tokens_out),
            provider=self.name,
        )

    def stream(
        self,
        request: CompletionRequest,
        *,
        cancel: CancellationToken | None = None,
    ) -> Iterator[CompletionChunk]:
        """Stream a completion as :class:`CompletionChunk` values.

        Only the *opening* of the stream is retried: once bytes have reached the
        caller, replaying would duplicate text in the transcript.
        """
        if not request.model:
            request.model = self.default_model
        request.stream = True
        if cancel is not None:
            cancel.raise_if_cancelled()
        self.require_key()
        payload = self._build_payload(request)
        url = self._stream_url(request)

        def open_stream() -> tuple[Iterator[str], str | None]:
            lines = iter(
                self._http.stream_lines(
                    "POST", url, json_body=payload, headers=self.auth_headers(),
                    silence=self.silence_timeout, provider=self.name,
                )
            )
            return lines, next(lines, None)

        lines, first = retry(open_stream, max_retries=self.max_retries, cancel=cancel)
        stream = lines if first is None else _chain(first, lines)
        for chunk in self._stream_chunks(stream, request):
            if cancel is not None and cancel.cancelled:
                _log.info("provider.stream_cancelled provider=%s", self.name)
                yield CompletionChunk(text="", done=True, usage={"cancelled": 1})
                return
            yield chunk

    # ------------------------------------------------------------- internals
    def _post(
        self, url: str, payload: dict[str, Any], request: CompletionRequest
    ) -> Any:
        response = self._http.post(url, json_body=payload, headers=self.auth_headers(), provider=self.name)
        if response.status_code >= 400:
            raise self._translate(response)
        return response.json(provider=self.name)

    def _translate(self, response: HttpResponse) -> ProviderError:
        """HTTP status -> typed error, with any provider-specific hint appended."""
        suffix = ""
        if response.status_code == 429:
            suffix = _rate_limit_hint(_safe_json(response.text))
        return status_error(
            response.status_code, response.text, response.headers, self.name, suffix=suffix
        )

    def _sse(self, lines: Iterator[str]) -> Iterator[tuple[str, str]]:
        """Decode ``event:``/``data:`` SSE lines into ``(event, data)`` pairs."""
        event = ""
        for line in lines:
            line = line.strip()
            if not line or line.startswith(":"):
                continue  # blank line or heartbeat comment
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                yield event, line[5:].strip()

    def _ndjson(self, lines: Iterator[str]) -> Iterator[Any]:
        """Decode a bare newline-delimited JSON stream."""
        for line in lines:
            line = line.strip()
            if line:
                yield _safe_json(line)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r} model={self.default_model!r}>"


def _chain(first: str, rest: Iterator[str]) -> Iterator[str]:
    yield first
    yield from rest


def _default_credentials() -> Any:
    """Lazily build the process-wide credential service."""
    global _DEFAULT_CREDENTIALS
    if _DEFAULT_CREDENTIALS is None:
        from ecc.core.security import CredentialService

        _DEFAULT_CREDENTIALS = CredentialService()
    return _DEFAULT_CREDENTIALS


_DEFAULT_CREDENTIALS: Any = None


# ==================================================================== OpenAI


class OpenAIProvider(AIProvider):
    """OpenAI and OpenAI-compatible ``/chat/completions`` endpoints."""

    name = "openai"
    display_name = "OpenAI"
    key_name = "openai_api_key"
    base_url = "https://api.openai.com/v1"
    default_model = "gpt-4.1-mini"

    def __init__(self, credentials: Any = None, **kwargs: Any) -> None:
        self.extra_headers = dict(kwargs.pop("extra_headers", None) or {})
        super().__init__(credentials, **kwargs)

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.require_key()}", **self.extra_headers}

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        return (
            model_info("gpt-5.1-mini"),
            model_info("gpt-5.1"),
            model_info("gpt-4.1"),
            model_info("gpt-4.1-mini"),
            model_info("gpt-4o"),
            model_info("gpt-4o-mini"),
            model_info("o4-mini"),
        )

    def _completion_url(self, request: CompletionRequest) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _stream_url(self, request: CompletionRequest) -> str:
        return self._completion_url(request)

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.to_dict() for m in request.messages],
            "temperature": request.temperature,
            "stream": bool(request.stream),
        }
        if request.max_tokens:
            payload["max_tokens"] = int(request.max_tokens)
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.tools:
            payload["tools"] = list(request.tools)
        if request.stream:
            payload["stream_options"] = {"include_usage": True}
        if request.extra:
            payload.update(request.extra)
        return payload

    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        if not isinstance(payload, dict):
            return "", 0, 0, "error"
        choices = payload.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        text = str(message.get("content") or "")
        usage = payload.get("usage") or {}
        finish = str(choices[0].get("finish_reason") or "stop") if choices else "stop"
        reasoning = str(message.get("reasoning_content") or "")
        if reasoning:
            text = f"{reasoning}\n\n{text}".strip()
        return (
            text,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            finish,
        )

    def _stream_chunks(
        self, lines: Iterator[str], request: CompletionRequest
    ) -> Iterator[CompletionChunk]:
        usage: dict[str, int] = {}
        for _event, data in self._sse(lines):
            if data == "[DONE]":
                yield CompletionChunk(text="", done=True, usage=usage)
                return
            payload = _safe_json(data)
            if not isinstance(payload, dict):
                continue
            raw_usage = payload.get("usage")
            if isinstance(raw_usage, dict):
                usage = {
                    "tokens_in": int(raw_usage.get("prompt_tokens") or 0),
                    "tokens_out": int(raw_usage.get("completion_tokens") or 0),
                }
            for choice in payload.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    yield CompletionChunk(text=str(piece), done=False)
        yield CompletionChunk(text="", done=True, usage=usage)


class RouterProvider(OpenAIProvider):
    """An OpenAI-compatible AI router such as 9Router.

    The address is the user's own, so unlike the vendor providers it has no
    default.  It is read from, in order: the ``base_url`` argument, the
    ``ECC_ROUTER_URL`` environment variable, and ``ai.router_url`` in the
    settings.  The key is the ``router_api_key`` credential.
    """

    name = "router"
    display_name = "AI router"
    key_name = "router_api_key"
    base_url = ""
    default_model = ""

    def __init__(
        self, credentials: Any = None, *, base_url: str = "", model: str = "", **kwargs: Any
    ) -> None:
        super().__init__(credentials, **kwargs)
        ai_config = getattr(self.config, "ai", self.config) if self.config is not None else None
        if ai_config is None:
            from ecc.core.config import config_store

            ai_config = config_store.load().ai
        self.base_url = (
            base_url or os.environ.get("ECC_ROUTER_URL") or getattr(ai_config, "router_url", "")
        ).strip()
        self.default_model = (model or getattr(ai_config, "default_model", "") or "").strip()
        self.silence_timeout = float(
            getattr(ai_config, "reply_silence_timeout", self.silence_timeout) or 0.0
        )
        self._remote_models: tuple[str, ...] = ()

    def available(self) -> bool:
        """Usable only once both an address and a key are configured."""
        return bool(self.base_url) and super().available()

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        names = self._remote_models or ((self.default_model,) if self.default_model else ())
        return tuple(model_info(name) for name in names)

    def list_remote_models(self) -> list[str]:
        """Model ids the router offers, from its ``/models`` endpoint."""
        response = self._http.get(
            self.probe_url(), headers=self.auth_headers(), timeout=min(self.timeout, 20.0),
            provider=self.name,
        )
        if response.status_code >= 400:
            raise status_error(response.status_code, response.text, response.headers, self.name)
        data = response.json(provider=self.name)
        items = data.get("data", []) if isinstance(data, dict) else []
        self._remote_models = tuple(
            str(item.get("id")) for item in items if isinstance(item, dict) and item.get("id")
        )
        return list(self._remote_models)


# ================================================================= Anthropic


class AnthropicProvider(AIProvider):
    """Anthropic Messages API (``/v1/messages``)."""

    name = "anthropic"
    display_name = "Anthropic Claude"
    key_name = "anthropic_api_key"
    base_url = "https://api.anthropic.com/v1"
    default_model = "claude-sonnet-4-5"
    #: Pinned API version; Anthropic requires it on every request.
    api_version = "2023-06-01"

    def auth_headers(self) -> dict[str, str]:
        return {"x-api-key": self.require_key(), "anthropic-version": self.api_version}

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        return (
            model_info("claude-sonnet-4-5"),
            model_info("claude-opus-4-5"),
            model_info("claude-haiku-4-5"),
            model_info("claude-3-7-sonnet-latest"),
            model_info("claude-3-5-haiku-latest"),
        )

    def _completion_url(self, request: CompletionRequest) -> str:
        return f"{self.base_url.rstrip('/')}/messages"

    def _stream_url(self, request: CompletionRequest) -> str:
        return self._completion_url(request)

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            # Anthropic rejects max_tokens = 0, so always send a positive value.
            "max_tokens": max(int(request.max_tokens or 0), 1),
            "temperature": request.temperature,
            "messages": [m.to_dict() for m in request.conversation],
            "stream": bool(request.stream),
        }
        system = request.system_prompt
        if system:
            payload["system"] = system
        if request.stop:
            payload["stop_sequences"] = list(request.stop)
        if request.tools:
            # Anthropic takes tools in its own schema; pass them through so a
            # caller supplying Anthropic-shaped tools is honoured.
            payload["tools"] = list(request.tools)
        if request.extra:
            payload.update(request.extra)
        return payload

    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        if not isinstance(payload, dict):
            return "", 0, 0, "error"
        blocks = payload.get("content") or []
        text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict))
        usage = payload.get("usage") or {}
        return (
            text,
            int(usage.get("input_tokens") or 0),
            int(usage.get("output_tokens") or 0),
            str(payload.get("stop_reason") or "end_turn"),
        )

    def _stream_chunks(
        self, lines: Iterator[str], request: CompletionRequest
    ) -> Iterator[CompletionChunk]:
        usage: dict[str, int] = {}
        for event, data in self._sse(lines):
            payload = _safe_json(data)
            if not isinstance(payload, dict):
                continue
            kind = payload.get("type") or event
            if kind == "content_block_delta":
                piece = (payload.get("delta") or {}).get("text")
                if piece:
                    yield CompletionChunk(text=str(piece), done=False)
            elif kind == "message_start":
                start_usage = (payload.get("message") or {}).get("usage") or {}
                usage["tokens_in"] = int(start_usage.get("input_tokens") or 0)
            elif kind == "message_delta":
                delta_usage = payload.get("usage") or {}
                if delta_usage.get("output_tokens"):
                    usage["tokens_out"] = int(delta_usage["output_tokens"])
        yield CompletionChunk(text="", done=True, usage=usage)


# ==================================================================== Gemini


class GeminiProvider(AIProvider):
    """Google Gemini ``generateContent`` endpoint."""

    name = "gemini"
    display_name = "Google Gemini"
    key_name = "gemini_api_key"
    base_url = "https://generativelanguage.googleapis.com/v1beta"
    default_model = "gemini-3.8-flash"
    #: Alternative credential key, for people who store it under the generic name.
    alternate_keys: tuple[str, ...] = ("google_api_key",)

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        # Newest first: Google closes older point releases to new keys, so the
        # most recent model is the one least likely to be refused.
        return (
            model_info("gemini-3.8-flash"),
            model_info("gemini-3.7-flash"),
            model_info("gemini-3.6-flash"),
            model_info("gemini-3.5-flash"),
            model_info("gemini-3.5-flash-lite"),
            model_info("gemini-3.1-flash-lite"),
            model_info("gemini-flash-latest"),
            model_info("gemini-flash-lite-latest"),
        )

    def _read_key(self) -> str:
        key = super()._read_key()
        if key:
            return key
        service = self.credentials or _default_credentials()
        getter = getattr(service, "get", None)
        if not callable(getter):
            return ""
        for alternate in self.alternate_keys:
            try:
                value = str(getter(alternate) or "").strip()
            except Exception as exc:  # noqa: BLE001 - a broken keyring is not fatal
                _log.warning("provider.key_unavailable provider=%s error=%s", self.name, exc)
                continue
            if value:
                return value
        return ""

    def auth_headers(self) -> dict[str, str]:
        # Gemini's documented scheme puts the key in the query string, so the
        # URL is built here and nowhere else and is never logged.
        return {}

    def _model_id(self, model: str) -> str:
        return (model or self.default_model).replace("models/", "")

    def _url(self, model: str, *, stream: bool) -> str:
        base = f"{self.base_url.rstrip('/')}/models/{self._model_id(model)}"
        key = self.require_key()
        if stream:
            return f"{base}:streamGenerateContent?alt=sse&key={key}"
        return f"{base}:generateContent?key={key}"

    def _completion_url(self, request: CompletionRequest) -> str:
        return self._url(request.model or self.default_model, stream=False)

    def _stream_url(self, request: CompletionRequest) -> str:
        return self._url(request.model or self.default_model, stream=True)

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        generation: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens:
            generation["maxOutputTokens"] = int(request.max_tokens)
        if request.stop:
            generation["stopSequences"] = list(request.stop)
        payload: dict[str, Any] = {
            "contents": [
                {"role": "user" if m.role == "user" else "model", "parts": [{"text": m.content}]}
                for m in request.conversation
            ],
            "generationConfig": generation,
        }
        system = request.system_prompt
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if request.extra:
            payload.update(request.extra)
        return payload

    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        if not isinstance(payload, dict):
            return "", 0, 0, "error"
        candidates = payload.get("candidates") or []
        text = ""
        finish = "stop"
        if candidates:
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
            finish = str(candidates[0].get("finishReason") or "stop").lower()
        usage = payload.get("usageMetadata") or {}
        return (
            text,
            int(usage.get("promptTokenCount") or 0),
            int(usage.get("candidatesTokenCount") or 0),
            finish,
        )

    def _stream_chunks(
        self, lines: Iterator[str], request: CompletionRequest
    ) -> Iterator[CompletionChunk]:
        usage: dict[str, int] = {}
        for _event, data in self._sse(lines):
            payload = _safe_json(data)
            if not isinstance(payload, dict):
                continue
            raw_usage = payload.get("usageMetadata")
            if isinstance(raw_usage, dict):
                usage = {
                    "tokens_in": int(raw_usage.get("promptTokenCount") or 0),
                    "tokens_out": int(raw_usage.get("candidatesTokenCount") or 0),
                }
            for candidate in payload.get("candidates") or []:
                for part in (candidate.get("content") or {}).get("parts") or []:
                    piece = part.get("text") if isinstance(part, dict) else None
                    if piece:
                        yield CompletionChunk(text=str(piece), done=False)
        yield CompletionChunk(text="", done=True, usage=usage)


# ===================================================================== Ollama


class OllamaProvider(AIProvider):
    """Local Ollama server (``http://localhost:11434`` by default)."""

    name = "ollama"
    display_name = "Ollama (local)"
    key_name = ""
    requires_key = False
    default_model = "llama3.1:8b"

    def __init__(
        self,
        credentials: Any = None,
        *,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(credentials, **kwargs)
        self.base_url = base_url or os.environ.get("ECC_OLLAMA_URL") or "http://localhost:11434"
        # A local model can take minutes to load before its first word: silence
        # here means "loading", not "gone".
        self.silence_timeout = 0.0

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        return (
            model_info("llama3.1:8b"),
            model_info("qwen2.5-coder:7b"),
            model_info("gemma3:4b"),
            model_info("codellama:13b"),
            model_info("mistral:7b"),
        )

    def available(self) -> bool:
        """No credential is needed, but an HTTP backend is."""
        return bool(HTTP_BACKEND)

    def validate_key(self) -> bool:
        """For Ollama, "validate" means "is the local server answering?"."""
        if not HTTP_BACKEND:
            return False
        try:
            response = self._http.get(
                self.probe_url(),
                timeout=min(self.timeout, LOCAL_PROBE_TIMEOUT),
                provider=self.name,
            )
        except ProviderError as exc:
            _log.debug("ollama.probe_failed error=%s", exc.message)
            return False
        return response.status_code < 400

    def probe_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/api/tags"

    def auth_headers(self) -> dict[str, str]:
        return {}

    def _completion_url(self, request: CompletionRequest) -> str:
        return f"{self.base_url.rstrip('/')}/api/chat"

    def _stream_url(self, request: CompletionRequest) -> str:
        return self._completion_url(request)

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens:
            options["num_predict"] = int(request.max_tokens)
        if request.stop:
            options["stop"] = list(request.stop)
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [m.to_dict() for m in request.messages],
            "stream": bool(request.stream),
            "options": options,
        }
        if request.extra:
            payload.update(request.extra)
        return payload

    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        if not isinstance(payload, dict):
            return "", 0, 0, "error"
        message = payload.get("message") or {}
        return (
            str(message.get("content") or ""),
            int(payload.get("prompt_eval_count") or 0),
            int(payload.get("eval_count") or 0),
            str(payload.get("done_reason") or "stop"),
        )

    def _stream_chunks(
        self, lines: Iterator[str], request: CompletionRequest
    ) -> Iterator[CompletionChunk]:
        usage: dict[str, int] = {}
        for payload in self._ndjson(lines):
            if not isinstance(payload, dict):
                continue
            if payload.get("error"):
                raise ProviderError(
                    f"ollama: {redact(str(payload['error']))[:300]}",
                    provider=self.name,
                    retryable=False,
                )
            piece = (payload.get("message") or {}).get("content") or ""
            if piece:
                yield CompletionChunk(text=str(piece), done=False)
            if payload.get("done"):
                usage = {
                    "tokens_in": int(payload.get("prompt_eval_count") or 0),
                    "tokens_out": int(payload.get("eval_count") or 0),
                }
        yield CompletionChunk(text="", done=True, usage=usage)


# ====================================================================== Echo


ECHO_BANNER = (
    "**[ ECC offline stub ]** No model was called - the `echo` provider returns a "
    "canned reply so the chat UI, streaming, persistence and usage meters can be "
    "exercised with no API key and no network."
)


class EchoProvider(AIProvider):
    """Deterministic offline stub.  Never touches the network."""

    name = "echo"
    display_name = "Echo (offline)"
    key_name = ""
    requires_key = False
    base_url = "echo://local"
    default_model = "echo"

    def __init__(
        self,
        credentials: Any = None,
        *,
        delay: float = ECHO_CHUNK_DELAY,
        **kwargs: Any,
    ) -> None:
        super().__init__(credentials, **kwargs)
        self.delay = max(0.0, float(delay))

    @property
    def models(self) -> tuple[ModelInfo, ...]:
        return (model_info("echo"),)

    def available(self) -> bool:
        return True

    def validate_key(self) -> bool:
        return True

    def auth_headers(self) -> dict[str, str]:
        return {}

    def probe_url(self) -> str:
        return self.base_url

    def _completion_url(self, request: CompletionRequest) -> str:
        return self.base_url

    def _stream_url(self, request: CompletionRequest) -> str:
        return self.base_url

    def _build_payload(self, request: CompletionRequest) -> dict[str, Any]:
        return {"messages": [m.to_dict() for m in request.messages]}

    def _parse_completion(
        self, payload: Any, request: CompletionRequest
    ) -> tuple[str, int, int, str]:
        """Unreachable: :meth:`complete` is overridden and never calls the API."""
        text = self._canned(request)
        return text, request.prompt_tokens_estimate(), max(len(text) // 4, 1), "stop"

    def _canned(self, request: CompletionRequest) -> str:
        """The clearly-labelled canned reply for *request*."""
        system = request.system_prompt.strip()
        turns = [m for m in request.conversation if m.role == "user"]
        question = turns[-1].content.strip() if turns else "(no user turn)"
        if len(question) > 800:
            question = question[:800] + "…"
        quoted = "\n> ".join(question.splitlines()) or question
        extras = request.extra or {}
        context_note = ""
        labels = extras.get("context_items") or []
        if labels:
            listed = ", ".join(str(label) for label in list(labels)[:12])
            context_note = f"**Context attached by ECC:** {listed}\n\n"
        return (
            f"{ECHO_BANNER}\n\n"
            f"**Prompt received** ({len(turns)} user turn(s), "
            f"~{request.prompt_tokens_estimate()} tokens):\n\n"
            f"> {quoted}\n\n"
            f"{context_note}"
            f"**Persona/system turn:** {system or '(none)'}\n\n"
            "Configure a real provider in *Settings > AI* (OpenAI, Anthropic, Gemini or a "
            "local Ollama server) to get real answers.\n\n"
            "```python\n"
            "# streaming, persistence and cost accounting all ran for real above\n"
            "print('hello from ECC')\n"
            "```"
        )

    def complete(
        self,
        request: CompletionRequest,
        *,
        cancel: CancellationToken | None = None,
    ) -> CompletionResult:
        if not request.model:
            request.model = self.default_model
        started = time.perf_counter()
        if cancel is not None:
            cancel.raise_if_cancelled()
        text = self._canned(request)
        tokens_in = request.prompt_tokens_estimate()
        tokens_out = max(len(text) // 4, 1)
        return CompletionResult(
            text=text,
            model=request.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            finish_reason="stop",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            cost_usd=0.0,
            provider=self.name,
        )

    def stream(
        self,
        request: CompletionRequest,
        *,
        cancel: CancellationToken | None = None,
    ) -> Iterator[CompletionChunk]:
        """Chunk the canned reply directly - no HTTP client is ever created."""
        if not request.model:
            request.model = self.default_model
        text = self._canned(request)
        total = request.prompt_tokens_estimate()
        for start in range(0, len(text), ECHO_CHUNK_CHARS):
            if cancel is not None and cancel.cancelled:
                yield CompletionChunk(text="", done=True, usage={"cancelled": 1})
                return
            yield CompletionChunk(text=text[start : start + ECHO_CHUNK_CHARS], done=False)
            if self.delay:
                time.sleep(self.delay)
        yield CompletionChunk(
            text="",
            done=True,
            usage={"tokens_in": total, "tokens_out": max(len(text) // 4, 1)},
        )


# ==================================================================== registry

#: name -> provider class.  ``credentials`` is injected by
#: :meth:`ProviderRegistry.create`.
PROVIDER_FACTORIES: dict[str, type[AIProvider]] = {
    RouterProvider.name: RouterProvider,
    OpenAIProvider.name: OpenAIProvider,
    AnthropicProvider.name: AnthropicProvider,
    GeminiProvider.name: GeminiProvider,
    OllamaProvider.name: OllamaProvider,
    EchoProvider.name: EchoProvider,
}

#: Display labels, kept beside the registry so it stays declarative.
PROVIDER_LABELS: dict[str, str] = {
    OpenAIProvider.name: OpenAIProvider.display_name,
    AnthropicProvider.name: AnthropicProvider.display_name,
    GeminiProvider.name: GeminiProvider.display_name,
    OllamaProvider.name: OllamaProvider.display_name,
    EchoProvider.name: EchoProvider.display_name,
}

#: Aliases so ``"none"``, ``"claude"`` or ``"local"`` resolve to something real.
PROVIDER_ALIASES: dict[str, str] = {
    "": EchoProvider.name,
    "none": EchoProvider.name,
    "offline": EchoProvider.name,
    "stub": EchoProvider.name,
    "local": OllamaProvider.name,
    "gpt": OpenAIProvider.name,
    "gpt4": OpenAIProvider.name,
    "claude": AnthropicProvider.name,
    "google": GeminiProvider.name,
    "9router": RouterProvider.name,
    "proxy": RouterProvider.name,
}

#: Preference order used by :meth:`ProviderRegistry.default_provider`.
PROVIDER_PREFERENCE: tuple[str, ...] = (
    "router",
    "openai",
    "anthropic",
    "gemini",
    "ollama",
    "echo",
)

#: Config values meaning "pick the best available provider for me".  They must
#: not be treated as a real choice, otherwise the shipped default
#: ``default_provider = "none"`` would pin every user to the offline stub and
#: never look at their credentials.
PROVIDER_AUTO: frozenset[str] = frozenset({"", "auto", "none", "default", "any"})


class ProviderRegistry:
    """Name -> factory map plus credential-aware construction.

    A *factory* is any callable accepting ``credentials`` as its first argument,
    so a third-party provider can be added without touching this class.
    """

    def __init__(self, credentials: Any = None, *, factories: dict[str, Any] | None = None) -> None:
        self.credentials = credentials
        self._factories: dict[str, Any] = dict(factories or PROVIDER_FACTORIES)
        #: name -> (monotonic deadline, verdict); see :meth:`_usable`.
        self._usable_cache: dict[str, tuple[float, bool]] = {}

    # -------------------------------------------------------------- registry
    def register(self, name: str, factory: Any, *, replace: bool = True) -> None:
        """Register *factory* under *name*."""
        if not callable(factory):
            raise ProviderError("Provider factory must be callable", provider=str(name))
        key = (name or "").strip().lower()
        if not key:
            raise ProviderError("Provider name must not be empty")
        if key in self._factories and not replace:
            raise ProviderError(f"Provider {key!r} is already registered", provider=key)
        self._factories[key] = factory

    def unregister(self, name: str) -> bool:
        return self._factories.pop(self.resolve(name), None) is not None

    def names(self) -> list[str]:
        """Every registered provider id, in registration order."""
        return list(self._factories)

    def resolve(self, name: str) -> str:
        """Canonical id for *name*, honouring :data:`PROVIDER_ALIASES`."""
        key = (name or "").strip().lower()
        return PROVIDER_ALIASES.get(key, key)

    def has(self, name: str) -> bool:
        return self.resolve(name) in self._factories

    def factory(self, name: str) -> Any:
        key = self.resolve(name)
        factory = self._factories.get(key)
        if factory is None:
            raise ProviderError(
                f"Unknown AI provider: {name!r}",
                provider=str(name),
                available=sorted(self._factories),
            )
        return factory

    # --------------------------------------------------------------- factory
    def create(self, name: str, credentials: Any = None, **kwargs: Any) -> AIProvider:
        """Instantiate a provider.  Never validates the key - that is :meth:`AIProvider.validate_key`."""
        key = self.resolve(name)
        factory = self.factory(key)
        creds = credentials if credentials is not None else self.credentials
        try:
            provider = factory(creds, **kwargs)
        except ProviderError:
            raise
        except TypeError:
            # A plain callable factory that does not accept our keyword arguments.
            provider = factory(creds)
        _log.debug("provider.created name=%s available=%s", key, _safe_available(provider))
        return provider

    def available_providers(self, credentials: Any = None) -> list[str]:
        """Ids of providers that could serve a request, in preference order."""
        return [key for key in self._ordered_names() if self._usable(key, credentials)]

    def default_provider(self, config: Any = None, credentials: Any = None) -> AIProvider:
        """The provider to use when the caller names none.

        Configured id first, then the first provider with usable credentials, then
        ``echo``.  ``echo`` is the guaranteed fallback because the assistant panel
        must still render on a machine with no credentials at all.
        """
        ai_config = getattr(config, "ai", config)
        configured = str(getattr(ai_config, "default_provider", "") or "").strip().lower()
        if configured and configured not in PROVIDER_AUTO and self.has(configured):
            if self._usable(self.resolve(configured), credentials):
                return self.create(configured, credentials)
            _log.info("provider.configured_unavailable name=%s", self.resolve(configured))
        for key in self._ordered_names():
            if key == EchoProvider.name:
                continue
            if self._usable(key, credentials):
                try:
                    return self.create(key, credentials)
                except Exception as exc:  # noqa: BLE001 - keep looking, do not crash
                    _log.debug("provider.create_failed name=%s error=%s", key, exc)
        if self.has(EchoProvider.name):
            return self.create(EchoProvider.name, credentials)
        # A registry built with an explicit factory map may omit ``echo``.  The
        # stub has no credentials and no network, so building it directly keeps
        # the "always render something" promise this method documents.
        _log.debug("provider.echo_unregistered using_direct_instance")
        return EchoProvider(credentials)

    # ------------------------------------------------------------- internals
    def _ordered_names(self) -> list[str]:
        known = [name for name in PROVIDER_PREFERENCE if name in self._factories]
        extra = [name for name in self._factories if name not in known]
        return known + extra

    def invalidate(self, name: str | None = None) -> None:
        """Forget cached probe verdicts.

        Called by the settings module after a credential or endpoint change so a
        newly configured key is usable immediately instead of after the TTL.
        """
        if name is None:
            self._usable_cache.clear()
        else:
            self._usable_cache.pop(self.resolve(name), None)

    def _usable(self, name: str, credentials: Any) -> bool:
        """Can this provider serve a request *right now*?

        Keyed providers are judged on credentials alone, so selection never costs
        five network round-trips.  Keyless ones (a local Ollama server) get a
        short ``/api/tags`` probe, otherwise a server that is not running would
        silently outrank the offline stub.

        Verdicts are cached for :data:`USABLE_CACHE_TTL`.  That probe is a
        blocking network call on a socket that is usually *closed*, and it was
        being paid while the AI panel was being constructed - roughly three
        seconds of frozen window on every open.  A local server's liveness
        changes on a human timescale, so a short TTL keeps provider selection
        instant without hiding a server the user just started.
        """
        key = self.resolve(name)
        now = time.monotonic()
        cached = self._usable_cache.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]

        verdict = self._probe(key, credentials)
        self._usable_cache[key] = (now + USABLE_CACHE_TTL, verdict)
        return verdict

    def _probe(self, key: str, credentials: Any) -> bool:
        """Do the uncached work behind :meth:`_usable`."""
        try:
            provider = self.create(key, credentials)
        except ProviderError:
            return False
        except Exception as exc:  # noqa: BLE001 - a third-party factory may raise anything
            _log.debug("provider.construct_failed name=%s error=%s", key, exc)
            return False
        try:
            if not provider.available():
                return False
            return provider.validate_key() if not provider.requires_key else True
        except Exception as exc:  # noqa: BLE001 - a broken factory must not break selection
            _log.debug("provider.usable_failed name=%s error=%s", key, exc)
            return False
        finally:
            close = getattr(provider, "close", None)
            if callable(close):
                close()

    def describe(self, credentials: Any = None) -> list[dict[str, Any]]:
        """One row per provider for the settings dialog and the model chooser."""
        rows: list[dict[str, Any]] = []
        for key in self._ordered_names():
            provider: AIProvider | None = None
            available, default_model, count, requires_key = False, "", 0, True
            try:
                provider = self.create(key, credentials)
                available = provider.available()
                default_model = provider.default_model
                count = len(provider.models)
                requires_key = bool(getattr(provider, "requires_key", True))
            except ProviderError as exc:
                _log.debug("provider.describe_failed name=%s error=%s", key, exc.message)
            finally:
                if provider is not None:
                    provider.close()
            rows.append(
                {
                    "id": key,
                    "label": PROVIDER_LABELS.get(key, key.title()),
                    "available": available,
                    "requires_key": requires_key,
                    "default_model": default_model,
                    "models": count,
                }
            )
        return rows


def _safe_available(provider: Any) -> bool:
    try:
        return bool(provider.available())
    except Exception as exc:  # noqa: BLE001 - never let a factory break boot
        _log.debug("provider.available_failed error=%s", exc)
        return False


__all__ = [
    "BODY_EXCERPT",
    "ECHO_BANNER",
    "HTTP_BACKEND",
    "LOCAL_PROBE_TIMEOUT",
    "MODEL_CATALOG",
    "PROVIDER_ALIASES",
    "PROVIDER_AUTO",
    "PROVIDER_FACTORIES",
    "PROVIDER_LABELS",
    "PROVIDER_PREFERENCE",
    "RETRY_BASE_DELAY",
    "RETRY_MAX_DELAY",
    "AIProvider",
    "AnthropicProvider",
    "CancellationToken",
    "ChatMessage",
    "CompletionChunk",
    "CompletionRequest",
    "CompletionResult",
    "EchoProvider",
    "GeminiProvider",
    "HttpClient",
    "HttpResponse",
    "ModelInfo",
    "OllamaProvider",
    "OpenAIProvider",
    "ProviderRegistry",
    "estimate_cost",
    "excerpt",
    "model_info",
    "retry",
    "status_error",
]