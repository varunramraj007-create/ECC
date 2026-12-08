"""What the model is sent, and how a request ends.

Regressions:

* A chat whose earlier turns held the offline stub's canned replies and an "AI
  request failed" message sent all of them to the router, plus the new message
  twice; the model answered "hi" with the stub's advice to configure a provider.
* Stop did nothing until the router sent its first word, 10-20 seconds with a
  slow model, so it was pressed again and again.
* A router that went quiet was waited on for the full 120 s before ECC asked
  again; the second try then answered in 30 s.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ecc.core.config import AppConfig
from ecc.core.errors import ProviderError, ProviderRateLimit
from ecc.core.events import EventBus
from ecc.core.security import CredentialService
from ecc.core.services import ServiceContainer
from ecc.modules.ai.providers import (
    PROVIDER_FACTORIES,
    RATE_LIMIT_MAX_WAIT,
    CancellationToken,
    ChatMessage,
    CompletionChunk,
    CompletionRequest,
    EchoProvider,
    OllamaProvider,
    ProviderRegistry,
    RouterProvider,
    retry,
    status_error,
    until_cancelled,
)
from ecc.modules.ai.service import AIService


class _MemoryStore:
    name = "memory"

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str) -> None:
        self.data[key] = value

    def delete(self, key: str) -> bool:
        return self.data.pop(key, None) is not None

    def list_keys(self) -> list[str]:
        return sorted(self.data)


class _Model(EchoProvider):
    """Stands in for a real model: answers, and keeps every request it was sent."""

    name = "model"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list = []

    def complete(self, request, *, cancel=None):
        self.requests.append(request)
        return super().complete(request, cancel=cancel)

    def stream(self, request, *, cancel=None):
        self.requests.append(request)
        yield from super().stream(request, cancel=cancel)


class _Broken(EchoProvider):
    name = "broken"

    def complete(self, request, *, cancel=None):
        raise ProviderError("Request timed out after 120s", provider=self.name)

    def stream(self, request, *, cancel=None):
        raise ProviderError("Request timed out after 120s", provider=self.name)


class _Silent(EchoProvider):
    """A router still waiting on a slow model: says nothing until released."""

    name = "silent"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.release = threading.Event()

    def stream(self, request, *, cancel=None):
        self.release.wait(10)
        yield CompletionChunk(text="too late", done=False)
        yield CompletionChunk(text="", done=True, usage={})


@pytest.fixture
def ai(database):
    bus = EventBus()
    container = ServiceContainer(bus)
    container.register(database, "database", replace=True)
    credentials = CredentialService(_MemoryStore())
    factories = dict(PROVIDER_FACTORIES)
    factories["echo"] = lambda creds, **kw: EchoProvider(creds, delay=0)
    factories["model"] = lambda creds, **kw: _Model(creds, delay=0)
    factories["broken"] = lambda creds, **kw: _Broken(creds, delay=0)
    factories["silent"] = lambda creds, **kw: _Silent(creds, delay=0)
    config = AppConfig()
    config.ai.default_provider = "model"
    config.ai.default_model = ""
    return AIService(
        container, bus, config=config, credentials=credentials,
        registry=ProviderRegistry(credentials, factories=factories),
    )


def _use(ai: AIService, provider: str) -> None:
    ai.ai_config.default_provider = provider


def _sent(ai: AIService) -> list[tuple[str, str]]:
    """(role, content) of every message in the model's last request."""
    request = ai.provider("model").requests[-1]
    return [(m.role, m.content) for m in request.messages]


@pytest.mark.parametrize("stream", [False, True])
def test_the_new_message_is_sent_once(ai: AIService, stream: bool):
    conversation = ai.create_conversation()
    ai.send(conversation.id, "what is a pull-up resistor?", stream=stream)
    sent = _sent(ai)
    assert [role for role, _ in sent] == ["user"]
    assert sum("pull-up" in content for _, content in sent) == 1


def test_earlier_exchanges_go_first_in_order(ai: AIService):
    conversation = ai.create_conversation()
    first = ai.send(conversation.id, "first question", stream=False)
    ai.send(conversation.id, "second question", stream=False)
    sent = _sent(ai)
    assert [role for role, _ in sent] == ["user", "assistant", "user"]
    assert sent[0][1] == "first question"
    assert sent[1][1] == first.text
    assert "second question" in sent[2][1]


def test_failed_and_stub_replies_are_left_out_with_their_question(ai: AIService):
    conversation = ai.create_conversation()
    _use(ai, "echo")
    ai.send(conversation.id, "Hey", stream=False)            # the offline stub's canned reply
    _use(ai, "broken")
    failed = ai.send(conversation.id, "Hey again", stream=False)
    assert failed.finish_reason == "error"
    _use(ai, "model")
    ai.send(conversation.id, "hi", stream=False)
    sent = _sent(ai)
    assert len(sent) == 1
    assert "hi" in sent[0][1]
    assert not any("Hey" in content or "failed" in content for _, content in sent)
    # The transcript itself keeps everything: only what the model is sent changes.
    assert len(ai.messages(conversation)) == 6


def test_a_real_exchange_after_a_failure_is_kept(ai: AIService):
    conversation = ai.create_conversation()
    _use(ai, "broken")
    ai.send(conversation.id, "lost question", stream=False)
    _use(ai, "model")
    answer = ai.send(conversation.id, "kept question", stream=False)
    ai.send(conversation.id, "follow-up", stream=False)
    sent = _sent(ai)
    assert [content for _, content in sent[:2]] == ["kept question", answer.text]
    assert not any("lost question" in content for _, content in sent)


def test_history_trimmed_to_fit_never_starts_on_a_reply(ai: AIService):
    turns = [
        {"role": "user", "content": "q " * 400},
        {"role": "assistant", "content": "a " * 400},
        {"role": "user", "content": "short"},
        {"role": "assistant", "content": "short reply"},
    ]
    # Room for the last three turns: the orphaned reply is dropped as well.
    kept = ai._fit_history(turns, limit=420)
    assert kept[0]["role"] == "user"
    assert [t["content"] for t in kept] == ["short", "short reply"]


# ---------------------------------------------------------------- rate limits
QUOTA_BODY = '{"error": {"message": "You exceeded your current quota, please check your plan and billing details."}}'


def test_out_of_quota_is_not_retried():
    error = status_error(429, QUOTA_BODY, {}, "router")
    assert isinstance(error, ProviderRateLimit)
    assert not error.retryable
    assert "out of quota" in error.message
    calls = []

    def call():
        calls.append(1)
        raise error

    with pytest.raises(ProviderRateLimit):
        retry(call, sleep=lambda _s: None)
    assert len(calls) == 1


def test_a_long_retry_after_is_not_waited_out():
    error = status_error(429, '{"error": {"message": "slow down"}}',
                         {"Retry-After": str(int(RATE_LIMIT_MAX_WAIT) + 60)}, "router")
    assert error.retryable
    waits: list[float] = []

    def call():
        raise error

    with pytest.raises(ProviderRateLimit):
        retry(call, sleep=waits.append)
    assert waits == []


def test_a_short_rate_limit_is_still_retried():
    error = status_error(429, '{"error": {"message": "slow down"}}', {"Retry-After": "2"}, "router")
    waits: list[float] = []
    calls = []

    def call():
        calls.append(1)
        if len(calls) < 2:
            raise error
        return "ok"

    assert retry(call, sleep=waits.append) == "ok"
    assert waits == [2.0]


# ---------------------------------------------------------------- stop
def _wait_until(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_stop_ends_a_request_the_server_has_not_answered(ai: AIService):
    _use(ai, "silent")
    conversation = ai.create_conversation()
    results = []
    worker = threading.Thread(
        target=lambda: results.append(ai.send(conversation.id, "hi", stream=True)), daemon=True
    )
    worker.start()
    try:
        _wait_until(lambda: ai.is_running(conversation.id))
        time.sleep(0.1)  # well inside the silence
        stopped = time.monotonic()
        assert ai.stop_request(conversation.id)
        worker.join(timeout=2)
        assert not worker.is_alive(), "Stop waited for the server"
        assert time.monotonic() - stopped < 1.0
    finally:
        ai.provider("silent").release.set()
    assert results[0].finish_reason == "cancelled"
    assert ai.messages(conversation)[-1].finish_reason == "cancelled"
    assert not ai.is_running(conversation.id)


def test_until_cancelled_passes_items_through_in_order():
    assert list(until_cancelled(iter([1, 2, 3]), CancellationToken())) == [1, 2, 3]
    assert list(until_cancelled(iter([1, 2]), None)) == [1, 2]


def test_until_cancelled_raises_the_streams_error_in_the_callers_thread():
    def failing():
        yield 1
        raise ProviderError("connection reset", provider="router")

    seen = []
    with pytest.raises(ProviderError, match="connection reset"):
        for item in until_cancelled(failing(), CancellationToken()):
            seen.append(item)
    assert seen == [1]


def test_until_cancelled_stops_waiting_on_a_silent_stream():
    release = threading.Event()

    def silent():
        release.wait(10)
        yield "too late"

    token = CancellationToken()
    timer = threading.Timer(0.1, token.cancel)
    timer.start()
    started = time.monotonic()
    try:
        assert list(until_cancelled(silent(), token)) == []
        assert time.monotonic() - started < 1.0
    finally:
        release.set()
        timer.cancel()


# ---------------------------------------------------------------- silence
class _QuietRouter(BaseHTTPRequestHandler):
    """Says nothing at all on the first ``server.quiet_calls`` requests, then streams "pong"."""

    protocol_version = "HTTP/1.0"

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.calls += 1
        if self.server.calls <= self.server.quiet_calls:
            time.sleep(self.server.quiet_for)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("po", "ng"):
            data = json.dumps({"choices": [{"delta": {"content": piece}}]})
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *_args) -> None:
        return


@pytest.fixture
def quiet_router(ecc_home):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietRouter)
    server.calls, server.quiet_calls, server.quiet_for = 0, 1, 3.0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    credentials = CredentialService(_MemoryStore())
    credentials.set("router_api_key", "sk-test-only")
    provider = RouterProvider(credentials, base_url=f"http://127.0.0.1:{server.server_address[1]}/v1")
    provider.silence_timeout = 0.3
    yield server, provider
    provider.close()
    server.shutdown()
    server.server_close()


def _ping() -> CompletionRequest:
    return CompletionRequest(messages=[ChatMessage("user", "ping")], model="model-a", stream=True)


def test_a_quiet_router_is_asked_again_without_waiting_it_out(quiet_router):
    server, provider = quiet_router
    started = time.monotonic()
    text = "".join(chunk.text for chunk in provider.stream(_ping()))
    assert text == "pong"
    assert server.calls == 2
    assert time.monotonic() - started < server.quiet_for


def test_a_router_that_stays_quiet_says_so(quiet_router):
    server, provider = quiet_router
    server.quiet_calls = 99
    provider.max_retries = 0
    with pytest.raises(ProviderError, match=r"No reply for 0\.3s"):
        list(provider.stream(_ping()))


def test_the_silence_limit_comes_from_the_settings(ecc_home):
    config = AppConfig()
    config.ai.reply_silence_timeout = 12.0
    assert RouterProvider(CredentialService(_MemoryStore()), config=config).silence_timeout == 12.0
    assert RouterProvider(CredentialService(_MemoryStore())).silence_timeout == 45.0
    # A local model can take minutes to load: silence there is not a failure.
    assert OllamaProvider(CredentialService(_MemoryStore())).silence_timeout == 0.0
