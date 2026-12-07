"""Connecting ECC to an OpenAI-compatible AI router.

A real HTTP server runs on a local port, so the check goes through the actual
HTTP client: a good key lists models, a bad one is rejected, and a closed port
is reported as unreachable.  Credentials live in memory - these tests must
never touch the real OS keyring.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ecc.core.config import AppConfig
from ecc.core.errors import ConfigurationError
from ecc.core.events import EventBus
from ecc.core.security import CredentialService
from ecc.modules.ai import router as router_lib
from ecc.modules.ai.providers import ProviderRegistry, RouterProvider
from ecc.modules.ai.service import AIService

GOOD_KEY = "sk-router-good-key-123"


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


class _RouterHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.headers.get("Authorization") != f"Bearer {GOOD_KEY}":
            self._send(401, {"error": {"message": "invalid api key"}})
        elif self.path == "/v1/models":
            self._send(200, {"data": [{"id": "model-a"}, {"id": "model-b"}]})
        else:
            self._send(404, {"error": {"message": "not found"}})

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_args) -> None:  # keep test output quiet
        return


@pytest.fixture
def router_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RouterHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture
def closed_url():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/v1"


@pytest.fixture
def ai(ecc_home):
    from ecc.core.config import config_store

    config_store.reset()
    credentials = CredentialService(_MemoryStore())
    service = AIService(
        None, EventBus(), config=AppConfig(), credentials=credentials,
        registry=ProviderRegistry(credentials),
    )
    yield service
    # Saving makes a config the process-wide one; do not leak it to other tests.
    config_store.reset()


# ------------------------------------------------------------------ address
@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("", ""),
        ("   ", ""),
        ("localhost:20128", "http://localhost:20128/v1"),
        ("127.0.0.1:20128/v1/", "http://127.0.0.1:20128/v1"),
        ("http://localhost:20128", "http://localhost:20128/v1"),
        ("router.example.com", "https://router.example.com/v1"),
        ("https://router.example.com/api/v1/?x=1#top", "https://router.example.com/api/v1"),
        ("  https://router.example.com/v1  ", "https://router.example.com/v1"),
    ],
)
def test_normalise_router_url(typed: str, expected: str):
    assert router_lib.normalise_router_url(typed) == expected


@pytest.mark.parametrize("typed", ["ftp://router.example.com", "http://", "://x"])
def test_normalise_rejects_nonsense(typed: str):
    with pytest.raises(ConfigurationError):
        router_lib.normalise_router_url(typed)


def test_plain_http_to_another_machine_is_flagged():
    assert router_lib.url_warning("http://localhost:20128/v1") == ""
    assert router_lib.url_warning("https://router.example.com/v1") == ""
    assert "unencrypted" in router_lib.url_warning("http://192.168.1.20:20128/v1")


# --------------------------------------------------------------- the check
def test_check_lists_models_with_a_good_key(router_url: str):
    result = router_lib.check_connection(router_url, GOOD_KEY)
    assert result.ok and result.status == router_lib.OK
    assert result.models == ("model-a", "model-b")


def test_check_says_the_key_was_rejected(router_url: str):
    result = router_lib.check_connection(router_url, "wrong-key")
    assert not result.ok and result.status == router_lib.REJECTED


def test_check_says_the_address_is_unreachable(closed_url: str):
    result = router_lib.check_connection(closed_url, GOOD_KEY, timeout=3)
    assert not result.ok and result.status == router_lib.UNREACHABLE


def test_check_asks_for_missing_details():
    assert router_lib.check_connection("", GOOD_KEY).status == router_lib.NO_URL
    assert router_lib.check_connection("localhost:1", "  ").status == router_lib.NO_KEY
    assert router_lib.check_connection("ftp://x", GOOD_KEY).status == router_lib.ERROR


# ------------------------------------------------------------- the service
def test_failed_check_saves_nothing(ai: AIService, router_url: str):
    result = ai.configure_router(router_url, "wrong-key")
    assert not result.ok
    settings = ai.router_settings()
    assert settings["url"] == "" and not settings["has_key"]
    assert ai.ai_config.default_provider == "none"


def test_configure_saves_and_selects_the_router(ai: AIService, router_url: str):
    result = ai.configure_router(router_url, GOOD_KEY, model="model-a")
    assert result.ok

    settings = ai.router_settings()
    assert settings["configured"] and settings["url"] == router_url
    assert ai.ai_config.default_provider == "router"
    provider = ai.registry.default_provider(ai.config, ai.credentials)
    assert isinstance(provider, RouterProvider)
    assert provider.base_url == router_url
    assert provider.default_model == "model-a"


def test_key_is_kept_out_of_settings_and_logs(ai: AIService, router_url: str, caplog, ecc_home):
    from ecc.core.config import config_store

    with caplog.at_level(logging.DEBUG):
        ai.configure_router(router_url, GOOD_KEY)
    saved = config_store.path.read_text(encoding="utf-8")
    assert GOOD_KEY not in saved
    assert GOOD_KEY not in caplog.text
    assert ai.credentials.get(router_lib.ROUTER_KEY_NAME) == GOOD_KEY


def test_changing_the_router_drops_the_cached_provider(ai: AIService, router_url: str):
    ai.configure_router(router_url, GOOD_KEY)
    first = ai.provider("router")
    assert first.base_url == router_url

    other = router_url.replace("127.0.0.1", "localhost")
    ai.configure_router(other, GOOD_KEY)
    second = ai.provider("router")
    assert second is not first
    assert second.base_url == other


def test_router_is_not_usable_without_an_address(ai: AIService):
    ai.credentials.set(router_lib.ROUTER_KEY_NAME, GOOD_KEY)
    assert not ai.router_settings()["configured"]
    assert ai.registry.create("router", ai.credentials).available() is False


# ------------------------------------------------------------------ dialog
class TestRouterDialog:
    @pytest.fixture
    def dialog(self, ai: AIService, qapp):
        from ecc.ui.router_dialog import RouterDialog

        dialog = RouterDialog(ai, None)
        yield dialog
        dialog.deleteLater()

    def test_save_connects_and_stores_the_key(self, dialog, ai, router_url, qtbot):
        from ecc.ui.router_dialog import CONNECTED

        dialog.url.setText(router_url)
        dialog.key.setText(GOOD_KEY)
        dialog.save()
        qtbot.waitUntil(lambda: dialog.outcome == CONNECTED, timeout=8000)
        assert ai.router_settings()["configured"]
        # Nothing chose a model, so one the router offers was picked.
        assert ai.ai_config.default_model == "model-a"

    def test_wrong_key_stays_open_and_saves_nothing(self, dialog, ai, router_url, qtbot):
        dialog.url.setText(router_url)
        dialog.key.setText("wrong-key")
        dialog.save()
        qtbot.waitUntil(lambda: "rejected" in dialog.status.text().lower(), timeout=8000)
        assert dialog.outcome == "cancelled"
        assert dialog.save_button.isEnabled(), "the dialog stayed locked after a failure"
        assert not ai.router_settings()["configured"]

    def test_test_button_lists_models_without_saving(self, dialog, ai, router_url, qtbot):
        dialog.url.setText(router_url)
        dialog.key.setText(GOOD_KEY)
        dialog.test()
        qtbot.waitUntil(lambda: dialog.model.count() == 2, timeout=8000)
        assert [dialog.model.itemText(i) for i in range(2)] == ["model-a", "model-b"]
        assert not ai.router_settings()["configured"]

    def test_empty_key_keeps_the_saved_one(self, dialog, ai, router_url, qtbot):
        ai.configure_router(router_url, GOOD_KEY)
        dialog.url.setText(router_url)
        dialog.key.setText("")
        dialog.test()
        qtbot.waitUntil(lambda: "connected" in dialog.status.text().lower(), timeout=8000)

    def test_skip_and_plain_http_warning(self, dialog):
        dialog.url.setText("http://192.168.1.20:20128/v1")
        assert "unencrypted" in dialog.warning.text()
        dialog.url.setText("http://localhost:20128/v1")
        assert dialog.warning.text() == ""
        dialog.skip()
        assert dialog.outcome == "skipped"


# ------------------------------------------------------------- model limits
def test_router_models_get_the_router_context_window(ai: AIService):
    from ecc.modules.ai.providers import model_info

    ai.ai_config.default_provider = "router"
    assert ai.context_window("claude-all-mix") == 32_768  # not the generic 8k
    assert ai.context_window("gpt-4o") == model_info("gpt-4o").context_window
    ai.ai_config.router_context_window = 65_536
    assert ai.context_window("vendor/some-model") == 65_536
    ai.ai_config.default_provider = "openai"
    assert ai.context_window("vendor/some-model") == 8_192


def test_the_agent_may_write_longer_replies(ai: AIService):
    ai.ai_config.default_provider = "router"
    assert ai._max_tokens("claude-all-mix", "chat") == 2_048
    assert ai._max_tokens("claude-all-mix", "agent") == 8_192
    ai.ai_config.agent_max_tokens = 100_000
    assert ai._max_tokens("claude-all-mix", "agent") == 32_768 // 4  # never past a quarter of the window
