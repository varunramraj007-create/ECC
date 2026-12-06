"""Infrastructure tests: config, paths, logging, events, services, commands."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pytest

from ecc.core.command import Command, CommandRegistry, fuzzy_score
from ecc.core.config import AppConfig, ConfigStore, EditorConfig
from ecc.core.errors import (
    ConfigurationError,
    ECCError,
    EventBusError,
    ExecutionError,
    ExecutionTimeout,
    GitError,
    ProviderAuthError,
    ProviderError,
    SecurityError,
    StorageError,
    ToolNotFoundError,
)
from ecc.core.events import Event, EventBus, Topic
from ecc.core.logging_setup import get_logger, redact, setup_logging
from ecc.core.paths import AppPaths, get_paths, set_paths
from ecc.core.security import CredentialService, EnvStore
from ecc.core.services import ServiceContainer, ServiceNotFoundError


# ------------------------------------------------------------------- paths
class TestPaths:
    def test_all_directories_created(self, ecc_home: Path):
        paths = get_paths()
        for directory in (
            paths.config_dir,
            paths.data_dir,
            paths.logs_dir,
            paths.cache_dir,
            paths.state_dir,
            paths.workspaces_dir,
            paths.backup_dir,
        ):
            assert directory.is_dir(), directory

    def test_database_path_respects_profile(self, ecc_home: Path):
        assert get_paths().profile == "test"
        assert get_paths().data_dir.parent.name == "test"

    def test_database_env_override(self, ecc_home: Path, monkeypatch, tmp_path):
        target = tmp_path / "custom.db"
        monkeypatch.setenv("ECC_DATABASE", str(target))
        assert get_paths().database_file == target

    def test_inside_workspaces(self, ecc_home: Path):
        paths = get_paths()
        assert paths.inside_workspaces(paths.workspaces_dir / "a" / "b.py")
        assert not paths.inside_workspaces(Path("C:/Windows/system32"))

    def test_set_paths_isolates(self, ecc_home: Path, tmp_path):
        custom = AppPaths(root=tmp_path / "other", profile="alt")
        set_paths(custom)
        try:
            assert get_paths().profile == "alt"
        finally:
            set_paths(None)
        assert get_paths().profile == "test"

    def test_free_space_check(self, ecc_home: Path):
        assert get_paths().require_free_space(1) >= 0

    def test_to_dict_exposes_layout(self, ecc_home: Path):
        assert "database" in get_paths().as_dict()


# ------------------------------------------------------------------- config
class TestConfig:
    def test_defaults_loaded_from_package(self, ecc_home: Path):
        store = ConfigStore()
        config = store.load()
        assert isinstance(config, AppConfig)
        assert isinstance(config.editor, EditorConfig)
        assert config.editor.tab_width == 4
        assert config.ui.theme in {"dark", "light"}

    def test_dotted_get_and_set(self, ecc_home: Path):
        config = ConfigStore().load()
        assert config.get("editor.font_size") == 13
        config.set("editor.font_size", 16)
        assert config.get("editor.font_size") == 16
        assert config.editor.font_size == 16

    def test_set_coerces_types(self, ecc_home: Path):
        config = AppConfig()
        config.set("ui.restore_layout", "false")
        assert config.ui.restore_layout is False
        config.set("terminal.scrollback", "9999")
        assert config.terminal.scrollback == 9999
        config.set("monitor.disk_paths", "C:\\, D:\\")
        assert config.monitor.disk_paths == ["C:\\", "D:\\"]

    def test_unknown_key_raises(self, ecc_home: Path):
        config = AppConfig()
        with pytest.raises(ConfigurationError):
            config.set("editor.nope", 1)
        with pytest.raises(ConfigurationError):
            config.section("nope")

    def test_override_is_silent(self, ecc_home: Path):
        AppConfig().override("does.not.exist", 1)  # no raise

    def test_roundtrip_persistence(self, ecc_home: Path):
        store = ConfigStore()
        config = store.load()
        config.set("ai.default_provider", "gemini")
        config.set("editor.font_family", "Cascadia Code")
        path = store.save()

        reloaded = ConfigStore(path).load()
        assert reloaded.ai.default_provider == "gemini"
        assert reloaded.editor.font_family == "Cascadia Code"

    def test_env_overrides(self, ecc_home: Path, monkeypatch):
        monkeypatch.setenv("ECC_UI__theme", "light")
        monkeypatch.setenv("ECC_EDITOR__font_size", "18")
        monkeypatch.setenv("ECC_AI__stream", "false")
        config = ConfigStore().load()
        assert config.ui.theme == "light"
        assert config.editor.font_size == 18
        assert config.ai.stream is False

    def test_corrupt_file_is_quarantined(self, ecc_home: Path):
        store = ConfigStore()
        path = ecc_home / "config" / "settings.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            store.load(force=True)
        assert path.with_suffix(".json.corrupt").exists()

    def test_unknown_keys_in_file_are_ignored(self, ecc_home: Path):
        path = ecc_home / "config" / "settings.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"ui": {"theme": "light", "bogus": 1}, "x": 2}), "utf-8")
        config = ConfigStore(path).load()
        assert config.ui.theme == "light"

    def test_reset_restores_defaults(self, ecc_home: Path):
        store = ConfigStore()
        store.load().set("ui.theme", "light")
        assert store.reset().ui.theme == "dark"

    def test_save_is_atomic(self, ecc_home: Path):
        store = ConfigStore()
        store.save()
        assert not list(store.path.parent.glob("*.tmp"))


# -------------------------------------------------------------------- errors
class TestErrors:
    def test_hierarchy_and_payload(self):
        err = ExecutionTimeout("too slow", seconds=30)
        assert isinstance(err, ExecutionError)
        assert isinstance(err, ECCError)
        assert err.code == "execution.timeout"
        assert err.severity == "warning"
        assert err.to_dict()["context"]["seconds"] == 30

    def test_provider_errors(self):
        auth = ProviderAuthError("bad key", provider="openai", status_code=401)
        assert auth.retryable is False
        assert auth.provider == "openai"
        assert isinstance(ProviderError("boom"), ECCError)

    def test_git_error_carries_stderr(self):
        err = GitError("conflict", exit_code=1, stderr="CONFLICT")
        assert err.stderr == "CONFLICT"
        assert err.exit_code == 1

    def test_tool_and_security_and_storage(self):
        assert ToolNotFoundError("x").severity == "warning"
        assert SecurityError("x").severity == "critical"
        assert StorageError("x").code == "storage.error"


# -------------------------------------------------------------------- events
class TestEventBus:
    def test_publish_and_receive(self, bus: EventBus):
        seen: list[Event] = []
        bus.subscribe(Topic.FILE_SAVED, seen.append)
        event = bus.publish(Topic.FILE_SAVED, path="a.py")
        assert len(seen) == 1
        assert seen[0].payload["path"] == "a.py"
        assert event.topic == "ide.file.saved"

    def test_subscription_is_removable(self, bus: EventBus):
        seen: list[Event] = []
        sub = bus.subscribe(Topic.FILE_SAVED, seen.append)
        bus.publish(Topic.FILE_SAVED)
        sub.unsubscribe()
        bus.publish(Topic.FILE_SAVED)
        assert len(seen) == 1

    def test_context_manager_scope(self, bus: EventBus):
        seen: list[Event] = []
        with bus.subscribe(Topic.FILE_SAVED, seen.append):
            bus.publish(Topic.FILE_SAVED)
        bus.publish(Topic.FILE_SAVED)
        assert len(seen) == 1

    def test_handler_exception_does_not_break_publisher(self, bus: EventBus):
        seen: list[Event] = []
        bus.subscribe(Topic.FILE_SAVED, lambda e: (_ for _ in ()).throw(RuntimeError("boom")))
        bus.subscribe(Topic.FILE_SAVED, seen.append)
        bus.publish(Topic.FILE_SAVED)  # must not raise
        assert len(seen) == 1

    def test_once(self, bus: EventBus):
        seen: list[Event] = []
        bus.subscribe(Topic.FILE_SAVED, seen.append, once=True)
        bus.publish(Topic.FILE_SAVED)
        bus.publish(Topic.FILE_SAVED)
        assert len(seen) == 1

    def test_wildcard(self, bus: EventBus):
        seen: list[str] = []
        bus.subscribe("*", lambda e: seen.append(e.topic), wildcard=True)
        bus.publish(Topic.FILE_SAVED)
        bus.publish(Topic.TASK_CHANGED)
        assert set(seen) == {"ide.file.saved", "tasks.changed"}

    def test_non_callable_rejected(self, bus: EventBus):
        with pytest.raises(EventBusError):
            bus.subscribe(Topic.FILE_SAVED, "not-callable")

    def test_history_bounded(self, bus: EventBus):
        for i in range(bus.MAX_HISTORY + 50):
            bus.publish(Topic.FILE_SAVED, i=i)
        assert len(bus.history(limit=1000)) == bus.MAX_HISTORY

    def test_history_filtered_by_topic(self, bus: EventBus):
        bus.publish(Topic.FILE_SAVED, a=1)
        bus.publish(Topic.TASK_CHANGED, b=2)
        assert len(bus.history("tasks.changed")) == 1

    def test_subscriber_count(self, bus: EventBus):
        bus.subscribe(Topic.FILE_SAVED, lambda e: None)
        assert bus.subscriber_count(Topic.FILE_SAVED) == 1
        assert bus.subscriber_count() == 1
        assert bus.topics() == ["ide.file.saved"]

    def test_thread_safety(self, bus: EventBus):
        import threading

        count = {"n": 0}
        lock = threading.Lock()

        def handler(event: Event) -> None:
            with lock:
                count["n"] += 1

        for _ in range(8):
            bus.subscribe(Topic.FILE_SAVED, handler)
        threads = [threading.Thread(target=lambda: bus.publish(Topic.FILE_SAVED)) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert count["n"] == 8 * 50

    def test_all_topics_are_unique(self):
        values = [t.value for t in Topic]
        assert len(values) == len(set(values))

    def test_clear(self, bus: EventBus):
        bus.subscribe(Topic.FILE_SAVED, lambda e: None)
        bus.clear()
        assert bus.subscriber_count() == 0


# ------------------------------------------------------------------ services
class TestServices:
    def test_register_and_require(self, container: ServiceContainer):
        class Thing:
            name = "thing"
            started = False

            def start(self) -> None:
                self.started = True

        thing = Thing()
        container.register(thing, "thing")
        assert container.require("thing") is thing
        assert container.has("thing")
        assert "thing" in container

    def test_duplicate_requires_replace_flag(self, container: ServiceContainer):
        container.register(object(), "x")
        with pytest.raises(ServiceNotFoundError):
            container.register(object(), "x")
        container.register(object(), "x", replace=True)

    def test_require_missing_raises(self, container: ServiceContainer):
        with pytest.raises(ServiceNotFoundError):
            container.require("missing")

    def test_start_all_survives_failure(self, container: ServiceContainer, bus: EventBus):
        errors: list[Event] = []
        bus.subscribe(Topic.ERROR_RAISED, errors.append)

        class Good:
            name = "good"

            def start(self) -> None:
                self.done = True

        class Bad:
            name = "bad"

            def start(self) -> None:
                raise RuntimeError("nope")

        container.register(Good(), "good")
        container.register(Bad(), "bad")
        container.start_all()
        assert len(errors) == 1
        container.stop_all()

    def test_stop_all_reverse_order(self, container: ServiceContainer):
        order: list[str] = []

        class S:
            def __init__(self, name: str) -> None:
                self.name = name

            def stop(self) -> None:
                order.append(self.name)

        container.register(S("a"), "a")
        container.register(S("b"), "b")
        container.stop_all()
        assert order == ["b", "a"]

    def test_unregister_and_names(self, container: ServiceContainer):
        container.register(object(), "a")
        container.register(object(), "b")
        assert container.names() == ["a", "b"]
        assert container.unregister("a").__class__ is object
        assert container.names() == ["b"]
        assert len(container) == 1


# ------------------------------------------------------------------ commands
class TestCommands:
    def test_search_ranking(self):
        registry = CommandRegistry()
        registry.register(Command("git.commit", "Git: Commit", lambda: None, category="Git"))
        registry.register(Command("term.new", "Terminal: New tab", lambda: None, category="Terminal"))
        top = registry.search("commit")
        assert top and top[0].command.id == "git.commit"

    def test_fuzzy_subsequence(self):
        assert fuzzy_score("gcmt", "git: commit staged changes") > 0
        assert fuzzy_score("zzz", "git: commit") == 0.0
        assert fuzzy_score("", "anything") == 1.0

    def test_prefix_scores_higher(self):
        text = "git: commit staged changes"
        assert fuzzy_score("git", text) > fuzzy_score("taged", text)

    def test_enabled_predicate(self):
        registry = CommandRegistry()
        registry.register(Command("x", "X", lambda: "ran", enabled=lambda: False))
        assert registry.invoke("x") is None
        assert registry.search("x")[0].command.is_enabled() is False

    def test_broken_predicate_is_caught(self):
        registry = CommandRegistry()
        registry.register(
            Command("x", "X", lambda: None, enabled=lambda: 1 / 0)
        )
        assert registry.get("x").is_enabled() is False

    def test_invoke_calls_handler(self):
        registry = CommandRegistry()
        registry.register(Command("x", "X", lambda a, b=1: a + b))
        assert registry.invoke("x", 2, b=3) == 5

    def test_invoke_unknown_raises(self):
        with pytest.raises(KeyError):
            CommandRegistry().invoke("nope")

    def test_empty_query_lists_all(self):
        registry = CommandRegistry()
        registry.register(Command("b", "Bee", lambda: None, category="B"))
        registry.register(Command("a", "Aye", lambda: None, category="A"))
        assert [m.label for m in registry.search("")] == ["A: Aye", "B: Bee"]

    def test_unregister(self):
        registry = CommandRegistry()
        registry.register(Command("x", "X", lambda: None))
        assert registry.unregister("x")
        assert not registry.unregister("x")


# ------------------------------------------------------------------- logging
class TestLogging:
    def test_file_handler_writes(self, ecc_home: Path):
        log = setup_logging(level=logging.DEBUG, force=True)
        log.info("hello from tests")
        for handler in log.handlers:
            handler.flush()
        assert get_paths().log_file.exists()
        assert "hello from tests" in get_paths().log_file.read_text("utf-8", errors="ignore")

    def test_get_logger_namespaces(self):
        assert get_logger("modules.git").name == "ecc.modules.git"
        assert get_logger("ecc.thing").name == "ecc.thing"

    @pytest.mark.parametrize(
        "raw,must_not_contain",
        [
            ("git remote add origin https://user:hunter2@github.com/a/b.git", "hunter2"),
            ("token=sk-abcdefghijklmnopqrstuvwxyz", "sk-abcdefghijklmnop"),  # secrets-ok
            ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc", "eyJhbGciOiJIUzI1NiJ9"),
            ("export GITHUB_TOKEN=ghp_16CharsOfNonsense0000", "ghp_16CharsOfNonsense0000"),
        ],
    )
    def test_redaction(self, raw: str, must_not_contain: str):
        out = redact(raw)
        assert must_not_contain not in out
        assert "***" in out

    def test_redaction_explicit_secret(self):
        assert "swordfish-123" not in redact("password=swordfish-123", ["swordfish-123"])


# ------------------------------------------------------------------ security
class TestCredentials:
    def test_env_store(self, monkeypatch):
        monkeypatch.setenv("ECC_SECRET_OPENAI_KEY", "sk-test-1234567890")
        store = EnvStore()
        assert store.get("openai_key") == "sk-test-1234567890"
        assert "OPENAI_KEY" in store.list_keys()

    def test_env_store_is_read_only(self):
        with pytest.raises(ConfigurationError):
            EnvStore().set("k", "v")

    def test_service_caches_and_masks(self, monkeypatch):
        monkeypatch.setenv("ECC_SECRET_TEST_KEY", "sk-abcdefghijklmnop")
        service = CredentialService(EnvStore())
        assert service.get("test_key") == "sk-abcdefghijklmnop"
        assert service.has("test_key")
        masked = service.mask("test_key")
        assert masked.startswith("sk-a") and masked.endswith(("op", "op")) and "*" in masked
        assert service.get("missing") is None
        assert service.mask("missing") == ""

    def test_short_secret_fully_masked(self, monkeypatch):
        monkeypatch.setenv("ECC_SECRET_SHORT", "abc")
        assert CredentialService(EnvStore()).mask("short") == "***"


# ------------------------------------------------------------------- timing
def test_timing_is_monotonic():
    start = time.perf_counter()
    time.sleep(0.01)
    assert time.perf_counter() - start >= 0.005