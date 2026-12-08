"""Layered configuration.

Resolution order (last wins):

1. Dataclass defaults declared in :class:`AppConfig`
2. ``config/defaults.json`` shipped with the package
3. The user settings file (``<ECC_HOME>/config/settings.json``)
4. Environment variables (``ECC_<SECTION>__<KEY>``)
5. Runtime overrides via :meth:`AppConfig.override`

Secrets (API keys, tokens) are **never** stored here.  They live in the
credential store, which is backed by OS keyring when available.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

from ecc.core.errors import ConfigurationError
from ecc.core.paths import get_paths

T = TypeVar("T")


def _env_prefix(section: str) -> str:
    return f"ECC_{section.upper().replace('-', '_')}__"


@dataclass
class EditorConfig:
    font_family: str = "Consolas"
    font_size: int = 13
    tab_width: int = 4
    insert_spaces: bool = True
    auto_indent: bool = True
    auto_close_brackets: bool = True
    auto_close_quotes: bool = True
    bracket_matching: bool = True
    highlight_current_line: bool = True
    show_line_numbers: bool = True
    show_minimap: bool = False
    word_wrap: bool = False
    restore_session: bool = True


@dataclass
class TerminalConfig:
    shell: str = ""  # empty -> platform default
    font_family: str = "Consolas"
    font_size: int = 12
    scrollback: int = 5000
    max_history: int = 2000
    default_cwd: str = ""


@dataclass
class ExecutionConfig:
    python_executable: str = ""
    node_executable: str = ""
    gcc_executable: str = ""
    gxx_executable: str = ""
    timeout_seconds: float = 30.0
    capture_memory: bool = True
    sandbox_enabled: bool = True
    allowed_write_roots: list[str] = field(default_factory=list)
    allow_network: bool = False


@dataclass
class AIConfig:
    default_provider: str = "none"
    default_model: str = ""
    max_context_tokens: int = 24_000
    temperature: float = 0.2
    stream: bool = True
    request_timeout: float = 120.0
    #: Seconds a streamed reply may send nothing at all before ECC gives up on
    #: that try and asks again (up to ``max_retries`` times).  A router that
    #: has gone quiet rarely recovers, while a fresh try usually answers in
    #: seconds.  0 waits the full ``request_timeout``.
    reply_silence_timeout: float = 45.0
    max_retries: int = 2
    send_telemetry: bool = False
    #: Address of the OpenAI-compatible AI router (9Router or similar).  The
    #: key is not stored here; it lives in the credential store.
    router_url: str = ""
    #: Ask for the router's address and key before a folder is opened.
    router_required: bool = True
    #: Context window assumed for router models ECC has no data on.  Routers
    #: mostly serve large modern models; 8k (the generic fallback) would cut
    #: files and history far too early.
    router_context_window: int = 32_768
    #: Longest reply the folder agent may write (edits and new files are long).
    agent_max_tokens: int = 8_192


@dataclass
class EmbeddedConfig:
    default_baud: int = 115200
    default_port: str = ""
    monitor_history: int = 5000
    auto_detect_interval: float = 3.0
    plot_buffer: int = 2000
    #: Explicit tool paths; empty means "find it" (PATH, then the installers' folders).
    arduino_cli_path: str = ""
    platformio_path: str = ""
    #: Longest a firmware build or upload may run, in seconds.
    firmware_timeout: float = 900.0


@dataclass
class VisionConfig:
    capture_device: int = 0
    capture_width: int = 1280
    capture_height: int = 720
    save_dir: str = ""
    detections_db_limit: int = 500
    tesseract_cmd: str = ""


@dataclass
class GitConfig:
    default_branch: str = "main"
    diff_context_lines: int = 3
    graph_max_commits: int = 300
    auto_fetch_minutes: int = 5
    redact_secrets: bool = True


@dataclass
class MonitorConfig:
    refresh_interval: float = 2.0
    history_points: int = 120
    disk_paths: list[str] = field(default_factory=list)
    network_interfaces: list[str] = field(default_factory=list)
    temperature: bool = True


@dataclass
class JournalConfig:
    #: The journal file, at the top of the opened folder.
    file_name: str = "JOURNAL.md"
    #: What ECC writes into the journal by itself.
    record_builds: bool = True
    record_uploads: bool = True
    record_ai_edits: bool = True


@dataclass
class UISettings:
    theme: str = "dark"
    accent: str = "#4c8dff"
    font_family: str = "Segoe UI"
    font_size: int = 10
    icon_theme: str = "native"
    show_status_bar: bool = True
    restore_layout: bool = True
    confirm_destructive_actions: bool = True


def _filter_kwargs(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keys *cls* declares, coercing to the field type."""
    out: dict[str, Any] = {}
    types = {f.name: f.type for f in fields(cls)}
    for key, value in data.items():
        if key not in types:
            continue
        out[key] = AppConfig._coerce(key, _default_for(cls, key), value)
    return out


def _default_for(cls: type, key: str) -> Any:
    """Current value of a declared field, so ``set`` can coerce new values."""
    for f in fields(cls):
        if f.name != key:
            continue
        if f.default_factory is not MISSING:  # type: ignore[misc]
            return f.default_factory()  # type: ignore[misc]
        if f.default is not MISSING:
            return f.default
        return None
    return None


@dataclass
class AppConfig:
    """Root configuration object."""

    editor: EditorConfig = field(default_factory=EditorConfig)
    terminal: TerminalConfig = field(default_factory=TerminalConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    embedded: EmbeddedConfig = field(default_factory=EmbeddedConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    git: GitConfig = field(default_factory=GitConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    journal: JournalConfig = field(default_factory=JournalConfig)
    ui: UISettings = field(default_factory=UISettings)
    schema_version: int = 1
    last_project_id: int | None = None
    onboarding_done: bool = False

    # ------------------------------------------------------------- accessors
    def section(self, name: str) -> Any:
        if not hasattr(self, name):
            raise ConfigurationError(f"Unknown configuration section: {name!r}", section=name)
        return getattr(self, name)

    def get(self, dotted: str, default: Any = None) -> Any:
        """Read ``"ui.theme"`` style keys."""
        parts = dotted.split(".")
        node: Any = self
        for part in parts:
            if not isinstance(node, dict) and hasattr(node, part):
                node = getattr(node, part)
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def set(self, dotted: str, value: Any) -> None:
        """Write ``"ui.theme"`` style keys, coercing to the declared type."""
        parts = dotted.split(".")
        node: Any = self
        for part in parts[:-1]:
            if not hasattr(node, part):
                raise ConfigurationError(f"Unknown configuration path: {dotted!r}")
            node = getattr(node, part)
        leaf = parts[-1]
        if not hasattr(node, leaf):
            raise ConfigurationError(f"Unknown configuration key: {dotted!r}", key=dotted)
        current = getattr(node, leaf)
        setattr(node, leaf, self._coerce(leaf, current, value))

    @staticmethod
    def _coerce(leaf: str, current: Any, value: Any) -> Any:
        if isinstance(current, bool):
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if isinstance(current, int) and not isinstance(current, bool):
            return int(value)
        if isinstance(current, float):
            return float(value)
        if isinstance(current, list):
            if isinstance(value, str):
                return [part.strip() for part in value.split(",") if part.strip()]
            return list(value)
        if isinstance(current, str):
            return str(value)
        if isinstance(current, dict) and isinstance(value, dict):
            return {**current, **value}
        return value

    def override(self, dotted: str, value: Any) -> None:
        """Same as :meth:`set` but tolerant: ignores unknown keys."""
        try:
            self.set(dotted, value)
        except ConfigurationError:
            pass

    # ------------------------------------------------------------ (de)serial
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppConfig:
        """Build a config from a plain dict, ignoring unknown keys.

        Nested sections are instantiated recursively so partially specified
        sections still receive their defaults.
        """
        data = data or {}
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data or data[f.name] is None:
                continue
            value = data[f.name]
            sub_cls = _SECTION_TYPES.get(f.name)
            if sub_cls is not None and isinstance(value, dict):
                kwargs[f.name] = sub_cls(**_filter_kwargs(sub_cls, value))
            else:
                current = _default_for(cls, f.name)
                if isinstance(current, (int, float, str, bool)) and not isinstance(current, bool):
                    try:
                        kwargs[f.name] = type(current)(value)
                    except (TypeError, ValueError):
                        pass
                elif isinstance(current, bool):
                    kwargs[f.name] = value if isinstance(value, bool) else str(value).lower() in {
                        "1", "true", "yes", "on"
                    }
                elif value is not None:
                    kwargs[f.name] = value
        return cls(**kwargs)


#: section name -> dataclass type, used by :meth:`AppConfig.from_dict`.
_SECTION_TYPES: dict[str, type] = {
    "editor": EditorConfig,
    "terminal": TerminalConfig,
    "execution": ExecutionConfig,
    "ai": AIConfig,
    "embedded": EmbeddedConfig,
    "vision": VisionConfig,
    "git": GitConfig,
    "monitor": MonitorConfig,
    "journal": JournalConfig,
    "ui": UISettings,
}


class ConfigStore:
    """Loads, caches and persists :class:`AppConfig`."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._config: AppConfig | None = None
        self._defaults_cache: dict[str, Any] | None = None

    @property
    def path(self) -> Path:
        return self._path or get_paths().settings_file

    # ------------------------------------------------------------------ load
    def _package_defaults(self) -> dict[str, Any]:
        if self._defaults_cache is None:
            resource = Path(__file__).with_name("data") / "defaults.json"
            if resource.is_file():
                try:
                    self._defaults_cache = json.loads(resource.read_text("utf-8"))
                except (OSError, json.JSONDecodeError):
                    self._defaults_cache = {}
            else:
                self._defaults_cache = {}
        return copy.deepcopy(self._defaults_cache)

    def _read(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text("utf-8"))
        except json.JSONDecodeError as exc:
            backup = path.with_suffix(path.suffix + ".corrupt")
            try:
                path.replace(backup)
            except OSError:  # pragma: no cover
                pass
            raise ConfigurationError(
                f"Settings file is not valid JSON (moved to {backup.name}): {exc}", path=str(path)
            ) from exc
        except OSError as exc:
            raise ConfigurationError(f"Cannot read settings: {exc}", path=str(path)) from exc
        return raw if isinstance(raw, dict) else {}

    def _env_overrides(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, raw in os.environ.items():
            if not key.startswith("ECC_") or "__" not in key:
                continue
            section, _, name = key[len("ECC_") :].partition("__")
            result.setdefault(section.lower(), {})[name.lower()] = _parse_env(raw)
        return result

    def load(self, *, force: bool = False) -> AppConfig:
        with self._lock:
            if self._config is not None and not force:
                return self._config
            merged = self._package_defaults()
            _deep_merge(merged, self._read(self.path))
            _deep_merge(merged, self._env_overrides())
            self._config = AppConfig.from_dict(merged)
            return self._config

    @property
    def current(self) -> AppConfig:
        return self.load()

    # ------------------------------------------------------------------ save
    def save(self, config: AppConfig | None = None) -> Path:
        with self._lock:
            config = config or self._config or AppConfig()
            payload = {"schema_version": config.schema_version, **config.to_dict()}
            path = self.path
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), "utf-8")
                tmp.replace(path)
            except OSError as exc:
                raise ConfigurationError(f"Cannot write settings: {exc}", path=str(path)) from exc
            self._config = config
            return path

    def reset(self) -> AppConfig:
        with self._lock:
            self._config = AppConfig.from_dict(self._package_defaults())
            return self._config


def _parse_env(raw: str) -> Any:
    low = raw.strip().lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"null", "none", ""}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if "," in raw:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return raw


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


#: Process wide store used by the application shell.
config_store = ConfigStore()