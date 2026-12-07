"""Settings service: config sections, credentials and tool detection.

One headless API over three things:

* :class:`~ecc.core.config.AppConfig` sections (via ``ConfigStore``) - read,
  write, reset, persist,
* :class:`~ecc.core.security.CredentialService` - API keys that must never
  land in ``settings.json``,
* external tool detection (git, compilers, node, tesseract…) persisted through
  ``ToolRepository`` so the UI can show what is installed.

No Qt widgets here.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

from ecc.core.config import AppConfig, config_store
from ecc.core.errors import ConfigurationError, ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.activity import ToolRepository

_log = get_logger(__name__)

#: credential key -> (label, env var hint) for the settings UI.
CREDENTIALS: tuple[tuple[str, str, str], ...] = (
    ("router_api_key", "AI router key", "ECC_SECRET_ROUTER_API_KEY"),
    ("openai_api_key", "OpenAI API key", "ECC_SECRET_OPENAI_API_KEY"),
    ("anthropic_api_key", "Anthropic API key", "ECC_SECRET_ANTHROPIC_API_KEY"),
    ("gemini_api_key", "Gemini API key", "ECC_SECRET_GEMINI_API_KEY"),
    ("github_token", "GitHub token", "ECC_SECRET_GITHUB_TOKEN"),
)

#: config section -> human title for the settings UI.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("ui", "Appearance"),
    ("editor", "Editor"),
    ("terminal", "Terminal"),
    ("execution", "Execution"),
    ("ai", "AI assistant"),
    ("embedded", "Embedded"),
    ("vision", "Computer vision"),
    ("git", "Git"),
    ("monitor", "System monitor"),
    ("journal", "Project journal"),
)


class SettingsService:
    """Configuration, credentials and tooling backend."""

    name = "settings"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self.save()

    # ---------------------------------------------------------------- config
    @property
    def config(self) -> AppConfig:
        return config_store.load()

    def sections(self) -> list[str]:
        return [name for name, _title in SECTIONS]

    def section_title(self, section: str) -> str:
        return dict(SECTIONS).get(section, section)

    def get_section(self, section: str) -> dict[str, Any]:
        """One config section as plain ``{key: value}`` pairs."""
        config = self.config
        target = getattr(config, section, None)
        if target is None or not is_dataclass(target):
            raise ConfigurationError(f"Unknown settings section: {section!r}", section=section)
        return {f.name: getattr(target, f.name) for f in fields(target)}

    def set_value(self, section: str, key: str, value: Any) -> Any:
        """Write one value (coerced) without saving yet; returns the coerced value."""
        config = self.config
        config.set(f"{section}.{key}", value)
        return config.get(f"{section}.{key}")

    def describe(self) -> dict[str, list[dict[str, Any]]]:
        """Every section with per-key type info for building forms."""

        def kind(value: Any) -> str:
            if isinstance(value, bool):
                return "bool"
            if isinstance(value, int):
                return "int"
            if isinstance(value, float):
                return "float"
            if isinstance(value, list):
                return "list"
            return "str"

        out: dict[str, list[dict[str, Any]]] = {}
        for section, _title in SECTIONS:
            entries = []
            for key, value in self.get_section(section).items():
                entries.append({"key": key, "value": value, "kind": kind(value)})
            out[section] = entries
        return out

    def reset_section(self, section: str) -> dict[str, Any]:
        from ecc.core.config import AppConfig as Fresh

        fresh = Fresh()
        current = self.config
        setattr(current, section, getattr(fresh, section))
        return self.get_section(section)

    def reset_all(self) -> None:
        config_store.reset()
        config_store.save()

    def save(self) -> None:
        config_store.save()

    def export(self) -> dict[str, Any]:
        return self.config.to_dict()

    # ------------------------------------------------------------ credentials
    def _credentials(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            service = self.container.get("credentials")
            if service is not None:
                return service
        from ecc.core.security import CredentialService

        return CredentialService()

    def credential_list(self) -> list[dict[str, str]]:
        service = self._credentials()
        backend = getattr(service, "backend", "unknown")
        return [
            {
                "key": key, "label": label, "env": env,
                "status": "set" if service.has(key) else "missing",
                "masked": service.mask(key),
                "backend": backend,
            }
            for key, label, env in CREDENTIALS
        ]

    def set_credential(self, key: str, value: str) -> None:
        if key not in {k for k, _l, _e in CREDENTIALS}:
            raise ConfigurationError(f"Unknown credential: {key!r}", key=key)
        if not value:
            self._credentials().delete(key)
        else:
            self._credentials().set(key, value)
        self._announce_credential_change(key)

    def delete_credential(self, key: str) -> bool:
        removed = bool(self._credentials().delete(key))
        if removed:
            self._announce_credential_change(key)
        return removed

    def _announce_credential_change(self, key: str) -> None:
        """Tell the AI module to re-probe, without either module importing the other.

        The provider registry caches its "can this serve a request?" verdict, so
        a newly entered key would otherwise stay unusable until the cache expired.
        """
        events = self.events
        if events is not None:
            events.publish(Topic.AI_CREDENTIALS_CHANGED, credential=key)

    # ----------------------------------------------------------------- tools
    def detect_tools(self) -> dict[str, dict[str, Any]]:
        """Probe the machine for external tools and persist the outcome.

        Blocking, and slow: every tool costs a ``--version`` subprocess and on
        Windows ``CreateProcess`` alone is ~450 ms each.  Callers on the GUI
        thread must use :meth:`tools`, which reads the persisted survey instead.
        """
        execution = self.container.get("execution") if self.container else None
        if execution is not None:
            snapshot = execution.tool_status()
        else:
            from ecc.modules.execution.engine import ToolchainLocator

            snapshot = ToolchainLocator().describe()
        db = self._db()
        if db is not None:
            try:
                with db.session() as session:
                    repo = ToolRepository(session)
                    for tool, info in snapshot.items():
                        repo.record_check(
                            tool, info.get("path", ""),
                            bool(info.get("path")), info.get("version", ""),
                        )
            except ECCError as exc:
                _log.debug("settings.tools_persist_failed error=%s", exc)
        return snapshot

    def tools(self, *, rescan: bool = False) -> list[dict[str, Any]]:
        """The persisted tool survey.  Never probes - see :meth:`detect_tools`.

        An empty list means "not surveyed yet"; the caller decides whether to
        kick off a background scan.  Probing costs one subprocess per tool, so
        doing it implicitly while a widget is being drawn froze the window for
        seconds on the first launch, when the table is still empty.
        """
        if rescan:
            return [
                {"tool": tool, "path": info.get("path", ""),
                 "version": info.get("version", ""),
                 "available": bool(info.get("path"))}
                for tool, info in self.detect_tools().items()
            ]
        db = self._db()
        if db is None:
            return []
        try:
            with db.session() as session:
                return [
                    {"tool": row.tool, "path": row.path, "version": row.version,
                     "available": bool(row.available)}
                    for row in ToolRepository(session).find_all()
                ]
        except ECCError as exc:
            _log.debug("settings.tools_read_failed error=%s", exc)
            return []

    def paths(self) -> dict[str, str]:
        from ecc.core.paths import get_paths

        return get_paths().as_dict()

    # ---------------------------------------------------------------- helpers
    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            db = self.container.get("database")
            if db is not None:
                return db
        try:
            from ecc.data.db import db as default_db

            return default_db
        except Exception as exc:  # noqa: BLE001 - run without persistence, but say so
            _log.warning("%s.database_unavailable error=%s", self.name, exc)
            return None


__all__ = ["CREDENTIALS", "SECTIONS", "SettingsService"]
