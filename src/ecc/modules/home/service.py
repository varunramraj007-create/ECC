"""Home service: the dashboard's aggregated snapshot, all headless.

The Home module owns no tables of its own (widget layout lives in
``SettingsRepository`` under ``home.layout``).  :class:`HomeService` asks the
other registered services for their summaries and returns one dict the view
renders as cards.  Every dependency is optional - a missing service simply
contributes an empty section instead of failing the whole dashboard.
"""

from __future__ import annotations

import time
from typing import Any

from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)


class HomeService:
    """Aggregates dashboard data from every other module."""

    name = "home"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    # ---------------------------------------------------------------- summary
    def summary(self) -> dict[str, Any]:
        """One dict with every dashboard section; never raises."""
        get = self._get
        return {
            "generated_at": time.time(),
            # ``project`` is a *property* on WorkspaceService, not a method -
            # calling it raised TypeError and left this card permanently blank.
            "project": self._attr(get("workspace"), "project"),
            "recent_files": self._safe_list(get("workspace"), "recent_files", 8),
            "tasks": self._tasks(),
            "git": self._safe_dict(get("git"), "summary"),
            "dsa": self._dsa(),
            "study": self._study(),
            # ``device_cards`` takes no limit - it already caps itself.
            "devices": self._safe_list(get("embedded"), "device_cards")[:6],
            "system": self._safe_dict(get("monitor"), "current"),
            "activity": self._activity(12),
            "ai": self._ai(),
        }

    def _tasks(self) -> dict[str, Any]:
        service = self._get("tasks")
        if service is None:
            return {"open": [], "overdue": [], "counts": {}}
        return {
            "open": self._safe_list(service, "open_tasks", 8),
            # ``overdue`` takes no limit; the dashboard just shows the first few.
            "overdue": self._safe_list(service, "overdue")[:8],
            "counts": self._safe_dict(service, "counts"),
        }

    def _dsa(self) -> dict[str, Any]:
        service = self._get("dsa")
        if service is None:
            return {"stats": {}, "streak": {}}
        return {
            "stats": self._safe_dict(service, "stats"),
            "streak": self._safe_dict(service, "streak"),
        }

    def _study(self) -> dict[str, Any]:
        service = self._get("learning")
        if service is None:
            return {"weekly_hours": 0.0, "streak": {}, "goals": []}
        return {
            "weekly_hours": self._safe(service, "weekly_hours"),
            "streak": self._safe_dict(service, "current_streak"),
            "goals": self._safe_list(service, "goals", 5),
        }

    def _activity(self, limit: int) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        try:
            from ecc.data.repositories.activity import ActivityRepository

            with db.session() as session:
                return [
                    {"kind": e.kind, "summary": e.summary, "created_at": e.created_at}
                    for e in ActivityRepository(session).feed(limit=limit)
                ]
        except Exception as exc:  # noqa: BLE001 - dashboard must never fail
            _log.debug("home.activity_failed error=%s", exc)
            return []

    def _ai(self) -> dict[str, Any]:
        service = self._get("ai")
        if service is None:
            return {"conversations": []}
        with _suppress():
            conversations = service.list_conversations(limit=5)
            return {
                "conversations": [
                    {"id": c.id, "title": c.title} if hasattr(c, "id")
                    else {"id": c.get("id"), "title": c.get("title")}
                    for c in (conversations or [])
                ]
            }
        return {"conversations": []}

    # ---------------------------------------------------------------- layout
    def layout(self) -> list[str]:
        """Widget order for the dashboard; defaults when never customised."""
        db = self._db()
        if db is None:
            return list(_DEFAULT_LAYOUT)
        try:
            from ecc.data.repositories.activity import SettingsRepository

            with db.session() as session:
                saved = SettingsRepository(session).get_value("home.layout", None)
                if isinstance(saved, list) and saved:
                    known = [w for w in saved if w in _DEFAULT_LAYOUT]
                    missing = [w for w in _DEFAULT_LAYOUT if w not in known]
                    return known + missing
        except Exception as exc:  # noqa: BLE001
            _log.debug("home.layout_failed error=%s", exc)
        return list(_DEFAULT_LAYOUT)

    def save_layout(self, order: list[str]) -> list[str]:
        db = self._db()
        if db is None:
            return list(order)
        try:
            from ecc.data.repositories.activity import SettingsRepository

            with db.session() as session:
                SettingsRepository(session).set_value(
                    "home.layout", [w for w in order if w in _DEFAULT_LAYOUT],
                    category="ui", description="Dashboard widget order",
                )
        except Exception as exc:  # noqa: BLE001
            _log.debug("home.save_layout_failed error=%s", exc)
        return self.layout()

    # ---------------------------------------------------------------- helpers
    def _get(self, name: str) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            return self.container.get(name)
        return None

    def _db(self) -> Any:
        service = self._get("database")
        if service is not None:
            return getattr(service, "database", service)
        if self.container is not None and hasattr(self.container, "get"):
            return self.container.get("database")
        return None

    @staticmethod
    def _attr(service: Any, name: str, default: Any = None) -> Any:
        """Read a plain attribute (not a method) off another service.

        Several services expose state as properties.  Routing those through
        :meth:`_safe` meant calling the value, which raised and was swallowed.
        """
        if service is None:
            return default
        try:
            value = getattr(service, name, default)
        except Exception as exc:  # noqa: BLE001 - a property may raise on its own
            _log.debug("home.section_failed service=%s error=%s", name, exc)
            return default
        return default if value is None else value

    @staticmethod
    def _safe(service: Any, method: str, *args: Any, default: Any = 0.0) -> Any:
        if service is None:
            return default
        try:
            return getattr(service, method)(*args)
        except Exception as exc:  # noqa: BLE001
            _log.debug("home.section_failed service=%s error=%s", method, exc)
            return default

    def _safe_list(self, service: Any, method: str, *args: Any) -> list[Any]:
        result = self._safe(service, method, *args, default=[])
        return list(result or [])

    def _safe_dict(self, service: Any, method: str, *args: Any) -> dict[str, Any]:
        result = self._safe(service, method, *args, default={})
        return dict(result or {})


_DEFAULT_LAYOUT = (
    "project", "tasks", "git", "dsa", "study", "devices",
    "system", "activity", "files", "ai",
)


class _suppress:
    """``with`` helper that swallows dashboard-section errors."""

    def __enter__(self) -> _suppress:
        return self

    def __exit__(self, exc_type: Any, exc: Any, _tb: Any) -> bool:
        if exc is not None:
            _log.debug("home.section_failed error=%s", exc)
        return True


__all__ = ["HomeService"]
