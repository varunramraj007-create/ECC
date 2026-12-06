"""Activity feed, coding statistics, metric samples and app settings."""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ecc.data.models import (
    ActivityEvent,
    AppSetting,
    CodingStat,
    MetricSample,
    ToolPreference,
)
from ecc.data.repositories.base import BaseRepository


class ActivityRepository(BaseRepository[ActivityEvent]):
    model = ActivityEvent
    default_order = ("created_at",)
    search_fields = ("kind", "summary", "source")

    def record(
        self,
        kind: str,
        summary: str,
        *,
        project_id: int | None = None,
        source: str = "",
        payload: dict[str, Any] | None = None,
    ) -> ActivityEvent:
        event = self.add(
            ActivityEvent(
                kind=kind,
                summary=summary[:1000],
                project_id=project_id,
                source=source,
                payload=payload or {},
                created_at=time.time(),
            )
        )
        self.prune()
        return event

    def feed(
        self, *, limit: int = 50, kinds: tuple[str, ...] = (), project_id: int | None = None
    ) -> list[ActivityEvent]:
        stmt = select(ActivityEvent).order_by(ActivityEvent.created_at.desc()).limit(limit)
        if kinds:
            stmt = stmt.where(ActivityEvent.kind.in_(kinds))
        if project_id is not None:
            stmt = stmt.where(ActivityEvent.project_id == project_id)
        return list(self.session.execute(stmt).scalars())

    def prune(self, keep: int = 5000) -> int:
        from sqlalchemy import delete

        total = self.count()
        if total <= keep:
            return 0
        ids = list(
            self.session.execute(
                select(ActivityEvent.id).order_by(ActivityEvent.created_at.desc()).offset(keep)
            ).scalars()
        )
        if not ids:
            return 0
        self.session.execute(delete(ActivityEvent).where(ActivityEvent.id.in_(ids)))
        self.session.flush()
        return len(ids)

    def timeline(self, days: int = 14) -> list[tuple[str, int]]:
        cutoff = time.time() - days * 86400
        day = day_expr(ActivityEvent.created_at)
        rows = self.session.execute(
            select(day, func.count())
            .where(ActivityEvent.created_at > cutoff)
            .group_by(day)
            .order_by(day)
        ).all()
        return [(str(row[0]), int(row[1])) for row in rows]


class StatsRepository(BaseRepository[CodingStat]):
    model = CodingStat
    default_order = ("day",)

    def bump(
        self,
        *,
        language: str = "",
        project_id: int | None = None,
        day: str = "",
        lines_added: int = 0,
        lines_removed: int = 0,
        commits: int = 0,
        executions: int = 0,
        focus_seconds: float = 0.0,
        problems_solved: int = 0,
    ) -> CodingStat:
        """Increment one day x language bucket (upsert)."""
        day = day or time.strftime("%Y-%m-%d")
        project_clause = (
            CodingStat.project_id.is_(project_id)
            if project_id is None
            else CodingStat.project_id == project_id
        )
        row = self.session.execute(
            select(CodingStat).where(
                CodingStat.day == day, CodingStat.language == language, project_clause
            )
        ).scalar_one_or_none()
        if row is None:
            # Column defaults are applied at INSERT time, so a pending instance
            # still holds None; initialise explicitly before accumulating.
            row = CodingStat(
                day=day,
                language=language,
                project_id=project_id,
                lines_added=0,
                lines_removed=0,
                commits=0,
                executions=0,
                focus_seconds=0.0,
                problems_solved=0,
            )
            self.session.add(row)
        row.lines_added += lines_added
        row.lines_removed += lines_removed
        row.commits += commits
        row.executions += executions
        row.focus_seconds += focus_seconds
        row.problems_solved += problems_solved
        self.session.flush()
        return row

    def range(self, days: int = 30, project_id: int | None = None) -> list[CodingStat]:
        cutoff = time.time() - days * 86400
        stmt = select(CodingStat).where(CodingStat.day >= time.strftime("%Y-%m-%d", time.localtime(cutoff)))
        if project_id is not None:
            stmt = stmt.where(CodingStat.project_id == project_id)
        return list(self.session.execute(stmt.order_by(CodingStat.day)).scalars())

    def by_language(self, days: int = 30) -> dict[str, dict[str, int]]:
        cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
        rows = self.session.execute(
            select(
                CodingStat.language,
                func.coalesce(func.sum(CodingStat.lines_added), 0),
                func.coalesce(func.sum(CodingStat.lines_removed), 0),
                func.coalesce(func.sum(CodingStat.executions), 0),
            )
            .where(CodingStat.day >= cutoff)
            .group_by(CodingStat.language)
        ).all()
        return {
            (lang or "unknown"): {
                "added": int(added),
                "removed": int(removed),
                "executions": int(execs),
            }
            for lang, added, removed, execs in rows
        }

    def daily(self, days: int = 30) -> list[tuple[str, int, int, int]]:
        """(day, added, removed, executions) for the heat-map."""
        cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - days * 86400))
        rows = self.session.execute(
            select(
                CodingStat.day,
                func.coalesce(func.sum(CodingStat.lines_added), 0),
                func.coalesce(func.sum(CodingStat.lines_removed), 0),
                func.coalesce(func.sum(CodingStat.executions), 0),
            )
            .where(CodingStat.day >= cutoff)
            .group_by(CodingStat.day)
            .order_by(CodingStat.day)
        ).all()
        return [(str(d), int(a), int(r), int(e)) for d, a, r, e in rows]


class MetricRepository(BaseRepository[MetricSample]):
    model = MetricSample
    default_order = ("sampled_at",)

    def recent(self, limit: int = 120) -> list[MetricSample]:
        return list(
            self.session.execute(
                select(MetricSample).order_by(MetricSample.sampled_at.desc()).limit(limit)
            ).scalars()
        )[::-1]

    def prune(self, keep: int = 5000) -> int:
        from sqlalchemy import delete

        total = self.count()
        if total <= keep:
            return 0
        ids = list(
            self.session.execute(
                select(MetricSample.id).order_by(MetricSample.sampled_at.desc()).offset(keep)
            ).scalars()
        )
        if not ids:
            return 0
        self.session.execute(delete(MetricSample).where(MetricSample.id.in_(ids)))
        self.session.flush()
        return len(ids)


class SettingsRepository(BaseRepository[AppSetting]):
    """Persisted key/value app state with JSON values."""

    model = AppSetting
    default_order = ("category",)

    def get_value(self, key: str, default: Any = None) -> Any:
        row = self.find_one(key=key)
        if row is None or row.value is None:
            return default
        value = row.value.get("v", default) if isinstance(row.value, dict) else row.value
        return value

    def set_value(self, key: str, value: Any, *, category: str = "general", description: str = "") -> AppSetting:
        row = self.find_one(key=key)
        if row is None:
            row = self.add(
                AppSetting(key=key, value={"v": value}, category=category, description=description)
            )
        else:
            row.value = {"v": value}
            row.category = category or row.category
        self.session.flush()
        return row

    def by_category(self, category: str) -> list[AppSetting]:
        return self.find_all(category=category)


class ToolRepository(BaseRepository[ToolPreference]):
    model = ToolPreference
    default_order = ("tool",)

    def record_check(
        self, tool: str, path: str, available: bool, version: str = ""
    ) -> ToolPreference:
        row = self.find_one(tool=tool)
        if row is None:
            row = self.add(ToolPreference(tool=tool))
        row.path = path
        row.available = available
        row.version = version
        row.last_checked_at = time.time()
        self.session.flush()
        return row

    def available_tools(self) -> dict[str, ToolPreference]:
        return {row.tool: row for row in self.find_all() if row.available}

    def best_path(self, tool: str, fallback: str = "") -> str:
        row = self.find_one(tool=tool)
        if row is not None and row.available and row.path:
            return row.path
        return fallback


def day_expr(column: Any) -> Any:
    """SQL expression turning a UTC-epoch column into a ``YYYY-MM-DD`` string.

    SQLite's ``strftime(..., 'unixepoch')`` converts to UTC, which is exactly
    what we want since all timestamps are stored as epoch seconds.
    """
    return func.strftime("%Y-%m-%d", column, "unixepoch")


def record_activity(
    session: Session,
    kind: str,
    summary: str,
    *,
    project_id: int | None = None,
    source: str = "",
    payload: dict[str, Any] | None = None,
) -> ActivityEvent:
    """Module-level shortcut for callers that only have a session."""
    return ActivityRepository(session).record(
        kind, summary, project_id=project_id, source=source, payload=payload
    )