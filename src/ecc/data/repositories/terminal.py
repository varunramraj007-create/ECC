"""Terminal session and command-history persistence.

A :class:`TerminalSession` row is the durable identity of one shell tab: which
shell it runs, where it is pointed and which environment overrides were set.
:class:`CommandHistory` rows are the searchable, per-session command log that
powers Ctrl+R, completions and the "what did I run last week" views.

Why a dedicated repository instead of ``BaseRepository(Model, session)``: the
terminal needs three queries the generic surface cannot express - substring
search over history, frequency counts for prefix completion, and pruning to a
configurable retention window.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import delete, func, select, update

from ecc.data.models import CommandHistory, TerminalSession
from ecc.data.repositories.base import BaseRepository


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards so a literal ``%`` in a query stays literal."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class TerminalRepository(BaseRepository[TerminalSession]):
    """Persisted shell tabs."""

    model = TerminalSession
    default_order = ("last_used_at",)
    search_fields = ("title", "shell", "cwd")

    # ------------------------------------------------------------------ write
    def create(
        self,
        *,
        title: str = "Terminal",
        shell: str = "",
        cwd: str = "",
        env_overrides: dict[str, str] | None = None,
        project_id: int | None = None,
        is_active: bool = True,
    ) -> TerminalSession:
        row = TerminalSession(
            title=title or "Terminal",
            shell=shell or "",
            cwd=cwd or "",
            env_overrides=dict(env_overrides or {}),
            project_id=project_id,
            is_active=is_active,
            last_used_at=time.time(),
        )
        if is_active:
            self.set_active(None)
        self.add(row)
        return row

    def set_active(self, session: TerminalSession | None) -> None:
        """Exactly one terminal session is active at a time.

        ORM-level update (not a core ``UPDATE``) so already-loaded instances in
        this session do not keep a stale ``is_active`` value.
        """
        self.session.execute(
            update(TerminalSession)
            .where(TerminalSession.is_active.is_(True))
            .values(is_active=False)
            .execution_options(synchronize_session="fetch")
        )
        if session is not None:
            session.is_active = True
        self.session.flush()

    def touch(self, session: TerminalSession) -> TerminalSession:
        session.last_used_at = time.time()
        self.session.flush()
        return session

    def update_state(
        self,
        session: TerminalSession,
        *,
        cwd: str | None = None,
        shell: str | None = None,
        title: str | None = None,
        env_overrides: dict[str, str] | None = None,
    ) -> TerminalSession:
        """Persist a cwd / shell / env change made by the service."""
        if cwd is not None:
            session.cwd = cwd
        if shell is not None:
            session.shell = shell
        if title is not None:
            session.title = title
        if env_overrides is not None:
            session.env_overrides = dict(env_overrides)
        session.last_used_at = time.time()
        self.session.flush()
        return session

    def delete(self, instance: TerminalSession) -> None:
        """Delete the session and its command history.

        The relationship already cascades, but the explicit delete keeps the
        behaviour identical when foreign keys are disabled (some SQLite builds)
        and avoids relying on ORM cascade ordering.
        """
        self.session.execute(
            delete(CommandHistory).where(CommandHistory.session_id == instance.id)
        )
        self.session.delete(instance)
        self.session.flush()

    # ------------------------------------------------------------------- read
    def recent(self, limit: int = 10, project_id: int | None = None) -> list[TerminalSession]:
        stmt = select(TerminalSession).order_by(TerminalSession.last_used_at.desc())
        if project_id is not None:
            stmt = stmt.where(TerminalSession.project_id == project_id)
        return list(self.session.execute(stmt.limit(limit)).scalars())

    def active(self) -> TerminalSession | None:
        return self.session.execute(
            select(TerminalSession).where(TerminalSession.is_active.is_(True)).limit(1)
        ).scalar_one_or_none()

    def for_project(self, project_id: int) -> list[TerminalSession]:
        return list(
            self.session.execute(
                select(TerminalSession)
                .where(TerminalSession.project_id == project_id)
                .order_by(TerminalSession.last_used_at.desc())
            ).scalars()
        )


class CommandHistoryRepository(BaseRepository[CommandHistory]):
    """The searchable, per-session command log."""

    model = CommandHistory
    default_order = ("created_at",)
    search_fields = ("text", "cwd", "shell")

    # ------------------------------------------------------------------ write
    def record(
        self,
        text: str,
        *,
        session_id: int | None = None,
        project_id: int | None = None,
        cwd: str = "",
        shell: str = "",
        exit_code: int | None = None,
        duration_ms: float = 0.0,
        output_bytes: int = 0,
        favorite: bool = False,
        explained: bool = False,
    ) -> CommandHistory:
        """Append one executed command.

        ``text`` is expected to be redacted by the caller: this table is a
        durable log and must never hold a token.
        """
        row = CommandHistory(
            text=text,
            session_id=session_id,
            project_id=project_id,
            cwd=cwd or "",
            shell=shell or "",
            exit_code=exit_code,
            duration_ms=float(duration_ms),
            output_bytes=int(output_bytes),
            favorite=favorite,
            explained=explained,
        )
        return self.add(row)

    def set_favorite(self, row: CommandHistory, value: bool | None = None) -> CommandHistory:
        row.favorite = (not row.favorite) if value is None else bool(value)
        self.session.flush()
        return row

    def mark_explained(self, row: CommandHistory, value: bool = True) -> CommandHistory:
        row.explained = bool(value)
        self.session.flush()
        return row

    def update_outcome(
        self, row: CommandHistory, *, exit_code: int | None, duration_ms: float, output_bytes: int
    ) -> CommandHistory:
        """Fill in the result of a command that was recorded before it ran."""
        row.exit_code = exit_code
        row.duration_ms = float(duration_ms)
        row.output_bytes = int(output_bytes)
        self.session.flush()
        return row

    def prune(self, keep: int = 2000) -> int:
        """Keep only the newest *keep* rows; returns how many were deleted."""
        keep = max(int(keep), 1)
        total = self.count()
        if total <= keep:
            return 0
        ids = list(
            self.session.execute(
                select(CommandHistory.id)
                .order_by(CommandHistory.created_at.desc(), CommandHistory.id.desc())
                .offset(keep)
            ).scalars()
        )
        if not ids:
            return 0
        self.session.execute(delete(CommandHistory).where(CommandHistory.id.in_(ids)))
        self.session.flush()
        return len(ids)

    def delete_for_session(self, session_id: int) -> int:
        result = self.session.execute(
            delete(CommandHistory).where(CommandHistory.session_id == session_id)
        )
        self.session.flush()
        return int(result.rowcount or 0)

    # ------------------------------------------------------------------- read
    def recent(
        self,
        limit: int = 100,
        *,
        session_id: int | None = None,
        project_id: int | None = None,
    ) -> list[CommandHistory]:
        stmt = select(CommandHistory)
        if session_id is not None:
            stmt = stmt.where(CommandHistory.session_id == session_id)
        if project_id is not None:
            stmt = stmt.where(CommandHistory.project_id == project_id)
        stmt = stmt.order_by(CommandHistory.created_at.desc(), CommandHistory.id.desc())
        rows = list(self.session.execute(stmt.limit(max(1, int(limit)))).scalars())
        return rows[::-1]  # oldest first: that is how the caller walks history

    def search(
        self,
        query: str,
        limit: int = 50,
        *,
        session_id: int | None = None,
        project_id: int | None = None,
    ) -> list[CommandHistory]:
        """Case-insensitive substring search over recorded command text."""
        needle = (query or "").strip()
        if not needle:
            return []
        stmt = select(CommandHistory).where(
            CommandHistory.text.ilike(f"%{_escape_like(needle)}%", escape="\\")
        )
        if session_id is not None:
            stmt = stmt.where(CommandHistory.session_id == session_id)
        if project_id is not None:
            stmt = stmt.where(CommandHistory.project_id == project_id)
        stmt = stmt.order_by(CommandHistory.created_at.desc(), CommandHistory.id.desc())
        return list(self.session.execute(stmt.limit(max(1, int(limit)))).scalars())

    def favorites(self, limit: int = 100) -> list[CommandHistory]:
        return list(
            self.session.execute(
                select(CommandHistory)
                .where(CommandHistory.favorite.is_(True))
                .order_by(CommandHistory.created_at.desc(), CommandHistory.id.desc())
                .limit(max(1, int(limit)))
            ).scalars()
        )

    def frequency(self, limit: int = 100) -> list[tuple[str, int]]:
        """``(text, times_used)`` ordered by usage, for prefix completion.

        Ties break alphabetically so the ranking is deterministic across runs.
        """
        rows = self.session.execute(
            select(CommandHistory.text, func.count().label("n"))
            .group_by(CommandHistory.text)
            .order_by(func.count().desc(), CommandHistory.text.asc())
            .limit(max(1, int(limit)))
        ).all()
        return [(str(text), int(count)) for text, count in rows if text]

    def stats(self) -> dict[str, Any]:
        total = self.count()
        favorites = self.count(favorite=True)  # type: ignore[arg-type]
        explained = self.count(explained=True)  # type: ignore[arg-type]
        distinct = int(
            self.session.execute(
                select(func.count(func.distinct(CommandHistory.text)))
            ).scalar_one()
            or 0
        )
        failed = int(
            self.session.execute(
                select(func.count()).where(CommandHistory.exit_code.notin_([0, None]))
            ).scalar_one()
            or 0
        )
        return {
            "total": total,
            "distinct": distinct,
            "favorites": int(favorites),
            "explained": int(explained),
            "failed": failed,
        }