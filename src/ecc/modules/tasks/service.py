"""Tasks service: kanban board, deadlines and time tracking, all headless.

Plain CRUD over :class:`TaskRepository` plus the derived queries the board and
the dashboard need (open, overdue, upcoming, counts).  No Qt widgets here.
"""

from __future__ import annotations

import time
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.learning import TaskRepository

_log = get_logger(__name__)

STATUSES = ("todo", "doing", "blocked", "done", "cancelled")


class TasksService:
    """Task board backend."""

    name = "tasks"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    # ------------------------------------------------------------------ read
    def board(self, project_id: int | None = None) -> dict[str, list[dict[str, Any]]]:
        db = self._require_db()
        with db.session() as session:
            raw = TaskRepository(session).board(project_id)
            return {status: [self._detach(t) for t in tasks] for status, tasks in raw.items()}

    def open_tasks(self, limit: int = 20) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(t) for t in TaskRepository(session).open_tasks(limit)]

    def overdue(self) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(t) for t in TaskRepository(session).overdue()]

    def upcoming(self, days: int = 14, limit: int = 20) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(t) for t in TaskRepository(session).upcoming(days, limit)]

    def counts(self) -> dict[str, int]:
        db = self._require_db()
        with db.session() as session:
            return TaskRepository(session).counts()

    def get(self, task_id: int) -> dict[str, Any] | None:
        db = self._require_db()
        with db.session() as session:
            row = TaskRepository(session).get(task_id)
            return self._detach(row) if row else None

    def subtasks(self, task_id: int) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(t) for t in TaskRepository(session).find_all(parent_id=task_id)]

    # ----------------------------------------------------------------- write
    def create(self, title: str, **kwargs: Any) -> dict[str, Any]:
        if not title.strip():
            raise StorageError("Task title cannot be empty")
        status = kwargs.get("status", "todo")
        if status not in STATUSES:
            raise StorageError(f"Unknown task status: {status!r}", status=status)
        workspace = self.container.get("workspace") if self.container else None
        project = getattr(workspace, "project", None) if workspace else None
        kwargs.setdefault("project_id", getattr(project, "id", None))
        db = self._require_db()
        with db.session() as session:
            row = TaskRepository(session).create(title.strip(), **kwargs)
            payload = self._detach(row)
        self.events.publish(Topic.TASK_CHANGED, action="created", id=payload["id"])
        return payload

    def update(self, task_id: int, **values: Any) -> dict[str, Any]:
        if "status" in values and values["status"] not in STATUSES:
            raise StorageError(f"Unknown task status: {values['status']!r}")
        if "title" in values and not str(values["title"]).strip():
            raise StorageError("Task title cannot be empty")
        db = self._require_db()
        with db.session() as session:
            repo = TaskRepository(session)
            row = repo.require(task_id)
            repo.update(row, **{k: v for k, v in values.items() if hasattr(row, k)})
            payload = self._detach(row)
        self.events.publish(Topic.TASK_CHANGED, action="updated", id=task_id)
        return payload

    def move(self, task_id: int, status: str) -> dict[str, Any]:
        """Move a task to another board column."""
        values: dict[str, Any] = {"status": status}
        now = time.time()
        if status == "doing":
            values["started_at"] = now
        if status == "done":
            values["completed_at"] = now
        return self.update(task_id, **values)

    def complete(self, task_id: int) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            repo = TaskRepository(session)
            payload = self._detach(repo.complete(repo.require(task_id)))
        self.events.publish(Topic.TASK_CHANGED, action="completed", id=task_id)
        return payload

    def add_time(self, task_id: int, hours: float) -> dict[str, Any]:
        if hours <= 0:
            raise StorageError("Logged time must be positive", hours=hours)
        db = self._require_db()
        with db.session() as session:
            repo = TaskRepository(session)
            payload = self._detach(repo.add_time(repo.require(task_id), hours))
        self.events.publish(Topic.TASK_CHANGED, action="time", id=task_id, hours=hours)
        return payload

    def delete(self, task_id: int) -> bool:
        db = self._require_db()
        with db.session() as session:
            repo = TaskRepository(session)
            row = repo.get(task_id)
            if row is None:
                return False
            repo.delete(row)
        self.events.publish(Topic.TASK_CHANGED, action="deleted", id=task_id)
        return True

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _detach(task: Any) -> dict[str, Any]:
        return {
            "id": task.id,
            "project_id": task.project_id,
            "parent_id": task.parent_id,
            "title": task.title,
            "notes": task.notes,
            "status": task.status,
            "priority": task.priority,
            "estimate_hours": task.estimate_hours,
            "spent_hours": task.spent_hours,
            "tags": list(task.tags or ()),
            "due_at": task.due_at,
            "started_at": task.started_at,
            "completed_at": task.completed_at,
            "position": task.position,
        }

    def _require_db(self) -> Any:
        db = None
        if self.container is not None and hasattr(self.container, "get"):
            db = self.container.get("database")
        if db is None:
            try:
                from ecc.data.db import db as default_db

                db = default_db
            except Exception as exc:  # noqa: BLE001
                raise StorageError("Database is not available") from exc
        return db


__all__ = ["STATUSES", "TasksService"]
