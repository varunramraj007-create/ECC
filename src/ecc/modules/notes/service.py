"""Notes service: markdown notes, search, tags, pins and backlinks.

Plain CRUD over :class:`NoteRepository` plus full-text ranking and the note
link graph.  No Qt widgets here.
"""

from __future__ import annotations

from typing import Any

from ecc.core.errors import StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.learning import NoteRepository

_log = get_logger(__name__)


class NotesService:
    """Markdown notes backend."""

    name = "notes"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    # ------------------------------------------------------------------ read
    def list(self, *, search: str = "", limit: int = 200, pinned_first: bool = True) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            repo = NoteRepository(session)
            if search.strip():
                rows = [note for note, _score in repo.fulltext(search, limit)]
            else:
                rows = repo.list(limit=limit).items
            if pinned_first:
                rows = sorted(rows, key=lambda n: (not n.pinned, -(n.updated_at or 0)))
            return [self._detach(n) for n in rows]

    def get(self, note_id: int) -> dict[str, Any] | None:
        db = self._require_db()
        with db.session() as session:
            row = NoteRepository(session).get(note_id)
            return self._detach(row) if row else None

    def search(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [
                {**self._detach(note), "score": score}
                for note, score in NoteRepository(session).fulltext(query, limit)
            ]

    def tags(self) -> list[tuple[str, int]]:
        db = self._require_db()
        with db.session() as session:
            return NoteRepository(session).all_tags()

    def backlinks(self, note_id: int) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(n) for n in NoteRepository(session).backlinks(note_id)]

    def count(self) -> int:
        db = self._require_db()
        with db.session() as session:
            return NoteRepository(session).count()

    # ----------------------------------------------------------------- write
    def create(self, title: str = "Untitled", body: str = "", **kwargs: Any) -> dict[str, Any]:
        workspace = self.container.get("workspace") if self.container else None
        project = getattr(workspace, "project", None) if workspace else None
        kwargs.setdefault("project_id", getattr(project, "id", None))
        db = self._require_db()
        with db.session() as session:
            row = NoteRepository(session).create(title or "Untitled", body, **kwargs)
            payload = self._detach(row)
        self.events.publish(Topic.NOTE_CHANGED, action="created", id=payload["id"])
        return payload

    def update(self, note_id: int, **values: Any) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            repo = NoteRepository(session)
            row = repo.require(note_id)
            if "body" in values:
                repo.update_body(row, values.pop("body"))
            repo.update(row, **{k: v for k, v in values.items() if hasattr(row, k)})
            payload = self._detach(row)
        self.events.publish(Topic.NOTE_CHANGED, action="updated", id=note_id)
        return payload

    def toggle_pin(self, note_id: int) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            repo = NoteRepository(session)
            row = repo.require(note_id)
            repo.update(row, pinned=not row.pinned)
            payload = self._detach(row)
        self.events.publish(Topic.NOTE_CHANGED, action="pinned", id=note_id)
        return payload

    def delete(self, note_id: int) -> bool:
        db = self._require_db()
        with db.session() as session:
            repo = NoteRepository(session)
            row = repo.get(note_id)
            if row is None:
                return False
            repo.delete(row)
        self.events.publish(Topic.NOTE_CHANGED, action="deleted", id=note_id)
        return True

    def link(self, source_id: int, target_id: int, relation: str = "related") -> dict[str, Any]:
        if source_id == target_id:
            raise StorageError("A note cannot link to itself")
        db = self._require_db()
        with db.session() as session:
            row = NoteRepository(session).link(source_id, target_id, relation)
            return {"id": row.id, "source_id": row.source_id, "target_id": row.target_id}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _detach(note: Any) -> dict[str, Any]:
        return {
            "id": note.id,
            "project_id": note.project_id,
            "title": note.title,
            "body": note.body,
            "body_format": note.body_format,
            "tags": list(note.tags or ()),
            "pinned": bool(note.pinned),
            "word_count": note.word_count,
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


__all__ = ["NotesService"]
