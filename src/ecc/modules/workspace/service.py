"""Workspace service: the currently open project plus open-file bookkeeping.

Several modules need to know "what is open right now".  Rather than each of them
reaching into the database, they ask this service.  It is the single source of
truth for session state that is *not* the project itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories import (
    ActivityRepository,
    FileRepository,
    ProjectRepository,
    StatsRepository,
)

_log = get_logger(__name__)


@dataclass
class OpenFile:
    record_id: int
    path: Path
    language: str
    is_dirty: bool = False
    cursor_line: int = 1
    cursor_column: int = 1
    scroll_y: int = 0
    opened_at: float = field(default_factory=time.time)

    @property
    def name(self) -> str:
        return self.path.name


class WorkspaceService:
    """Owns the active project and the set of open editor buffers."""

    name = "workspace"

    def __init__(self, container: Any = None, events: EventBus | None = None, *, config: Any = None) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self._project: Any = None
        self._open: dict[str, OpenFile] = {}
        self._focus: str = ""
        self._started = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                project = ProjectRepository(session).active()
                if project is not None:
                    self._project = project
                    self._open = {
                        f.path: OpenFile(
                            record_id=f.id,
                            path=Path(f.path),
                            language=f.language,
                        )
                        for f in FileRepository(session).open_files()
                    }
        except Exception as exc:  # noqa: BLE001 - a failed restore is not fatal
            _log.warning("workspace.restore_failed error=%s", exc)

    def stop(self) -> None:
        self._started = False

    # -------------------------------------------------------------- projects
    @property
    def project(self) -> Any | None:
        return self._project

    @property
    def project_root(self) -> Path | None:
        return Path(self._project.root_path) if self._project is not None else None

    def open_project(self, project_id: int) -> Any:
        db = self._db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            repo.set_active(project)
            repo.touch(project)
            ActivityRepository(session).record(
                "project.open", f"Opened project {project.name}", project_id=project.id, source="workspace"
            )
            self.config.last_project_id = project.id
            payload = {"id": project.id, "name": project.name, "root": project.root_path}
        self._project = project
        self._open.clear()
        self.events.publish(Topic.PROJECT_OPENED, **payload)
        self.events.publish(Topic.PROJECT_CHANGED, project_id=project.id)
        return project

    def open_folder(self, path: str | Path) -> tuple[Any, bool]:
        """Open any folder on disk as the active project, like "File > Open Folder".

        The folder is used in place - nothing is copied or moved.  A folder ECC
        has seen before reopens its existing project (keeping its history);
        a new one is registered under the folder's name.  Returns
        ``(project, created)``.
        """
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise StorageError(f"Not a folder: {root}", path=str(root))
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        with db.session() as session:
            repo = ProjectRepository(session)
            existing = repo.by_path(root)
            created = existing is None
            project_id = (existing or repo.create(root.name or str(root), root)).id
        project = self.open_project(project_id)
        self.sync_project_files()
        _log.info("workspace.folder_opened root=%s created=%s", root, created)
        return project, created

    def recent_folders(self, limit: int = 10) -> list[dict[str, Any]]:
        """Folders opened before, newest first, excluding the current one.

        Folders that no longer exist are left out rather than offered as a
        link that can only fail.
        """
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            rows = ProjectRepository(session).recent(limit * 3)
            found = [
                {"id": p.id, "name": p.name, "path": p.root_path}
                for p in rows
                if Path(p.root_path).is_dir()
            ]
        return found[:limit]

    def create_project(
        self, name: str, root: str | Path, *, description: str = "", language: str = "", kind: str = "project"
    ) -> Any:
        db = self._db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.create(name, str(root), description=description, language=language, kind=kind)
            ActivityRepository(session).record(
                "project.create",
                f"Created project {project.name}",
                project_id=project.id,
                source="workspace",
            )
            payload = {"id": project.id, "name": project.name, "root": project.root_path}
        self._project = project
        self.events.publish(Topic.PROJECT_OPENED, **payload)
        return project

    def close_project(self) -> None:
        if self._project is None:
            return
        db = self._db()
        with db.session() as session:
            ProjectRepository(session).set_active(None)
        self.events.publish(Topic.PROJECT_CLOSED, id=self._project.id, name=self._project.name)
        self._project = None
        self._open.clear()

    def sync_project_files(self) -> dict[str, Any]:
        """Re-index the project tree into the database."""
        if self._project is None:
            return {"added": 0, "updated": 0, "removed": 0, "total": 0}
        db = self._db()
        with db.session() as session:
            summary = FileRepository(session).sync_project(self._project)
        self.events.publish(Topic.PROJECT_CHANGED, project_id=self._project.id, synced=True)
        return summary

    def project_files(self) -> list[Any]:
        if self._project is None:
            return []
        db = self._db()
        with db.session() as session:
            return FileRepository(session).find_all(project_id=self._project.id)

    def project_tree(self) -> dict[str, Any]:
        if self._project is None:
            return {"name": "", "path": "", "children": {}, "files": 0}
        db = self._db()
        with db.session() as session:
            return FileRepository(session).tree(self._project.id)

    # ------------------------------------------------------------ open files
    @property
    def open_files(self) -> list[OpenFile]:
        return sorted(self._open.values(), key=lambda f: f.opened_at)

    @property
    def focused_file(self) -> OpenFile | None:
        return self._open.get(self._focus)

    def open_file(self, path: str | Path) -> OpenFile:
        db = self._db()
        p = Path(path).expanduser().resolve()
        if str(p) in self._open:
            self._focus = str(p)
            return self._open[str(p)]
        project_id = self._project.id if self._project is not None else None
        with db.session() as session:
            repo = FileRepository(session)
            record = repo.upsert_from_disk(
                p, project_id, project_root=self.project_root
            )
            repo.mark_opened(record)
            language = record.language
            record_id = record.id
        entry = OpenFile(record_id=record_id, path=p, language=language)
        self._open[str(p)] = entry
        self._focus = str(p)
        self.events.publish(
            Topic.FILE_OPENED,
            path=str(p),
            record_id=record_id,
            language=language,
            project_id=project_id,
        )
        return entry

    def close_file(self, path: str | Path, *, force: bool = False) -> bool:
        key = str(Path(path).expanduser().resolve())
        entry = self._open.pop(key, None)
        if entry is None:
            return False
        if not force and entry.is_dirty:
            self._open[key] = entry
            return False
        db = self._db()
        with db.session() as session:
            repo = FileRepository(session)
            record = repo.get(entry.record_id)
            if record is not None:
                repo.mark_opened(record, is_open=False)
        if self._focus == key:
            self._focus = next(iter(self._open), "")
        self.events.publish(Topic.FILE_CLOSED, path=key, name=entry.name)
        return True

    def mark_dirty(self, path: str | Path, dirty: bool = True) -> None:
        key = str(Path(path).expanduser().resolve())
        entry = self._open.get(key)
        if entry is not None:
            entry.is_dirty = dirty

    def mark_saved(self, path: str | Path) -> None:
        key = str(Path(path).expanduser().resolve())
        entry = self._open.get(key)
        if entry is not None:
            entry.is_dirty = False
        db = self._db()
        if db is not None and Path(key).exists():
            with db.session() as session:
                FileRepository(session).upsert_from_disk(
                    Path(key),
                    self._project.id if self._project else None,
                    project_root=self.project_root,
                )
        self.events.publish(Topic.FILE_SAVED, path=key)

    def focus(self, path: str | Path) -> None:
        self._focus = str(Path(path).expanduser().resolve())
        entry = self._open.get(self._focus)
        self.events.publish(
            Topic.EDITOR_SELECTION_CHANGED,
            path=self._focus,
            line=entry.cursor_line if entry else 1,
            column=entry.cursor_column if entry else 1,
        )

    def record_focus_time(self, seconds: float, *, language: str = "") -> None:
        if seconds <= 1 or self._project is None:
            return
        db = self._db()
        with db.session() as session:
            StatsRepository(session).bump(
                language=language or "unknown",
                project_id=self._project.id,
                focus_seconds=seconds,
            )

    def recent_files(self, limit: int = 15) -> list[dict[str, Any]]:
        db = self._db()
        with db.session() as session:
            records = FileRepository(session).recent(limit=limit)
            return [
                {
                    "id": r.id,
                    "path": r.path,
                    "name": r.name,
                    "language": r.language,
                    "last_opened_at": r.last_opened_at or 0,
                    "exists": Path(r.path).exists(),
                }
                for r in records
            ]

    # ---------------------------------------------------------------- helpers
    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            db = self.container.get("database")
            if db is not None:
                return db
        from ecc.data.db import db as default_db

        return default_db