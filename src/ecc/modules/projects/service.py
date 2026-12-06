"""Projects service: project registry, statistics and lifecycle, all headless.

:class:`WorkspaceService` owns *which* project is open; this service owns the
*registry* - listing, creating, renaming, deleting and per-project statistics
for the Projects module and the Home dashboard.  No Qt widgets here.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories import (
    ActivityRepository,
    FileRepository,
    ProjectRepository,
)

_log = get_logger(__name__)


class ProjectsService:
    """Project registry and statistics."""

    name = "projects"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    # ------------------------------------------------------------------ list
    def list(self, *, search: str = "", limit: int = 200) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            page = repo.list(search=search, limit=limit)
            return [self._detach(p) for p in page.items]

    def get(self, project_id: int) -> dict[str, Any] | None:
        db = self._require_db()
        with db.session() as session:
            row = ProjectRepository(session).get(project_id)
            return self._detach(row) if row else None

    def active(self) -> dict[str, Any] | None:
        db = self._require_db()
        with db.session() as session:
            row = ProjectRepository(session).active()
            return self._detach(row) if row else None

    def count(self) -> int:
        db = self._require_db()
        with db.session() as session:
            return ProjectRepository(session).count()

    # ---------------------------------------------------------------- create
    def create(
        self, name: str, root: str | Path, *, description: str = "",
        language: str = "", kind: str = "project", initialise_git: bool = False,
    ) -> dict[str, Any]:
        if not name.strip():
            raise StorageError("Project name cannot be empty")
        root_path = Path(root).expanduser().resolve()
        root_path.mkdir(parents=True, exist_ok=True)
        workspace = self.container.get("workspace") if self.container else None
        if workspace is not None:
            project = workspace.create_project(
                name.strip(), root_path, description=description, language=language, kind=kind
            )
            payload = self._detach(project)
        else:
            db = self._require_db()
            with db.session() as session:
                project = ProjectRepository(session).create(
                    name.strip(), str(root_path), description=description,
                    language=language, kind=kind,
                )
                payload = self._detach(project)
        if initialise_git:
            git = self.container.get("git") if self.container else None
            if git is not None:
                try:
                    git.init(root_path)
                except Exception as exc:  # noqa: BLE001 - git init is a nicety
                    _log.debug("projects.git_init_failed error=%s", exc)
        try:
            self.sync_files(payload["id"])
        except Exception as exc:  # noqa: BLE001 - indexing must not break creation
            _log.debug("projects.sync_failed error=%s", exc)
        self.events.publish(Topic.PROJECT_CHANGED, project_id=payload["id"])
        return payload

    def open(self, project_id: int) -> dict[str, Any]:
        workspace = self.container.get("workspace") if self.container else None
        if workspace is not None:
            return self._detach(workspace.open_project(project_id))
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            repo.set_active(project)
            return self._detach(project)

    def rename(self, project_id: int, name: str) -> dict[str, Any]:
        if not name.strip():
            raise StorageError("Project name cannot be empty")
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            repo.update(project, name=name.strip())
            return self._detach(project)

    def update(self, project_id: int, **values: Any) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            allowed = {"description", "language", "kind", "tags"}
            repo.update(project, **{k: v for k, v in values.items() if k in allowed})
            return self._detach(project)

    def delete(self, project_id: int, *, delete_files: bool = False) -> bool:
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.get(project_id)
            if project is None:
                return False
            root = project.root_path
            repo.delete(project)
        workspace = self.container.get("workspace") if self.container else None
        if workspace is not None and getattr(workspace.project, "id", None) == project_id:
            workspace.close_project()
        if delete_files:
            try:
                shutil.rmtree(root, ignore_errors=True)
            except OSError as exc:
                _log.warning("projects.delete_files_failed path=%s error=%s", root, exc)
        self.events.publish(Topic.PROJECT_CLOSED, id=project_id)
        return True

    # ----------------------------------------------------------------- stats
    def stats(self, project_id: int) -> dict[str, Any]:
        """File counts, language split and recent activity for one project."""
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            files = FileRepository(session).find_all(project_id=project.id)
            languages = FileRepository(session).languages(project.id)
            activity = ActivityRepository(session).feed(project_id=project.id, limit=10)
            return {
                "id": project.id,
                "name": project.name,
                "root": project.root_path,
                "files": len(files),
                "lines": sum(f.line_count or 0 for f in files),
                "bytes": sum(f.size_bytes or 0 for f in files),
                "languages": languages,
                "recent_activity": [
                    {"kind": e.kind, "summary": e.summary, "created_at": e.created_at}
                    for e in activity
                ],
            }

    def sync_files(self, project_id: int) -> dict[str, Any]:
        workspace = self.container.get("workspace") if self.container else None
        current = getattr(workspace, "project", None) if workspace else None
        db = self._require_db()
        with db.session() as session:
            repo = ProjectRepository(session)
            project = repo.require(project_id)
            summary = FileRepository(session).sync_project(project)
        if current is not None and current.id == project_id and workspace is not None:
            self.events.publish(Topic.PROJECT_CHANGED, project_id=project_id, synced=True)
        return summary

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        db = self._require_db()
        with db.session() as session:
            return [self._detach(p) for p in ProjectRepository(session).recent(limit)]

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _detach(project: Any) -> dict[str, Any]:
        return {
            "id": project.id,
            "name": project.name,
            "slug": project.slug,
            "root_path": project.root_path,
            "description": project.description,
            "language": project.language,
            "kind": project.kind,
            "is_active": bool(project.is_active),
            "tags": list(project.tags or ()),
            "created_at": project.created_at,
            "updated_at": getattr(project, "updated_at", None) or project.created_at,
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


__all__ = ["ProjectsService"]
