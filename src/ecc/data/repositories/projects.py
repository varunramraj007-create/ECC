"""Project, file and symbol repositories."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sqlalchemy import func, or_, select, update

from ecc.data.models import CodeSymbol, FileRecord, Project
from ecc.data.repositories.base import BaseRepository

#: Tie-breaker for :meth:`ProjectRepository.guess_project_language`.
LANGUAGE_PRIORITY = (
    "python", "cpp", "c", "arduino", "rust", "java", "javascript", "typescript",
    "go", "shell", "sql", "html", "css", "yaml", "json", "markdown", "text",
)

IGNORED_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "node_modules", ".venv", "venv", "env", "dist", "build",
    ".idea", ".vscode", ".tox", ".ecc",
}

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cxx": "cpp", ".cc": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".ino": "arduino",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".html": "html", ".htm": "html", ".xml": "xml",
    ".css": "css", ".scss": "css", ".less": "css",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".fish": "bash",
    ".ps1": "powershell",
    ".json": "json", ".jsonc": "json",
    ".yml": "yaml", ".yaml": "yaml",
    ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".sql": "sql",
    ".md": "markdown", ".markdown": "markdown", ".rst": "rst",
    ".txt": "text", ".log": "text",
    ".java": "java", ".kt": "kotlin", ".rs": "rust", ".go": "go", ".rb": "ruby",
    ".zig": "zig", ".v": "verilog", ".sv": "systemverilog", ".hdl": "vhdl",
    ".ino_arduino": "arduino",
    ".ipynb": "jupyter",
    ".dockerfile": "dockerfile", ".gitignore": "git", ".makefile": "make",
}


def detect_language(path: str | Path) -> str:
    """Language id from extension, with special-cased filenames."""
    p = Path(path)
    name = p.name.lower()
    if name in {"dockerfile", "containerfile"}:
        return "dockerfile"
    if name in {"makefile", "gnumakefile"} or p.suffix.lower() == ".mk":
        return "make"
    if name == ".gitignore":
        return "git"
    if p.suffix.lower() == ".ino":
        return "arduino"
    if p.suffix.lower() in {".h", ".hpp"}:
        # Ambiguous between C and C++: .h is treated as C, .hpp as C++.
        return "cpp" if p.suffix.lower() in {".hpp", ".hh", ".hxx"} else "c"
    return LANG_BY_EXT.get(p.suffix.lower(), "text")


def count_lines(path: Path) -> int:
    try:
        with path.open("rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return 0


def checksum(path: Path, limit: int = 4 * 1024 * 1024) -> str:
    """SHA-256 of the first *limit* bytes - enough to detect edits cheaply."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            digest.update(fh.read(limit))
    except OSError:
        return ""
    return digest.hexdigest()


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.").lower()
    return slug or "project"


class ProjectRepository(BaseRepository[Project]):
    model = Project
    default_order = ("name",)
    search_fields = ("name", "description", "root_path")

    # ------------------------------------------------------------------ read
    def active(self) -> Project | None:
        return self.session.execute(
            select(Project).where(Project.is_active.is_(True)).limit(1)
        ).scalar_one_or_none()

    def recent(self, limit: int = 10) -> list[Project]:
        return list(
            self.session.execute(
                select(Project)
                .where(Project.is_active.is_(False))
                .order_by(Project.updated_at.desc())
                .limit(limit)
            ).scalars()
        )

    def by_slug(self, slug: str) -> Project | None:
        return self.find_one(slug=slug)

    def by_path(self, root: str | Path) -> Project | None:
        return self.find_one(root_path=str(Path(root).resolve()))

    def set_active(self, project: Project | None) -> None:
        """Exactly one project is active at a time.

        Uses ORM-level updates rather than a core UPDATE so the identity map
        stays consistent - a core statement would leave stale ``is_active``
        values on already-loaded instances.
        """
        self.session.execute(
            update(Project)
            .where(Project.is_active.is_(True))
            .values(is_active=False)
            .execution_options(synchronize_session="fetch")
        )
        if project is not None:
            project.is_active = True
        self.session.flush()

    # ----------------------------------------------------------------- write
    def create(
        self,
        name: str,
        root_path: str | Path,
        *,
        description: str = "",
        language: str = "",
        kind: str = "project",
        tags: Iterable[str] = (),
    ) -> Project:
        root = Path(root_path).expanduser().resolve()
        existing = self.by_path(root)
        if existing is not None:
            self.update(existing, name=name, last_opened_at=time.time())
            return existing

        slug = slugify(name)
        candidate, counter = slug, 1
        while self.by_slug(candidate) is not None:
            counter += 1
            candidate = f"{slug}-{counter}"

        if not language:
            language = self.guess_project_language(root)
        project = Project(
            name=name,
            slug=candidate,
            root_path=str(root),
            description=description,
            language=language,
            kind=kind,
            tags=list(tags),
            is_active=True,
        )
        self.add(project)
        self.set_active(project)
        return project

    @staticmethod
    def guess_project_language(root: Path) -> str:
        """Pick the dominant language from extension counts (max 500 files).

        Ties are broken by :data:`LANGUAGE_PRIORITY`, which favours languages
        the IDE can actually run and highlight over markup or plain text.
        """
        counts: dict[str, int] = {}
        for path in _iter_files(root):
            language = detect_language(path)
            counts[language] = counts.get(language, 0) + 1
        counts.pop("text", None)
        if not counts:
            return "mixed"

        def sort_key(item: tuple[str, int]) -> tuple[int, int]:
            language, count = item
            try:
                rank = LANGUAGE_PRIORITY.index(language)
            except ValueError:
                rank = len(LANGUAGE_PRIORITY)
            return (-count, rank)

        return sorted(counts.items(), key=sort_key)[0][0]

    def touch(self, project: Project) -> Project:
        project.updated_at = time.time()
        project.last_opened_at = time.time()
        self.session.flush()
        return project

    def delete(self, instance: Project) -> None:
        from ecc.data.models import GitRepository

        self.session.execute(
            GitRepository.__table__.delete().where(GitRepository.project_id == instance.id)
        )
        self.session.delete(instance)
        self.session.flush()


class FileRepository(BaseRepository[FileRecord]):
    model = FileRecord
    default_order = ("last_opened_at",)
    search_fields = ("name", "path", "rel_path")

    def by_path(self, path: str | Path, project_id: int | None = None) -> FileRecord | None:
        stmt = select(FileRecord).where(FileRecord.path == str(Path(path).resolve()))
        if project_id is not None:
            stmt = stmt.where(FileRecord.project_id == project_id)
        return self.session.execute(stmt.limit(1)).scalar_one_or_none()

    def recent(self, limit: int = 20, project_id: int | None = None) -> list[FileRecord]:
        stmt = select(FileRecord).order_by(FileRecord.last_opened_at.desc().nulls_last())
        if project_id is not None:
            stmt = stmt.where(FileRecord.project_id == project_id)
        return list(self.session.execute(stmt.limit(limit)).scalars())

    def recently_modified(self, limit: int = 20) -> list[FileRecord]:
        return list(
            self.session.execute(
                select(FileRecord).order_by(FileRecord.last_modified.desc()).limit(limit)
            ).scalars()
        )

    def open_files(self) -> list[FileRecord]:
        return self.find_all(is_open=True)

    def upsert_from_disk(
        self, path: str | Path, project_id: int | None = None, *, project_root: Path | None = None
    ) -> FileRecord:
        """Create or refresh a file row from the filesystem."""
        p = Path(path).expanduser().resolve()
        try:
            stat = p.stat()
            size, mtime = stat.st_size, stat.st_mtime
        except OSError:
            size, mtime = 0, 0.0
        rel = ""
        if project_root is not None:
            try:
                rel = str(p.relative_to(project_root))
            except ValueError:
                rel = p.name
        record = self.by_path(p, project_id)
        language = detect_language(p)
        values = {
            "name": p.name,
            "rel_path": rel,
            "extension": p.suffix.lower(),
            "language": language,
            "size_bytes": size,
            "line_count": count_lines(p) if size < 5 * 1024 * 1024 else 0,
            "checksum": checksum(p),
            "last_modified": mtime,
        }
        if record is None:
            record = FileRecord(
                path=str(p), project_id=project_id, last_opened_at=time.time(), **values
            )
            return self.add(record)
        self.update(record, **values)
        return record

    def sync_project(
        self, project: Project, *, max_files: int = 20_000
    ) -> dict[str, Any]:
        """Walk the project tree and reconcile the file table.

        Returns a summary: added / updated / removed / skipped counts.  Files
        outside the project root are ignored, and heavy/ignored directories are
        pruned while walking.
        """
        root = Path(project.root_path)
        seen: set[str] = set()
        added = updated = 0
        for path in _iter_files(root, max_files=max_files):
            resolved = str(path.resolve())
            seen.add(resolved)
            existing = self.by_path(path, project.id)
            if existing is None:
                self.upsert_from_disk(path, project.id, project_root=root)
                added += 1
            elif existing.last_modified != path.stat().st_mtime:
                self.upsert_from_disk(path, project.id, project_root=root)
                updated += 1
        stale = [
            f.id
            for f in self.find_all(project_id=project.id)
            if f.path not in seen and not f.is_open
        ]
        if stale:
            self.delete_where(id=stale)
        return {"added": added, "updated": updated, "removed": len(stale), "total": len(seen)}

    def tree(self, project_id: int, root: str = "") -> dict[str, Any]:
        """Build a nested dict tree for the project explorer widget."""
        records = self.find_all(project_id=project_id)
        root_node: dict[str, Any] = {"name": "", "path": "", "children": {}, "files": 0}
        for record in records:
            rel = record.rel_path or record.name
            parts = [p for p in rel.replace("\\", "/").split("/") if p]
            if root and parts and parts[0] == root:
                parts = parts[1:]
            node = root_node
            for part in parts[:-1]:
                child = node["children"].get(part)
                if child is None:
                    child = {"name": part, "path": "", "children": {}, "files": 0}
                    node["children"][part] = child
                node = child
                node["files"] += 0
            if parts:
                node["children"][parts[-1]] = {
                    "name": parts[-1],
                    "path": record.path,
                    "children": {},
                    "files": 0,
                    "id": record.id,
                    "language": record.language,
                    "is_dir": False,
                }
                node["files"] += 1
        return root_node

    def languages(self, project_id: int | None = None) -> dict[str, int]:
        stmt = select(FileRecord.language, func.count()).group_by(FileRecord.language)
        if project_id is not None:
            stmt = stmt.where(FileRecord.project_id == project_id)
        return {lang or "text": int(count) for lang, count in self.session.execute(stmt).all()}

    def mark_opened(self, record: FileRecord, *, is_open: bool = True) -> FileRecord:
        record.is_open = is_open
        if is_open:
            record.last_opened_at = time.time()
        self.session.flush()
        return record

    def search_text(self, query: str, limit: int = 50) -> list[tuple[FileRecord, int, str]]:
        """Grep-style search across indexed file *paths* (content search lives
        in the IDE module, which has the files open)."""
        escaped = query.replace("%", "").replace("_", "")
        if not escaped:
            return []
        rows = self.session.execute(
            select(FileRecord)
            .where(or_(FileRecord.name.ilike(f"%{escaped}%"), FileRecord.rel_path.ilike(f"%{escaped}%")))
            .limit(limit)
        ).scalars()
        return [(r, 0, r.rel_path or r.name) for r in rows]


def _iter_files(root: Path, *, max_files: int = 20_000):
    """Yield candidate source files under *root*, pruning noise directories."""
    root = Path(root)
    if not root.is_dir():
        return
    count = 0
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = list(current.iterdir())
        except (OSError, PermissionError):
            continue
        for entry in entries:
            if entry.is_dir():
                if entry.name in IGNORED_DIRS or entry.name.startswith("."):
                    continue
                stack.append(entry)
            elif entry.is_file():
                count += 1
                if count > max_files:
                    return
                yield entry


class SymbolRepository(BaseRepository[CodeSymbol]):
    model = CodeSymbol
    default_order = ("line",)
    search_fields = ("name", "qualified_name")

    def replace_for_file(self, file_id: int, symbols: Iterable[CodeSymbol]) -> list[CodeSymbol]:
        self.delete_where(file_id=file_id)
        items = list(symbols)
        return self.add_all(items) if items else []

    def for_file(self, file_id: int) -> list[CodeSymbol]:
        return list(
            self.session.execute(
                select(CodeSymbol)
                .where(CodeSymbol.file_id == file_id)
                .order_by(CodeSymbol.line)
            ).scalars()
        )

    def search(self, query: str, limit: int = 50) -> list[CodeSymbol]:
        escaped = query.replace("%", "").replace("_", "")
        return list(
            self.session.execute(
                select(CodeSymbol)
                .where(CodeSymbol.name.ilike(f"%{escaped}%"))
                .order_by(CodeSymbol.name)
                .limit(limit)
            ).scalars()
        )

    def outline(self, project_id: int | None = None) -> list[CodeSymbol]:
        stmt = (
            select(CodeSymbol, FileRecord.path)
            .join(FileRecord, CodeSymbol.file_id == FileRecord.id)
            .order_by(FileRecord.path, CodeSymbol.line)
        )
        if project_id is not None:
            stmt = stmt.where(FileRecord.project_id == project_id)
        return [
            {"symbol": sym, "path": path} for sym, path in self.session.execute(stmt).all()
        ]