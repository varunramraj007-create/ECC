"""IDE data classes: diagnostics, search hits, replace results, documents, sessions.

No Qt imports."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError

from .fileio import MAX_UNDO


class Severity(str, Enum):
    """Diagnostic severity - the same words the shell uses for log levels."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass
class Diagnostic:
    """One problem found in a buffer."""

    severity: Severity | str = Severity.ERROR
    line: int = 1
    column: int = 0
    message: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": Severity(self.severity).value if self.severity else Severity.ERROR.value,
            "line": int(self.line),
            "column": int(self.column),
            "message": self.message,
            "source": self.source,
        }


@dataclass
class SearchHit:
    """One match.  ``text`` is the trimmed line, ``preview`` a window on it."""

    path: str
    line: int
    column: int
    text: str
    preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "column": self.column,
            "text": self.text,
            "preview": self.preview,
        }


@dataclass
class ReplaceResult:
    """Outcome of replacing inside a single file."""

    path: str
    replacements: int = 0
    changed: bool = False
    saved: bool = False
    text: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "replacements": self.replacements,
            "changed": self.changed,
            "saved": self.saved,
            "error": self.error,
        }


@dataclass
class ReplaceSummary:
    """Outcome of a project-wide replace."""

    files: list[ReplaceResult] = field(default_factory=list)
    scanned: int = 0
    skipped: int = 0
    truncated: bool = False
    dry_run: bool = False

    @property
    def replacements(self) -> int:
        return sum(item.replacements for item in self.files)

    @property
    def changed_paths(self) -> list[str]:
        return [item.path for item in self.files if item.changed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": [item.to_dict() for item in self.files],
            "scanned": self.scanned,
            "skipped": self.skipped,
            "replacements": self.replacements,
            "truncated": self.truncated,
            "dry_run": self.dry_run,
        }


@dataclass
class ExternalChange:
    """A file changed on disk while its buffer was open."""

    path: str
    kind: str = "modified"  # modified | deleted | recreated
    detected_at: float = field(default_factory=time.time)
    disk_checksum: str = ""
    buffer_checksum: str = ""
    dirty: bool = False
    resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "detected_at": self.detected_at,
            "disk_checksum": self.disk_checksum,
            "buffer_checksum": self.buffer_checksum,
            "dirty": self.dirty,
            "resolved": self.resolved,
        }


@dataclass
class FilePreview:
    """A bounded look at a file that is too big to open."""

    path: str
    text: str = ""
    total_lines: int = 0
    shown_lines: int = 0
    size_bytes: int = 0
    binary: bool = False
    truncated: bool = False
    encoding: str = "utf-8"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_lines": self.total_lines,
            "shown_lines": self.shown_lines,
            "size_bytes": self.size_bytes,
            "binary": self.binary,
            "truncated": self.truncated,
            "encoding": self.encoding,
            "reason": self.reason,
        }


@dataclass
class FormatResult:
    """Result of :meth:`IDEService.format_code`.

    Iterating the result yields the documented 3-tuple
    ``(new_text, tool_name, changed)``; ``reason`` explains a refusal.
    """

    text: str
    tool: str = "none"
    changed: bool = False
    reason: str = ""

    def __iter__(self) -> Iterator[Any]:
        return iter((self.text, self.tool, self.changed))

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int) -> Any:
        return (self.text, self.tool, self.changed)[index]

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "changed": self.changed, "reason": self.reason}


@dataclass
class EditorDocument:
    """One open buffer.

    ``undo_available`` is backed by a bounded snapshot stack: the headless
    editor has no Qt undo group, so a simple text stack keeps Ctrl+Z working for
    the few operations that go through the service (replace, format, reload).
    """

    path: Path
    text: str = ""
    language: str = "text"
    encoding: str = "utf-8"
    dirty: bool = False
    read_only: bool = False
    exists: bool = True
    cursor_line: int = 1
    cursor_column: int = 1
    scroll_y: int = 0
    opened_at: float = field(default_factory=time.time)
    modified_at: float = field(default_factory=time.time)
    line_endings: str = "\n"
    conflicts: list[ExternalChange] = field(default_factory=list)
    _undo: list[str] = field(default_factory=list, repr=False)
    _redo: list[str] = field(default_factory=list, repr=False)

    # -- identity
    @property
    def key(self) -> str:
        return str(self.path)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def suffix(self) -> str:
        return self.path.suffix.lower()

    @property
    def line_count(self) -> int:
        return self.text.count("\n") + (1 if self.text and not self.text.endswith("\n") else 0)

    @property
    def size_bytes(self) -> int:
        return len(self.text.encode(self.encoding, errors="replace"))

    # -- undo
    @property
    def undo_available(self) -> bool:
        return bool(self._undo)

    @property
    def redo_available(self) -> bool:
        return bool(self._redo)

    def push_undo(self) -> None:
        """Snapshot the current text before a destructive change."""
        self._undo.append(self.text)
        if len(self._undo) > MAX_UNDO:
            del self._undo[:-MAX_UNDO]
        self._redo.clear()

    def undo(self) -> str | None:
        if not self._undo:
            return None
        self._redo.append(self.text)
        self.text = self._undo.pop()
        self.dirty = True
        self.touch()
        return self.text

    def redo(self) -> str | None:
        if not self._redo:
            return None
        self._undo.append(self.text)
        self.text = self._redo.pop()
        self.dirty = True
        self.touch()
        return self.text

    # -- state
    def touch(self) -> None:
        self.modified_at = time.time()

    def set_cursor(self, line: int, column: int) -> None:
        self.cursor_line = max(int(line), 1)
        self.cursor_column = max(int(column), 1)

    def add_conflict(self, change: ExternalChange) -> None:
        self.conflicts.append(change)

    @property
    def has_conflict(self) -> bool:
        return any(not item.resolved for item in self.conflicts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.key,
            "name": self.name,
            "language": self.language,
            "encoding": self.encoding,
            "dirty": self.dirty,
            "read_only": self.read_only,
            "exists": self.exists,
            "cursor_line": self.cursor_line,
            "cursor_column": self.cursor_column,
            "scroll_y": self.scroll_y,
            "line_count": self.line_count,
            "conflict": self.has_conflict,
        }


class EditorSession:
    """The set of open buffers, keyed by absolute path.

    Deliberately synchronous and single-threaded: the GUI owns it.  Background
    work must go through :class:`IDEService`, which takes the session lock.
    """

    def __init__(self) -> None:
        self._documents: dict[str, EditorDocument] = {}
        self._active: str = ""

    # -- collection protocol
    def __len__(self) -> int:
        return len(self._documents)

    def __contains__(self, path: object) -> bool:
        return isinstance(path, (str, Path)) and self._key(path) in self._documents

    def __iter__(self) -> Iterator[EditorDocument]:
        return iter(self._documents.values())

    def keys(self) -> list[str]:
        return list(self._documents)

    # -- access
    @staticmethod
    def _key(path: str | Path) -> str:
        return str(Path(path))

    def get(self, path: str | Path) -> EditorDocument | None:
        return self._documents.get(self._key(path))

    def require(self, path: str | Path) -> EditorDocument:
        document = self.get(path)
        if document is None:
            raise StorageError(f"No open document for {self._key(path)}", path=self._key(path))
        return document

    def open_document(self, document: EditorDocument) -> EditorDocument:
        existing = self._documents.get(document.key)
        if existing is not None:
            return existing
        self._documents[document.key] = document
        self._active = document.key
        return document

    def close_document(self, path: str | Path) -> EditorDocument | None:
        key = self._key(path)
        document = self._documents.pop(key, None)
        if self._active == key:
            self._active = next(iter(self._documents), "")
        return document

    def set_active(self, path: str | Path) -> None:
        key = self._key(path)
        if key in self._documents:
            self._active = key

    @property
    def active(self) -> EditorDocument | None:
        return self._documents.get(self._active)

    @property
    def active_path(self) -> str:
        return self._active

    @property
    def documents(self) -> list[EditorDocument]:
        return list(self._documents.values())

    def paths(self) -> list[str]:
        return list(self._documents)

    def close_all(self) -> list[EditorDocument]:
        items = list(self._documents.values())
        self._documents.clear()
        self._active = ""
        return items

    def to_state(self) -> list[dict[str, Any]]:
        return [
            {
                "path": doc.key,
                "language": doc.language,
                "cursor_line": doc.cursor_line,
                "cursor_column": doc.cursor_column,
                "scroll_y": doc.scroll_y,
                "dirty": doc.dirty,
            }
            for doc in self._documents.values()
        ]
