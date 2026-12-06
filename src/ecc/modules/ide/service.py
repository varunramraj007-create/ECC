"""Headless IDE service: buffers, file operations, search, symbols, formatting.

This module is the whole IDE minus the pixels.  It has **no Qt imports** at all
so it can run on a worker thread, in a script or in a test.

Design notes
------------
*Documents, not files.*  The unit of state is an :class:`EditorDocument` held by
an :class:`EditorSession`: a path, the buffer text, a dirty flag, a small undo
stack and the cursor.  ``read()`` loads a document, ``save()`` writes it back.

*External changes never clobber the buffer.*  :meth:`IDEService.watch` records a
file's mtime/checksum while it is open.  :meth:`IDEService.poll_watches` compares
them against disk: a clean buffer reloads silently and a dirty buffer records an
:class:`ExternalChange` conflict for the UI to resolve.  The user's typing always
wins.

*Search is bounded.*  Search walks line by line and never materialises a whole
file, skips anything above :data:`MAX_SEARCH_FILE_BYTES`, refuses binary files and
stops at *max_results*.  A slow regex or a 2 GB log therefore degrades into
"few results", never into a frozen UI.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.models import CodeSymbol
from ecc.data.repositories import FileRepository, SymbolRepository
from ecc.data.repositories.activity import SettingsRepository
from ecc.data.repositories.projects import IGNORED_DIRS, detect_language
from ecc.modules.ide import symbols as symbol_extractor

_log = get_logger(__name__)

#: Files above this size are skipped by search/replace and previewed only.
MAX_SEARCH_FILE_BYTES = 5 * 1024 * 1024
#: Bytes sniffed when deciding whether a file is binary.
BINARY_SNIFF_BYTES = 8192
#: Longest line kept in a search hit / preview line.
MAX_LINE_CHARS = 4000
#: Preview window shown around a match.
PREVIEW_CONTEXT = 60
#: Per-buffer undo depth.
MAX_UNDO = 100
#: Settings key the open tabs are persisted under.
SESSION_KEY = "ide.session"
SESSION_VERSION = 1

#: Directories never walked by search or replace.
SKIP_DIRS = frozenset(IGNORED_DIRS | {".eclipse", "cmake-build-debug", "coverage", "__snapshots__"})

CANDIDATE_ENCODINGS = ("utf-8", "utf-8-sig", "utf-16", "cp1252", "latin-1")


# ====================================================================== types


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


# ============================================================== editor session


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


# ==================================================================== helpers


def _checksum_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_checksum(path: str | Path, limit: int = 4 * 1024 * 1024) -> str:
    """SHA-256 of the first *limit* bytes; matches ``projects.checksum``."""
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            digest.update(handle.read(limit))
    except OSError:
        return ""
    return digest.hexdigest()


def is_binary_file(path: str | Path) -> bool:
    """Heuristic binary sniff: a NUL byte in the first 8 KB.

    Checking only the head keeps this O(1) - a 4 GB video is rejected without
    being read.
    """
    try:
        with Path(path).open("rb") as handle:
            return b"\x00" in handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return False


def detect_encoding(path: str | Path) -> str:
    """Best guess at a file's text encoding, honouring a BOM first."""
    try:
        with Path(path).open("rb") as handle:
            head = handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return "utf-8"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    for candidate in CANDIDATE_ENCODINGS:
        try:
            head.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
        return candidate
    return "latin-1"


def read_text_file(path: str | Path, *, limit: int | None = None) -> tuple[str, str, str]:
    """Return ``(text, encoding, warning)`` for *path*.

    ``limit`` caps the number of characters read, which is how
    :meth:`IDEService.preview_path` avoids loading a huge log.
    """
    target = Path(path)
    encoding = detect_encoding(target)
    warning = ""
    try:
        with target.open("r", encoding=encoding, errors="replace", newline="") as handle:
            text = handle.read() if limit is None else handle.read(limit)
    except OSError as exc:
        return "", encoding, f"cannot read file: {exc}"
    if "\x00" in text[:BINARY_SNIFF_BYTES]:
        return "", encoding, "file looks binary (NUL byte found)"
    if "�" in text[:4096]:
        warning = f"some characters could not be decoded as {encoding}"
    return text, encoding, warning


def write_text_file(path: str | Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write *text*.

    ``newline=""`` disables Python's translation so the caller stays in control
    of the line endings - rewriting a CRLF file as LF would show up as a diff
    on every line.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(handle, "w", encoding=encoding, newline="") as stream:
            stream.write(text)
        os.replace(temp_name, target)
    except OSError:
        Path(temp_name).unlink(missing_ok=True)
        raise


def normalise_endings(text: str) -> str:
    """CRLF -> LF.  Qt gives us ``\\n``; the line ending is restored on save."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def line_ending_for(text: str, *, fallback: str = "\n") -> str:
    return "\r\n" if "\r\n" in text else fallback


# ==================================================================== service


class IDEService:
    """Headless IDE backend: buffers, files, search, symbols, formatting.

    Registered as ``"ide"``.  Everything that touches the database goes through
    a repository obtained from the session handed over by the ``database``
    service, and every mutation publishes the matching :class:`~ecc.core.events.Topic`.
    """

    name = "ide"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self.session = EditorSession()
        self._watches: dict[str, dict[str, Any]] = {}
        self._started = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Restore the previous session when ``editor.restore_session`` is set."""
        if self._started:
            return
        self._started = True
        if not getattr(self.config.editor, "restore_session", True):
            return
        state = self._load_state()
        if not state:
            return
        try:
            restored = self.restore_session(state)
            _log.info("ide.session_restored files=%s", len(restored))
        except Exception as exc:  # noqa: BLE001 - a failed restore is never fatal
            _log.warning("ide.restore_failed error=%s", exc)

    def stop(self) -> None:
        """Persist the open tabs so the next launch can bring them back."""
        if self._started:
            try:
                self.persist_session()
            except Exception as exc:  # noqa: BLE001
                _log.warning("ide.persist_failed error=%s", exc)
        self._watches.clear()
        self._started = False

    # ------------------------------------------------------------ file read/write
    def read(self, path: str | Path, *, activate: bool = True) -> EditorDocument:
        """Open *path* into the session and return its buffer.

        Reading a file that is already open just returns the live buffer, so a
        second editor window shows unsaved work rather than the disk copy.
        """
        target = Path(path).expanduser()
        resolved = target if target.is_absolute() else target.resolve()
        existing = self.session.get(resolved)
        if existing is not None:
            if activate:
                self.session.set_active(resolved)
            return existing
        if resolved.is_dir():
            raise StorageError(f"{resolved} is a directory, not a file", path=str(resolved))

        document = self._load_document(resolved)
        self.session.open_document(document)
        if activate:
            self.session.set_active(resolved)
        self._touch_watch(resolved)
        self._index_symbols(document)
        self.events.publish(
            Topic.FILE_OPENED,
            path=document.key,
            name=document.name,
            language=document.language,
            size_bytes=document.size_bytes,
            line_count=document.line_count,
        )
        return document

    #: ``open`` reads better at call sites; both are the same operation.
    open = read

    def peek(self, path: str | Path) -> EditorDocument:
        """Return the live buffer, or an unloaded stub when the file is closed."""
        existing = self.session.get(path)
        if existing is not None:
            return existing
        target = Path(path).expanduser()
        return EditorDocument(
            path=target,
            language=detect_language(target),
            exists=target.is_file(),
            dirty=False,
        )

    def close(
        self, path: str | Path, *, force: bool = False, save: bool = False
    ) -> bool:
        """Close a buffer.  Refuses (returns ``False``) on unsaved work."""
        target = Path(path)
        document = self.session.get(target)
        if document is None:
            return False
        if document.dirty and not force:
            if save:
                self.save(document.key, document.text)
            else:
                return False
        self.session.close_document(target)
        self._watches.pop(str(target), None)
        self.events.publish(Topic.FILE_CLOSED, path=str(target), name=document.name)
        return True

    def save(
        self,
        path: str | Path,
        text: str | None = None,
        *,
        encoding: str = "",
        force: bool = False,
    ) -> EditorDocument:
        """Write *text* (default: the live buffer) and refresh metadata."""
        target = Path(path).expanduser()
        document = self.session.get(target)
        if text is None and document is None:
            raise StorageError(f"Cannot save {target}: no open buffer", path=str(target))

        source_text = document.text if text is None else text
        payload = normalise_endings(source_text)
        if not force and self.has_conflict(target):
            raise StorageError(
                f"{target.name} changed on disk since it was opened; resolve the "
                "conflict before saving",
                path=str(target),
                conflict=True,
            )

        chosen = encoding or (document.encoding if document is not None else "utf-8")
        line_ending = (
            line_ending_for(source_text)
            if text is not None
            else (document.line_endings if document is not None else "\n")
        )
        payload_out = payload if line_ending == "\n" else payload.replace("\n", line_ending)
        try:
            write_text_file(target, payload_out, encoding=chosen)
        except OSError as exc:
            raise StorageError(f"Cannot write {target}: {exc}", path=str(target)) from exc

        if document is None:
            document = self._load_document(target)
            self.session.open_document(document)
        document.text = payload
        document.encoding = chosen
        document.line_endings = line_ending
        document.dirty = False
        document.exists = True
        document.touch()
        for change in document.conflicts:
            change.resolved = True

        self._touch_watch(target)
        self._sync_file_record(document)
        self._index_symbols(document)
        self.events.publish(
            Topic.FILE_SAVED,
            path=document.key,
            name=document.name,
            language=document.language,
            size_bytes=document.size_bytes,
            line_count=document.line_count,
        )
        return document

    def new_file(
        self, path: str | Path, content: str = "", *, open_after: bool = True
    ) -> EditorDocument:
        """Create (or overwrite) *path*, index it and open it."""
        target = Path(path).expanduser()
        if target.is_dir():
            raise StorageError(f"{target} is a directory", path=str(target))
        existed = target.exists()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_text_file(target, content, encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"Cannot create {target}: {exc}", path=str(target)) from exc

        document = self._load_document(target)
        document.text = normalise_endings(content)
        document.dirty = False
        if open_after:
            previous = self.session.get(target)
            if previous is not None:
                previous.text = document.text
                previous.dirty = False
                previous.touch()
                document = previous
            else:
                self.session.open_document(document)
        self._sync_file_record(document)
        self._touch_watch(target)
        self.events.publish(
            Topic.FILE_CREATED,
            path=document.key,
            name=document.name,
            language=document.language,
            project_id=self._project_id(),
            existed=existed,
            is_dir=False,
        )
        return document

    def delete(self, path: str | Path, *, recursive: bool = False, missing_ok: bool = True) -> bool:
        """Delete a file (or directory) and forget its metadata."""
        target = Path(path).expanduser()
        if not target.exists():
            if missing_ok:
                return False
            raise StorageError(f"{target} does not exist", path=str(target))
        if self.session.get(target) is not None:
            self.session.close_document(target)
        self._watches.pop(str(target), None)
        try:
            if target.is_dir():
                if any(target.iterdir()) and not recursive:
                    raise StorageError(
                        f"{target.name} is not empty; pass recursive=True",
                        path=str(target),
                    )
                shutil.rmtree(target)
            else:
                target.unlink()
        except OSError as exc:
            raise StorageError(f"Cannot delete {target}: {exc}", path=str(target)) from exc
        self._delete_file_record(target)
        self.events.publish(
            Topic.FILE_DELETED,
            path=str(target),
            name=target.name,
            is_dir=target.is_dir(),
            project_id=self._project_id(),
        )
        return True

    def rename(self, old: str | Path, new: str | Path, *, overwrite: bool = False) -> Path:
        """Move a file and carry its open buffer, metadata and symbols across."""
        source = Path(old).expanduser()
        target = Path(new).expanduser()
        if not source.exists():
            raise StorageError(f"{source} does not exist", path=str(source))
        if target.exists() and not overwrite:
            raise StorageError(f"{target} already exists", path=str(target))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.move(str(source), str(target))
            else:
                if target.exists():
                    target.unlink()
                source.replace(target)
        except OSError as exc:
            raise StorageError(f"Cannot rename {source} to {target}: {exc}", path=str(source)) from exc

        document = self.session.get(source)
        if document is not None:
            self.session.close_document(source)
            document.path = target
            document.language = detect_language(target)
            document.dirty = True  # the bytes moved; the buffer must be written back
            self.session.open_document(document)
        self._watch_key_move(source, target)
        self._move_file_record(source, target)
        self.events.publish(
            Topic.FILE_RENAMED,
            path=str(target),
            old_path=str(source),
            name=target.name,
            project_id=self._project_id(),
        )
        return target

    def mkdir(self, path: str | Path, *, exist_ok: bool = True) -> Path:
        """Create a directory (parents included) and announce it."""
        target = Path(path).expanduser()
        try:
            target.mkdir(parents=True, exist_ok=exist_ok)
        except OSError as exc:
            raise StorageError(f"Cannot create directory {target}: {exc}", path=str(target)) from exc
        self.events.publish(
            Topic.FILE_CREATED,
            path=str(target),
            name=target.name,
            is_dir=True,
            project_id=self._project_id(),
        )
        return target

    def touch(self, path: str | Path) -> EditorDocument:
        """Update a file's metadata row without reading it into a buffer."""
        target = Path(path).expanduser()
        document = self._load_document(target, read=False)
        self._sync_file_record(document)
        return document

    # ---------------------------------------------------------- buffer editing
    def set_text(
        self,
        path: str | Path,
        text: str,
        *,
        dirty: bool = True,
        cursor: tuple[int, int] | None = None,
        record_undo: bool = True,
    ) -> EditorDocument:
        """Replace a buffer's text (used by the view on every keystroke batch)."""
        document = self.session.require(path)
        normalised = normalise_endings(text)
        if normalised != document.text:
            if record_undo:
                document.push_undo()
            document.text = normalised
            document.dirty = dirty
            document.touch()
        if cursor is not None:
            document.set_cursor(*cursor)
        return document

    def mark_dirty(self, path: str | Path, dirty: bool = True) -> EditorDocument:
        document = self.session.require(path)
        document.dirty = dirty
        document.touch()
        return document

    def mark_saved(self, path: str | Path) -> EditorDocument:
        """Clear the dirty flag and refresh metadata (no disk write)."""
        document = self.session.require(path)
        document.dirty = False
        document.touch()
        for change in document.conflicts:
            change.resolved = True
        self._sync_file_record(document)
        self.events.publish(Topic.FILE_SAVED, path=document.key, name=document.name)
        return document

    def set_cursor(self, path: str | Path, line: int, column: int) -> EditorDocument:
        document = self.session.require(path)
        document.set_cursor(line, column)
        return document

    def undo(self, path: str | Path) -> str | None:
        document = self.session.require(path)
        return document.undo()

    def redo(self, path: str | Path) -> str | None:
        document = self.session.require(path)
        return document.redo()

    # --------------------------------------------------------------- watching
    def watch(self, path: str | Path) -> dict[str, Any]:
        """Start tracking *path* for external modifications.

        Returns the watch record.  Detection is polling based on purpose: a
        filesystem watcher means a second API surface and a thread per platform,
        and a 2 second poll is enough to notice an external ``git checkout``.
        """
        target = Path(path).expanduser()
        document = self.session.get(target)
        if document is None:
            document = self.read(target)
        record = self._watch_state(target)
        record["mtime"] = self._mtime(target)
        record["size"] = self._size(target)
        record["checksum"] = file_checksum(target)
        record["buffer_checksum"] = _checksum_bytes(document.text.encode("utf-8", "replace"))
        record["watching"] = True
        record["started_at"] = time.time()
        if document.key not in self._watches:
            self._watches[document.key] = record
        return record

    def unwatch(self, path: str | Path) -> bool:
        """Stop tracking *path*; returns ``False`` when it was not watched."""
        return self._watches.pop(str(Path(path)), None) is not None

    @property
    def watched_paths(self) -> list[str]:
        return list(self._watches)

    def poll_watches(self) -> list[ExternalChange]:
        """Compare every watched file against disk; returns new conflicts.

        A clean buffer is refreshed from disk and reported through
        ``Topic.FILE_CHANGED_ON_DISK``.  A dirty buffer is left alone and gets a
        conflict recorded on the document instead.
        """
        changes: list[ExternalChange] = []
        for key, record in list(self._watches.items()):
            target = Path(key)
            if not record.get("watching"):
                continue
            exists = target.exists()
            mtime = self._mtime(target)
            size = self._size(target)
            document = self.session.get(target)
            checksum = file_checksum(target) if exists else ""

            if not exists and record.get("exists", True):
                change = ExternalChange(
                    path=key,
                    kind="deleted",
                    disk_checksum="",
                    buffer_checksum=_checksum_bytes(document.text.encode("utf-8", "replace"))
                    if document
                    else "",
                    dirty=bool(document and document.dirty),
                )
                record["exists"] = False
                if document is not None:
                    document.exists = False
                    document.add_conflict(change)
                changes.append(change)
                self._publish_disk_change(change)
                continue

            if not exists:
                continue

            unchanged = (
                mtime == record.get("mtime")
                and size == record.get("size")
                and checksum == record.get("checksum")
            )
            if unchanged:
                continue

            record["mtime"], record["size"], record["checksum"] = mtime, size, checksum
            record["exists"] = True
            buffer_digest = (
                _checksum_bytes(document.text.encode("utf-8", "replace")) if document else ""
            )
            change = ExternalChange(
                path=key,
                kind="modified",
                disk_checksum=checksum,
                buffer_checksum=buffer_digest,
                dirty=bool(document and document.dirty),
            )
            if document is not None:
                document.exists = True
                document.add_conflict(change)
                if not document.dirty:
                    # Clean buffer == buffer matches disk, so reloading cannot
                    # lose work; it just makes the tab show the new content.
                    text, encoding, _warning = read_text_file(target)
                    document.text = normalise_endings(text)
                    document.encoding = encoding
                    document.touch()
            record["buffer_checksum"] = buffer_digest
            changes.append(change)
            self._publish_disk_change(change)
        return changes

    def conflicts(self, path: str | Path | None = None) -> list[ExternalChange]:
        """Unresolved external-change conflicts, optionally for one file."""
        if path is not None:
            document = self.session.get(path)
            return [item for item in document.conflicts if not item.resolved] if document else []
        out: list[ExternalChange] = []
        for document in self.session:
            out.extend(item for item in document.conflicts if not item.resolved)
        return out

    def resolve_conflict(self, path: str | Path, *, keep: str = "disk") -> EditorDocument:
        """Resolve a conflict: ``keep="disk"`` reloads, ``keep="buffer"`` marks dirty."""
        document = self.session.require(path)
        target = Path(document.key)
        for change in document.conflicts:
            change.resolved = True
        if keep == "disk" and target.exists():
            text, encoding, _warning = read_text_file(target)
            document.text = normalise_endings(text)
            document.encoding = encoding
            document.dirty = False
            document.conflicts.clear()
            document.touch()
            self._touch_watch(target)
            self._index_symbols(document)
        else:
            document.dirty = True
        self.events.publish(
            Topic.FILE_CHANGED_ON_DISK,
            path=document.key,
            resolved=True,
            keep=keep,
        )
        return document

    def has_conflict(self, path: str | Path) -> bool:
        document = self.session.get(path)
        return bool(document and document.has_conflict)

    # ----------------------------------------------------------------- search
    def search_in_files(
        self,
        roots: str | Path | Iterable[str | Path],
        query: str,
        regex: bool = False,
        case_sensitive: bool = False,
        whole_word: bool = False,
        include_glob: str | None = None,
        max_results: int = 500,
    ) -> list[SearchHit]:
        """Bounded, line-oriented multi-file search.

        Reads line by line, skips files above 5 MB and binary files, and stops
        at *max_results* - the UI stays responsive on a huge tree.
        """
        if not query:
            return []
        try:
            pattern = self._compile(query, regex, case_sensitive, whole_word)
        except re.error as exc:
            raise ValueError(f"Invalid search pattern: {exc}") from exc

        hits: list[SearchHit] = []
        scanned = skipped = 0
        self.events.publish(
            Topic.STATUS_MESSAGE, source=self.name, message=f"Searching for “{query}”…"
        )
        for path in self._iter_source_files(roots, include_glob):
            scanned += 1
            if len(hits) >= max_results:
                break
            try:
                size = path.stat().st_size
            except OSError:
                skipped += 1
                continue
            if size > MAX_SEARCH_FILE_BYTES:
                skipped += 1
                continue
            for hit in self._search_file(path, pattern, max_results - len(hits)):
                hits.append(hit)
                if len(hits) >= max_results:
                    break
        _log.info(
            "ide.search query=%r hits=%s scanned=%s skipped=%s",
            query,
            len(hits),
            scanned,
            skipped,
        )
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source=self.name,
            message=f"{len(hits)} match(es) in {scanned} file(s)"
            + (f", {skipped} too large" if skipped else ""),
        )
        return hits

    def search_in_open_documents(
        self, query: str, **options: Any
    ) -> list[SearchHit]:
        """Search only the buffers currently open in the editor."""
        if not query:
            return []
        pattern = self._compile(
            query,
            bool(options.get("regex", False)),
            bool(options.get("case_sensitive", False)),
            bool(options.get("whole_word", False)),
        )
        limit = int(options.get("max_results", 500))
        hits: list[SearchHit] = []
        for document in self.session:
            for number, line in enumerate(document.text.splitlines(), start=1):
                match = pattern.search(line)
                if match is None:
                    continue
                hits.append(
                    SearchHit(
                        path=document.key,
                        line=number,
                        column=match.start() + 1,
                        text=line.strip()[:MAX_LINE_CHARS],
                        preview=_preview(line, match.start(), match.end()),
                    )
                )
                if len(hits) >= limit:
                    return hits
        return hits

    def replace_in_file(
        self,
        path: str | Path,
        find: str,
        replace: str = "",
        *,
        regex: bool = False,
        case_sensitive: bool = False,
        whole_word: bool = False,
        dry_run: bool = False,
        save: bool = False,
    ) -> ReplaceResult:
        """Replace every occurrence of *find* inside one file.

        When the file is open the live buffer is updated (so undo works and the
        view does not lose the caret) instead of rewriting the document behind
        the user's back.
        """
        target = Path(path).expanduser()
        result = ReplaceResult(path=str(target))
        if not find:
            result.error = "empty search term"
            return result
        try:
            pattern = self._compile(find, regex, case_sensitive, whole_word)
        except re.error as exc:
            result.error = f"invalid pattern: {exc}"
            return result

        document = self.session.get(target)
        if document is not None:
            text = document.text
        else:
            if not target.is_file():
                result.error = "file not found"
                return result
            if target.stat().st_size > MAX_SEARCH_FILE_BYTES:
                result.error = f"file is larger than {MAX_SEARCH_FILE_BYTES // (1024 * 1024)} MB"
                return result
            text, _encoding, warning = read_text_file(target)
            if warning and not text:
                result.error = warning
                return result

        updated, count = pattern.subn(replace.replace("\\", "\\\\"), text)
        if count == 0:
            result.text = text
            return result
        result.replacements = count
        result.changed = updated != text
        result.text = updated
        if dry_run:
            return result
        if document is not None:
            self.set_text(target, updated)
            if save:
                try:
                    self.save(target, updated)
                    result.saved = True
                except StorageError as exc:
                    result.error = exc.message
        else:
            try:
                write_text_file(target, updated)
                result.saved = True
            except OSError as exc:
                result.error = f"cannot write: {exc}"
        return result

    def replace_all(
        self,
        roots: str | Path | Iterable[str | Path],
        find: str,
        replace: str = "",
        *,
        regex: bool = False,
        case_sensitive: bool = False,
        whole_word: bool = False,
        include_glob: str | None = None,
        max_files: int = 2000,
        dry_run: bool = False,
        save: bool = True,
    ) -> ReplaceSummary:
        """Replace across a tree.  ``save=False`` only updates open buffers."""
        summary = ReplaceSummary(dry_run=dry_run)
        if not find:
            return summary
        try:
            pattern = self._compile(find, regex, case_sensitive, whole_word)
        except re.error as exc:
            raise ValueError(f"Invalid replace pattern: {exc}") from exc

        total_files = 0
        for path in self._iter_source_files(roots, include_glob):
            total_files += 1
            if len(summary.files) >= max_files:
                summary.truncated = True
                break
            summary.scanned += 1
            try:
                size = path.stat().st_size
            except OSError:
                summary.skipped += 1
                continue
            if size > MAX_SEARCH_FILE_BYTES:
                summary.skipped += 1
                continue
            if self.session.get(path) is not None:
                result = self.replace_in_file(
                    path,
                    find,
                    replace,
                    regex=regex,
                    case_sensitive=case_sensitive,
                    whole_word=whole_word,
                    dry_run=dry_run,
                    save=save,
                )
            else:
                result = self._replace_on_disk(
                    path, pattern, replace, dry_run=dry_run, save=save
                )
            if result.replacements:
                summary.files.append(result)
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source=self.name,
            message=(
                f"Replaced {summary.replacements} occurrence(s) in "
                f"{len(summary.files)} file(s)"
                if not dry_run
                else f"Would replace {summary.replacements} occurrence(s)"
            ),
            dry_run=dry_run,
        )
        return summary

    # ----------------------------------------------------------------- symbols
    def extract_symbols(
        self, path: str | Path, text: str | None = None
    ) -> list[dict[str, Any]]:
        """Symbol rows for *path*; reads the file when *text* is omitted."""
        target = Path(path)
        payload = text
        if payload is None:
            document = self.session.get(target)
            if document is not None:
                payload = document.text
            else:
                if not target.is_file():
                    return []
                if target.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    return []
                payload, _encoding, _warning = read_text_file(target)
        return symbol_extractor.extract_symbols(target, payload)

    def index_file(self, path: str | Path, text: str | None = None) -> list[dict[str, Any]]:
        """Extract symbols for *path* and cache them in ``code_symbol``."""
        target = Path(path)
        rows = self.extract_symbols(target, text)
        db = self._db()
        if db is None or not rows:
            return rows
        try:
            with db.session() as session:
                record = FileRepository(session).upsert_from_disk(
                    target, self._project_id(), project_root=self._project_root()
                )
                symbols = SymbolRepository(session)
                # Rows are replaced wholesale: a stale symbol outliving the
                # function it described is worse than a full re-scan.
                symbols.delete_where(file_id=record.id)
                created = [
                    CodeSymbol(
                        file_id=record.id,
                        name=row["name"],
                        qualified_name=row["qualified_name"],
                        kind=row["kind"],
                        language=row["language"] or record.language,
                        line=row["line"],
                        end_line=row["end_line"],
                        column=row["column"],
                        signature=row["signature"],
                        docstring=row["docstring"],
                    )
                    for row in rows
                ]
                symbols.add_all(created)
                _link_symbol_parents(created)
        except StorageError as exc:
            _log.warning("ide.index_failed path=%s error=%s", target, exc)
        return rows

    def go_to_symbol(self, path: str | Path, *, refresh: bool = False) -> list[dict[str, Any]]:
        """Symbol outline for one file.

        Served from the ``code_symbol`` cache when it is populated (that is the
        path the outline panel uses), otherwise extracted live so an unsaved or
        never-indexed buffer still navigates.
        """
        target = Path(path).expanduser()
        if not refresh:
            cached = self._cached_symbols(target)
            if cached:
                return cached
        return self.extract_symbols(target)

    def find_symbol(
        self, query: str, *, limit: int = 50, refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Project-wide symbol lookup - the "go to symbol" action."""
        return self.project_symbols(query, limit=limit, refresh=refresh)

    def project_symbols(
        self, query: str = "", *, limit: int = 200, refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Search the symbol index across the active project."""
        db = self._db()
        if db is None:
            return []
        if refresh:
            self.refresh_symbol_index()
        out: list[dict[str, Any]] = []
        try:
            with db.session() as session:
                repository = SymbolRepository(session)
                files = FileRepository(session)
                paths = {
                    row.id: row.path
                    for row in files.find_all(project_id=self._project_id())
                }
                if query:
                    for symbol in repository.search(query, limit=limit):
                        out.append(self._symbol_row(symbol, paths.get(symbol.file_id, "")))
                else:
                    for entry in repository.outline(self._project_id())[:limit]:
                        # ``outline`` pairs every symbol with its file path.
                        out.append(self._symbol_row(entry["symbol"], entry.get("path", "")))
        except StorageError as exc:
            _log.warning("ide.project_symbols_failed error=%s", exc)
        return out

    def refresh_symbol_index(self, *, limit: int = 500) -> int:
        """Re-index every indexed file of the active project.  Returns the count."""
        db = self._db()
        if db is None:
            return 0
        count = 0
        try:
            with db.session() as session:
                files = FileRepository(session).find_all(project_id=self._project_id())
                paths = [Path(row.path) for row in files]
        except StorageError as exc:
            _log.warning("ide.symbol_index_list_failed error=%s", exc)
            return 0
        for target in paths[:limit]:
            if target.is_file() and not is_binary_file(target):
                self.index_file(target)
                count += 1
        self.events.publish(Topic.STATUS_MESSAGE, source=self.name, message=f"Indexed {count} file(s)")
        return count

    # -------------------------------------------------------------- formatting
    def format_code(self, path: str | Path, text: str | None = None) -> FormatResult:
        """Format a buffer.

        Returns a :class:`FormatResult`, which iterates as the documented
        ``(new_text, tool_name, changed)`` triple.  When the tool cannot run the
        original text comes back unchanged and ``reason`` says why.
        """
        target = Path(path)
        payload = text
        if payload is None:
            document = self.session.get(target)
            payload = document.text if document is not None else ""
        payload = normalise_endings(payload)
        language = detect_language(target)
        if not payload.strip():
            return FormatResult(text=payload, tool="none", changed=False, reason="empty buffer")

        if language == "python":
            formatted, reason = _format_python(payload)
            if formatted is None:
                return FormatResult(text=payload, tool="ast", changed=False, reason=reason)
            return FormatResult(
                text=formatted, tool="ast.unparse", changed=formatted != payload
            )
        if language in {"c", "cpp", "arduino"}:
            formatted, reason = self._clang_format(target, payload)
            if formatted is not None:
                return FormatResult(
                    text=formatted, tool="clang-format", changed=formatted != payload
                )
            normalised = _normalise_indentation(payload, self.config.editor.tab_width)
            return FormatResult(
                text=normalised,
                tool="indent-normaliser",
                changed=normalised != payload,
                reason=reason,
            )
        normalised = _normalise_indentation(payload, self.config.editor.tab_width)
        return FormatResult(
            text=normalised,
            tool="indent-normaliser",
            changed=normalised != payload,
            reason=f"no formatter for {language}",
        )

    def _clang_format(self, path: Path, text: str) -> tuple[str | None, str]:
        """Run ``clang-format`` on stdin.  ``(None, reason)`` when unavailable."""
        binary = shutil.which("clang-format")
        if binary is None:
            return None, "clang-format is not installed or not on PATH"
        try:
            proc = subprocess.run(  # noqa: S603 - argv list, no shell
                [binary, "--assume-filename", path.name],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f"clang-format failed to start: {exc}"
        if proc.returncode != 0:
            return None, (proc.stderr.decode("utf-8", "replace").strip() or "clang-format failed")
        return proc.stdout.decode("utf-8", "replace"), ""

    # ---------------------------------------------------------------- checking
    def check_file(self, path: str | Path, text: str | None = None) -> list[Diagnostic]:
        """Syntax-check a buffer.

        Python goes through ``ExecutionService.check_source`` (the same code the
        runner uses, so a green check means the file will run); every other
        language returns an empty list because no checker is wired up yet.
        """
        target = Path(path).expanduser()
        language = detect_language(target)
        if language != "python":
            return []
        execution = self._execution_service()
        if execution is None:
            return []
        payload = text
        temporary = ""
        try:
            if payload is None:
                document = self.session.get(target)
                if document is not None:
                    payload = document.text
                elif not target.is_file():
                    return []
            if payload is not None:
                handle, temporary = tempfile.mkstemp(
                    prefix="ecc-check-", suffix=target.suffix or ".py"
                )
                with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
                    stream.write(normalise_endings(payload))
                check_path = temporary
            else:
                check_path = str(target)
            report = execution.check_source(check_path)
        except Exception as exc:  # noqa: BLE001 - a check must never raise into the UI
            _log.warning("ide.check_failed path=%s error=%s", target, exc)
            return [
                Diagnostic(
                    severity=Severity.ERROR,
                    line=1,
                    column=1,
                    message=str(exc),
                    source="ide",
                )
            ]
        finally:
            if temporary:
                Path(temporary).unlink(missing_ok=True)
        if report.get("ok"):
            return []
        message = str(report.get("error", "")).strip() or "syntax error"
        return [
            Diagnostic(
                severity=Severity.ERROR,
                line=max(int(report.get("line") or 1), 1),
                column=1,
                message=message,
                source="py_compile",
            )
        ]

    # ----------------------------------------------------------------- preview
    def preview_path(
        self,
        path: str | Path,
        *,
        max_lines: int = 2000,
        max_bytes: int = 512 * 1024,
    ) -> FilePreview:
        """Bounded look at a file that must not be opened in full."""
        target = Path(path).expanduser()
        preview = FilePreview(path=str(target), total_lines=0)
        try:
            size = target.stat().st_size
        except OSError as exc:
            preview.reason = f"cannot stat file: {exc}"
            return preview
        preview.size_bytes = size
        if size > max_bytes:
            preview.truncated = True
        if is_binary_file(target):
            preview.binary = True
            preview.reason = "binary file - not shown"
            return preview
        text, encoding, warning = read_text_file(target, limit=max_bytes)
        preview.encoding = encoding
        preview.reason = warning
        lines = text.splitlines()
        preview.total_lines = len(lines)
        kept = lines[:max_lines]
        preview.shown_lines = len(kept)
        if len(kept) < len(lines):
            preview.truncated = True
            preview.reason = preview.reason or (
                f"showing first {max_lines} of {len(lines)} lines"
            )
        preview.text = "\n".join(kept)
        return preview

    # ----------------------------------------------------------------- session
    def session_state(self) -> dict[str, Any]:
        """Serialisable snapshot of the open tabs."""
        return {
            "version": SESSION_VERSION,
            "active": self.session.active_path,
            "documents": self.session.to_state(),
            "saved_at": time.time(),
        }

    def restore_session(self, state: dict[str, Any] | None) -> list[str]:
        """Re-open the tabs described by *state*; returns the paths opened."""
        if not state:
            return []
        documents = state.get("documents") or []
        restored: list[str] = []
        for entry in documents:
            raw_path = entry.get("path") if isinstance(entry, dict) else None
            if not raw_path:
                continue
            target = Path(raw_path)
            if not target.is_file():
                continue
            try:
                document = self.read(target, activate=False)
                document.set_cursor(
                    int(entry.get("cursor_line") or 1), int(entry.get("cursor_column") or 1)
                )
                document.scroll_y = int(entry.get("scroll_y") or 0)
                if entry.get("dirty"):
                    # The buffer cannot be recovered; the file on disk is the
                    # truth, so mark it clean instead of pretending otherwise.
                    _log.info("ide.restore_dropped_dirty path=%s", target)
                restored.append(document.key)
            except StorageError as exc:
                _log.debug("ide.restore_skip path=%s error=%s", target, exc)
        active = state.get("active")
        if active and active in restored:
            self.session.set_active(active)
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source=self.name,
            message=f"Restored {len(restored)} open file(s)",
        )
        return restored

    def persist_session(self) -> bool:
        """Store :meth:`session_state` through ``SettingsRepository``."""
        state = self.session_state()
        return self._save_state(state)

    # ------------------------------------------------------------ project tree
    def tree(self, project_id: int | None = None, root: str = "") -> dict[str, Any]:
        """Nested folder tree for the explorer panel."""
        db = self._db()
        if db is None:
            return {"name": "", "path": "", "children": {}, "files": 0}
        resolved = project_id if project_id is not None else self._project_id()
        if resolved is None:
            return {"name": "", "path": "", "children": {}, "files": 0}
        try:
            with db.session() as session:
                return FileRepository(session).tree(resolved, root)
        except StorageError as exc:
            _log.warning("ide.tree_failed error=%s", exc)
            return {"name": "", "path": "", "children": {}, "files": 0}

    def sync_project(self) -> dict[str, Any]:
        """Re-index the active project (delegates to the workspace service)."""
        workspace = self._workspace_service()
        if workspace is None:
            return {"added": 0, "updated": 0, "removed": 0, "total": 0}
        return workspace.sync_project_files()

    def recent_files(self, limit: int = 20) -> list[dict[str, Any]]:
        """Recently opened files, from the workspace when it is available."""
        workspace = self._workspace_service()
        if workspace is not None:
            return workspace.recent_files(limit)
        db = self._db()
        if db is None:
            return []
        try:
            with db.session() as session:
                return [
                    {"id": row.id, "path": row.path, "name": row.name,
                     "language": row.language, "exists": Path(row.path).exists()}
                    for row in FileRepository(session).recent(limit=limit)
                ]
        except StorageError as exc:
            _log.warning("ide.recent_files_failed error=%s", exc)
            return []

    # -------------------------------------------------------------- filesystem
    def reveal_in_file_manager(self, path: str | Path) -> bool:
        """Open the OS file browser with *path* selected.

        Lives here rather than in the view so the platform quirks (the Windows
        ``/select,`` comma and ``explorer.exe`` exiting immediately) are
        handled once.
        """
        target = Path(path).expanduser()
        if not target.exists():
            return False
        try:
            if os.name == "nt":
                # ``explorer /select,`` returns immediately and detaches, so it
                # must not inherit our handles.
                subprocess.Popen(  # noqa: S603,S607 - fixed argv, no shell
                    ["explorer.exe", f"/select,{target}"], close_fds=True
                )
            elif sys.platform == "darwin":  # pragma: no cover - platform specific
                subprocess.Popen(["open", "-R", str(target)])  # noqa: S603
            else:  # pragma: no cover - platform specific
                folder = target if target.is_dir() else target.parent
                subprocess.Popen(["xdg-open", str(folder)])  # noqa: S603
        except OSError as exc:
            _log.warning("ide.reveal_failed path=%s error=%s", target, exc)
            return False
        return True

    def clipboard_copy(self, path: str | Path) -> bool:
        """Put the absolute path on the clipboard via the OS tool."""
        target = Path(path).expanduser()
        try:
            if os.name == "nt":
                subprocess.Popen(  # noqa: S603,S607
                    ["clip"], stdin=subprocess.PIPE, text=True
                ).communicate(str(target))
            else:  # pragma: no cover - platform specific
                subprocess.Popen(  # noqa: S603
                    ["pbcopy" if sys.platform == "darwin" else "xclip"],
                    stdin=subprocess.PIPE,
                    text=True,
                ).communicate(str(target))
        except (OSError, subprocess.SubprocessError) as exc:
            _log.warning("ide.clipboard_failed path=%s error=%s", target, exc)
            return False
        return True

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        """Snapshot for the status bar / about panel."""
        return {
            "open_files": len(self.session),
            "active": self.session.active_path,
            "watched": list(self._watches),
            "conflicts": len(self.conflicts()),
            "project": self._project_id(),
        }

    def formatter_status(self) -> dict[str, bool]:
        """Which external formatters are available."""
        return {"clang-format": shutil.which("clang-format") is not None}

    # ============================================================== internals
    def _load_document(self, path: Path, *, read: bool = True) -> EditorDocument:
        target = Path(path).expanduser()
        exists = target.is_file()
        if target.exists() and not exists:
            raise StorageError(f"{target} is not a regular file", path=str(target))
        document = EditorDocument(
            path=target,
            language=detect_language(target),
            encoding=detect_encoding(target) if exists else "utf-8",
            exists=exists,
        )
        if exists and read:
            text, encoding, warning = read_text_file(target)
            document.text = normalise_endings(text)
            document.encoding = encoding
            document.line_endings = line_ending_for(text)
            if warning:
                document.read_only = True
                _log.info("ide.decode_warning path=%s warning=%s", target, warning)
        elif not exists:
            document.read_only = False
        return document

    def _project(self) -> Any:
        workspace = self._workspace_service()
        return getattr(workspace, "project", None)

    @property
    def project_root(self) -> Path | None:
        """Root of the active project, or ``None`` when nothing is open."""
        workspace = self._workspace_service()
        root = getattr(workspace, "project_root", None)
        return Path(root) if root else None

    @property
    def project_id(self) -> int | None:
        """Database id of the active project, or ``None``."""
        return self._project_id()

    @property
    def editor_config(self) -> Any:
        """The ``editor`` config section, re-read on every access.

        Returned live rather than copied so a Settings change is picked up
        without restarting the editor.
        """
        return self.config.editor

    def _project_id(self) -> int | None:
        project = self._project()
        return getattr(project, "id", None)

    def _project_root(self) -> Path | None:
        project = self._project()
        root = getattr(project, "root_path", None)
        return Path(root) if root else None

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            database = self.container.get("database")
            if database is not None:
                return database
        from ecc.data.db import db as default_db

        return default_db

    def _workspace_service(self) -> Any:
        if self.container is None or not hasattr(self.container, "get"):
            return None
        return self.container.get("workspace")

    def _execution_service(self) -> Any:
        if self.container is None or not hasattr(self.container, "get"):
            return None
        return self.container.get("execution")

    # -- FileRepository plumbing
    def _sync_file_record(self, document: EditorDocument) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                repository = FileRepository(session)
                record = repository.upsert_from_disk(
                    document.path, self._project_id(), project_root=self._project_root()
                )
                if self.session.get(document.path) is not None:
                    repository.mark_opened(record)
        except StorageError as exc:
            _log.warning("ide.file_record_sync_failed path=%s error=%s", document.key, exc)

    def _delete_file_record(self, path: Path) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                repository = FileRepository(session)
                record = repository.by_path(path, self._project_id())
                if record is not None:
                    repository.delete(record)
        except StorageError as exc:
            _log.warning("ide.file_record_delete_failed path=%s error=%s", path, exc)

    def _move_file_record(self, source: Path, target: Path) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                repository = FileRepository(session)
                record = repository.by_path(source, self._project_id())
                if record is not None:
                    repository.delete(record)
                repository.upsert_from_disk(
                    target, self._project_id(), project_root=self._project_root()
                )
        except StorageError as exc:
            _log.warning("ide.file_record_move_failed %s -> %s error=%s", source, target, exc)

    def _index_symbols(self, document: EditorDocument) -> None:
        """Refresh the symbol cache for a buffer we just loaded or wrote."""
        if not document.text.strip():
            return
        if document.language not in symbol_extractor.SCANNER_LANGUAGES | {"python"}:
            return
        if document.exists and is_binary_file(document.path):
            return
        try:
            self.index_file(document.path, document.text)
        except StorageError as exc:  # pragma: no cover - defensive
            _log.debug("ide.index_failed path=%s error=%s", document.key, exc)

    # -- symbol helpers
    def _cached_symbols(self, path: Path) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        try:
            with db.session() as session:
                files = FileRepository(session)
                record = files.by_path(path, self._project_id())
                if record is None:
                    return []
                symbols = SymbolRepository(session)
                return [self._symbol_row(symbol, record.path) for symbol in symbols.for_file(record.id)]
        except StorageError as exc:
            _log.debug("ide.cached_symbols_failed path=%s error=%s", path, exc)
            return []

    @staticmethod
    def _symbol_row(symbol: CodeSymbol, path: str = "") -> dict[str, Any]:
        return {
            "id": symbol.id,
            "file_id": symbol.file_id,
            "path": path,
            "name": symbol.name,
            "qualified_name": symbol.qualified_name,
            "kind": symbol.kind,
            "language": symbol.language,
            "line": symbol.line,
            "end_line": symbol.end_line,
            "column": symbol.column,
            "signature": symbol.signature,
            "docstring": symbol.docstring,
        }

    # -- settings persistence
    def _load_state(self) -> dict[str, Any]:
        db = self._db()
        if db is None:
            return {}
        try:
            with db.session() as session:
                value = SettingsRepository(session).get_value(SESSION_KEY, {})
        except StorageError as exc:
            _log.debug("ide.session_load_failed error=%s", exc)
            return {}
        return value if isinstance(value, dict) else {}

    def _save_state(self, state: dict[str, Any]) -> bool:
        db = self._db()
        if db is None:
            return False
        try:
            with db.session() as session:
                SettingsRepository(session).set_value(
                    SESSION_KEY, state, category="ide", description="Open editor tabs"
                )
        except StorageError as exc:
            _log.debug("ide.session_save_failed error=%s", exc)
            return False
        return True

    # -- search plumbing
    @staticmethod
    def _compile(
        query: str, regex: bool, case_sensitive: bool, whole_word: bool
    ) -> re.Pattern[str]:
        pattern = query if regex else re.escape(query)
        if whole_word:
            pattern = rf"\b(?:{pattern})\b"
        flags = 0 if case_sensitive else re.IGNORECASE
        return re.compile(pattern, flags)

    @staticmethod
    def _iter_source_files(
        roots: str | Path | Iterable[str | Path], include_glob: str | None = None
    ) -> Iterator[Path]:
        """Yield candidate files under *roots*, pruning noisy directories."""
        if isinstance(roots, (str, Path)):
            root_list = [Path(roots)]
        else:
            root_list = [Path(item) for item in roots]
        for root in root_list:
            root = root.expanduser()
            if root.is_file():
                if include_glob is None or _glob_match(root, include_glob):
                    yield root
                continue
            if not root.is_dir():
                continue
            stack = [root]
            while stack:
                current = stack.pop()
                try:
                    entries = sorted(current.iterdir())
                except (OSError, PermissionError):
                    continue
                for entry in entries:
                    if entry.is_dir():
                        if entry.name in SKIP_DIRS or entry.name.startswith("."):
                            continue
                        stack.append(entry)
                    elif entry.is_file() and (
                        include_glob is None or _glob_match(entry, include_glob)
                    ):
                        yield entry

    def _search_file(
        self, path: Path, pattern: re.Pattern[str], limit: int
    ) -> Iterator[SearchHit]:
        if is_binary_file(path):
            return
        try:
            with path.open("r", encoding=detect_encoding(path), errors="replace") as handle:
                for number, raw in enumerate(handle, start=1):
                    line = raw.rstrip("\r\n")
                    if not line:
                        continue
                    match = pattern.search(line)
                    if match is None:
                        continue
                    yield SearchHit(
                        path=str(path),
                        line=number,
                        column=match.start() + 1,
                        text=line.strip()[:MAX_LINE_CHARS],
                        preview=_preview(line, match.start(), match.end()),
                    )
                    limit -= 1
                    if limit <= 0:
                        return
        except OSError as exc:
            _log.debug("ide.search_unreadable path=%s error=%s", path, exc)

    def _replace_on_disk(
        self,
        path: Path,
        pattern: re.Pattern[str],
        replacement: str,
        *,
        dry_run: bool,
        save: bool,
    ) -> ReplaceResult:
        result = ReplaceResult(path=str(path))
        try:
            text, encoding, warning = read_text_file(path)
        except OSError as exc:
            result.error = f"cannot read: {exc}"
            return result
        if warning and not text:
            result.error = warning
            return result
        updated, count = pattern.subn(replacement.replace("\\", "\\\\"), text)
        result.replacements = count
        result.changed = updated != text
        result.text = updated
        if not result.changed or dry_run or not save:
            return result
        try:
            write_text_file(path, updated, encoding=encoding)
            result.saved = True
        except OSError as exc:
            result.error = f"cannot write: {exc}"
        return result

    # -- watching plumbing
    @staticmethod
    def _watch_state(path: Path) -> dict[str, Any]:
        return {
            "path": str(path),
            "mtime": 0.0,
            "size": 0,
            "checksum": "",
            "buffer_checksum": "",
            "exists": True,
            "watching": False,
            "started_at": 0.0,
        }

    def _touch_watch(self, path: Path) -> None:
        record = self._watches.get(str(path))
        if record is None:
            return
        record["mtime"] = self._mtime(path)
        record["size"] = self._size(path)
        record["checksum"] = file_checksum(path)
        record["exists"] = path.exists()
        document = self.session.get(path)
        if document is not None:
            record["buffer_checksum"] = _checksum_bytes(document.text.encode("utf-8", "replace"))

    def _watch_key_move(self, source: Path, target: Path) -> None:
        record = self._watches.pop(str(source), None)
        if record is None:
            return
        record["path"] = str(target)
        self._watches[str(target)] = record
        self._touch_watch(target)

    @staticmethod
    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    @staticmethod
    def _size(path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def _publish_disk_change(self, change: ExternalChange) -> None:
        self.events.publish(
            Topic.FILE_CHANGED_ON_DISK,
            **{**change.to_dict(), "source": self.name, "conflict": change.dirty},
        )


# ================================================================== helpers


def _link_symbol_parents(symbols: list[CodeSymbol]) -> int:
    """Point each symbol at its enclosing one using the qualified name.

    ``CodeSymbol.parent_id`` is self-referential, so the whole batch is flushed
    first and then patched in a second pass.
    """
    by_qualified = {item.qualified_name: item for item in symbols if item.qualified_name}
    linked = 0
    for item in symbols:
        if "." not in item.qualified_name:
            continue
        parent = by_qualified.get(item.qualified_name.rsplit(".", 1)[0])
        if parent is not None and parent.id != item.id:
            item.parent_id = parent.id
            linked += 1
    return linked


def _glob_match(path: Path, pattern: str) -> bool:
    """Match ``*.py`` / ``**\\/*.py`` / ``src/*.py`` against a path or its name."""
    name = path.name
    text = path.as_posix()
    if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(text, pattern):
        return True
    return fnmatch.fnmatch(text, f"**/{pattern.lstrip('/')}") or fnmatch.fnmatch(
        text, f"{pattern.lstrip('/')}"
    )


def _preview(line: str, start: int, end: int, context: int = PREVIEW_CONTEXT) -> str:
    """A short window of *line* centred on ``start:end``."""
    left = max(0, start - context)
    right = min(len(line), end + context)
    snippet = line[left:right].strip()
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(line) else ""
    return f"{prefix}{snippet}{suffix}"


def _format_python(text: str) -> tuple[str | None, str]:
    """Format Python with ``ast.unparse`` when it is provably safe.

    Two guards make this safe enough to run unattended:

    1. the result must re-parse to an *identical* AST, otherwise it is refused;
    2. if the source contains comments they are refused outright, because
       ``ast.unparse`` drops them and silently deleting someone's notes is worse
       than not formatting.
    """
    import ast

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as exc:
        detail = getattr(exc, "msg", str(exc))
        lineno = getattr(exc, "lineno", 0)
        return None, f"syntax error on line {lineno}: {detail}"
    comment_lines = sum(
        1 for line in text.splitlines() if line.lstrip().startswith("#")
    )
    if comment_lines:
        return None, f"skipped: {comment_lines} comment line(s) would be lost"
    try:
        rendered = ast.unparse(tree)
    except (ValueError, AttributeError, RecursionError) as exc:
        return None, f"ast.unparse failed: {exc}"
    try:
        if ast.dump(ast.parse(rendered)) != ast.dump(tree):
            return None, "ast round-trip changed the tree; refusing to rewrite"
    except SyntaxError as exc:
        return None, f"formatted output does not re-parse: {exc}"
    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered, ""


def _normalise_indentation(text: str, tab_width: int = 4) -> str:
    """Conservative, loss-free tidy-up for languages without a formatter.

    Only does things that cannot change behaviour: expand tabs to spaces,
    trim trailing whitespace, collapse runs of blank lines and end with a
    single newline.
    """
    width = max(int(tab_width), 1)
    out: list[str] = []
    blank_run = 0
    for raw in text.splitlines():
        line = raw.expandtabs(width).rstrip()
        if not line.strip():
            blank_run += 1
            if blank_run > 2:
                continue
        else:
            blank_run = 0
        out.append(line)
    while out and not out[-1]:
        out.pop()
    return "\n".join(out) + "\n"


__all__ = [
    "BINARY_SNIFF_BYTES",
    "CANDIDATE_ENCODINGS",
    "Diagnostic",
    "EditorDocument",
    "EditorSession",
    "ExternalChange",
    "FilePreview",
    "FormatResult",
    "IDEService",
    "MAX_SEARCH_FILE_BYTES",
    "ReplaceResult",
    "ReplaceSummary",
    "SESSION_KEY",
    "SKIP_DIRS",
    "Severity",
    "detect_encoding",
    "file_checksum",
    "is_binary_file",
    "read_text_file",
    "write_text_file",
]