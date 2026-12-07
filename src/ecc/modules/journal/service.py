"""Project journal: a ``JOURNAL.md`` in the opened folder, kept by ECC and the user.

ECC adds an entry when a firmware build or upload finishes and when the user
applies a change the folder agent proposed.  The user adds notes from the
Journal panel, or writes in the file directly.  It is plain markdown, so it
reads well on GitHub and in any editor::

    # Project journal

    ## 2026-12-07

    ### 14:32 · Build OK · Arduino Uno
    <!-- ecc:journal {"kind": "build", ...} -->
    - Flash 1,958 of 32,256 bytes (6.1%) · RAM 188 of 2,048 bytes (9.2%)

Rules that keep the user's own writing safe:

* ECC only ever adds to the end of the file.
* The one exception is *folding*: builds in a row, and the files of one agent
  reply, are merged into the last entry instead of adding an entry each.  ECC
  rewrites that entry only while it is still exactly what ECC wrote (its
  marker carries a checksum), so a line the user adds under it stops the fold.
* Paths are relative to the folder and the home folder is written as ``~``:
  the file is meant to be committed, so it must not carry this PC's paths.
* The file keeps its own line endings and byte-order mark.

No Qt here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

DEFAULT_FILE_NAME = "JOURNAL.md"
HEADER = (
    "# Project journal\n"
    "\n"
    "Kept by ECC: firmware builds and uploads and the AI edits you apply are added\n"
    "automatically, with the notes you write in the Journal panel. You can also\n"
    "write here directly - ECC only adds to the end of this file.\n"
)

MARKER = "ecc:journal"
#: Entry kinds ECC writes.  A heading the user wrote has kind "".
KINDS = ("note", "build", "upload", "ai-edit")
KIND_LABELS = {"note": "Notes", "build": "Builds", "upload": "Uploads", "ai-edit": "AI edits"}
#: Compiler errors listed in a failed build's entry.
MAX_ERRORS = 5
#: Longest agent explanation kept in an AI edit entry.
MAX_EXPLANATION = 600
MAX_REQUEST = 300

_DAY = re.compile(r"^##\s+(\d{4}-\d{2}-\d{2})\s*$")
_SECTION = re.compile(r"^##\s")
_ENTRY = re.compile(r"^###\s+(?:(\d{1,2}:\d{2})\s*·\s*)?(.*?)\s*$")
_MARK = re.compile(r"^<!--\s*" + re.escape(MARKER) + r"\s+(\{.*\})\s*-->\s*$")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)
_BOM = "﻿"

# Automatic entries arrive from worker threads; one lock keeps writers apart.
_WRITE_LOCK = threading.RLock()


class JournalError(ECCError):
    code = "journal.failed"


# ================================================================ entries
@dataclass(frozen=True)
class JournalEntry:
    """One ``###`` entry of the file."""

    day: str
    time: str
    title: str
    body: str
    kind: str = ""
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    #: Line span in the file: heading line, and the line after the entry.
    start: int = 0
    end: int = 0

    @property
    def by_ecc(self) -> bool:
        """True for entries ECC wrote (with its marker), notes included."""
        return bool(self.kind)

    @property
    def modified(self) -> bool:
        """True when the entry no longer matches what ECC wrote."""
        return not self.kind or self.meta.get("h") != checksum(self.title, self.body)

    @property
    def label(self) -> str:
        return KIND_LABELS.get(self.kind, "Your writing")


def checksum(title: str, body: str) -> str:
    text = f"{title.strip()}\n{body.strip()}"
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def parse_journal(text: str) -> list[JournalEntry]:
    """Split a journal into its ``###`` entries, oldest first.

    ``## YYYY-MM-DD`` headings set the day of the entries under them; any other
    ``##`` heading ends the current entry and clears the day.  Text that is not
    under an entry heading (the title, an intro) is not an entry.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").lstrip(_BOM).split("\n")
    entries: list[JournalEntry] = []
    day = ""
    current: dict[str, Any] | None = None

    def close(end: int) -> None:
        nonlocal current
        if current is None:
            return
        body_lines: list[str] = current["lines"]
        meta: dict[str, Any] = {}
        for index, line in enumerate(body_lines):
            if not line.strip():
                continue
            match = _MARK.match(line.strip())
            if match:
                try:
                    loaded = json.loads(match.group(1))
                    meta = loaded if isinstance(loaded, dict) else {}
                except ValueError:
                    meta = {}
                del body_lines[index]
            break
        kind = str(meta.get("kind", "")) if meta.get("kind") in KINDS else ""
        entries.append(JournalEntry(
            day=current["day"], time=current["time"], title=current["title"],
            body="\n".join(body_lines).strip("\n"), kind=kind, meta=meta if kind else {},
            start=current["start"], end=end,
        ))
        current = None

    for index, line in enumerate(lines):
        if _SECTION.match(line):
            close(index)
            match = _DAY.match(line)
            day = match.group(1) if match else ""
            continue
        match = _ENTRY.match(line)
        if match:
            close(index)
            current = {"day": day, "time": match.group(1) or "", "title": match.group(2),
                       "start": index, "lines": []}
            continue
        if current is not None:
            current["lines"].append(line)
    close(len(lines))
    return entries


def render_entry(time: str, title: str, body: str, meta: dict[str, Any]) -> str:
    """One entry as markdown, its marker carrying *meta* and a checksum."""
    title = " ".join(title.split())
    body = body.strip("\n")
    data = {**meta, "h": checksum(title, body)}
    # "--" cannot appear inside an HTML comment; a JSON escape keeps it out.
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True).replace("--", "-\\u002d")
    lines = [f"### {time} · {title}", f"<!-- {MARKER} {payload} -->"]
    if body:
        lines.append(body)
    return "\n".join(lines) + "\n"


# ================================================================ the file
#: A merge callback: given the last entry, the new (title, body, meta) or None.
Merge = Callable[[JournalEntry], "tuple[str, str, dict[str, Any]] | None"]


class Journal:
    """One folder's journal file."""

    def __init__(
        self,
        root: str | Path,
        file_name: str = DEFAULT_FILE_NAME,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root)
        self.path = self.root / (file_name or DEFAULT_FILE_NAME)
        self._clock = clock or datetime.now

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def read(self) -> str:
        """The file's text with ``\\n`` line endings; "" when there is none."""
        return self._read_raw()[0]

    def entries(self) -> list[JournalEntry]:
        return parse_journal(self.read())

    def create(self) -> bool:
        """Write the file with its heading; False if it already exists."""
        with _WRITE_LOCK:
            if self.exists:
                return False
            self._write(HEADER, "\n", False)
        return True

    def add(
        self,
        kind: str,
        title: str,
        body: str,
        meta: dict[str, Any] | None = None,
        *,
        merge: Merge | None = None,
    ) -> JournalEntry:
        """Add an entry at the end of the file (or fold it into the last one).

        *merge* is asked about the last entry when that entry has the same kind,
        is from today and is still exactly as ECC wrote it.  If it returns a new
        ``(title, body, meta)`` the last entry is replaced by it.
        """
        if kind not in KINDS:
            raise JournalError(f"Unknown journal entry kind: {kind!r}")
        now = self._clock()
        day, time = now.strftime("%Y-%m-%d"), now.strftime("%H:%M")
        meta = {**(meta or {}), "kind": kind}
        with _WRITE_LOCK:
            text, newline, bom = self._read_raw()
            if not text.strip():
                text = HEADER
            lines = text.split("\n")
            entries = parse_journal(text)
            last = entries[-1] if entries else None
            merged = None
            if (merge is not None and last is not None and last.kind == kind
                    and last.day == day and not last.modified
                    and not any(line.strip() for line in lines[last.end:])):
                merged = merge(last)
            if merged is not None:
                title, body, new_meta = merged
                meta = {**new_meta, "kind": kind}
                head = "\n".join(lines[:last.start]).rstrip("\n")  # type: ignore[union-attr]
                text = head + "\n\n" + render_entry(time, title, body, meta)
            else:
                text = text.rstrip("\n") + "\n"
                if _last_day(text) != day:
                    text += f"\n## {day}\n"
                text += "\n" + render_entry(time, title, body, meta)
            self._write(text, newline, bom)
        added = parse_journal(text)[-1]
        _log.info("journal.added kind=%s folded=%s path=%s", kind, merged is not None, self.path)
        return added

    # ------------------------------------------------------------------ io
    def _read_raw(self) -> tuple[str, str, bool]:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return "", "\n", False
        except OSError as exc:
            raise JournalError(f"Could not read {self.path.name}: {exc}") from exc
        text = raw.decode("utf-8", errors="replace")
        bom = text.startswith(_BOM)
        text = text.lstrip(_BOM)
        newline = "\r\n" if "\r\n" in text else "\n"
        return text.replace("\r\n", "\n").replace("\r", "\n"), newline, bom

    def _write(self, text: str, newline: str, bom: bool) -> None:
        data = ((_BOM if bom else "") + text.replace("\n", newline)).encode("utf-8")
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix=".journal-", suffix=".tmp", dir=str(self.root))
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(temp, self.path)
            except BaseException:
                Path(temp).unlink(missing_ok=True)
                raise
        except OSError as exc:
            raise JournalError(f"Could not write {self.path.name}: {exc}") from exc


def _last_day(text: str) -> str:
    """The day the end of the file is under; "" after a ``##`` heading of the user's."""
    for line in reversed(text.split("\n")):
        if _SECTION.match(line):
            match = _DAY.match(line)
            return match.group(1) if match else ""
    return ""


# ================================================================ helpers
def shorten_path(path: str, root: str | Path | None, home: str | Path | None = None) -> str:
    """*path* relative to *root* (forward slashes), else with the home folder as ``~``."""
    if not path:
        return ""
    candidate = Path(path)
    if root is not None and candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(Path(root).resolve()).as_posix()
        except (ValueError, OSError):
            pass
    home = Path(home) if home is not None else Path.home()
    if candidate.is_absolute():
        try:
            return "~/" + candidate.resolve().relative_to(home.resolve()).as_posix()
        except (ValueError, OSError):
            return candidate.as_posix()
    return path.replace("\\", "/")


def shorten_text(text: str, root: str | Path | None, home: str | Path | None = None) -> str:
    """Replace the folder and home paths inside free *text*."""
    for base, replacement in ((root, ""), (home if home is not None else Path.home(), "~/")):
        if not base:
            continue
        for form in {str(Path(base)), Path(base).as_posix()}:
            if len(form) > 3:
                text = re.sub(re.escape(form) + r"[\\/]", replacement.replace("\\", r"\\"),
                              text, flags=re.IGNORECASE)
    return text


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return cut + "…"


def demote_headings(text: str) -> str:
    """Turn markdown headings into bold lines so they cannot split the journal."""
    return _HEADING.sub(lambda m: f"**{m.group(2)}**", text)


def quote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.strip().split("\n"))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


# ================================================================ entry text
def firmware_entry(
    *,
    task: str,
    ok: bool,
    board: str,
    port: str = "",
    tool: str = "",
    memory: str = "",
    errors: list[str] | None = None,
    error_count: int = 0,
    hint: str = "",
    timed_out: bool = False,
    duration: float = 0.0,
    runs: int = 1,
    failed: int = 0,
    since: str = "",
) -> tuple[str, str]:
    """Title and body for a build or upload entry."""
    verb = "Upload" if task == "upload" else "Build"
    outcome = "OK" if ok else ("timed out" if timed_out else "failed")
    where = board or "board"
    if task == "upload" and port:
        where += f" on {port}"
    title = f"{verb} {outcome} · {where}"
    lines: list[str] = []
    if ok and memory:
        lines.append(f"- {memory}")
    if not ok:
        shown = list(errors or [])[:MAX_ERRORS]
        total = max(error_count, len(shown))
        if shown:
            lines.append(f"- {_plural(total, 'error')}:")
            lines.extend(f"  - {line}" for line in shown)
            if total > len(shown):
                lines.append(f"  - …and {total - len(shown)} more")
        elif timed_out:
            lines.append("- Stopped at the time limit.")
        else:
            lines.append("- No compiler errors were reported; the Firmware panel has the full output.")
        if hint:
            lines.append(f"- Hint: {hint}")
    if task == "build" and runs > 1:
        lines.append(f"- {runs} builds since {since}: {failed} failed, {runs - failed} OK")
    detail = []
    if duration:
        detail.append(f"{duration:.1f} s")
    if tool:
        detail.append(tool)
    if detail:
        lines.append(f"- Took {', with '.join(detail)}" if len(detail) == 2 else f"- {detail[0]}")
    return title, "\n".join(lines)


_STATUS_WORDS = {"edited": "edited", "created": "created", "undone": "change undone"}


def ai_edit_entry(
    files: list[list[Any]], *, request: str = "", explanation: str = "", model: str = ""
) -> tuple[str, str]:
    """Title and body for the files one agent reply changed.

    *files* holds ``[path, status, added, removed]`` rows, status being
    ``edited``, ``created`` or ``undone``.
    """
    live = [row for row in files if row[1] != "undone"]
    if not live:
        title = "AI edit undone · " + (files[0][0] if len(files) == 1 else _plural(len(files), "file"))
    else:
        title = "AI edit · " + (live[0][0] if len(live) == 1 else _plural(len(live), "file"))
    lines: list[str] = []
    if request:
        lines += [f"Asked: {clip(' '.join(request.split()), MAX_REQUEST)}", ""]
    if explanation.strip():
        lines += [quote(demote_headings(clip(explanation, MAX_EXPLANATION))), ""]
    for path, status, added, removed in files:
        counts = ""
        if status != "undone":
            counts = f" (+{added} −{removed})" if status == "edited" else f" (+{added})"
        lines.append(f"- `{path}` {_STATUS_WORDS.get(status, status)}{counts}")
    if model:
        lines.append(f"- Model: {model}")
    return title, "\n".join(lines)


# ================================================================ service
class JournalService:
    """Writes ECC's own entries into the open folder's journal."""

    name = "journal"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self._clock = clock
        self._subscriptions: list[Any] = []

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._subscriptions:
            return
        self._subscriptions = [
            self.events.subscribe(Topic.FIRMWARE_FINISHED, self._on_firmware),
            self.events.subscribe(Topic.AI_EDIT_APPLIED, self._on_ai_edit),
        ]

    def stop(self) -> None:
        for subscription in self._subscriptions:
            try:
                subscription.unsubscribe()
            except Exception as exc:  # noqa: BLE001 - shutting down anyway
                _log.debug("journal.unsubscribe_failed error=%s", exc)
        self._subscriptions = []

    # ------------------------------------------------------------------- read
    @property
    def settings(self) -> Any:
        return getattr(self.config, "journal", None)

    @property
    def file_name(self) -> str:
        return str(getattr(self.settings, "file_name", "") or DEFAULT_FILE_NAME)

    def root(self) -> Path | None:
        """The opened folder, which owns the journal."""
        workspace = self.container.get("workspace") if self.container is not None else None
        root = getattr(workspace, "project_root", None) if workspace is not None else None
        return Path(root) if root else None

    def journal(self, root: str | Path | None = None) -> Journal | None:
        folder = Path(root) if root else self.root()
        if folder is None:
            return None
        return Journal(folder, self.file_name, clock=self._clock)

    def entries(self, root: str | Path | None = None) -> list[JournalEntry]:
        journal = self.journal(root)
        return journal.entries() if journal is not None else []

    # ------------------------------------------------------------------ write
    def add_note(self, text: str, *, root: str | Path | None = None) -> JournalEntry:
        """Add the user's own note, stamped with the branch and commit when known."""
        body = demote_headings(text.strip())
        if not body:
            raise JournalError("Write the note first.")
        journal = self.journal(root)
        if journal is None:
            raise JournalError("Open a folder to keep a journal.")
        branch, commit = self._git_position(journal.root)
        title = "Note"
        meta: dict[str, Any] = {}
        if branch or commit:
            title += " (" + " @ ".join(part for part in (branch, commit) if part) + ")"
            meta = {"branch": branch, "commit": commit}
        entry = journal.add("note", title, body, meta)
        self._changed(journal, entry)
        return entry

    def record_firmware(self, payload: dict[str, Any]) -> JournalEntry | None:
        """A build or upload finished: add it, folding builds in a row."""
        task = str(payload.get("task", ""))
        if task not in ("build", "upload") or payload.get("cancelled"):
            return None
        if not getattr(self.settings, "record_uploads" if task == "upload" else "record_builds", True):
            return None
        journal = self._journal_for(payload.get("project", ""))
        if journal is None:
            return None
        ok = bool(payload.get("ok"))
        board = str(payload.get("board", "") or "")
        errors = [self._error_line(item, journal.root) for item in payload.get("errors") or ()]
        details = dict(
            task=task, ok=ok, board=board, port=str(payload.get("port", "") or ""),
            tool=str(payload.get("tool", "") or ""), memory=str(payload.get("memory", "") or ""),
            errors=[e for e in errors if e], error_count=int(payload.get("error_count", 0) or 0),
            hint=shorten_text(str(payload.get("hint", "") or ""), journal.root),
            timed_out=bool(payload.get("timed_out")), duration=float(payload.get("duration", 0) or 0),
        )
        time = (self._clock or datetime.now)().strftime("%H:%M")
        meta: dict[str, Any] = {"board": board}
        if task == "build":
            meta.update(runs=1, failed=0 if ok else 1, since=time)
        title, body = firmware_entry(**details)

        def merge(last: JournalEntry) -> tuple[str, str, dict[str, Any]] | None:
            if task != "build" or last.meta.get("board") != board:
                return None
            runs = int(last.meta.get("runs", 1) or 1) + 1
            failed = int(last.meta.get("failed", 0) or 0) + (0 if ok else 1)
            since = str(last.meta.get("since", "") or last.time)
            new_title, new_body = firmware_entry(**details, runs=runs, failed=failed, since=since)
            return new_title, new_body, {"board": board, "runs": runs, "failed": failed, "since": since}

        return self._add(journal, task, title, body, meta, merge)

    def record_ai_edit(self, payload: dict[str, Any]) -> JournalEntry | None:
        """The user applied (or undid) an agent's change: add it to that reply's entry."""
        if not getattr(self.settings, "record_ai_edits", True):
            return None
        journal = self._journal_for(payload.get("root", ""))
        if journal is None:
            return None
        path = str(payload.get("path", "") or "").replace("\\", "/")
        if not path:
            return None
        if payload.get("action") == "undone":
            status = "undone"
        else:
            status = "created" if payload.get("kind") == "create" else "edited"
        row = [path, status, int(payload.get("added", 0) or 0), int(payload.get("removed", 0) or 0)]
        reply = str(payload.get("reply", "") or "")
        texts = dict(
            request=str(payload.get("request", "") or ""),
            explanation=shorten_text(str(payload.get("explanation", "") or ""), journal.root),
            model=str(payload.get("model", "") or ""),
        )
        title, body = ai_edit_entry([row], **texts)

        def merge(last: JournalEntry) -> tuple[str, str, dict[str, Any]] | None:
            if not reply or last.meta.get("reply") != reply:
                return None
            files = [list(item) for item in last.meta.get("files", []) if isinstance(item, list)]
            for index, item in enumerate(files):
                if item and item[0] == path:
                    files[index] = row
                    break
            else:
                files.append(row)
            new_title, new_body = ai_edit_entry(files, **texts)
            return new_title, new_body, {"reply": reply, "files": files}

        return self._add(journal, "ai-edit", title, body, {"reply": reply, "files": [row]}, merge)

    # ---------------------------------------------------------------- helpers
    def _add(
        self, journal: Journal, kind: str, title: str, body: str, meta: dict[str, Any], merge: Merge
    ) -> JournalEntry | None:
        try:
            entry = journal.add(kind, title, body, meta, merge=merge)
        except JournalError as exc:
            _log.warning("journal.write_failed kind=%s error=%s", kind, exc)
            self.events.publish(Topic.STATUS_MESSAGE, source=self.name, message=str(exc))
            return None
        self._changed(journal, entry)
        return entry

    def _changed(self, journal: Journal, entry: JournalEntry) -> None:
        self.events.publish(
            Topic.JOURNAL_CHANGED, source=self.name, root=str(journal.root),
            path=str(journal.path), kind=entry.kind,
        )

    def _journal_for(self, event_root: Any) -> Journal | None:
        """The open folder's journal, if the event happened inside that folder."""
        root = self.root()
        if root is None:
            return None
        if event_root:
            try:
                where = Path(str(event_root)).resolve()
                folder = root.resolve()
            except OSError:
                return None
            if where != folder and folder not in where.parents:
                return None
        return self.journal(root)

    @staticmethod
    def _error_line(item: Any, root: Path) -> str:
        if isinstance(item, str):
            return shorten_text(item, root)
        if not isinstance(item, dict):
            return ""
        where = shorten_path(str(item.get("path", "") or ""), root)
        line, column = int(item.get("line", 0) or 0), int(item.get("column", 0) or 0)
        if line:
            where += f":{line}" + (f":{column}" if column else "")
        message = " ".join(str(item.get("message", "") or "").split())
        return f"`{where}` {message}".strip() if where else message

    def _git_position(self, root: Path) -> tuple[str, str]:
        git = self.container.get("git") if self.container is not None else None
        active = getattr(git, "active", None) if git is not None else None
        if active is None:
            return "", ""
        try:
            repo = Path(active.path).resolve()
            folder = root.resolve()
            if folder != repo and repo not in folder.parents:
                return "", ""
            branch = str(git.current_branch() or "")
            commit = str(active.client.head_sha() or "")[:7]
        except Exception as exc:  # noqa: BLE001 - a note without its commit is still a note
            _log.debug("journal.git_position_failed error=%s", exc)
            return "", ""
        return branch, commit

    def _on_firmware(self, event: Any) -> None:
        self.record_firmware(dict(getattr(event, "payload", None) or {}))

    def _on_ai_edit(self, event: Any) -> None:
        self.record_ai_edit(dict(getattr(event, "payload", None) or {}))


__all__ = [
    "DEFAULT_FILE_NAME",
    "HEADER",
    "KINDS",
    "KIND_LABELS",
    "Journal",
    "JournalEntry",
    "JournalError",
    "JournalService",
    "ai_edit_entry",
    "checksum",
    "firmware_entry",
    "parse_journal",
    "render_entry",
    "shorten_path",
    "shorten_text",
]
