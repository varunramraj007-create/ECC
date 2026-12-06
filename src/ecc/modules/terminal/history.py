"""Command history: persistence, search, completion and navigation.

Three layers, deliberately separate:

1. **Storage** - :class:`CommandHistoryRepository` (in ``ecc.data.repositories``)
   is the durable log, written by :class:`TerminalService`.
2. **Index** - this module keeps an in-memory ring buffer plus a frequency table
   so completion and Ctrl+R stay instant even with tens of thousands of rows.
3. **Navigation** - per-session cursor state for Up/Down through the ring.

Everything degrades gracefully when there is no database: the service runs
headlessly in tests and scripts, so history is best effort by design and a
storage failure logs and continues rather than breaking the terminal.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.logging_setup import get_logger, redact

_log = get_logger(__name__)

#: How many entries stay in memory for navigation and completion.
MEMORY_CAPACITY = 2000

#: How many distinct commands the frequency table keeps.
FREQUENCY_CAPACITY = 1000

#: Empty directories are dropped from shell history files; they are almost
#: always the user pressing Up through a directory they abandoned.
_HISTORY_NOISE = {"", "exit", "logout", "clear", "cls"}


@dataclass
class HistoryEntry:
    """One remembered command.

    Mirrors the :class:`ecc.data.models.CommandHistory` row without importing
    it, so the view and the service can pass entries around without a live
    session or database.
    """

    text: str
    cwd: str = ""
    shell: str = ""
    session_id: int | None = None
    row_id: int | None = None
    exit_code: int | None = None
    duration_ms: float = 0.0
    favorite: bool = False
    explained: bool = False
    created_at: float = field(default_factory=time.time)
    uses: int = 1
    source: str = "typed"  # typed | file

    @property
    def failed(self) -> bool:
        return self.exit_code not in (0, None)

    @property
    def first_token(self) -> str:
        return self.text.split()[0] if self.text.split() else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "cwd": self.cwd,
            "shell": self.shell,
            "session_id": self.session_id,
            "row_id": self.row_id,
            "exit_code": self.exit_code,
            "duration_ms": self.duration_ms,
            "favorite": self.favorite,
            "explained": self.explained,
            "created_at": self.created_at,
            "uses": self.uses,
            "source": self.source,
        }

    @classmethod
    def from_row(cls, row: Any) -> HistoryEntry:
        """Adapt a SQLAlchemy row, tolerating a session that has expired it."""
        return cls(
            text=row.text or "",
            cwd=getattr(row, "cwd", "") or "",
            shell=getattr(row, "shell", "") or "",
            session_id=getattr(row, "session_id", None),
            row_id=getattr(row, "id", None),
            exit_code=getattr(row, "exit_code", None),
            duration_ms=float(getattr(row, "duration_ms", 0.0) or 0.0),
            favorite=bool(getattr(row, "favorite", False)),
            explained=bool(getattr(row, "explained", False)),
            created_at=float(getattr(row, "created_at", 0.0) or time.time()),
        )


@dataclass
class Suggestion:
    """A ranked completion candidate."""

    text: str
    score: float
    uses: int = 1

    @property
    def label(self) -> str:
        return f"{self.text}   ({self.uses}x)" if self.uses > 1 else self.text


class _Navigation:
    """Up/Down cursor through one session's history.

    ``index`` is how far back from the newest entry the cursor sits; ``-1``
    means "the line the user is typing", which is where the cursor must return
    to after they navigate past the newest command.
    """

    def __init__(self) -> None:
        self.index = -1
        self.draft = ""

    def reset(self) -> None:
        self.index = -1
        self.draft = ""

    def remember_draft(self, text: str) -> None:
        """Save what the user had typed before navigation started."""
        if self.index == -1:
            self.draft = text

    def previous(self, entries: list[HistoryEntry]) -> str | None:
        if not entries:
            return None
        self.index = min(self.index + 1, len(entries) - 1)
        return entries[len(entries) - 1 - self.index].text

    def next(self, entries: list[HistoryEntry]) -> str | None:
        if self.index <= -1:
            return None
        self.index -= 1
        if self.index == -1:
            return self.draft
        return entries[len(entries) - 1 - self.index].text

    @property
    def navigating(self) -> bool:
        return self.index > -1


class CommandHistoryService:
    """In-memory command history with persistence, search and completion.

    The service owns the ring buffer; the repository owns the rows.  Every
    public method is safe to call when there is no database - the service simply
    does not persist.
    """

    def __init__(
        self,
        database: Any = None,
        *,
        capacity: int = MEMORY_CAPACITY,
        max_rows: int = 2000,
    ) -> None:
        self._database = database
        self._capacity = max(int(capacity), 50)
        self._max_rows = max(int(max_rows), 50)
        self._lock = threading.RLock()
        self._entries: deque[HistoryEntry] = deque(maxlen=self._capacity)
        self._by_text: dict[str, HistoryEntry] = {}
        self._nav: dict[str, _Navigation] = {}
        self._counts: dict[str, int] = {}
        self._last_row_id: int | None = None
        self._started = False

    # ------------------------------------------------------------- lifecycle
    @property
    def database(self) -> Any:
        if self._database is not None:
            return self._database
        from ecc.data.db import db as default_db

        return default_db

    def start(self) -> None:
        """Load the most recent rows into memory.  Called by the container."""
        if self._started:
            return
        self._started = True
        try:
            self.load()
        except Exception as exc:  # noqa: BLE001 - history is best effort
            _log.warning("terminal.history_load_failed error=%s", exc)

    def stop(self) -> None:
        """Drop the loaded rows; the next :meth:`start` reloads them."""
        self._started = False

    # ----------------------------------------------------------------- write
    def add(
        self,
        text: str,
        *,
        cwd: str = "",
        shell: str = "",
        session_id: int | None = None,
        project_id: int | None = None,
        exit_code: int | None = None,
        duration_ms: float = 0.0,
        output_bytes: int = 0,
        favorite: bool = False,
        explained: bool = False,
        persist: bool = True,
    ) -> HistoryEntry | None:
        """Record a command.

        Consecutive duplicates are folded into the previous entry rather than
        appended: pressing Up and Enter on the same line ten times should leave
        one entry with ``uses == 10``, which is also what makes frequency-ranked
        completion meaningful.

        ``text`` is redacted on the way in - history is a durable log and must
        never hold a token, however the user typed it.
        """
        safe = redact(text.strip())
        if not safe:
            return None
        now = time.time()
        with self._lock:
            existing = self._by_text.get(safe)
            if (
                existing is not None
                and self._entries
                and self._entries[-1].text == safe
            ):
                existing.uses += 1
                existing.created_at = now
                if cwd:
                    existing.cwd = cwd
                if session_id is not None:
                    existing.session_id = session_id
                if exit_code is not None:
                    existing.exit_code = exit_code
                    existing.duration_ms = duration_ms
            else:
                entry = HistoryEntry(
                    text=safe,
                    cwd=cwd,
                    shell=shell,
                    session_id=session_id,
                    exit_code=exit_code,
                    duration_ms=duration_ms,
                    favorite=favorite,
                    explained=explained,
                    created_at=now,
                )
                self._entries.append(entry)
                self._by_text[safe] = entry
            self._counts[safe] = self._counts.get(safe, 0) + 1
            self._trim()
            # Navigating history after submitting must start from the top.
            self.reset_navigation(str(session_id) if session_id is not None else "")

        if persist:
            self._persist(
                safe,
                session_id=session_id,
                project_id=project_id,
                cwd=cwd,
                shell=shell,
                exit_code=exit_code,
                duration_ms=duration_ms,
                output_bytes=output_bytes,
                explained=explained,
            )
        entry = self._by_text.get(safe)
        return entry

    def _trim(self) -> None:
        """Drop evicted ring entries from the by-text index."""
        while len(self._entries) > self._capacity:  # pragma: no cover - deque self-trims
            oldest = self._entries[0]
            self._entries.popleft()
            if self._by_text.get(oldest.text) is oldest:
                self._by_text.pop(oldest.text, None)
        if len(self._counts) > FREQUENCY_CAPACITY:
            for text, _ in sorted(self._counts.items(), key=lambda item: item[1])[
                : len(self._counts) - FREQUENCY_CAPACITY
            ]:
                self._counts.pop(text, None)

    def record_outcome(
        self,
        text: str,
        *,
        exit_code: int | None = None,
        duration_ms: float = 0.0,
        output_bytes: int = 0,
    ) -> None:
        """Attach a result to a command already recorded by :meth:`add`.

        The service records on submit (so the command is searchable even while
        it is still running) and reports the result afterwards.  This is the
        second half; it deliberately does **not** count as another use, because
        one command executed once must not look like it was typed twice.
        """
        safe = redact(text.strip())
        if not safe:
            return
        with self._lock:
            entry = self._by_text.get(safe)
            if entry is None:
                return
            entry.exit_code = exit_code
            entry.duration_ms = duration_ms
            row_id = entry.row_id
        if row_id is None:
            return
        try:
            from ecc.data.repositories.terminal import CommandHistoryRepository

            with self.database.session() as session:
                repo = CommandHistoryRepository(session)
                row = repo.get(row_id)
                if row is not None:
                    repo.update_outcome(
                        row, exit_code=exit_code, duration_ms=duration_ms, output_bytes=output_bytes
                    )
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.history_outcome_failed error=%s", exc)

    def _persist(
        self,
        text: str,
        *,
        session_id: int | None,
        project_id: int | None,
        cwd: str,
        shell: str,
        exit_code: int | None,
        duration_ms: float,
        output_bytes: int,
        explained: bool,
    ) -> None:
        """Write one row.  Never raises: a history row is not worth an error."""
        try:
            from ecc.data.repositories.terminal import CommandHistoryRepository

            with self.database.session() as session:
                row = CommandHistoryRepository(session).record(
                    text,
                    session_id=session_id,
                    project_id=project_id,
                    cwd=cwd,
                    shell=shell,
                    exit_code=exit_code,
                    duration_ms=duration_ms,
                    output_bytes=output_bytes,
                    explained=explained,
                )
                self._last_row_id = row.id
        except Exception as exc:  # noqa: BLE001 - history is best effort
            _log.debug("terminal.history_persist_failed error=%s", exc)

    def mark_favorite(self, text: str, value: bool | None = None) -> bool:
        """Toggle (or set) the favourite flag; returns the new value."""
        with self._lock:
            entry = self._by_text.get(text)
            if entry is None:
                return False
            entry.favorite = (not entry.favorite) if value is None else bool(value)
            favorite = entry.favorite
            row_id = entry.row_id
        if row_id is not None:
            try:
                from ecc.data.repositories.terminal import CommandHistoryRepository

                with self.database.session() as session:
                    CommandHistoryRepository(session).set_favorite(
                        CommandHistoryRepository(session).require(row_id), favorite
                    )
            except Exception as exc:  # noqa: BLE001 - best effort
                _log.debug("terminal.history_favorite_failed error=%s", exc)
        return favorite

    def mark_explained(self, text: str) -> None:
        """Flag an entry as explained so the UI can dim the hint."""
        with self._lock:
            entry = self._by_text.get(text)
            if entry is None:
                return
            entry.explained = True
            row_id = entry.row_id
        if row_id is not None:
            try:
                from ecc.data.repositories.terminal import CommandHistoryRepository

                with self.database.session() as session:
                    CommandHistoryRepository(session).mark_explained(
                        CommandHistoryRepository(session).require(row_id)
                    )
            except Exception as exc:  # noqa: BLE001 - best effort
                _log.debug("terminal.history_explained_failed error=%s", exc)

    def clear(self, *, delete_rows: bool = False) -> int:
        """Empty the in-memory history; optionally delete the persisted rows."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            self._by_text.clear()
            self._counts.clear()
            self._nav.clear()
        if delete_rows:
            try:
                from ecc.data.repositories.terminal import CommandHistoryRepository

                with self.database.session() as session:
                    count = CommandHistoryRepository(session).delete_where(id=self._all_row_ids())
            except Exception as exc:  # noqa: BLE001 - best effort
                _log.debug("terminal.history_clear_failed error=%s", exc)
        return count

    def _all_row_ids(self) -> list[int]:
        with self._lock:
            return [entry.row_id for entry in self._entries if entry.row_id is not None]

    def prune(self, keep: int | None = None) -> int:
        """Delete persisted rows beyond the retention window."""
        keep = self._max_rows if keep is None else keep
        try:
            from ecc.data.repositories.terminal import CommandHistoryRepository

            with self.database.session() as session:
                removed = CommandHistoryRepository(session).prune(keep)
            _log.debug("terminal.history_pruned removed=%d keep=%d", removed, keep)
            return removed
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.history_prune_failed error=%s", exc)
            return 0

    # ------------------------------------------------------------------ read
    @property
    def entries(self) -> list[HistoryEntry]:
        """Oldest first - the order the navigation cursor expects."""
        with self._lock:
            return list(self._entries)

    def recent(self, limit: int = 100, *, session_id: int | None = None) -> list[HistoryEntry]:
        """The newest entries, oldest first, optionally scoped to one session."""
        with self._lock:
            items = [
                entry
                for entry in self._entries
                if session_id is None or entry.session_id in (None, session_id)
            ]
        return items[-max(1, limit) :]

    def load(self, limit: int | None = None) -> int:
        """Rehydrate the ring buffer from the database; returns rows loaded."""
        limit = limit or self._capacity
        try:
            from ecc.data.repositories.terminal import CommandHistoryRepository

            with self.database.session() as session:
                rows = CommandHistoryRepository(session).recent(limit)
        except Exception as exc:  # noqa: BLE001 - history is best effort
            _log.debug("terminal.history_load_failed error=%s", exc)
            return 0
        with self._lock:
            self._entries.clear()
            self._by_text.clear()
            for row in rows:
                entry = HistoryEntry.from_row(row)
                self._entries.append(entry)
                self._by_text[entry.text] = entry
                self._counts[entry.text] = self._counts.get(entry.text, 0) + 1
                self._last_row_id = entry.row_id or self._last_row_id
        return len(rows)

    def search(
        self, query: str, limit: int = 50, *, session_id: int | None = None
    ) -> list[HistoryEntry]:
        """Case-insensitive substring search, newest first.

        The in-memory ring answers first because it is instant; if it does not
        fill *limit* the database is queried, so Ctrl+R can reach commands from
        previous sessions.
        """
        needle = (query or "").strip().lower()
        if not needle:
            return []
        with self._lock:
            found = [entry for entry in reversed(self._entries) if needle in entry.text.lower()]
        if len(found) >= limit or not self._database:
            return found[:limit]
        try:
            from ecc.data.repositories.terminal import CommandHistoryRepository

            with self.database.session() as session:
                rows = CommandHistoryRepository(session).search(
                    needle, max(limit, 50), session_id=session_id
                )
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.history_search_failed error=%s", exc)
            return found[:limit]
        known = {entry.text for entry in found}
        extra = [HistoryEntry.from_row(row) for row in rows if row.text not in known]
        return (found + extra)[:limit]

    def reverse_search(self, query: str, limit: int = 20) -> list[HistoryEntry]:
        """Ctrl+R ordering: substring match, most recently used first."""
        return self.search(query, limit)

    # ------------------------------------------------------------ completion
    def suggest(self, prefix: str, limit: int = 8) -> list[Suggestion]:
        """Ranked completions for a typed *prefix*.

        Ranking is frequency-weighted with a recency nudge, and an exact prefix
        match always beats a mid-line one, because what the user is typing is
        almost always the start of the command.
        """
        needle = (prefix or "").strip()
        if not needle:
            return self.frequent(limit)
        lowered = needle.lower()
        now = time.time()
        scored: list[Suggestion] = []
        with self._lock:
            source = list(self._by_text.values())
            counts = dict(self._counts)
        for entry in source:
            text_lower = entry.text.lower()
            if not text_lower.startswith(lowered) and needle not in text_lower:
                continue
            uses = max(counts.get(entry.text, entry.uses), 1)
            # A prefix match is what the user is almost always typing, so it
            # outranks a mid-line match even when the latter is more frequent.
            prefix_bonus = 8.0 if text_lower.startswith(lowered) else 0.0
            # Half-life of roughly a week: recent use matters, old use decays.
            recency = 1.0 + 2.0 * _decay(now - entry.created_at)
            favorite_bonus = 2.0 if entry.favorite else 0.0
            penalty = 0.25 if entry.failed else 0.0
            scored.append(
                Suggestion(
                    text=entry.text,
                    score=(uses * 1.0 + prefix_bonus) * recency + favorite_bonus - penalty,
                    uses=uses,
                )
            )
        scored.sort(key=lambda item: (-item.score, -item.uses, item.text))
        return scored[: max(1, limit)]

    def frequent(self, limit: int = 10) -> list[Suggestion]:
        """The most-used commands, for an empty input line."""
        with self._lock:
            items = [
                Suggestion(text=text, score=float(count), uses=count)
                for text, count in self._counts.items()
            ]
        items.sort(key=lambda item: (-item.score, item.text))
        return items[: max(1, limit)]

    def favorites(self, limit: int = 20) -> list[HistoryEntry]:
        """Entries the user marked as favourites."""
        with self._lock:
            return [entry for entry in self._entries if entry.favorite][-limit:]

    def stats(self) -> dict[str, Any]:
        """Counts for the history panel."""
        with self._lock:
            total = len(self._entries)
            distinct = len(self._by_text)
            favorites = sum(1 for entry in self._entries if entry.favorite)
            explained = sum(1 for entry in self._entries if entry.explained)
            failed = sum(1 for entry in self._entries if entry.failed)
        return {
            "total": total,
            "distinct": distinct,
            "favorites": favorites,
            "explained": explained,
            "failed": failed,
        }

    # ------------------------------------------------------------ navigation
    def _navigation(self, key: str) -> _Navigation:
        nav = self._nav.get(key)
        if nav is None:
            nav = _Navigation()
            self._nav[key] = nav
        return nav

    def previous(self, session_id: str | int | None = None) -> str | None:
        """Up: the previous command for this session, or ``None`` at the top."""
        key = str(session_id or "")
        with self._lock:
            entries = [
                entry
                for entry in self._entries
                if entry.session_id is None or str(entry.session_id) == key
            ]
            if not entries:
                return None
            return self._navigation(key).previous(entries)

    def next(self, session_id: str | int | None = None) -> str | None:
        """Down: the next command, or the saved draft past the newest one."""
        key = str(session_id or "")
        with self._lock:
            entries = [
                entry
                for entry in self._entries
                if entry.session_id is None or str(entry.session_id) == key
            ]
            return self._navigation(key).next(entries)

    def remember_draft(self, text: str, session_id: str | int | None = None) -> None:
        """Save the in-progress line so Down past the newest entry restores it."""
        with self._lock:
            self._navigation(str(session_id or "")).remember_draft(text)

    def reset_navigation(self, session_id: str | int | None = None) -> None:
        """Send the Up/Down cursor back to the newest entry."""
        with self._lock:
            self._nav.pop(str(session_id or ""), None)

    # -------------------------------------------------- shell history files
    def read_shell_history(self, path: str | Path, limit: int = 500) -> list[HistoryEntry]:
        """Read a shell's own history file (best effort, never raises).

        PowerShell writes a UTF-16LE console history, POSIX shells write plain
        text, and zsh writes one line per command *with a leading timestamp
        field*.  All three shapes are handled; anything unrecognised yields
        nothing rather than garbage entries.
        """
        target = Path(path).expanduser()
        if not target.is_file():
            return []
        try:
            raw = target.read_bytes()
        except OSError as exc:
            _log.debug("terminal.shell_history_unreadable path=%s error=%s", target.name, exc)
            return []
        text = _decode_history(raw)
        entries: list[HistoryEntry] = []
        for line in text.splitlines():
            command = _clean_history_line(line)
            if not command:
                continue
            entries.append(
                HistoryEntry(
                    text=redact(command),
                    source="file",
                    uses=1,
                )
            )
            if len(entries) >= limit:
                break
        return entries

    def import_shell_history(self, path: str | Path, limit: int = 500) -> int:
        """Merge a shell history file into the ring buffer, without persisting.

        Importing is deliberately not persisted: the rows already exist in the
        user's own history file, and duplicating them would double every count.
        """
        entries = self.read_shell_history(path, limit)
        if not entries:
            return 0
        with self._lock:
            for entry in entries:
                existing = self._by_text.get(entry.text)
                if existing is not None:
                    existing.uses += 1
                    existing.created_at = max(existing.created_at, entry.created_at)
                    continue
                self._entries.append(entry)
                self._by_text[entry.text] = entry
            self._counts.clear()  # recomputed lazily from the entries
            for entry in self._entries:
                self._counts[entry.text] = self._counts.get(entry.text, 0) + 1
        _log.debug("terminal.shell_history_imported path=%s entries=%d", Path(path).name, len(entries))
        return len(entries)

    def remember_history_file(self, shell: str, path: str | Path) -> None:
        """Record where a shell keeps its history so a restart can re-read it.

        Stored in the persisted ``app_setting`` table rather than in a terminal
        session row: the path belongs to the *shell*, not to any one tab.
        """
        if not path:
            return
        try:
            from ecc.data.repositories.activity import SettingsRepository

            with self.database.session() as session:
                SettingsRepository(session).set_value(
                    f"terminal.history_file.{shell}",
                    str(path),
                    category="terminal",
                    description=f"History file used by the {shell} shell",
                )
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.history_file_remember_failed shell=%s error=%s", shell, exc)

    def remembered_history_file(self, shell: str) -> str:
        """The stored history-file path for *shell*, or ``""``."""
        try:
            from ecc.data.repositories.activity import SettingsRepository

            with self.database.session() as session:
                return str(
                    SettingsRepository(session).get_value(f"terminal.history_file.{shell}", "")
                    or ""
                )
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.history_file_lookup_failed shell=%s error=%s", shell, exc)
            return ""

    def restore_from_shell_files(self, shells: list[Any]) -> dict[str, int]:
        """Import history for each shell that has one; returns counts per shell."""
        result: dict[str, int] = {}
        for spec in shells:
            if not getattr(spec, "supports_history_file", False):
                continue
            name = getattr(spec, "name", "")
            path = self.remembered_history_file(name) or getattr(spec, "path_hint", "")
            if not path:
                continue
            result[name] = self.import_shell_history(path)
        return result


def _decay(age_seconds: float) -> float:
    """Exponential recency weight with a one-week half-life."""
    if age_seconds <= 0:
        return 1.0
    import math

    return math.exp(-math.log(2.0) * age_seconds / (7 * 86400))


def _decode_history(raw: bytes) -> str:
    """Decode a shell history file, tolerating UTF-16 and bad bytes."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")  # pragma: no cover - latin-1 always wins


def _clean_history_line(line: str) -> str:
    """Normalise one history line, dropping shells' metadata fields."""
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped.startswith(": "):  # zsh extended history: ": 1699999999:0;cmd"
        _, _, remainder = stripped.partition(";")
        stripped = remainder.strip()
    if stripped.startswith("#"):  # comment line written by some shells
        return ""
    if stripped in _HISTORY_NOISE:
        return ""
    # A multi-line continuation is stored as separate records; only the tail is
    # runnable on its own, so keep the record as-is rather than guessing.
    return stripped[:2000]


__all__ = [
    "CommandHistoryService",
    "FREQUENCY_CAPACITY",
    "HistoryEntry",
    "MEMORY_CAPACITY",
    "Suggestion",
]