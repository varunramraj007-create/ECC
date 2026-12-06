"""Constants and text-file helpers for the IDE: encodings, line endings, checksums.

No Qt imports."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from ecc.data.repositories.projects import IGNORED_DIRS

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
