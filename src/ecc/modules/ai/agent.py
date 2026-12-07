"""The folder agent: an AI that reads the open project and proposes edits.

Headless (no Qt).  How it works:

1. The question goes to the model with a list of the project's files and the
   open file.  :data:`AGENT_SYSTEM_PROMPT` explains a small text protocol, which
   works with any model behind an OpenAI-compatible router (no function-calling
   support needed):

   * ``<read path="rtl/top.v"/>`` asks ECC for a file;
   * ``<edit path="...">`` with ``SEARCH`` / ``REPLACE`` blocks proposes a change;
   * ``<create path="...">…</create>`` proposes a new file;
   * ``<run task="build"/>`` / ``<run task="upload"/>`` asks to compile the
     firmware or flash it to the board - only offered when the folder is a
     firmware project, and only run when the user clicks Run.

2. :func:`run_agent` answers read requests itself (reading is safe), for a few
   rounds, then turns the proposed edits into :class:`FileChange` objects with a
   unified diff.  **Nothing is written** at this point.

3. The user approves each change; :func:`apply_change` writes it (refusing if
   the file changed since the proposal) and :func:`undo_change` puts it back.

4. A requested build or upload comes back as :attr:`AgentResult.run`.  The
   panel runs it only when the user approves, and a failed run goes back to
   the model with :func:`run_result_message` so it can fix its own errors.

Every file that leaves the machine is scrubbed of credentials first (see
:func:`ecc.modules.ai.assistant.scrub`), secret files are never read, and paths
outside the project folder are refused.
"""

from __future__ import annotations

import difflib
import fnmatch
import hashlib
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ecc.data.repositories.projects import IGNORED_DIRS

from .assistant import (
    EDITOR_SYSTEM_PROMPT,
    HDL_LANGUAGES,
    MARK,
    EditorSnapshot,
    QuickAction,
    build_request,
    scrub,
)

#: Largest file the agent reads in full; longer ones are cut with a note.
MAX_READ_CHARS = 60_000
#: Files answered per round, so one reply cannot pull in the whole project.
MAX_READS_PER_ROUND = 8
#: Files listed in the project map.
MAX_TREE_ENTRIES = 400
#: Model replies per question (reading rounds plus one fix-up round).
MAX_ROUNDS = 6

#: Never read or written by the agent, whatever the model asks.
SECRET_FILES = (".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12", "id_rsa*", "id_ed25519*",
                "*.keystore", "*.jks", "credentials*", "secrets.*")
ALLOWED_FILES = (".env.example", ".env.sample", ".env.template")
SKIP_DIRS = frozenset(IGNORED_DIRS | {".ecc", "cmake-build-debug", ".pio"})
ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

AGENT_SYSTEM_PROMPT = EDITOR_SYSTEM_PROMPT + """

You are working on the user's project folder. You can read its files and \
propose changes. ECC shows every change to the user as a diff and writes it \
only if they approve.

To read files, reply with read requests (up to 8 at a time) and nothing else:
<read path="rtl/top.v"/>
ECC replies with their contents. Read a file before you change it.

To change an existing file, use one block per file with one or more \
SEARCH/REPLACE pairs:
<edit path="rtl/top.v">
<<<<<<< SEARCH
lines copied exactly from the file
=======
the new lines
>>>>>>> REPLACE
</edit>
The SEARCH text must match the file exactly, including indentation, and \
appear only once - include a few unchanged lines around the change. Keep \
blocks small.

To create a new file:
<create path="sim/top_tb.v">
the whole file
</create>

Paths are relative to the project folder and use forward slashes. Never edit \
lines marked <redacted>. Outside the blocks, say briefly what you changed and \
why. If no change is needed, just answer."""

#: Added to the instructions when the open folder is a firmware project.
FIRMWARE_PROMPT = """

This folder is a firmware project: {description}
ECC can compile it and upload ("flash") it to the board, but only when the \
user clicks Run, each time. To ask, put one of these on its own line at the \
end of your reply, after any changes:
<run task="build"/>   - compile, to check the code
<run task="upload"/>  - compile and write it to the board
Ask at most once per reply, and only when it helps: after you change code, or \
when the user asks you to build or flash. ECC sends you the output when it \
fails; then fix the errors. Never say the code compiles or was uploaded until \
you have seen ECC's result - this replaces the rule that you cannot run a \
compiler, for this project only."""

#: One-click requests shown in Agent mode.
AGENT_ACTIONS: tuple[QuickAction, ...] = (
    QuickAction(
        "agent_fix", "Fix this file",
        "Find the bugs in the open file and propose fixes. Read any other files you need.",
    ),
    QuickAction(
        "agent_testbench", "Add testbench",
        "Write a self-checking testbench for the module in the open file as a new file "
        "(put it next to the other testbenches if the project has any). Cover reset, "
        "normal operation and edge cases, and print PASS or FAIL.",
        hdl_only=True,
    ),
    QuickAction(
        "agent_explain", "Explain project",
        "Read the main files and explain how this project fits together: what each part "
        "does and how they connect. Do not change anything.",
    ),
    QuickAction(
        "agent_review", "Review project",
        "Review this project for bugs and risky constructs. Read the files that matter, "
        "list the problems by file, and propose fixes for the serious ones.",
    ),
)


def agent_actions_for(language: str) -> list[QuickAction]:
    """Agent-mode quick actions that fit the open file."""
    is_hdl = (language or "").lower() in HDL_LANGUAGES
    return [a for a in AGENT_ACTIONS if is_hdl or not a.hdl_only]


_READ = re.compile(r"<read\s+path\s*=\s*[\"']([^\"']+)[\"']\s*/?>(?:\s*</read>)?", re.IGNORECASE)
_EDIT = re.compile(r"<edit\s+path\s*=\s*[\"']([^\"']+)[\"']\s*>(.*?)</edit>", re.IGNORECASE | re.DOTALL)
_CREATE = re.compile(
    r"<create\s+path\s*=\s*[\"']([^\"']+)[\"']\s*>\n?(.*?)</create>", re.IGNORECASE | re.DOTALL
)
_PAIR = re.compile(
    r"<{5,9} ?SEARCH[^\n]*\n(.*?)\n?={5,9}[ \t]*\n(.*?)\n?>{5,9} ?REPLACE", re.DOTALL
)
_RUN = re.compile(r"<run\s+task\s*=\s*[\"'](build|upload)[\"']\s*/?>(?:\s*</run>)?", re.IGNORECASE)
_FENCE = re.compile(r"^\s*```[^\n]*\n(.*?)\n?```\s*$", re.DOTALL)


class AgentError(Exception):
    """A request the agent refuses (a path outside the folder, a secret file …)."""


# ================================================================ the folder
class ProjectFolder:
    """Safe, read-mostly access to one project folder."""

    def __init__(self, root: str | Path, *, secrets: list[str] | tuple[str, ...] = ()) -> None:
        self.root = Path(root).resolve()
        self.secrets = tuple(secrets)

    @property
    def name(self) -> str:
        return self.root.name or str(self.root)

    def resolve(self, relative: str) -> Path:
        """The absolute path of *relative*, or :class:`AgentError` if it is off limits."""
        text = (relative or "").strip().replace("\\", "/")
        if not text:
            raise AgentError("empty path")
        if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
            raise AgentError(f"{text}: use a path relative to the project folder")
        target = (self.root / text).resolve()
        if target != self.root and self.root not in target.parents:
            raise AgentError(f"{text}: outside the project folder")
        parts = target.relative_to(self.root).parts
        if any(part in SKIP_DIRS for part in parts[:-1]) or ".git" in parts:
            raise AgentError(f"{text}: inside an ignored folder")
        if is_secret_file(target.name):
            raise AgentError(f"{text}: may hold credentials, so it is never read or changed")
        return target

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def files(self, limit: int = MAX_TREE_ENTRIES * 5) -> list[str]:
        """Relative paths of the files the agent may see (no ignored folders, no secrets)."""
        found: list[str] = []
        for current, dirs, names in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(names):
                if not is_secret_file(name):
                    found.append((Path(current) / name).relative_to(self.root).as_posix())
                    if len(found) >= limit:
                        return found
        return found

    def similar(self, relative: str, *, limit: int = 3) -> list[str]:
        """Files named like *relative* elsewhere in the folder (for a path that missed)."""
        wanted = PurePosixPath((relative or "").replace("\\", "/")).name.lower()
        if not wanted:
            return []
        return [f for f in self.files() if PurePosixPath(f).name.lower() == wanted][:limit]

    def tree(self, limit: int = MAX_TREE_ENTRIES) -> str:
        """The project's files, one per line, for the model to choose from."""
        lines: list[str] = []
        total = 0
        for current, dirs, files in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(files):
                if is_secret_file(name):
                    continue
                total += 1
                if len(lines) < limit:
                    path = Path(current) / name
                    try:
                        size = path.stat().st_size
                    except OSError:
                        continue
                    lines.append(f"{self.relative(path)}  ({_size(size)})")
        if total > limit:
            lines.append(f"... and {total - limit} more files")
        return "\n".join(lines) or "(the folder is empty)"

    def read(self, relative: str, *, limit: int = MAX_READ_CHARS) -> str:
        """The scrubbed text of a file, as the model will see it."""
        path = self.resolve(relative)
        if not path.is_file():
            raise AgentError(f"{relative}: no such file")
        text, _encoding = read_text(path)
        cleaned = scrub(text, self.secrets)
        if len(cleaned) > limit:
            cleaned = cleaned[:limit] + f"\n... (cut: the file has {len(text):,} characters)"
        return cleaned


def is_secret_file(name: str) -> bool:
    if name in ALLOWED_FILES:
        return False
    return any(fnmatch.fnmatch(name.lower(), pattern) for pattern in SECRET_FILES)


def read_text(path: Path) -> tuple[str, str]:
    """``(text, encoding)``; :class:`AgentError` for binary or unreadable files."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise AgentError(f"{path.name}: cannot be read ({exc.strerror or exc})") from exc
    if b"\0" in data[:8192]:
        raise AgentError(f"{path.name}: binary file")
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AgentError(f"{path.name}: unknown text encoding")  # pragma: no cover - latin-1 decodes all


def _size(size: int) -> str:
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} KB"


# ============================================================ the protocol
@dataclass(frozen=True)
class EditBlock:
    search: str
    replace: str


@dataclass(frozen=True)
class ProposedEdit:
    """What the model asked for, before it is checked against the files."""

    path: str
    kind: str  # "edit" or "create"
    blocks: tuple[EditBlock, ...] = ()
    content: str = ""


@dataclass(frozen=True)
class Reply:
    """A model reply split into its parts."""

    text: str
    reads: tuple[str, ...]
    edits: tuple[ProposedEdit, ...]
    #: Blocks that could not be parsed, as messages for the model.
    problems: tuple[str, ...] = ()
    #: Firmware tasks asked for, in order ("build" / "upload").
    runs: tuple[str, ...] = ()

    @property
    def run(self) -> str:
        """The task to offer: an upload includes the build, so it wins."""
        return "upload" if "upload" in self.runs else ("build" if self.runs else "")


def parse_reply(text: str) -> Reply:
    """Find the read requests and proposed edits in a model reply."""
    text = text or ""
    reads: list[str] = []
    for match in _READ.finditer(text):
        path = match.group(1).strip()
        if path and path not in reads:
            reads.append(path)
    edits: list[ProposedEdit] = []
    problems: list[str] = []
    for match in _EDIT.finditer(text):
        path, body = match.group(1).strip(), match.group(2)
        blocks = tuple(EditBlock(s, r) for s, r in _PAIR.findall(body))
        if blocks:
            edits.append(ProposedEdit(path, "edit", blocks))
        else:
            problems.append(f"{path}: the edit block has no SEARCH/REPLACE pair")
    for match in _CREATE.finditer(text):
        content = match.group(2)
        fenced = _FENCE.match(content)
        if fenced:
            content = fenced.group(1)
        content = content.rstrip("\n") + "\n" if content.strip() else ""
        edits.append(ProposedEdit(match.group(1).strip(), "create", content=content))
    runs = tuple(match.group(1).lower() for match in _RUN.finditer(text))
    return Reply(text, tuple(reads), tuple(edits), tuple(problems), runs)


def trim_after_reads(text: str) -> str:
    """A reply that asks for files ends with those requests.

    Weaker models carry on after ``<read .../>``: they imagine ECC's answer
    ("ECC replies with its contents. Let's assume..."), then edit or ask to
    build on the strength of it.  Everything after the first run of read
    requests is dropped, so only real file contents are ever acted on.
    """
    text = text or ""
    first = _READ.search(text)
    if first is None:
        return text
    end = first.end()
    while True:
        gap = len(text) - end - len(text[end:].lstrip())
        following = _READ.match(text, end + gap)
        if following is None:
            return text[:end]
        end = following.end()


def visible_text(text: str) -> str:
    """The reply as the user should read it: tags replaced by short notes."""
    text = trim_after_reads(text or "")
    shown = _READ.sub(lambda m: f"*(reading `{m.group(1).strip()}`)*", text)
    shown = _EDIT.sub(lambda m: f"*(proposed change to `{m.group(1).strip()}` - see below)*", shown)
    shown = _CREATE.sub(lambda m: f"*(proposed new file `{m.group(1).strip()}` - see below)*", shown)
    shown = _RUN.sub(
        lambda m: "*(asks to build and upload - see below)*" if m.group(1).lower() == "upload"
        else "*(asks to build - see below)*",
        shown,
    )
    return re.sub(r"\n{3,}", "\n\n", shown).strip()


# =============================================================== the changes
@dataclass
class FileChange:
    """One proposed change, ready to show as a diff and to apply."""

    path: str  # relative, forward slashes
    kind: str  # "edit" or "create"
    before: str  # "" for a new file
    after: str
    encoding: str = "utf-8"
    newline: str = "\n"
    status: str = "proposed"  # proposed / applied / rejected / undone

    @property
    def diff(self) -> str:
        before = self.before.splitlines(keepends=True)
        after = self.after.splitlines(keepends=True)
        name = self.path
        lines = difflib.unified_diff(
            before, after, fromfile=f"a/{name}" if self.kind == "edit" else "/dev/null",
            tofile=f"b/{name}", n=3,
        )
        return "".join(line if line.endswith("\n") else line + "\n" for line in lines)

    @property
    def counts(self) -> tuple[int, int]:
        """``(added, removed)`` lines."""
        added = removed = 0
        for line in self.diff.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        return added, removed


def prepare_changes(
    folder: ProjectFolder, edits: tuple[ProposedEdit, ...] | list[ProposedEdit]
) -> tuple[list[FileChange], list[str]]:
    """Check proposed edits against the files on disk.

    Returns the changes that can be applied and, for the rest, messages that
    say why (to send back to the model).  Several edits to one file are
    combined into one change.
    """
    changes: dict[str, FileChange] = {}
    problems: list[str] = []
    for edit in edits:
        try:
            path = folder.resolve(edit.path)
            relative = folder.relative(path)
            if edit.kind == "create":
                if MARK in edit.content:
                    raise AgentError(f"{relative}: the new file contains {MARK}")
                if path.exists() or relative in changes:
                    raise AgentError(f"{relative}: already exists - use an edit block instead")
                changes[relative] = FileChange(relative, "create", "", edit.content)
                continue
            if relative in changes:
                change = changes[relative]
            else:
                if not path.is_file():
                    raise AgentError(f"{relative}: no such file (use a create block for new files)")
                raw, encoding = read_text(path)
                newline = "\r\n" if "\r\n" in raw else "\n"
                text = raw.replace("\r\n", "\n")
                change = FileChange(relative, "edit", text, text, encoding, newline)
            updated = change.after
            for block in edit.blocks:
                updated = _apply_block(relative, updated, block)
            change.after = updated
            changes[relative] = change
        except AgentError as exc:
            problems.append(str(exc))
    ready = [c for c in changes.values() if c.after != c.before]
    return ready, problems


def _apply_block(path: str, text: str, block: EditBlock) -> str:
    search = block.search.replace("\r\n", "\n")
    replace = block.replace.replace("\r\n", "\n")
    if MARK in search or MARK in replace:
        raise AgentError(f"{path}: lines marked {MARK} hold credentials and cannot be edited")
    if not search.strip():
        raise AgentError(f"{path}: a SEARCH section is empty - copy the lines to replace")
    count = text.count(search)
    if count > 1:
        raise AgentError(f"{path}: the SEARCH text appears {count} times - include more lines")
    if count == 1:
        start = text.index(search)
        end = start + len(search)
    else:
        # Models often get trailing spaces or the final newline wrong; match per line.
        found = _loose_find(text, search)
        if found is None:
            first = search.strip().splitlines()[0][:60]
            raise AgentError(
                f"{path}: SEARCH text not found (starting {first!r}) - read the file again"
            )
        start, end = found
    if not replace and text[end:end + 1] == "\n":
        end += 1  # deleting lines: take their line break too
    return text[:start] + replace + text[end:]


def _loose_find(text: str, search: str) -> tuple[int, int] | None:
    """Find *search* ignoring trailing whitespace; ``(start, end)`` if exactly once."""
    lines = text.split("\n")
    wanted = [line.rstrip() for line in search.strip("\n").split("\n")]
    hits: list[int] = []
    for i in range(len(lines) - len(wanted) + 1):
        if all(lines[i + j].rstrip() == wanted[j] for j in range(len(wanted))):
            hits.append(i)
    if len(hits) != 1:
        return None
    i = hits[0]
    start = sum(len(line) + 1 for line in lines[:i])
    end = start + sum(len(line) + 1 for line in lines[i : i + len(wanted)]) - 1
    return start, end


# ================================================================ apply/undo
def _checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _current(folder: ProjectFolder, change: FileChange) -> str | None:
    """The file's text now (LF line endings), or ``None`` if it does not exist."""
    path = folder.resolve(change.path)
    if not path.exists():
        return None
    return read_text(path)[0].replace("\r\n", "\n")


def _write(path: Path, text: str, change: FileChange) -> None:
    data = text.replace("\n", change.newline) if change.newline != "\n" else text
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding=change.encoding, newline="") as stream:
            stream.write(data)
        os.replace(temp, path)
    except OSError as exc:
        Path(temp).unlink(missing_ok=True)
        raise AgentError(f"{change.path}: could not be written ({exc.strerror or exc})") from exc


def apply_change(folder: ProjectFolder, change: FileChange) -> None:
    """Write an approved change; refuses if the file changed since it was proposed."""
    if change.status == "applied":
        return
    current = _current(folder, change)
    if change.kind == "create":
        if current is not None:
            raise AgentError(f"{change.path}: a file with this name now exists")
    elif current is None:
        raise AgentError(f"{change.path}: the file was deleted")
    elif _checksum(current) != _checksum(change.before):
        raise AgentError(f"{change.path}: the file changed since this was proposed - ask again")
    _write(folder.resolve(change.path), change.after, change)
    change.status = "applied"


def undo_change(folder: ProjectFolder, change: FileChange) -> None:
    """Put the file back as it was; refuses if it was edited after the change."""
    if change.status != "applied":
        return
    path = folder.resolve(change.path)
    current = _current(folder, change)
    if current is None or _checksum(current) != _checksum(change.after):
        raise AgentError(f"{change.path}: the file was changed after this edit - undo it by hand")
    if change.kind == "create":
        path.unlink()
    else:
        _write(path, change.before, change)
    change.status = "undone"


# ================================================================== the loop
@dataclass
class AgentResult:
    """What one question to the agent produced."""

    text: str = ""
    changes: list[FileChange] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    rounds: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    finish_reason: str = "stop"
    error: str = ""
    #: A firmware task the model asked for ("build" / "upload"), to approve.
    run: str = ""

    @property
    def ok(self) -> bool:
        return self.finish_reason == "stop"


def system_prompt(firmware: str = "") -> str:
    """The agent's instructions, with the firmware part when there is a project."""
    if not firmware:
        return AGENT_SYSTEM_PROMPT
    return AGENT_SYSTEM_PROMPT + FIRMWARE_PROMPT.format(description=firmware.strip())


def run_result_message(task: str, report: str, *, ok: bool) -> str:
    """What the model is told after the user ran the build it asked for."""
    verb = "upload" if task == "upload" else "build"
    if ok:
        return f"ECC ran the {verb} you asked for and it succeeded.\n\n{report.strip()}"
    return (
        f"ECC ran the {verb} you asked for and it failed.\n\n{report.strip()}\n\n"
        "Fix the cause: read the files you need and propose the changes. If the problem "
        "is outside the code (wiring, port, drivers, a missing tool), say what the user "
        f"should do instead. Ask for another {verb} once your changes are ready."
    )


def first_message(question: str, folder: ProjectFolder) -> str:
    """The question plus the project map, as sent in the first round."""
    return (
        f"{question.strip()}\n\n---\nThe open project folder is called {folder.name}. Its files, "
        "with paths relative to that folder - use them exactly as listed, without "
        f"{folder.name}/ in front:\n{folder.tree()}"
    )


def files_message(folder: ProjectFolder, paths: list[str]) -> tuple[str, list[str]]:
    """The contents of the requested files, and the paths actually read."""
    parts: list[str] = []
    done: list[str] = []
    for relative in paths[:MAX_READS_PER_ROUND]:
        try:
            text = folder.read(relative)
            name = folder.relative(folder.resolve(relative))
            parts.append(f"=== {name} ===\n```\n{text}\n```")
            done.append(name)
        except AgentError as exc:
            asked = relative.strip().replace("\\", "/")
            others = [p for p in folder.similar(relative) if p != asked]
            hint = (" - did you mean " + " or ".join(f"`{p}`" for p in others) + "?") if others else ""
            parts.append(f"=== {relative} ===\n(not available: {exc}{hint})")
    if len(paths) > MAX_READS_PER_ROUND:
        parts.append(f"(only the first {MAX_READS_PER_ROUND} files were read; ask for the rest next)")
    return "Here are the files you asked for.\n\n" + "\n\n".join(parts), done


def run_agent(
    send: Callable[..., Any],
    folder: ProjectFolder,
    question: str,
    *,
    snapshot: EditorSnapshot | None = None,
    on_step: Callable[[str, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    max_rounds: int = MAX_ROUNDS,
    firmware: str = "",
    follow_up: bool = False,
) -> AgentResult:
    """Answer *question* about *folder*, reading files as the model asks.

    *send* is ``AIService.send`` bound to one conversation:
    ``send(text, context=..., system=...)`` returning a ``CompletionResult``.
    *on_step(kind, detail)* reports progress (``"read"``, ``"thinking"``,
    ``"retry"``).  Nothing is written to disk.

    *firmware* describes the folder's firmware project (board, port, tool);
    when given, the model may ask to build or upload (:attr:`AgentResult.run`),
    and without it such requests are ignored.  *follow_up* sends *question* as
    it is, without the file list - for continuing the same conversation, such
    as reporting a build's result.
    """
    step = on_step or (lambda _kind, _detail: None)
    stop = should_stop or (lambda: False)
    result = AgentResult()
    context = build_request(snapshot, secrets=folder.secrets) if snapshot and snapshot.has_file else None
    message = question.strip() if follow_up else first_message(question, folder)
    system = system_prompt(firmware)
    texts: list[str] = []
    changes: dict[str, FileChange] = {}
    retried = False
    while result.rounds < max_rounds:
        step("thinking", f"round {result.rounds + 1}")
        reply = send(message, context=context, system=system)
        context = None  # the open file goes with the first message only
        result.rounds += 1
        result.tokens_in += int(getattr(reply, "tokens_in", 0) or 0)
        result.tokens_out += int(getattr(reply, "tokens_out", 0) or 0)
        finish = str(getattr(reply, "finish_reason", "stop") or "stop")
        if finish in ("error", "cancelled"):
            result.finish_reason = finish
            result.error = str(getattr(reply, "error", "") or finish)
            break
        parsed = parse_reply(trim_after_reads(str(getattr(reply, "text", "") or "")))
        shown = visible_text(parsed.text)
        if shown:
            texts.append(shown)
        ready, problems = prepare_changes(folder, parsed.edits)
        for change in ready:
            changes[change.path] = change
        if parsed.run and firmware and not parsed.reads:
            # a build asked for before the model has seen the files is premature
            result.run = parsed.run
        problems = list(parsed.problems) + problems
        if stop():
            result.finish_reason = "cancelled"
            break
        if parsed.reads and result.rounds < max_rounds:
            step("read", ", ".join(parsed.reads[:MAX_READS_PER_ROUND]))
            message, done = files_message(folder, list(parsed.reads))
            result.reads.extend(p for p in done if p not in result.reads)
            if problems:
                message += "\n\nThese proposed changes could not be used:\n- " + "\n- ".join(problems)
            continue
        if problems and not retried and result.rounds < max_rounds:
            retried = True
            step("retry", f"{len(problems)} change(s) did not match")
            message = (
                "These proposed changes could not be used:\n- " + "\n- ".join(problems)
                + "\nSend corrected blocks for just these (read the files again if needed)."
            )
            continue
        result.problems = problems
        break
    result.text = "\n\n".join(texts)
    result.changes = list(changes.values())
    return result


__all__ = [
    "AGENT_ACTIONS",
    "AGENT_SYSTEM_PROMPT",
    "FIRMWARE_PROMPT",
    "MAX_ROUNDS",
    "AgentError",
    "AgentResult",
    "agent_actions_for",
    "EditBlock",
    "FileChange",
    "ProjectFolder",
    "ProposedEdit",
    "Reply",
    "apply_change",
    "files_message",
    "first_message",
    "is_secret_file",
    "parse_reply",
    "prepare_changes",
    "read_text",
    "run_agent",
    "run_result_message",
    "system_prompt",
    "undo_change",
    "visible_text",
]
