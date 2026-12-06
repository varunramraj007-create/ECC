"""Context assembly for the AI assistant.

What gets sent with a prompt
---------------------------
ECC knows things the model cannot see: the file in the editor, the selection,
the last forty lines of the terminal, the working-tree diff, the traceback the
runner just printed, the tail of a serial log, the last CV detections, the DSA
problem on screen and the learning material being studied.  Every one of those
is *opt-in* through :class:`ContextRequest` - nothing is attached implicitly,
because silently shipping a 4,000-line log costs tokens and leaks whatever was
on the user's screen.

Priority order
--------------
:meth:`ContextBuilder.build` honours the declared order, not the order the UI
happened to toggle boxes in:

``active file`` -> ``selection`` -> ``last error`` -> ``git`` -> ``terminal``
-> ``serial`` -> ``cv`` -> ``dsa`` -> ``learning``

When the total would overflow the model's window, whole *sources* are dropped
from the bottom up and a single trailing marker names exactly what was left
out and why.  A silently truncated prompt is worse than a missing one, so the
model is told.

No Qt, no network: this module only turns a request into a string.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from typing import Any

from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

#: Characters per token.  4 is the standard rough English average and matches
#: the approximation :meth:`MessageRepository.context_window` already uses, so
#: the budget maths is consistent across the module.
CHARS_PER_TOKEN = 4

#: Headroom always left for the model's reply.
REPLY_RESERVE = 1_024

#: Never attach fewer than this many tokens of a single source, however tight
#: the budget - a half-shown traceback teaches the model nothing.
MIN_SOURCE_TOKENS = 64

#: Cap on a single source, so one 50,000-line log cannot eat the whole window.
MAX_SOURCE_TOKENS = 8_000


def estimate_tokens(text: str) -> int:
    """Approximate token count of *text*.

    Deliberately cheap and deterministic: no tokenizer is loaded, because the
    only thing the number feeds is a budget, and a budget does not need to be
    exact - it needs to be consistent and instant.
    """
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


# ======================================================================= items


@dataclass
class ContextItem:
    """One assembled piece of context, tagged with where it came from."""

    kind: str
    label: str
    text: str = ""
    tokens: int = 0
    #: True when the source had to be shortened to fit its own slice.
    truncated: bool = False
    #: Where the text came from, e.g. ``"main.py"`` or ``"COM3"``.
    origin: str = ""

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = estimate_tokens(self.text)

    @property
    def empty(self) -> bool:
        return not self.text.strip()

    def render(self) -> str:
        """The block as it appears inside the prompt."""
        if self.empty:
            return ""
        header = f"### {self.label}"
        if self.origin:
            header += f"  ({self.origin})"
        if self.truncated:
            header += "  [shortened]"
        return f"{header}\n```\n{self.text.rstrip()}\n```"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "origin": self.origin,
            "tokens": self.tokens,
            "truncated": self.truncated,
            "chars": len(self.text),
        }


# ===================================================================== request


@dataclass
class ContextRequest:
    """Which sources to attach, and what is in them.

    Every source is opt-in.  ``include_*`` is the switch; the remaining fields
    of that pair hold the payload the view collected.
    """

    # ---- active file ------------------------------------------------------
    include_file: bool = False
    file_path: str = ""
    file_text: str = ""
    file_language: str = ""
    #: Cursor line; the window is centred on the selection or this line.
    cursor_line: int = 1
    #: Lines of the file kept around the anchor.
    max_lines: int = 120
    #: 1-based inclusive line range of the user's selection, if any.
    selection_start: int = 0
    selection_end: int = 0

    # ---- selection --------------------------------------------------------
    include_selection: bool = False
    selection_text: str = ""

    # ---- terminal ---------------------------------------------------------
    include_terminal: bool = False
    terminal_output: str = ""
    terminal_lines: int = 40
    terminal_command: str = ""

    # ---- git --------------------------------------------------------------
    include_git: bool = False
    git_status: str = ""
    git_diff: str = ""
    git_branch: str = ""
    git_diff_context: int = 3

    # ---- last error -------------------------------------------------------
    include_error: bool = False
    error_text: str = ""
    error_source: str = ""

    # ---- embedded ---------------------------------------------------------
    include_serial: bool = False
    serial_log: str = ""
    serial_lines: int = 60
    serial_port: str = ""

    # ---- computer vision --------------------------------------------------
    include_cv: bool = False
    cv_detections: str = ""
    cv_stats: str = ""
    cv_pipeline: str = ""

    # ---- DSA --------------------------------------------------------------
    include_dsa: bool = False
    dsa_problem: str = ""
    dsa_constraints: str = ""
    dsa_language: str = ""

    # ---- learning ---------------------------------------------------------
    include_learning: bool = False
    learning_material: str = ""
    learning_subject: str = ""

    #: Per-request budget; ``0`` means "use the model's window minus a reserve".
    max_tokens: int = 0
    #: Anything the caller wants recorded in the message's context snapshot.
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- helpers
    def enabled_sources(self) -> list[str]:
        """The source ids whose switch is on, in declaration order."""
        return [f.name for f in fields(self) if f.name.startswith("include_") and getattr(self, f.name)]

    def is_empty(self) -> bool:
        return not self.enabled_sources()

    def source_payload(self, kind: str) -> str:
        """Raw text configured for one source (empty when not enabled)."""
        mapping = {
            "file": self.file_text,
            "selection": self.selection_text,
            "terminal": self.terminal_output,
            "git": "\n".join(part for part in (self.git_status, self.git_diff) if part),
            "error": self.error_text,
            "serial": self.serial_log,
            "cv": "\n".join(part for part in (self.cv_detections, self.cv_stats) if part),
            "dsa": "\n".join(part for part in (self.dsa_problem, self.dsa_constraints) if part),
            "learning": self.learning_material,
        }
        if not self._includes(kind):
            return ""
        return mapping.get(kind, "")

    def _includes(self, kind: str) -> bool:
        return bool(getattr(self, f"include_{kind}", False))

    def to_dict(self) -> dict[str, Any]:
        """Snapshot stored on the message row - flags only, never the payload."""
        return {
            "sources": self.enabled_sources(),
            "max_lines": self.max_lines,
            "max_tokens": self.max_tokens,
            "terminal_lines": self.terminal_lines,
            "serial_lines": self.serial_lines,
            "file": self.file_path,
            **({"extra": dict(self.extra)} if self.extra else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextRequest:
        """Rebuild a request from :meth:`to_dict` output (flags and limits only)."""
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (data or {}).items() if k in allowed})


# ====================================================================== result


@dataclass
class AssembledContext:
    """The clipped context plus a full account of what was dropped."""

    text: str = ""
    items: list[ContextItem] = field(default_factory=list)
    tokens: int = 0
    limit: int = 0
    dropped: list[str] = field(default_factory=list)
    budget: int = 0

    @property
    def empty(self) -> bool:
        return not self.items

    @property
    def kinds(self) -> list[str]:
        return [item.kind for item in self.items]

    def item(self, kind: str) -> ContextItem | None:
        return next((i for i in self.items if i.kind == kind), None)

    @property
    def marker(self) -> str:
        """The trailing note naming dropped sources, or ``""``."""
        if not self.dropped:
            return ""
        listed = ", ".join(self.dropped)
        return (
            f"> **ECC context note:** {len(self.dropped)} source(s) were dropped to fit "
            f"the {self.limit:,}-token window of the selected model: {listed}. "
            "Re-ask for one of them explicitly, or pick a larger model, to include it."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "limit": self.limit,
            "dropped": list(self.dropped),
            "items": [item.to_dict() for item in self.items],
        }


# ===================================================================== builder

#: Declaration order doubles as priority: earlier wins when the budget is tight.
SOURCE_ORDER: tuple[str, ...] = (
    "file",
    "selection",
    "error",
    "git",
    "terminal",
    "serial",
    "cv",
    "dsa",
    "learning",
)

SOURCE_LABELS: dict[str, str] = {
    "file": "Active file",
    "selection": "Selected text",
    "terminal": "Terminal output",
    "git": "Git state",
    "error": "Last error",
    "serial": "Serial log",
    "cv": "Computer vision results",
    "dsa": "DSA problem",
    "learning": "Learning material",
}


class ContextBuilder:
    """Turns a :class:`ContextRequest` into a budgeted, labelled prompt block."""

    def __init__(
        self,
        *,
        reply_reserve: int = REPLY_RESERVE,
        max_source_tokens: int = MAX_SOURCE_TOKENS,
        min_source_tokens: int = MIN_SOURCE_TOKENS,
    ) -> None:
        self.reply_reserve = max(0, int(reply_reserve))
        self.max_source_tokens = max(1, int(max_source_tokens))
        self.min_source_tokens = max(1, int(min_source_tokens))

    def _window_budget(self, window: int) -> int:
        """How much of *window* the context may claim.

        The reply reserve is honoured, but a window smaller than the reserve
        still gets a usable share - clamping to zero would leave the model with
        no context at all on a small local model, which is never the intent.
        """
        if window <= 0:
            return max(self.reply_reserve, self.min_source_tokens)
        return max(window - self.reply_reserve, window // 2, self.min_source_tokens)

    # ------------------------------------------------------------- assembly
    def build(
        self,
        request: ContextRequest,
        *,
        context_window: int = 0,
        budget: int = 0,
    ) -> AssembledContext:
        """Assemble, clip and label the context.

        *context_window* is the model's window; *budget* overrides the total the
        caller is willing to spend (history usually already owns part of it).
        """
        window = int(context_window or 0)
        limit = int(budget or request.max_tokens or 0) or self._window_budget(window)
        limit = max(limit, self.min_source_tokens)

        candidates = [
            item for item in self._collect(request) if not item.empty
        ]
        assembled = self._fit(candidates, limit)
        used = sum(item.tokens for item in assembled)
        text = "\n\n".join(block for block in (item.render() for item in assembled) if block)
        result = AssembledContext(
            text=text,
            items=assembled,
            tokens=used,
            limit=limit,
            dropped=[item.label for item in candidates[len(assembled) :]],
            budget=limit,
        )
        if result.dropped:
            # The marker rides on the end of the text *and* on the object, so a
            # caller that renders its own layout can still show it.
            result.text = f"{text}\n\n{result.marker}" if text else result.marker
        _log.debug(
            "context.built sources=%s tokens=%d limit=%d dropped=%d",
            result.kinds, used, limit, len(result.dropped),
        )
        return result

    def prompt(
        self,
        request: ContextRequest,
        *,
        question: str = "",
        context_window: int = 0,
        budget: int = 0,
    ) -> str:
        """The full user message: question first, then the context block.

        The question leads so the model's attention lands on it first even when
        the context is long.
        """
        assembled = self.build(request, context_window=context_window, budget=budget)
        if not assembled.text:
            return question.strip()
        header = "Context captured by the Engineering Command Center:"
        body = f"{header}\n\n{assembled.text}"
        if not question.strip():
            return body
        return f"{question.strip()}\n\n---\n\n{body}"

    def total_tokens(self, request: ContextRequest) -> int:
        """Token cost of the request's sources *before* any clipping."""
        return sum(item.tokens for item in self._collect(request) if not item.empty)

    # ----------------------------------------------------------- collection
    def _collect(self, request: ContextRequest) -> list[ContextItem]:
        """One :class:`ContextItem` per enabled source, in priority order."""
        items: list[ContextItem] = []
        for kind in SOURCE_ORDER:
            if not request._includes(kind):
                continue
            item = getattr(self, f"_{kind}_item", lambda _r: None)(request)
            if item is not None and not item.empty:
                items.append(item)
        for name, text in sorted((request.extra or {}).items()):
            # Extra sources are appended last: they are additive, never
            # displacing the structured ones the module knows how to label.
            item = ContextItem(kind=name, label=f"Extra context: {name}", text=str(text))
            if not item.empty:
                items.append(item)
        return items

    def _slice(self, text: str, max_tokens: int) -> tuple[str, bool]:
        """Clip *text* to *max_tokens*, keeping the head and tail."""
        if estimate_tokens(text) <= max_tokens:
            return text, False
        budget_chars = max(1, max_tokens * CHARS_PER_TOKEN)
        if len(text) <= budget_chars:
            return text, False
        head = budget_chars * 2 // 3
        tail = budget_chars - head
        omitted = len(text) - budget_chars
        return (
            f"{text[:head]}\n\n... [{omitted:,} characters omitted] ...\n\n{text[-tail:]}",
            True,
        )

    def _fit(self, candidates: list[ContextItem], limit: int) -> list[ContextItem]:
        """Take sources in priority order until the budget is exhausted."""
        kept: list[ContextItem] = []
        used = 0
        for index, item in enumerate(candidates):
            remaining = limit - used
            if remaining <= 0:
                break
            per_source = min(self.max_source_tokens, remaining)
            if index == 0:
                # The highest-priority source is never dropped entirely; it is
                # shortened instead, because a window on the file the user is
                # editing is the single most valuable thing we can send.
                per_source = min(self.max_source_tokens, max(remaining, self.min_source_tokens))
            text, truncated = self._slice(item.text, per_source)
            clipped = ContextItem(
                kind=item.kind,
                label=item.label,
                text=text,
                origin=item.origin,
                truncated=truncated or item.truncated,
            )
            kept.append(clipped)
            used += clipped.tokens
        return kept

    # ------------------------------------------------------------- sources
    def _file_item(self, request: ContextRequest) -> ContextItem | None:
        text = request.file_text or ""
        if not text.strip():
            return None
        window = max(1, int(request.max_lines))
        anchor = request.selection_start or request.cursor_line or 1
        excerpt, start_line, total = _line_window(text, anchor, window)
        truncated = start_line > 1 or (start_line - 1 + _count(excerpt)) < total
        suffix = f" lines {start_line}-{start_line + _count(excerpt) - 1} of {total}"
        return ContextItem(
            kind="file",
            label=f"Active file: {request.file_path or 'buffer'}",
            text=excerpt,
            origin=request.file_language or suffix.strip(),
            truncated=truncated,
        )

    def _selection_item(self, request: ContextRequest) -> ContextItem | None:
        if not request.selection_text.strip():
            return None
        text, truncated = self._slice(request.selection_text, self.max_source_tokens)
        origin = ""
        if request.selection_start and request.selection_end:
            origin = f"lines {request.selection_start}-{request.selection_end}"
        elif request.file_path:
            origin = request.file_path
        return ContextItem(
            kind="selection",
            label="Selected text",
            text=text,
            origin=origin,
            truncated=truncated,
        )

    def _error_item(self, request: ContextRequest) -> ContextItem | None:
        if not request.error_text.strip():
            return None
        text, truncated = self._slice(request.error_text, self.max_source_tokens)
        return ContextItem(
            kind="error",
            label="Last error / traceback",
            text=text,
            origin=request.error_source,
            truncated=truncated,
        )

    def _git_item(self, request: ContextRequest) -> ContextItem | None:
        parts: list[str] = []
        head = request.git_branch.strip()
        if head:
            parts.append(f"branch: {head}")
        if request.git_status.strip():
            parts.append(f"status:\n{request.git_status.strip()}")
        if request.git_diff.strip():
            parts.append(f"diff (-U{max(0, int(request.git_diff_context))}):\n{request.git_diff.strip()}")
        if not parts:
            return None
        text, truncated = self._slice("\n\n".join(parts), self.max_source_tokens)
        return ContextItem(kind="git", label="Git state", text=text, truncated=truncated)

    def _terminal_item(self, request: ContextRequest) -> ContextItem | None:
        if not request.terminal_output.strip():
            return None
        text = _tail(request.terminal_output, max(1, int(request.terminal_lines)))
        if request.terminal_command.strip():
            text = f"$ {request.terminal_command.strip()}\n{text}"
        body, truncated = self._slice(text, self.max_source_tokens)
        return ContextItem(
            kind="terminal",
            label="Terminal output (last lines)",
            text=body,
            truncated=truncated,
        )

    def _serial_item(self, request: ContextRequest) -> ContextItem | None:
        if not request.serial_log.strip():
            return None
        text = _tail(request.serial_log, max(1, int(request.serial_lines)))
        body, truncated = self._slice(text, self.max_source_tokens)
        return ContextItem(
            kind="serial",
            label="Serial log tail",
            text=body,
            origin=request.serial_port,
            truncated=truncated,
        )

    def _cv_item(self, request: ContextRequest) -> ContextItem | None:
        parts = []
        if request.cv_pipeline.strip():
            parts.append(f"pipeline: {request.cv_pipeline.strip()}")
        if request.cv_detections.strip():
            parts.append(f"detections:\n{request.cv_detections.strip()}")
        if request.cv_stats.strip():
            parts.append(f"stats:\n{request.cv_stats.strip()}")
        if not parts:
            return None
        text, truncated = self._slice("\n\n".join(parts), self.max_source_tokens)
        return ContextItem(kind="cv", label="Computer vision results", text=text, truncated=truncated)

    def _dsa_item(self, request: ContextRequest) -> ContextItem | None:
        parts = []
        if request.dsa_problem.strip():
            parts.append(request.dsa_problem.strip())
        if request.dsa_constraints.strip():
            parts.append(f"Constraints: {request.dsa_constraints.strip()}")
        if not parts:
            return None
        text, truncated = self._slice("\n\n".join(parts), self.max_source_tokens)
        return ContextItem(
            kind="dsa",
            label="Problem statement",
            text=text,
            origin=request.dsa_language,
            truncated=truncated,
        )

    def _learning_item(self, request: ContextRequest) -> ContextItem | None:
        if not request.learning_material.strip():
            return None
        text, truncated = self._slice(request.learning_material, self.max_source_tokens)
        return ContextItem(
            kind="learning",
            label="Learning material",
            text=text,
            origin=request.learning_subject,
            truncated=truncated,
        )


# ====================================================================== helpers


def _count(text: str) -> int:
    return len(text.splitlines()) or (1 if text else 0)


def _tail(text: str, lines: int) -> str:
    """The last *lines* lines of *text*."""
    kept = text.splitlines()[-lines:]
    if len(text.splitlines()) <= lines:
        return text
    return "\n".join(["... [earlier output omitted]", *kept])


def _line_window(text: str, anchor: int, window: int) -> tuple[str, int, int]:
    """``window`` lines centred on ``anchor`` (1-based).

    Returns ``(excerpt, first_line_number, total_lines)``.  The anchor is biased
    forward: when the selection sits at the top of the window, the remainder is
    filled with context below rather than above, because the reader is looking
    at what comes *after* the cursor.
    """
    lines = text.splitlines()
    total = len(lines)
    if total <= window:
        return text, 1, total
    centre = max(1, min(int(anchor), total))
    start = max(1, centre - window // 2)
    end = min(total, start + window - 1)
    start = max(1, end - window + 1)
    return "\n".join(lines[start - 1 : end]), start, total


def sources_for_labels(kinds: Iterable[str]) -> list[str]:
    """Human labels for a list of source ids, in priority order."""
    wanted = {str(k) for k in kinds}
    return [SOURCE_LABELS[k] for k in SOURCE_ORDER if k in wanted and k in SOURCE_LABELS]


__all__ = [
    "CHARS_PER_TOKEN",
    "MAX_SOURCE_TOKENS",
    "MIN_SOURCE_TOKENS",
    "REPLY_RESERVE",
    "SOURCE_LABELS",
    "SOURCE_ORDER",
    "AssembledContext",
    "ContextBuilder",
    "ContextItem",
    "ContextRequest",
    "estimate_tokens",
    "sources_for_labels",
]