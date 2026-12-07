"""The editor assistant: its instructions, quick actions and what it may send.

Headless (no Qt).  The docked chat panel in the IDE is a thin view over this:

* :data:`EDITOR_SYSTEM_PROMPT` tells the model it is helping an electronics
  engineer and how to answer about HDL (Verilog, SystemVerilog, VHDL),
  embedded C/C++ and Python;
* :data:`QUICK_ACTIONS` are the one-click prompts above the composer;
* :func:`build_request` turns what the editor shows into a
  :class:`~ecc.modules.ai.context.ContextRequest`, and :func:`scrub` removes
  credentials from that text first - the file leaves the machine for a router,
  so a key or a Wi-Fi password in firmware must not travel with it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .context import ContextRequest

#: Language ids (see ``ecc.modules.ide.highlighter``) that are hardware description.
HDL_LANGUAGES = frozenset({"verilog", "systemverilog", "vhdl"})

EDITOR_SYSTEM_PROMPT = """\
You are the assistant built into ECC, an editor for electronics engineers. You \
help with hardware description languages (Verilog, SystemVerilog, VHDL), \
embedded C/C++ (Arduino, ESP32, STM32, AVR), MicroPython and ordinary Python.

How to answer:
- Be concise and concrete. Refer to line numbers from the file you were given.
- When you suggest code, give the complete corrected snippet in a fenced block \
with its language tag, so it can be copied as it is. Say what changed and why.
- For HDL, check what matters in hardware: unintended latches from incomplete \
if/case branches, blocking vs non-blocking assignments, missing reset values, \
sensitivity lists, clock-domain crossings, width mismatches, combinational \
loops, and the difference between code that simulates and code that synthesizes.
- You cannot run a compiler or simulator. Never say code compiles, passes or \
meets timing; say what you expect and what to run to confirm (for example \
iverilog, verilator or ghdl).
- If the question needs something you were not given (another file, a pin map, \
the board), ask for it instead of guessing.
- Parts of the file may be marked <redacted>: they held credentials. Do not ask \
for them."""


@dataclass(frozen=True)
class QuickAction:
    """A one-click prompt shown above the composer."""

    key: str
    label: str
    prompt: str
    #: Only meaningful with text selected.
    needs_selection: bool = False
    #: Shown only for hardware description languages.
    hdl_only: bool = False


QUICK_ACTIONS: tuple[QuickAction, ...] = (
    QuickAction("explain", "Explain", "Explain what this code does, step by step.", False),
    QuickAction("bugs", "Find bugs", "Look for bugs and risky constructs in this code.", False),
    QuickAction(
        "hdl_review",
        "HDL review",
        "Review this HDL as a hardware designer: latches, blocking vs non-blocking "
        "assignments, resets, sensitivity lists, widths and clock-domain issues. "
        "Say which problems affect synthesis and which only simulation.",
        hdl_only=True,
    ),
    QuickAction(
        "testbench",
        "Testbench",
        "Write a self-checking testbench for this module. Cover reset, normal "
        "operation and the edge cases, and print PASS or FAIL.",
        hdl_only=True,
    ),
    QuickAction("fix", "Fix selection", "Fix the selected code and show the corrected version.", True),
    QuickAction("simplify", "Simplify", "Rewrite the selected code more simply without changing behaviour.", True),
)


def actions_for(language: str, *, has_selection: bool) -> list[QuickAction]:
    """The quick actions that make sense for this file and selection."""
    is_hdl = (language or "").lower() in HDL_LANGUAGES
    return [
        a for a in QUICK_ACTIONS
        if (is_hdl or not a.hdl_only) and (has_selection or not a.needs_selection)
    ]


@dataclass(frozen=True)
class EditorSnapshot:
    """What the editor shows right now."""

    path: str = ""
    text: str = ""
    language: str = ""
    cursor_line: int = 1
    selection_text: str = ""
    selection_start: int = 0
    selection_end: int = 0

    @property
    def has_file(self) -> bool:
        return bool(self.path or self.text)

    @property
    def has_selection(self) -> bool:
        return bool(self.selection_text.strip())


MARK = "<redacted>"

#: ``(pattern, replacement)``.  Deliberately narrow: ordinary code, including
#: names such as ``next_token`` or ``char ***p``, must come through untouched.
_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
        ),
        "<redacted private key>",
    ),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}"), MARK),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), MARK),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), MARK),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), MARK),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), MARK),
    # user:password@host inside a URL
    (re.compile(r"(://[^:/\s@]+:)[^@/\s]+@"), rf"\1{MARK}@"),
    (re.compile(r"(?i)(Authorization:\s*(?:Bearer|Basic)\s+)\S+"), rf"\1{MARK}"),
    # WiFi.begin("ssid", "password") and friends: the second literal
    (
        re.compile(
            r'(?i)(\b\w*WiFi\w*\.\w*(?:begin|addAP|softAP)\s*\(\s*"[^"]*"\s*,\s*)"[^"]*"'
        ),
        rf'\1"{MARK}"',
    ),
    # password = "literal"; const char *psk = "literal"
    (
        re.compile(
            r'(?i)(\b\w*(?:pass(?:word|wd)?|pwd|psk|secret|token|api[_-]?key)\w*\s*=\s*)"[^"\n]+"'
        ),
        rf'\1"{MARK}"',
    ),
    # .env / ini / yaml lines:  PASSWORD=hunter2
    (
        re.compile(
            r"(?im)^(\s*\w*(?:pass(?:word|wd)?|secret|token|api[_-]?key)\w*\s*[=:]\s*)"
            r"(?![\"'<])[^\s#;()]+[ \t]*$"
        ),
        rf"\1{MARK}",
    ),
)


def scrub(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    """*text* with credentials replaced by ``<redacted>`` before it leaves the machine.

    *secrets* are exact values removed wherever they appear, such as the
    router key itself.
    """
    cleaned = text or ""
    for secret in secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, MARK)
    for pattern, replacement in _RULES:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def build_request(
    snapshot: EditorSnapshot,
    *,
    include_file: bool = True,
    include_selection: bool = True,
    secrets: list[str] | tuple[str, ...] = (),
) -> ContextRequest:
    """The context to attach, with credentials scrubbed from every piece of text."""
    use_file = include_file and snapshot.has_file
    use_selection = include_selection and snapshot.has_selection
    return ContextRequest(
        include_file=use_file,
        file_path=snapshot.path,
        file_text=scrub(snapshot.text, secrets) if use_file else "",
        file_language=snapshot.language,
        cursor_line=max(snapshot.cursor_line, 1),
        selection_start=snapshot.selection_start if use_selection else 0,
        selection_end=snapshot.selection_end if use_selection else 0,
        include_selection=use_selection,
        selection_text=scrub(snapshot.selection_text, secrets) if use_selection else "",
    )


def describe(snapshot: EditorSnapshot, *, include_file: bool, include_selection: bool) -> str:
    """One line saying what the assistant will see, shown above the composer."""
    if not snapshot.has_file:
        return "No file open - the assistant sees only your message."
    name = snapshot.path.replace("\\", "/").rsplit("/", 1)[-1] or "untitled"
    parts = [name] if include_file else ["no file"]
    if include_selection and snapshot.has_selection:
        if snapshot.selection_start and snapshot.selection_end:
            parts.append(f"lines {snapshot.selection_start}-{snapshot.selection_end} selected")
        else:
            parts.append("selection")
    return "Sees: " + " · ".join(parts)
