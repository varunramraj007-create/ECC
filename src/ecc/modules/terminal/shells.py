"""Platform shell abstraction.

ECC does not embed a terminal emulator; it *spawns real shells*.  That keeps
behaviour identical to what the user already knows, supports PowerShell
pipelines natively, and means every shell the machine has is automatically
available.

Detection
---------
:func:`available_shells` verifies each candidate by actually running a trivial
probe command.  ``shutil.which`` is not enough: a stale PATH entry, a Store stub
or a WSL binary with no installed distribution all resolve to something that
cannot run anything.

Prompting
---------
This service is a *dispatcher*, not an interactive shell: every command is
handed to the shell in non-interactive mode via its ``-c``/``-Command`` form.
The session's working directory is therefore real process state (each command
is a fresh child started in the tracked ``cwd``) rather than shell state.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import ToolNotFoundError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

IS_WINDOWS = os.name == "nt"

#: Probe timeout.  A working shell answers in milliseconds; WSL is the slow one.
PROBE_TIMEOUT = 8.0

#: marker echoed by every probe so a shell that starts but prints nothing fails.
PROBE_TOKEN = "ecc-probe-ok"


@dataclass(frozen=True)
class ShellSpec:
    """One detected shell.

    ``env_markers`` holds the variables that identify the shell *inside a child
    process* - mostly ``$SHELL``-style hints plus the ECC markers so nested ECC
    processes can tell they were started from a terminal tab.
    """

    name: str
    argv: list[str] = field(default_factory=list)
    env_markers: dict[str, str] = field(default_factory=dict)
    path_hint: str = ""
    supports_history_file: bool = False
    is_default: bool = False
    #: ``"posix"``, ``"powershell"``, ``"cmd"`` or ``"wsl"`` - selects how a
    #: command line is turned into an argv.
    dialect: str = "posix"

    @property
    def executable(self) -> str:
        return self.argv[0] if self.argv else self.name

    @property
    def display(self) -> str:
        return {
            "powershell": "PowerShell",
            "cmd": "Command Prompt",
            "wsl": "WSL",
            "bash": "Bash",
            "zsh": "Zsh",
            "fish": "Fish",
        }.get(self.name, self.name)

    @property
    def prompt(self) -> str:
        """The prompt string the view shows before the input line."""
        return {"powershell": "PS", "cmd": "CMD", "wsl": "WSL"}.get(self.name, "$")

    def command_argv(self, command: str) -> list[str]:
        """argv that runs *command* non-interactively in this shell."""
        if self.dialect == "powershell":
            return [*self.argv, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command]
        if self.dialect == "cmd":
            return [*self.argv, "/d", "/s", "/c", command]
        if self.dialect == "wsl":
            return [*self.argv, "--", "sh", "-c", command]
        return [*self.argv, "-c", command]

    def to_dict(self) -> dict[str, Any]:
        """A serialisable snapshot, used by the shell chooser."""
        return {
            "name": self.name,
            "display": self.display,
            "path": self.executable,
            "dialect": self.dialect,
            "supports_history_file": self.supports_history_file,
            "is_default": self.is_default,
        }


#: Candidates in preference order.  The first one that probes successfully and
#: matches :func:`default_shell`'s rule becomes the default.
PROFILES: dict[str, dict[str, Any]] = {
    "powershell": {
        "dialect": "powershell",
        "env_markers": {"ECC_SHELL": "powershell", "POWERSHELL_TELEMETRY_OPTOUT": "1"},
        "supports_history_file": False,  # PSReadLine history is per-console-session
        "history_file": lambda home: Path(
            os.environ.get("APPDATA", str(home))
        ) / "Microsoft" / "Windows" / "PowerShell" / "PSReadLine" / "ConsoleHost_history.txt",
    },
    "pwsh": {
        "dialect": "powershell",
        "env_markers": {"ECC_SHELL": "pwsh", "POWERSHELL_TELEMETRY_OPTOUT": "1"},
        "supports_history_file": False,
        "history_file": lambda home: Path(
            os.environ.get("APPDATA", str(home))
        ) / "Microsoft" / "PowerShell" / "PSReadLine" / "ConsoleHost_history.txt",
    },
    "cmd": {
        "dialect": "cmd",
        "env_markers": {"ECC_SHELL": "cmd"},
        # cmd.exe has no persistent history file at all.
        "supports_history_file": False,
        "history_file": lambda home: Path(home) / "AppData" / "Roaming" / "Microsoft"
        / "Windows" / "ConsoleHost_history.txt",
    },
    "bash": {
        "dialect": "posix",
        "env_markers": {"ECC_SHELL": "bash"},
        "supports_history_file": True,
        "history_file": lambda home: Path(home) / ".bash_history",
    },
    "zsh": {
        "dialect": "posix",
        "env_markers": {"ECC_SHELL": "zsh"},
        "supports_history_file": True,
        "history_file": lambda home: Path(home) / ".zsh_history",
    },
    "fish": {
        "dialect": "posix",
        "env_markers": {"ECC_SHELL": "fish"},
        "supports_history_file": True,
        "history_file": lambda home: Path(home) / ".local" / "share" / "fish" / "fish_history",
    },
    "wsl": {
        "dialect": "wsl",
        "env_markers": {"ECC_SHELL": "wsl"},
        # The history file lives inside the distro, so it is not readable here.
        "supports_history_file": False,
        "history_file": None,
    },
}

#: Binary names probed per shell id, in order.
_CANDIDATES: dict[str, tuple[str, ...]] = {
    "powershell": ("pwsh", "powershell"),
    "pwsh": ("pwsh",),
    "cmd": ("cmd",),
    "bash": ("bash",),
    "zsh": ("zsh",),
    "fish": ("fish",),
    "wsl": ("wsl",),
}

#: Extra absolute paths worth probing when PATH comes up empty.  Git for
#: Windows installs a full MSYS2 bash that is frequently *not* on PATH.
_EXTRA_PATHS: dict[str, tuple[str, ...]] = {
    "bash": (
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files\Git\usr\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ),
}

#: Detection order.  ``pwsh`` is probed before ``powershell`` because the
#: cross-platform PowerShell is the better default when both exist.
_DETECTION_ORDER: tuple[str, ...] = (
    "pwsh", "powershell", "cmd", "bash", "zsh", "fish", "wsl",
)

_cache: dict[str, Any] = {"shells": None, "at": 0.0}
#: Serialises detection: a caller that arrives while a probe is running waits
#: for it and reuses the result instead of spawning a second set of shells.
_detect_lock = threading.Lock()
_CACHE_TTL = 60.0


# --------------------------------------------------------------------- probing


def _probe(spec: ShellSpec, timeout: float = PROBE_TIMEOUT) -> bool:
    """True when *spec* can actually run a trivial command."""
    argv = spec.command_argv(f"echo {PROBE_TOKEN}")
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "timeout": timeout,
        "check": False,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.run(argv, **kwargs)  # noqa: S603 - argv list, never a shell string
    except (OSError, subprocess.SubprocessError) as exc:
        _log.debug("shell.probe_failed shell=%s error=%s", spec.name, exc)
        return False
    output = (proc.stdout or b"").decode("utf-8", errors="replace")
    # A shell can exit 0 while failing to do anything useful (WSL with no
    # distro prints an error to stderr and exits 1), so the marker is the real
    # test of "it runs".
    if proc.returncode != 0 or PROBE_TOKEN not in output:
        _log.debug("shell.probe_no_output shell=%s rc=%s", spec.name, proc.returncode)
        return False
    return True


def _build(name: str, binary: str) -> ShellSpec:
    profile = PROFILES[name]
    return ShellSpec(
        name=name,
        argv=[binary],
        env_markers=dict(profile["env_markers"]),
        path_hint=binary,
        supports_history_file=bool(profile["supports_history_file"]),
        dialect=str(profile["dialect"]),
    )


def available_shells(*, force: bool = False, timeout: float = PROBE_TIMEOUT) -> list[ShellSpec]:
    """Every shell on this machine that passes a live probe.

    Results are cached briefly: probing spawns six processes and the terminal
    toolbar asks for this list every time it is repainted.
    """
    with _detect_lock:
        now = time.monotonic()
        if not force and _cache["shells"] is not None and now - _cache["at"] < _CACHE_TTL:
            return list(_cache["shells"])
        found = _detect(timeout)
        _cache["shells"] = found
        _cache["at"] = time.monotonic()
    _log.debug("shell.detected count=%d shells=%s", len(found), [s.name for s in found])
    return list(found)


def _candidate_binaries() -> list[tuple[str, list[str]]]:
    """(shell name, binaries to try in order) for every shell present on disk."""
    result: list[tuple[str, list[str]]] = []
    for name in _DETECTION_ORDER:
        binaries: list[str] = []
        for candidate in _CANDIDATES.get(name, (name,)):
            resolved = shutil.which(candidate)
            if resolved and resolved not in binaries:
                binaries.append(resolved)
        for extra in _EXTRA_PATHS.get(name, ()):
            if Path(extra).is_file() and extra not in binaries:
                binaries.append(extra)
        if binaries:
            result.append((name, binaries))
    return result


def _first_working(name: str, binaries: list[str], timeout: float) -> ShellSpec | None:
    for binary in binaries:
        spec = _build(name, binary)
        if _probe(spec, timeout=timeout):
            return spec
    return None


def _detect(timeout: float) -> list[ShellSpec]:
    """Probe every shell concurrently; keep ``_DETECTION_ORDER`` in the result.

    Probes are dominated by process start-up (WSL boots its VM just to answer
    ``echo``: ~4 s), so running them one after another cost the *sum* of all
    of them - ~7 s on a typical Windows machine.  In parallel it costs the
    slowest one.
    """
    candidates = _candidate_binaries()
    if not candidates:
        return []
    with ThreadPoolExecutor(max_workers=len(candidates), thread_name_prefix="shell-probe") as pool:
        futures = [pool.submit(_first_working, name, bins, timeout) for name, bins in candidates]
        results = [f.result() for f in futures]
    found: list[ShellSpec] = []
    seen: set[str] = set()
    for spec in results:
        if spec is not None and spec.path_hint not in seen:
            seen.add(spec.path_hint)
            found.append(spec)
    # Until ``default_shell`` applies the per-platform rule, the first detected
    # shell is the provisional default so callers always get a flagged entry.
    return _mark_default(found, 0)


def _mark_default(shells: list[ShellSpec], index: int) -> list[ShellSpec]:
    """Copy *shells* with the entry at *index* flagged as the default."""
    out: list[ShellSpec] = []
    for position, spec in enumerate(shells):
        out.append(
            ShellSpec(
                name=spec.name,
                argv=list(spec.argv),
                env_markers=dict(spec.env_markers),
                path_hint=spec.path_hint,
                supports_history_file=spec.supports_history_file,
                is_default=position == index,
                dialect=spec.dialect,
            )
        )
    return out


def default_shell(preferred: str = "") -> ShellSpec:
    """The shell a new tab should use.

    Windows prefers PowerShell and falls back to ``cmd``; POSIX honours
    ``$SHELL`` and falls back to bash.  *preferred* (from ``TerminalConfig.shell``)
    wins over everything when it actually resolves.
    """
    shells = available_shells()
    if not shells:
        # Nothing probed - hand back a spec so the UI can still render and the
        # error surfaces on first use instead of at construction time.
        fallback = "cmd" if IS_WINDOWS else "bash"
        binary = shutil.which("cmd") if IS_WINDOWS else shutil.which("bash")
        return _build(fallback, binary or fallback)

    wanted = (preferred or "").strip().lower()
    if wanted:
        for spec in shells:
            if wanted in {spec.name, spec.executable.lower(), spec.display.lower()}:
                return spec
    chosen_index = 0
    if IS_WINDOWS:
        chosen_index = next(
            (i for i, s in enumerate(shells) if s.name in {"pwsh", "powershell", "cmd"}), 0
        )
    else:
        env_shell = Path(os.environ.get("SHELL", "")).name
        chosen_index = next(
            (i for i, s in enumerate(shells) if s.name == env_shell),
            next((i for i, s in enumerate(shells) if s.name == "bash"), 0),
        )
    return _mark_default(shells, chosen_index)[chosen_index]


def get_shell(name: str) -> ShellSpec:
    """Resolve a shell id by name; falls back to the platform default."""
    wanted = (name or "").strip().lower()
    if not wanted:
        return default_shell()
    for spec in available_shells():
        if wanted in {spec.name, spec.executable.lower(), spec.display.lower(), Path(spec.executable).name.lower()}:
            return spec
    return default_shell(wanted)


def require_shell(name: str) -> ShellSpec:
    """Like :func:`get_shell` but raises when *name* is not installed."""
    wanted = (name or "").strip().lower()
    if not wanted:
        return default_shell()
    for spec in available_shells():
        if wanted in {spec.name, Path(spec.executable).name.lower(), spec.display.lower()}:
            return spec
    raise ToolNotFoundError(
        f"Shell {name!r} was not found on this machine",
        shell=name,
        available=[s.name for s in available_shells()],
    )


# ----------------------------------------------------------------------- env


def build_env(
    spec: ShellSpec,
    overrides: dict[str, str] | None = None,
    *,
    base: dict[str, str] | None = None,
) -> dict[str, str]:
    """Environment for a child of *spec*.

    Two deliberate choices: output is forced to UTF-8 (a Windows cmd running
    under the OEM code page otherwise mangles any non-ASCII build output), and
    pager prompts are disabled so a ``git log`` cannot block a headless reader
    thread waiting for input.
    """
    env = dict(base if base is not None else os.environ)
    env.update(spec.env_markers)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["GIT_PAGER"] = "cat"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if spec.dialect == "posix":
        env["TERM"] = "dumb"
        env["PAGER"] = "cat"
    for key, value in (overrides or {}).items():
        if not key or not isinstance(key, str):
            continue
        env[key] = str(value)
    return env


def history_file(spec: ShellSpec, home: Path | str | None = None) -> str:
    """Path of the shell's own history file, or ``""`` when it has none.

    Persisted alongside the session so a restart can offer the user's existing
    command history even though ECC never lets the shell write to it.
    """
    profile = PROFILES.get(spec.name)
    if not profile or not spec.supports_history_file:
        return ""
    builder = profile.get("history_file")
    if builder is None:
        return ""
    try:
        base = Path(home) if home is not None else Path.home()
        return str(builder(base))
    except (OSError, RuntimeError):  # pragma: no cover - no home directory
        return ""


def spawn_kwargs() -> dict[str, Any]:
    """Platform-specific Popen flags shared by the service and the engine."""
    if os.name == "nt":
        # A new process group keeps Ctrl+C aimed at ECC instead of the child,
        # and lets taskkill /T reach grandchildren on cancel.
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def default_cwd() -> Path:
    """A sane starting directory: the user's home, or the CWD as a fallback."""
    try:
        return Path.home()
    except (OSError, RuntimeError):  # pragma: no cover - no home directory
        return Path(os.getcwd() if hasattr(os, "getcwd") else sys.path[0] or ".").resolve()