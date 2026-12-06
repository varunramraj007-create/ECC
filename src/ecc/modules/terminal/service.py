"""Terminal service: headless shell dispatch.

Responsibilities
----------------
* Own one :class:`TerminalSessionState` per tab.
* Execute commands through a real shell and stream the output back on the bus.
* Track working directory, environment overrides and cancellation per session.
* Feed the command history and the explainer.

Deliberately **not** a PTY.  ECC spawns one non-interactive shell per command, so
the service is usable headlessly (tests, scripts, the DSA judge) and every
command has a well-defined exit code.  The price is that shell *state* - a
variable set in one command, a ``cd`` inside a compound statement - does not
persist; the session's cwd is therefore tracked by ECC itself, which is why a
leading ``cd`` is intercepted rather than spawned.

No Qt is imported here.  Long work happens on worker threads and results are
published on the event bus, which the shell's Qt bridge marshals to the GUI
thread.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import ExecutionError, SecurityError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger, redact

from .explainer import Explanation, explain, split_stages
from .history import CommandHistoryService
from .shells import (
    ShellSpec,
    available_shells,
    build_env,
    default_shell,
    history_file,
    require_shell,
    spawn_kwargs,
)

_log = get_logger(__name__)

#: Lines retained per session for replay into a freshly opened view.
SCROLLBACK_LINES = 5000

#: Output cap per stream for one command, mirroring the execution engine.
MAX_STREAM_BYTES = 8 * 1024 * 1024

#: Default wall-clock limit for a command run without an explicit timeout.
DEFAULT_TIMEOUT = 300.0

#: Grace period between terminate() and kill() when cancelling.
TERMINATE_GRACE = 2.0

#: Directories ``cd`` may never leave, relative to the workspace root.
_ALLOWED_PARENTS = 0


@dataclass
class TerminalSessionState:
    """Live state for one terminal tab."""

    id: str
    title: str = "Terminal"
    shell: ShellSpec = field(default_factory=default_shell)
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    process: subprocess.Popen | None = None
    running: bool = False
    buffer: deque[str] = field(default_factory=lambda: deque(maxlen=SCROLLBACK_LINES))
    project_id: int | None = None
    #: Database row id, so history and state survive a restart.
    row_id: int | None = None
    created_at: float = field(default_factory=time.time)
    #: Working directory to restore; guards ``cd`` against leaving the workspace.
    workspace_root: str = ""
    last_command: str = ""
    last_exit_code: int | None = None
    cancelled: bool = False
    #: Set while a command is running so a second submit is refused.
    started_at: float = 0.0

    @property
    def display_name(self) -> str:
        return f"{self.title} ({self.shell.display})"

    @property
    def idle(self) -> bool:
        return not self.running

    @property
    def duration_ms(self) -> float:
        return (time.time() - self.started_at) * 1000 if self.started_at else 0.0

    def prompt(self) -> str:
        """The prompt the view shows before the input line."""
        return f"{self.shell.prompt} {Path(self.cwd).name or self.cwd}"

    def transcript(self, limit: int = SCROLLBACK_LINES) -> str:
        """The last *limit* output lines, for restoring a reopened tab."""
        return "\n".join(list(self.buffer)[-limit:])

    def to_dict(self) -> dict[str, Any]:
        """A serialisable snapshot, used by the tab tooltip and status bar."""
        return {
            "id": self.id,
            "title": self.title,
            "shell": self.shell.name,
            "shell_path": self.shell.executable,
            "cwd": self.cwd,
            "running": self.running,
            "project_id": self.project_id,
            "env": dict(self.env),
            "lines": len(self.buffer),
            "last_exit_code": self.last_exit_code,
        }


class TerminalService:
    """Headless shell sessions.  Registered as ``"terminal"``."""

    name = "terminal"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
        history: CommandHistoryService | None = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self._terminal_config = self.config.terminal
        self.history = history or CommandHistoryService(
            self._db(),
            capacity=int(getattr(self._terminal_config, "scrollback", SCROLLBACK_LINES) or SCROLLBACK_LINES),
            max_rows=int(getattr(self._terminal_config, "max_history", 2000) or 2000),
        )
        self._sessions: dict[str, TerminalSessionState] = {}
        self._lock = threading.RLock()
        self._started = False
        #: Set False to let ``cd`` leave the workspace.
        self.restrict_cwd = True

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Warm the history cache and detect shells in the background.

        Shell detection spawns every installed shell (WSL alone takes ~4 s to
        boot), so it must not block start-up.  It runs on a daemon thread;
        anything that needs the list before it finishes simply waits on the
        detection lock in :func:`available_shells` and reuses the result.
        """
        if self._started:
            return
        self._started = True
        self.history.start()
        threading.Thread(
            target=self._detect_shells, name="terminal-shell-detect", daemon=True
        ).start()

    def _detect_shells(self) -> None:
        try:
            shells = self.shells()
            _log.info(
                "terminal.shells_detected shells=%s default=%s",
                [spec.name for spec in shells],
                default_shell(getattr(self._terminal_config, "shell", "")).name,
            )
        except Exception as exc:  # noqa: BLE001 - detection is retried on demand
            _log.warning("terminal.shell_detect_failed error=%s", exc)

    def stop(self) -> None:
        """Terminate every running command so no orphan processes survive."""
        with self._lock:
            sessions = list(self._sessions.values())
        for session in sessions:
            if session.running:
                self.cancel(session.id, force=True)
        self.history.stop()
        self._started = False

    # -------------------------------------------------------------- sessions
    def create_session(
        self,
        cwd: str | Path | None = None,
        shell_name: str = "",
        env: dict[str, str] | None = None,
        project_id: int | None = None,
        *,
        title: str = "",
    ) -> TerminalSessionState:
        """Create a tab.

        *cwd* defaults to the active project root, then to the configured
        default, then to the home directory.  The chosen directory becomes the
        session's workspace root, which bounds later ``cd`` commands.
        """
        resolved_cwd = self._resolve_initial_cwd(cwd)
        spec = (
            require_shell(shell_name)
            if shell_name
            else default_shell(getattr(self._terminal_config, "shell", ""))
        )
        session_id = uuid.uuid4().hex[:12]
        safe_env = self._safe_env(env)
        session = TerminalSessionState(
            id=session_id,
            title=title or f"{spec.display}",
            shell=spec,
            cwd=resolved_cwd,
            env=safe_env,
            project_id=project_id,
            workspace_root=resolved_cwd,
        )
        with self._lock:
            self._sessions[session_id] = session

        self._persist_session(session)
        session.buffer.append(
            f"{spec.display}  -  {resolved_cwd}"
            + (f"  ({len(safe_env)} env override(s))" if safe_env else "")
        )
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            line=f"New session in {resolved_cwd}",
            stream="system",
        )
        _log.info("terminal.session_created id=%s shell=%s cwd=%s", session.id, spec.name, resolved_cwd)
        return session

    def close_session(self, session_id: str) -> bool:
        """Cancel anything running, forget the state, publish ``TERMINAL_CLOSED``."""
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
        if session.running:
            self.cancel(session_id, force=True)
        with self._lock:
            self._sessions.pop(session_id, None)
        self._delete_session_row(session.row_id)
        self.events.publish(Topic.TERMINAL_CLOSED, session_id=session_id, cwd=session.cwd)
        _log.info("terminal.session_closed id=%s", session_id)
        return True

    def list_sessions(self) -> list[TerminalSessionState]:
        """Every open session, in creation order."""
        with self._lock:
            return list(self._sessions.values())

    def session(self, session_id: str) -> TerminalSessionState | None:
        """The session with this id, or ``None``."""
        with self._lock:
            return self._sessions.get(session_id)

    def require_session(self, session_id: str) -> TerminalSessionState:
        """Like :meth:`session` but raises ``ExecutionError`` when unknown."""
        session = self.session(session_id)
        if session is None:
            raise ExecutionError(
                f"Unknown terminal session: {session_id}",
                session_id=session_id,
                available=sorted(self._sessions),
            )
        return session

    def session_count(self) -> int:
        """How many sessions are open."""
        with self._lock:
            return len(self._sessions)

    def split_session(self, session_id: str) -> TerminalSessionState:
        """A second tab with the same shell, directory and environment."""
        source = self.require_session(session_id)
        return self.create_session(
            source.cwd,
            source.shell.name,
            source.env,
            source.project_id,
            title=source.title,
        )

    # ----------------------------------------------------------------- shells
    def shells(self, *, force: bool = False) -> list[ShellSpec]:
        """Shells detected on this machine (probed, cached)."""
        return available_shells(force=force)

    def default_shell(self) -> ShellSpec:
        """The shell a new tab uses when the user has not chosen one."""
        return default_shell(getattr(self._terminal_config, "shell", ""))

    def change_shell(self, session_id: str, shell_name: str) -> ShellSpec:
        """Switch a session's shell.  Refuses while a command is running."""
        session = self.require_session(session_id)
        if session.running:
            raise ExecutionError(
                "Cannot change the shell while a command is running", session_id=session_id
            )
        spec = require_shell(shell_name)
        session.shell = spec
        session.title = spec.display
        self._persist_session(session)
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            line=f"Shell switched to {spec.display}",
            stream="system",
        )
        return spec

    # ----------------------------------------------------------------- input
    def set_env(self, session_id: str, name: str, value: Any) -> dict[str, str]:
        """Set one environment variable for the session and persist it."""
        session = self.require_session(session_id)
        key = (name or "").strip()
        if not key or "=" in key or not key.replace("_", "").isalnum():
            raise ExecutionError(f"Not a valid environment variable name: {name!r}", name=name)
        session.env[key] = str(value)
        self._persist_session(session)
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            line=f"${key}={redact(str(value))}",
            stream="system",
        )
        return dict(session.env)

    def unset_env(self, session_id: str, name: str) -> dict[str, str]:
        """Remove one environment override and persist the change."""
        session = self.require_session(session_id)
        session.env.pop((name or "").strip(), None)
        self._persist_session(session)
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            line=f"${name} unset",
            stream="system",
        )
        return dict(session.env)

    def env(self, session_id: str) -> dict[str, str]:
        """The full environment the next command will run with."""
        session = self.require_session(session_id)
        return build_env(session.shell, session.env)

    @staticmethod
    def _safe_env(env: dict[str, str] | None) -> dict[str, str]:
        if not env:
            return {}
        return {
            str(key): redact(str(value))
            for key, value in env.items()
            if key and str(key).replace("_", "").isalnum()
        }

    # ------------------------------------------------------- working directory
    def change_directory(
        self, session_id: str, path: str | Path, *, allow_outside: bool | None = None
    ) -> str:
        """Move a session's working directory.

        Rejects a directory outside the session's workspace root unless
        ``allow_outside`` (or the service-wide ``restrict_cwd = False``) says
        otherwise.  The check is on the *resolved* path, so ``../../etc`` cannot
        slip past it.
        """
        session = self.require_session(session_id)
        target = self._resolve_directory(session, path)
        guarded = self.restrict_cwd if allow_outside is None else not allow_outside
        if guarded:
            root = session.workspace_root or session.cwd
            if root and not _is_within(target, root):
                raise SecurityError(
                    f"Refusing to leave the workspace: {target} is outside {root}",
                    path=str(target),
                    workspace=root,
                    hint="Pass allow_outside=True to permit this.",
                )
        session.cwd = str(target)
        self._persist_session(session)
        self.events.publish(Topic.TERMINAL_OUTPUT, session_id=session.id, line=str(target), stream="cwd")
        return session.cwd

    def cwd(self, session_id: str) -> str:
        """The directory the next command will run in."""
        return self.require_session(session_id).cwd

    def _resolve_directory(self, session: TerminalSessionState, path: str | Path) -> Path:
        raw = str(path).strip().strip('"').strip("'")
        if not raw or raw == "~":
            raw = str(Path.home())
        elif raw.startswith("~/"):
            raw = str(Path.home() / raw[2:])
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = Path(session.cwd) / candidate
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise ExecutionError(f"Cannot resolve directory {raw!r}: {exc}", path=raw) from exc
        if not resolved.is_dir():
            raise ExecutionError(f"No such directory: {resolved}", path=str(resolved))
        return resolved

    def _resolve_initial_cwd(self, cwd: str | Path | None) -> str:
        configured = getattr(self._terminal_config, "default_cwd", "")
        candidates = [cwd, self._project_root(), configured, Path.home()]
        for candidate in candidates:
            if not candidate:
                continue
            try:
                path = Path(candidate).expanduser()
                if path.is_dir():
                    return str(path.resolve())
            except OSError:  # pragma: no cover - unreadable path
                continue
        return str(Path.cwd())  # pragma: no cover - home always exists

    def _project_root(self) -> str:
        workspace = self.container.get("workspace") if self.container else None
        root = getattr(workspace, "project_root", None)
        return str(root) if root else ""

    # ------------------------------------------------------------ execution
    def submit(
        self,
        session_id: str,
        command: str,
        *,
        timeout: float | None = None,
        wait: bool = False,
    ) -> dict[str, Any]:
        """Run *command* and return immediately.

        This is the non-blocking entry point the view uses.  Output arrives as
        ``Topic.TERMINAL_OUTPUT`` events line by line, followed by one
        ``Topic.TERMINAL_COMMAND_FINISHED``.  ``cd`` is intercepted and never
        spawned.  With ``wait=True`` the call blocks until the command finishes,
        which is convenient in scripts and tests.
        """
        session = self.require_session(session_id)
        text = (command or "").strip()
        if not text:
            return {"ok": False, "reason": "empty", "session_id": session_id}
        if session.running:
            self._emit(
                session,
                "A command is already running in this session. Stop it first.",
                stream="system",
            )
            return {"ok": False, "reason": "busy", "session_id": session_id}

        redirect = _intercept_cd(text)
        if redirect is not None:
            return self._handle_cd(session, redirect)

        session.running = True
        session.cancelled = False
        session.started_at = time.time()
        session.last_command = redact(text)
        safe = redact(text)

        self.history.add(
            safe,
            cwd=session.cwd,
            shell=session.shell.name,
            session_id=session.row_id,
            project_id=session.project_id,
        )
        self.events.publish(
            Topic.TERMINAL_COMMAND_SUBMITTED,
            session_id=session.id,
            command=safe,
            cwd=session.cwd,
            shell=session.shell.name,
        )
        self._emit(session, text, stream="command")

        try:
            proc = self._spawn(session, text)
        except (OSError, ExecutionError) as exc:
            session.running = False
            message = getattr(exc, "message", str(exc))
            self._emit(session, message, stream="stderr")
            self._finish(session, safe, 127, (time.time() - session.started_at) * 1000, 0)
            return {"ok": False, "reason": "spawn_failed", "error": message, "session_id": session_id}

        session.process = proc
        if wait:
            return self._wait_blocking(session, proc, text, timeout)
        worker = threading.Thread(
            target=self._reader_loop,
            args=(session, proc, safe),
            name=f"ecc-terminal-{session.id}",
            daemon=True,
        )
        worker.start()
        return {"ok": True, "session_id": session_id, "pid": proc.pid, "command": safe}

    def run(self, session_id: str, command: str, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`submit` with the blocking behaviour of a shell run.

        The requirement is a callable ``run``; this delegates so both names
        behave identically and only one implementation exists.
        """
        kwargs.setdefault("wait", True)
        return self.submit(session_id, command, **kwargs)

    def run_blocking(
        self,
        session_id: str,
        command: str,
        *,
        timeout: float | None = None,
    ) -> tuple[int | None, str, str, float]:
        """Run *command* synchronously.

        Returns ``(exit_code, stdout, stderr, duration_ms)``.  This is the
        headless entry point - no event bus subscription, no UI, and the caller
        gets the full output.
        """
        session = self.require_session(session_id)
        text = (command or "").strip()
        if not text:
            return 0, "", "", 0.0

        redirect = _intercept_cd(text)
        if redirect is not None:
            exit_code, stdout, stderr = self._handle_cd(session, redirect)
            return exit_code, stdout, stderr, 0.0

        session.running = True
        session.cancelled = False
        session.started_at = time.time()
        session.last_command = redact(text)
        safe = redact(text)
        self.history.add(
            safe,
            cwd=session.cwd,
            shell=session.shell.name,
            session_id=session.row_id,
            project_id=session.project_id,
        )
        self.events.publish(
            Topic.TERMINAL_COMMAND_SUBMITTED,
            session_id=session.id,
            command=safe,
            cwd=session.cwd,
            shell=session.shell.name,
        )
        try:
            proc = self._spawn(session, text)
        except (OSError, ExecutionError) as exc:
            session.running = False
            message = getattr(exc, "message", str(exc))
            return 127, "", message, 0.0
        session.process = proc
        stdout, stderr = _decode_stream(proc.stdout), _decode_stream(proc.stderr)
        try:
            proc.wait(timeout=timeout or self._timeout(timeout))
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            stdout, stderr = _decode_stream(proc.stdout), _decode_stream(proc.stderr)
            stderr += f"\nCommand timed out after {timeout or self._timeout(timeout):g}s."
            session.running = False
            session.process = None
            return None, stdout, stderr, (time.time() - session.started_at) * 1000
        duration = (time.time() - session.started_at) * 1000
        session.running = False
        session.process = None
        session.last_exit_code = proc.returncode
        self.history.record_outcome(
            safe,
            exit_code=proc.returncode,
            duration_ms=duration,
            output_bytes=len(stdout) + len(stderr),
        )
        self.events.publish(
            Topic.TERMINAL_COMMAND_FINISHED,
            session_id=session.id,
            command=safe,
            exit_code=proc.returncode,
            duration_ms=duration,
            status="ok" if proc.returncode == 0 else "error",
            cwd=session.cwd,
        )
        _log.info(
            "terminal.command id=%s exit=%s duration=%.0fms",
            session.id, proc.returncode, duration,
        )
        return proc.returncode, stdout, stderr, duration

    def _wait_blocking(
        self,
        session: TerminalSessionState,
        proc: subprocess.Popen,
        text: str,
        timeout: float | None,
    ) -> dict[str, Any]:
        """Drain a spawned process on a worker thread but wait for the result.

        Reading happens on a helper thread so a full pipe buffer cannot deadlock
        the wait; the events are published exactly as in the async path.
        """
        done = threading.Event()
        result: dict[str, Any] = {}

        def collect() -> None:
            self._pump(session, proc.stdout, "stdout")
            self._pump(session, proc.stderr, "stderr")
            done.set()

        reader = threading.Thread(
            target=collect, name=f"ecc-terminal-drain-{session.id}", daemon=True
        )
        reader.start()
        try:
            proc.wait(timeout=timeout or self._timeout(timeout))
        except subprocess.TimeoutExpired:
            self._kill_tree(proc)
            self._emit(session, "Command timed out and was killed.", stream="system")
        reader.join(timeout=2.0)
        done.wait(timeout=0.1)
        code = proc.poll()
        duration = (time.time() - session.started_at) * 1000
        with self._lock:
            if session.process is proc:
                session.process = None
            session.running = False
            session.last_exit_code = code
        self._finish(session, redact(text), code, duration, self._output_size(session))
        result["exit_code"] = code
        return {"ok": code == 0, "session_id": session.id, "exit_code": code, **result}

    def _reader_loop(
        self, session: TerminalSessionState, proc: subprocess.Popen, text: str
    ) -> None:
        """Drain both streams, then finish.  Runs on the session's worker thread."""
        timeout = self._timeout(None)
        readers = [
            threading.Thread(
                target=self._pump, args=(session, proc.stdout, "stdout"), daemon=True
            ),
            threading.Thread(
                target=self._pump, args=(session, proc.stderr, "stderr"), daemon=True
            ),
        ]
        for reader in readers:
            reader.start()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            session.cancelled = True
            self._emit(
                session,
                f"Command timed out after {timeout:g}s and was killed.",
                stream="system",
            )
            self._kill_tree(proc)
        for reader in readers:
            reader.join(timeout=2.0)
        duration = (time.time() - session.started_at) * 1000
        code = proc.poll()
        with self._lock:
            if session.process is proc:
                session.process = None
            session.running = False
            session.last_exit_code = code
        self._finish(session, text, code, duration, self._output_size(session))

    def _finish(
        self, session: TerminalSessionState, text: str, code: int | None, duration: float, size: int
    ) -> None:
        status = "cancelled" if session.cancelled else ("ok" if code == 0 else "error")
        self.history.record_outcome(
            text, exit_code=code, duration_ms=duration, output_bytes=size
        )
        self.events.publish(
            Topic.TERMINAL_COMMAND_FINISHED,
            session_id=session.id,
            command=text,
            exit_code=code,
            duration_ms=duration,
            status=status,
            cwd=session.cwd,
        )
        _log.info(
            "terminal.command_finished id=%s status=%s exit=%s duration=%.0fms",
            session.id, status, code, duration,
        )

    def _output_size(self, session: TerminalSessionState) -> int:
        return sum(len(line) for line in list(session.buffer)[-200:])

    def _pump(
        self, session: TerminalSessionState, stream: Any, name: str
    ) -> None:
        """Read one pipe line by line and publish each line as it arrives."""
        if stream is None:
            return
        budget = MAX_STREAM_BYTES
        try:
            for raw in iter(stream.readline, b""):
                if not raw:
                    break
                budget -= len(raw)
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                self._emit(session, redact(line), stream=name)
                if budget <= 0:
                    self._emit(session, "... [output truncated]", stream="system")
                    break
        except (OSError, ValueError) as exc:
            # The pipe is closed by kill(); that is a normal end of stream.
            _log.debug("terminal.stream_closed id=%s stream=%s error=%s", session.id, name, exc)
        finally:
            try:
                stream.close()
            except (OSError, ValueError):  # pragma: no cover - already closed
                pass

    def _spawn(self, session: TerminalSessionState, command: str) -> subprocess.Popen:
        """Start one non-interactive shell running *command*.

        A new process group (Windows) or session (POSIX) isolates the child from
        Ctrl+C so cancel can reach the whole tree instead of the GUI.
        """
        argv = session.shell.command_argv(command)
        env = build_env(session.shell, session.env)
        kwargs: dict[str, Any] = {
            "cwd": session.cwd,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": False,
            **spawn_kwargs(),
        }
        _log.debug("terminal.spawn id=%s shell=%s cwd=%s", session.id, session.shell.name, session.cwd)
        try:
            return subprocess.Popen(argv, **kwargs)  # noqa: S603 - argv list, never a shell string
        except FileNotFoundError as exc:
            raise ExecutionError(
                f"Shell not found: {session.shell.executable}", shell=session.shell.name
            ) from exc
        except OSError as exc:
            raise ExecutionError(
                f"Cannot start {session.shell.display}: {exc}", shell=session.shell.name
            ) from exc

    def cancel(self, session_id: str, *, force: bool = False, grace: float = TERMINATE_GRACE) -> bool:
        """Stop the running command: terminate first, then kill the tree.

        Graceful first because a SIGTERM lets the process flush buffers and run
        its cleanup handlers; the tree kill is the backstop for anything that
        ignores it.
        """
        session = self.require_session(session_id)
        proc = session.process
        if proc is None or proc.poll() is not None:
            if session.running:
                session.running = False
            return False
        session.cancelled = True
        _log.info("terminal.cancel id=%s pid=%s force=%s", session_id, proc.pid, force)
        if not force:
            self._terminate(proc)
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                _log.info("terminal.cancel_escalate id=%s pid=%s", session_id, proc.pid)
        if proc.poll() is None:
            self._kill_tree(proc)
        session.process = None
        session.running = False
        self.events.publish(
            Topic.TERMINAL_OUTPUT, session_id=session_id, line="^C  (cancelled)", stream="system"
        )
        return True

    #: ``terminate`` reads better at the call site for the graceful half.
    terminate = cancel

    @staticmethod
    def _terminate(proc: subprocess.Popen) -> None:
        try:
            proc.terminate()
        except OSError as exc:  # pragma: no cover - already gone
            _log.debug("terminal.terminate_failed pid=%s error=%s", proc.pid, exc)

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        """Terminate the child *and everything it spawned*.

        Mirrors ``ExecutionEngine._kill_tree``: ``taskkill /T`` reaches
        grandchildren on Windows, ``killpg`` on POSIX.  A grandchild left
        running after the user pressed "kill" is exactly the bug this prevents.
        """
        try:
            if os.name == "nt":
                subprocess.run(  # noqa: S603 - fixed argv
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
            else:
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
            _log.warning("terminal.kill_tree_failed pid=%s error=%s", proc.pid, exc)
        finally:
            try:
                proc.kill()
            except OSError:  # pragma: no cover - already gone
                pass

    def kill_all(self) -> int:
        """Cancel every running command; returns how many were stopped."""
        stopped = 0
        for session in self.list_sessions():
            if session.running and self.cancel(session.id, force=True):
                stopped += 1
        return stopped

    def _timeout(self, override: float | None) -> float:
        if override:
            return float(override)
        return float(getattr(self.config.execution, "timeout_seconds", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT)

    # ------------------------------------------------------------- cd parsing
    def _handle_cd(self, session: TerminalSessionState, redirect: str) -> dict[str, Any]:
        """Apply a ``cd`` without spawning a process.

        A shell created per command has no persistent state, so ``cd`` has to be
        modelled by the service: the next command is started in the new
        directory.  This is why ``cd`` cannot be part of a pipeline or a
        compound statement - see :func:`_intercept_cd`.
        """
        text = redirect.strip()
        parts = text.split()
        words = [word for word in parts[1:] if not word.startswith("/d")]
        target = " ".join(words).strip() or str(Path.home())
        try:
            new_cwd = self.change_directory(session.id, target)
        except SecurityError as exc:
            self._emit(session, str(exc), stream="stderr")
            return {"ok": False, "reason": "rejected", "error": str(exc), "session_id": session.id}
        except ExecutionError as exc:
            self._emit(session, str(exc), stream="stderr")
            return {"ok": False, "reason": "failed", "error": str(exc), "session_id": session.id}
        self._emit(session, new_cwd, stream="cwd")
        return {"ok": True, "session_id": session.id, "cwd": new_cwd, "handled": "cd"}

    # ----------------------------------------------------------- explanation
    def command_explanation(
        self, session_id: str, command: str, *, persist: bool = True
    ) -> Explanation:
        """Explain *command*, mark the history entry explained and publish it.

        Returns an :class:`~ecc.modules.terminal.explainer.Explanation` for
        every input, including commands ECC does not recognise, so the view can
        always show something.
        """
        session = self.require_session(session_id)
        text = (command or "").strip()
        explanation = explain(text)
        if persist and text:
            self.history.mark_explained(redact(text))
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            kind="explanation",
            command=explanation.command,
            summary=explanation.summary,
            purpose=explanation.purpose,
            flags=[f.render() for f in explanation.flags],
            risks=explanation.risks,
            see_also=explanation.see_also,
            category=explanation.category,
            recognized=explanation.recognized,
        )
        self.events.publish(
            Topic.STATUS_MESSAGE,
            source="terminal",
            text=f"{explanation.summary}" + ("  ⚠ risk" if explanation.dangerous else ""),
            level="warning" if explanation.dangerous else "info",
        )
        _log.debug(
            "terminal.explained id=%s recognized=%s risks=%d",
            session.id, explanation.recognized, len(explanation.risks),
        )
        return explanation

    def explain(self, session_id: str, command: str) -> Explanation:
        """Short alias for :meth:`command_explanation`."""
        return self.command_explanation(session_id, command)

    # ------------------------------------------------------------- internals
    def _emit(self, session: TerminalSessionState, line: str, *, stream: str) -> None:
        """Append to the session buffer and publish one output event."""
        session.buffer.append(line)
        self.events.publish(
            Topic.TERMINAL_OUTPUT,
            session_id=session.id,
            line=redact(line),
            stream=stream,
            cwd=session.cwd,
        )

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            database = self.container.get("database")
            if database is not None:
                return database
        from ecc.data.db import db as default_db

        return default_db

    def _persist_session(self, session: TerminalSessionState) -> None:
        try:
            from ecc.data.repositories.terminal import TerminalRepository

            with self._db().session() as db_session:
                repo = TerminalRepository(db_session)
                if session.row_id is None:
                    row = repo.create(
                        title=session.title,
                        shell=session.shell.name,
                        cwd=session.cwd,
                        env_overrides=session.env,
                        project_id=session.project_id,
                    )
                    session.row_id = row.id
                else:
                    row = repo.get(session.row_id)
                    if row is None:
                        # The row was deleted while the tab was open (project
                        # removed); recreate rather than losing the session.
                        row = repo.create(
                            title=session.title,
                            shell=session.shell.name,
                            cwd=session.cwd,
                            env_overrides=session.env,
                            project_id=session.project_id,
                        )
                        session.row_id = row.id
                    else:
                        repo.update_state(
                            row,
                            cwd=session.cwd,
                            shell=session.shell.name,
                            title=session.title,
                            env_overrides=session.env,
                        )
        except Exception as exc:  # noqa: BLE001 - a tab must open without a database
            _log.debug("terminal.session_persist_failed id=%s error=%s", session.id, exc)

    def _delete_session_row(self, row_id: int | None) -> None:
        if row_id is None:
            return
        try:
            from ecc.data.repositories.terminal import TerminalRepository

            with self._db().session() as db_session:
                repo = TerminalRepository(db_session)
                row = repo.get(row_id)
                if row is not None:
                    repo.delete(row)
        except Exception as exc:  # noqa: BLE001 - best effort
            _log.debug("terminal.session_delete_failed row=%s error=%s", row_id, exc)

    def remember_shell_history_files(self) -> dict[str, str]:
        """Persist each shell's history-file path so a restart can re-read it."""
        found: dict[str, str] = {}
        for spec in self.shells():
            if not spec.supports_history_file:
                continue
            path = history_file(spec)
            if not path:
                continue
            self.history.remember_history_file(spec.name, path)
            found[spec.name] = path
        return found

    def restore_history(self) -> dict[str, int]:
        """Reload DB history, then merge in the shells' own history files."""
        loaded = self.history.load()
        merged = self.history.restore_from_shell_files(self.shells())
        if loaded or merged:
            _log.info("terminal.history_restored db=%d files=%s", loaded, merged)
        return merged

    def history_stats(self) -> dict[str, Any]:
        """Counts for the history panel: total, distinct, favourites, failures."""
        return self.history.stats()


# ------------------------------------------------------------------ helpers


def _is_within(path: Path, root: str) -> bool:
    """True when *path* is *root* or lives under it, compared resolved."""
    try:
        resolved_root = Path(root).resolve()
    except OSError:  # pragma: no cover - unreadable root
        return False
    try:
        path.relative_to(resolved_root)
    except ValueError:
        return False
    return True


def _decode_stream(stream: Any) -> str:
    """Read a pipe fully; returns ``""`` for a closed or dead stream."""
    if stream is None:
        return ""
    try:
        data = stream.read() or b""
    except (OSError, ValueError):  # pragma: no cover - closed by kill
        return ""
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass
    text = data.decode("utf-8", errors="replace")
    if len(text) > MAX_STREAM_BYTES:
        text = text[:MAX_STREAM_BYTES] + "\n... [output truncated]"
    return text


#: ``cd``/``chdir`` prefixes that are intercepted instead of spawned.
_CD_COMMANDS = frozenset({"cd", "chdir", "pushd"})


def _intercept_cd(command: str) -> str | None:
    """Return *command* when it is a bare directory change, else ``None``.

    Only a command that is *entirely* a directory change is intercepted.  A
    ``cd`` inside a pipeline or a compound statement cannot be modelled, because
    the shell's cwd would change for that one child process only and every later
    command would silently start from the old place - so those fall through to a
    real shell and behave exactly as the shell says.
    """
    stripped = command.strip()
    if split_stages(stripped) != [stripped]:
        return None
    head, _, tail = stripped.partition(" ")
    if head.lower() not in _CD_COMMANDS:
        return None
    # A bare `cd` means home; both forms are handled the same way downstream.
    return stripped


__all__ = [
    "DEFAULT_TIMEOUT",
    "SCROLLBACK_LINES",
    "TERMINATE_GRACE",
    "TerminalService",
    "TerminalSessionState",
]