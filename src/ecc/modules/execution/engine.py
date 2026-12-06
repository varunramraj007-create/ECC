"""Code execution engine.

Responsibilities
----------------
* Detect the language of a source file and pick a toolchain.
* Compile (C/C++/Arduino) then run, always capturing stdout/stderr separately.
* Enforce a wall-clock timeout and kill the whole process tree.
* Measure wall time and, on Linux/macOS, peak RSS.
* Never run with elevated privileges; never shell-interpolate user text.

Security posture
----------------
* Arguments are passed as a **list** - no shell parsing, so a filename such as
  ``a; rm -rf ~`` is inert.
* On Windows a Job Object kills the whole tree on timeout; elsewhere the
  process is started in its own session/process group and the group is killed.
* When ``sandbox_enabled`` is set, the child runs in a scratch working directory
  with a scrubbed environment (``PYTHONDONTWRITEBYTECODE``, no API keys, no
  ``PYTHONPATH`` pointing at the user's site-packages).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ecc.core.errors import ExecutionError, ToolNotFoundError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger, redact

_log = get_logger(__name__)

MAX_CAPTURE_BYTES = 2 * 1024 * 1024  # 2 MB per stream
MAX_LINE_BYTES = 200_000

#: File types copied into the sandbox so local imports/data files resolve.
STAGED_SUFFIXES = frozenset(
    {".py", ".pyi", ".json", ".yaml", ".yml", ".toml", ".txt", ".csv", ".jsonl",
     ".c", ".h", ".cpp", ".hpp", ".js", ".mjs", ".ts"}
)


class Language(str, Enum):
    PYTHON = "python"
    C = "c"
    CPP = "cpp"
    ARDUINO = "arduino"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JAVA = "java"
    RUST = "rust"
    GO = "go"
    SHELL = "bash"

    @property
    def display(self) -> str:
        return {
            Language.PYTHON: "Python",
            Language.C: "C",
            Language.CPP: "C++",
            Language.ARDUINO: "Arduino (C++)",
            Language.JAVASCRIPT: "JavaScript",
            Language.TYPESCRIPT: "TypeScript",
            Language.JAVA: "Java",
            Language.RUST: "Rust",
            Language.GO: "Go",
            Language.SHELL: "Bash",
        }[self]

    @property
    def is_compiled(self) -> bool:
        return self in {
            Language.C,
            Language.CPP,
            Language.ARDUINO,
            Language.JAVA,
            Language.RUST,
            Language.GO,
        }


EXTENSION_LANGUAGE = {
    ".py": Language.PYTHON,
    ".pyw": Language.PYTHON,
    ".c": Language.C,
    ".h": Language.C,
    ".cpp": Language.CPP,
    ".cc": Language.CPP,
    ".cxx": Language.CPP,
    ".hpp": Language.CPP,
    ".ino": Language.ARDUINO,
    ".js": Language.JAVASCRIPT,
    ".mjs": Language.JAVASCRIPT,
    ".ts": Language.TYPESCRIPT,
    ".java": Language.JAVA,
    ".rs": Language.RUST,
    ".go": Language.GO,
    ".sh": Language.SHELL,
    ".bash": Language.SHELL,
}

EXEC_LANGUAGES = {
    Language.PYTHON,
    Language.C,
    Language.CPP,
    Language.JAVASCRIPT,
    Language.TYPESCRIPT,
    Language.SHELL,
}


def detect_language(path: str | Path) -> Language:
    p = Path(path)
    if p.name.lower() in {"makefile", "cmakelists.txt"}:
        return Language.SHELL
    return EXTENSION_LANGUAGE.get(p.suffix.lower(), Language.PYTHON)


class RunStatus(str, Enum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"
    COMPILE_ERROR = "compile_error"
    TOOL_MISSING = "tool_missing"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class ExecutionResult:
    status: RunStatus
    language: Language
    exit_code: int | None
    stdout: str
    stderr: str
    duration_ms: float
    peak_memory_kb: int | None = None
    command: list[str] = field(default_factory=list)
    cwd: str = ""
    artifacts: list[str] = field(default_factory=list)
    message: str = ""
    started_at: float = field(default_factory=time.time)
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.status is RunStatus.OK

    @property
    def success_line(self) -> str:
        return f"Process finished with exit code {self.exit_code} in {self.duration_ms:.0f} ms"

    @property
    def error_line(self) -> str:
        first = next(
            (line for line in self.stderr.splitlines() if line.strip()), self.message or "failed"
        )
        return f"{first} (exit {self.exit_code}, {self.duration_ms:.0f} ms)"

    def summary(self) -> str:
        if self.ok:
            return self.success_line
        if self.status is RunStatus.TIMEOUT:
            return f"Execution timed out after {self.duration_ms / 1000:.1f}s"
        if self.status is RunStatus.COMPILE_ERROR:
            return "Compilation failed"
        if self.status is RunStatus.TOOL_MISSING:
            return f"No toolchain for {self.language.display}"
        return self.error_line

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "language": self.language.value,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "peak_memory_kb": self.peak_memory_kb,
            "command": self.command,
            "cwd": self.cwd,
            "message": self.message,
            "started_at": self.started_at,
        }


@dataclass
class ExecutionRequest:
    source: Path | str
    language: Language | None = None
    args: list[str] = field(default_factory=list)
    cwd: Path | str | None = None
    stdin: str = ""
    timeout: float = 30.0
    env: dict[str, str] = field(default_factory=dict)
    sandbox: bool = True
    capture_memory: bool = True
    label: str = ""


class ToolchainLocator:
    """Finds external binaries, honouring explicit config overrides."""

    def __init__(self, overrides: dict[str, str] | None = None) -> None:
        self._overrides = {k: v for k, v in (overrides or {}).items() if v}

    def find(self, *names: str) -> str | None:
        for name in names:
            override = self._overrides.get(name)
            if override and Path(override).exists():
                return override
            found = shutil.which(name)
            if found:
                return found
        return None

    def require(self, *names: str) -> str:
        found = self.find(*names)
        if not found:
            raise ToolNotFoundError(
                f"None of {', '.join(names)} is installed or on PATH",
                searched=list(names),
            )
        return found

    def version(self, binary: str, args: tuple[str, ...] = ("--version",)) -> str:
        try:
            proc = subprocess.run(  # noqa: S603
                [binary, *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            out = (proc.stdout or proc.stderr).strip().splitlines()
            return out[0][:120] if out else ""
        except (OSError, subprocess.SubprocessError):
            return ""

    def python(self) -> str:
        return self._overrides.get("python") or sys.executable or "python"

    def describe(self) -> dict[str, dict[str, str]]:
        """Snapshot of tool availability, persisted by the settings module."""
        checks = {
            "python": ("python", "python3"),
            "node": ("node",),
            "gcc": ("gcc", "cc", "clang"),
            "g++": ("g++", "c++", "clang++"),
            "git": ("git",),
            "tesseract": ("tesseract",),
            "arduino-cli": ("arduino-cli",),
            "platformio": ("platformio", "pio"),
        }
        return {
            tool: {
                "path": self.find(*candidates) or "",
                "version": self.version(candidates[0]) if self.find(*candidates) else "",
            }
            for tool, candidates in checks.items()
        }


class ExecutionEngine:
    """Compiles and runs user code with timeouts and captured output."""

    def __init__(
        self,
        events: EventBus | None = None,
        *,
        tools: ToolchainLocator | None = None,
        sandbox_dir: Path | None = None,
    ) -> None:
        self.events = events or EventBus()
        self.tools = tools or ToolchainLocator()
        self._sandbox_root = sandbox_dir

    # ------------------------------------------------------------------ api
    def run(self, request: ExecutionRequest) -> ExecutionResult:
        """Synchronously execute *request* and return the result."""
        source = Path(request.source).expanduser().resolve()
        language = request.language or detect_language(source)
        started = time.perf_counter()

        self.events.publish(
            Topic.CODE_RUN_STARTED,
            path=str(source),
            language=language.value,
            label=request.label,
        )

        if language not in EXEC_LANGUAGES and language is not Language.ARDUINO:
            result = self._reject(
                language, f"{language.display} cannot be executed by the built-in runner"
            )
            self._finish(result, started)
            return result

        workdir = self._prepare_workspace(request, source)
        staged = self._staged_path(source, workdir, request)
        try:
            if language.is_compiled:
                result = self._compile_and_run(request, language, staged, workdir, started)
            else:
                result = self._run_interpreted(request, language, staged, workdir, started)
        except ToolNotFoundError as exc:
            result = ExecutionResult(
                status=RunStatus.TOOL_MISSING,
                language=language,
                exit_code=None,
                stdout="",
                stderr="",
                duration_ms=(time.perf_counter() - started) * 1000,
                message=str(exc),
                cwd=str(workdir),
            )
            self._finish(result, started)
            return result
        except ExecutionError as exc:
            result = ExecutionResult(
                status=RunStatus.ERROR,
                language=language,
                exit_code=None,
                stdout="",
                stderr=str(exc),
                duration_ms=(time.perf_counter() - started) * 1000,
                message=str(exc),
                cwd=str(workdir),
            )
            self._finish(result, started)
            return result

        self._finish(result, started)
        return result

    # ------------------------------------------------------------- internals
    def _reject(self, language: Language, message: str) -> ExecutionResult:
        return ExecutionResult(
            status=RunStatus.REJECTED,
            language=language,
            exit_code=None,
            stdout="",
            stderr=message,
            duration_ms=0.0,
            message=message,
        )

    #: Cap on the sibling files copied into a sandbox, to keep staging cheap.
    MAX_STAGED_SIBLINGS = 200

    def _prepare_workspace(self, request: ExecutionRequest, source: Path) -> Path:
        """Create the working directory and stage the source for *request*.

        Layout rules, chosen so the entry point's own relative imports work:

        * The source lives inside a package (its directory has ``__init__.py``)
          -> the whole package directory is mirrored into ``<sandbox>/<pkg>/``
          and the process runs from the sandbox root.
        * Otherwise the file and its importable siblings are mirrored flat into
          the sandbox root, so ``open("data.txt")`` and ``import helper`` work.

        The original tree is never written to.
        """
        if not request.sandbox:
            return Path(request.cwd).resolve() if request.cwd else source.parent

        base = self._sandbox_root or Path(tempfile.gettempdir()) / "ecc-sandbox"
        base.mkdir(parents=True, exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix="run-", dir=str(base)))

        source_dir = source.parent
        try:
            if (source_dir / "__init__.py").is_file():
                target = workdir / source_dir.name
                shutil.copytree(
                    source_dir,
                    target,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".venv"),
                )
            else:
                shutil.copy2(source, workdir / source.name)
                self._stage_siblings(source_dir, workdir)
        except OSError as exc:
            raise ExecutionError(f"Cannot stage source for execution: {exc}") from exc
        return workdir

    def _stage_siblings(self, source_dir: Path, staged_dir: Path) -> None:
        """Copy importable siblings so local modules and data files resolve."""
        copied = 0
        try:
            entries = sorted(source_dir.iterdir())
        except OSError:
            return
        for entry in entries:
            if copied >= self.MAX_STAGED_SIBLINGS:
                break
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_file() and entry.suffix.lower() in STAGED_SUFFIXES:
                try:
                    shutil.copy2(entry, staged_dir / entry.name)
                    copied += 1
                except OSError:  # pragma: no cover - best effort
                    continue
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                try:
                    shutil.copytree(
                        entry,
                        staged_dir / entry.name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
                    )
                    copied += 1
                except OSError:  # pragma: no cover - best effort
                    continue

    def _child_env(self, request: ExecutionRequest, workdir: Path) -> dict[str, str]:
        env = dict(os.environ)
        if request.sandbox:
            for key in list(env):
                if key.startswith(("ECC_SECRET_", "OPENAI_", "ANTHROPIC_", "GEMINI_")):
                    env.pop(key, None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["HOME"] = str(workdir)
            env["TEMP"] = str(workdir)
            env["TMP"] = str(workdir)
            # The interpreter puts the *script's* directory on sys.path, so a
            # package entry point needs the sandbox root to import its package.
            env["PYTHONPATH"] = str(workdir)
        env.update(request.env)
        return env

    @staticmethod
    def _staged_path(source: Path, workdir: Path, request: ExecutionRequest) -> Path:
        """Where the entry point actually lives for this run.

        Sandboxed runs mirror the source's parent directory name inside the
        scratch dir (see :meth:`_prepare_workspace`); unsandboxed runs use the
        original file.
        """
        if not request.sandbox:
            return source
        source_dir = source.parent
        if (source_dir / "__init__.py").is_file():
            return workdir / source_dir.name / source.name
        return workdir / source.name

    def _run_interpreted(
        self,
        request: ExecutionRequest,
        language: Language,
        source: Path,
        workdir: Path,
        started: float,
    ) -> ExecutionResult:
        staged = source
        if language is Language.PYTHON:
            argv = [self.tools.python(), "-u", str(staged), *request.args]
        elif language in (Language.JAVASCRIPT, Language.TYPESCRIPT):
            node = self.tools.find("node", "nodejs")
            if not node:
                raise ToolNotFoundError("Node.js is not installed or on PATH")
            argv = [node, str(staged), *request.args]
        elif language is Language.SHELL:
            argv = [self._shell(), str(staged), *request.args]
        else:  # pragma: no cover - guarded by EXEC_LANGUAGES
            raise ExecutionError(f"No interpreter for {language.value}")
        # Run from the scratch root so ``pkg.module`` style imports resolve
        # against the staged mirror rather than the user's cwd.
        cwd = workdir
        return self._spawn(argv, request, workdir, staged, started, compile_first=False, cwd=cwd)

    def _compile_and_run(
        self,
        request: ExecutionRequest,
        language: Language,
        source: Path,
        workdir: Path,
        started: float,
    ) -> ExecutionResult:
        staged = source
        # One path for compile and run.  MinGW keeps an explicit ".out" suffix
        # rather than appending ".exe", so naming the output "a.out" and then
        # running "a.out.exe" fails with "file not found" on Windows.
        binary = workdir / ("a.exe" if os.name == "nt" else "a.out")
        if language is Language.C:
            compiler = self.tools.find("gcc", "cc", "clang")
            if not compiler:
                raise ToolNotFoundError("No C compiler found (gcc/cc/clang)")
            argv = [compiler, str(staged), "-o", str(binary), "-std=c17"]
        elif language in (Language.CPP, Language.ARDUINO):
            compiler = self.tools.find("g++", "c++", "clang++")
            if not compiler:
                raise ToolNotFoundError("No C++ compiler found (g++/c++/clang++)")
            argv = [compiler, str(staged), "-o", str(binary), "-std=c++17"]
        else:
            raise ExecutionError(f"{language.display} is not runnable locally")

        compile_result = self._spawn(
            argv, request, workdir, staged, started, compile_first=True, capture_memory=False
        )
        if compile_result.exit_code != 0:
            compile_result.status = RunStatus.COMPILE_ERROR
            compile_result.message = "Compilation failed"
            if not compile_result.stderr.strip():
                compile_result.stderr = (
                    f"{self.tools.find('gcc', 'cc', 'clang') or 'compiler'} exited with code "
                    f"{compile_result.exit_code} without diagnostics"
                )
            return compile_result
        return self._spawn(
            [str(binary), *request.args], request, workdir, staged, started, compile_first=False
        )

    def _spawn(
        self,
        argv: list[str],
        request: ExecutionRequest,
        workdir: Path,
        staged: Path,
        started: float,
        *,
        compile_first: bool,
        capture_memory: bool = True,
        cwd: Path | None = None,
    ) -> ExecutionResult:
        language = request.language or detect_language(staged)
        env = self._child_env(request, workdir)
        popen_kwargs: dict[str, Any] = {
            "cwd": str(cwd or workdir),
            "env": env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": False,
        }
        if os.name == "nt":
            # CREATE_NEW_PROCESS_GROUP isolates Ctrl+C from the shell and lets
            # taskkill /T reach grandchildren on timeout.
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            # new session == new process group, so killpg() reaches children
            popen_kwargs["start_new_session"] = True

        _log.debug("execution.spawn argv=%s cwd=%s", argv, workdir)
        try:
            proc = subprocess.Popen(argv, **popen_kwargs)  # noqa: S603 - argv list, no shell
        except FileNotFoundError as exc:
            raise ToolNotFoundError(f"Cannot start {argv[0]}: {exc}") from exc
        except OSError as exc:
            if _is_bad_binary(exc):
                # The file exists but is not a runnable program: a broken or
                # mismatched toolchain, not a problem with the user's code.
                raise ToolNotFoundError(
                    f"No usable {language.display} toolchain: {argv[0]} exists but "
                    f"cannot be executed as a program",
                    binary=argv[0],
                    detail=str(exc),
                ) from exc
            if getattr(exc, "winerror", None) in _POLICY_BLOCKED_WINERRORS:
                # Smart App Control / WDAC / AppLocker refused to launch the
                # file.  Nothing is wrong with the code or the toolchain, so
                # say what actually happened instead of a bare WinError.
                raise ExecutionError(
                    f"Windows blocked {Path(argv[0]).name} from running "
                    f"(Smart App Control or an application control policy): {exc}"
                ) from exc
            raise ExecutionError(f"Cannot start process: {exc}") from exc

        try:
            stdout, stderr = proc.communicate(
                input=request.stdin.encode("utf-8") if request.stdin else None,
                timeout=request.timeout,
            )
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover
                stdout, stderr = b"", b""

        duration = (time.perf_counter() - started) * 1000
        out_text, out_trunc = _decode(stdout)
        err_text, err_trunc = _decode(stderr)
        if compile_first and err_trunc:
            err_text = _clip(err_text)
        peak = self._peak_memory(proc.pid) if (capture_memory and request.capture_memory) else None

        status = RunStatus.OK
        if timed_out:
            status = RunStatus.TIMEOUT
            err_text += f"\nExecution timed out after {request.timeout:g}s and the process was killed."
        elif proc.returncode not in (0, None):
            status = RunStatus.ERROR

        return ExecutionResult(
            status=status,
            language=language,
            exit_code=None if timed_out else proc.returncode,
            stdout=out_text,
            stderr=err_text,
            duration_ms=duration,
            peak_memory_kb=peak,
            command=argv,
            cwd=str(workdir),
            truncated=out_trunc or err_trunc,
        )

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        """Terminate the child *and* anything it spawned."""
        try:
            if os.name == "nt":
                subprocess.run(  # noqa: S603
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
            else:
                import signal

                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
            _log.warning("execution.kill_failed pid=%s error=%s", proc.pid, exc)
        finally:
            try:
                proc.kill()
            except OSError:  # pragma: no cover
                pass

    @staticmethod
    def _peak_memory(pid: int) -> int | None:
        """Peak RSS in KB.  Best effort; ``None`` when unavailable."""
        try:
            import resource
        except ImportError:
            return None
        try:  # pragma: no cover - child already exited
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            return int(usage.ru_maxrss)
        except (ValueError, OSError):
            return None

    @staticmethod
    def _shell() -> str:
        if os.name == "nt":
            return os.environ.get("COMSPEC", "cmd.exe")
        return os.environ.get("SHELL", "/bin/sh")

    def _finish(self, result: ExecutionResult, started: float) -> None:
        if not result.duration_ms:
            result.duration_ms = (time.perf_counter() - started) * 1000
        safe = {**result.to_dict(), "stdout": redact(result.stdout[-2000:]), "stderr": redact(result.stderr[-2000:])}
        self.events.publish(Topic.CODE_RUN_FINISHED, **safe)
        _log.info(
            "execution.finished status=%s language=%s duration=%.0fms exit=%s",
            result.status.value,
            result.language.value,
            result.duration_ms,
            result.exit_code,
        )

    # ------------------------------------------------------------- utilities
    def run_json(self, source: Path | str, payload: str | None = None, **kwargs: Any) -> dict[str, Any]:
        """Run a JSON-producing program and parse stdout.

        Used by the DSA judge and the CV pipeline: a user program that reads one
        JSON request from stdin and writes one JSON response to stdout.
        """
        request = ExecutionRequest(
            source=source,
            stdin=json.dumps(payload or {}),
            sandbox=False,
            **kwargs,
        )
        result = self.run(request)
        if result.exit_code != 0:
            raise ExecutionError(
                result.stderr.strip() or f"Program exited with {result.exit_code}",
                stdout=result.stdout,
            )
        text = result.stdout.strip()
        if not text:
            return {}
        last_line = text.splitlines()[-1]
        try:
            parsed = json.loads(last_line)
        except json.JSONDecodeError as exc:
            raise ExecutionError(f"Program did not return JSON: {exc}", stdout=text) from exc
        return parsed if isinstance(parsed, dict) else {"result": parsed}


#: Windows error codes meaning "the file exists but is not a runnable program":
#: ERROR_BAD_EXE_FORMAT, ERROR_EXE_MACHINE_TYPE_MISMATCH,
#: ERROR_INVALID_EXE_ACTIVE_BITS.  Linux reports ENOEXEC (8) as errno.
_BAD_BINARY_WINERRORS = frozenset({193, 216, 2168})
# 4551: blocked by an Application Control (WDAC / Smart App Control) policy.
# 1260: blocked by a group policy (AppLocker / Software Restriction Policies).
_POLICY_BLOCKED_WINERRORS = frozenset({4551, 1260})
_BAD_BINARY_ERRNOS = frozenset({8})
_BAD_BINARY_MESSAGES = (
    "Bad EXE format",
    "not a valid Win32 application",
    "not compatible with the version of Windows you're running",
    "Exec format error",
)


def _is_bad_binary(exc: OSError) -> bool:
    return (
        getattr(exc, "winerror", None) in _BAD_BINARY_WINERRORS
        or getattr(exc, "errno", None) in _BAD_BINARY_ERRNOS
        or any(text in str(exc) for text in _BAD_BINARY_MESSAGES)
    )


def _decode(raw: bytes | None) -> tuple[str, bool]:
    if not raw:
        return "", False
    truncated = len(raw) > MAX_CAPTURE_BYTES
    raw = raw[:MAX_CAPTURE_BYTES]
    text = raw.decode("utf-8", errors="replace")
    if truncated:
        text += "\n... [output truncated]"
    return text, truncated


def _clip(text: str, limit: int = MAX_LINE_BYTES) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated]"


class ExecutionService:
    """Service wrapper: owns the engine, records runs, publishes events."""

    name = "execution"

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
        overrides = {
            "python": getattr(self.config.execution, "python_executable", ""),
            "node": getattr(self.config.execution, "node_executable", ""),
            "gcc": getattr(self.config.execution, "gcc_executable", ""),
            "g++": getattr(self.config.execution, "gxx_executable", ""),
        }
        self.engine = ExecutionEngine(self.events, tools=ToolchainLocator(overrides))
        self._runs: list[ExecutionResult] = []
        self._history: list[ExecutionRequest] = []

    # ------------------------------------------------------------------ api
    def run_file(self, path: str | Path, **kwargs: Any) -> ExecutionResult:
        source = Path(path)
        kwargs.setdefault("timeout", self.config.execution.timeout_seconds)
        kwargs.setdefault("sandbox", self.config.execution.sandbox_enabled)
        kwargs.setdefault("capture_memory", self.config.execution.capture_memory)
        request = ExecutionRequest(source=source, **kwargs)
        result = self.engine.run(request)
        self._remember(request, result)
        return result

    def run_source(
        self,
        source: str,
        language: Language | str = Language.PYTHON,
        *,
        filename: str = "",
        **kwargs: Any,
    ) -> ExecutionResult:
        """Run in-memory code by staging it in a temp file."""
        import tempfile

        lang = Language(language) if isinstance(language, str) else language
        suffix = {
            Language.PYTHON: ".py",
            Language.C: ".c",
            Language.CPP: ".cpp",
            Language.ARDUINO: ".ino",
            Language.JAVASCRIPT: ".js",
            Language.TYPESCRIPT: ".ts",
            Language.SHELL: ".sh",
        }.get(lang, ".txt")
        handle, path = tempfile.mkstemp(suffix=suffix, prefix="ecc-src-")
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(source)
        kwargs.setdefault("timeout", self.config.execution.timeout_seconds)
        request = ExecutionRequest(
            source=Path(path), language=lang, label=filename, **kwargs
        )
        result = self.engine.run(request)
        self._remember(request, result)
        return result

    def run_args(
        self,
        path: str | Path,
        argv: list[str],
        *,
        stdin: str = "",
        timeout: float = 30.0,
        language: Language | None = None,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        sandbox: bool = False,
    ) -> ExecutionResult:
        """Run with explicit arguments - the DSA judge uses this."""
        request = ExecutionRequest(
            source=Path(path),
            language=language,
            args=list(argv),
            stdin=stdin,
            timeout=timeout,
            cwd=cwd,
            env=env or {},
            sandbox=sandbox,
            capture_memory=False,
        )
        result = self.engine.run(request)
        self._remember(request, result)
        return result

    def check_source(self, path: str | Path, *, project_root: str | Path | None = None) -> dict[str, Any]:
        """``python -m py_compile`` style syntax check for interpreted files."""
        source = Path(path)
        language = detect_language(source)
        if language is Language.PYTHON:
            import py_compile
            import tempfile

            # py_compile insists on a regular file for its output, so the cache
            # goes to a temp file that is discarded immediately.
            with tempfile.TemporaryDirectory(prefix="ecc-compile-") as tmp:
                cache = Path(tmp) / f"{source.stem}.pyc"
                try:
                    py_compile.compile(str(source), doraise=True, cfile=str(cache))
                except py_compile.PyCompileError as exc:
                    return {
                        "ok": False,
                        "language": language.value,
                        "error": str(exc).strip(),
                        "line": _error_line(exc),
                    }
                except (OSError, SyntaxError, ValueError) as exc:
                    return {
                        "ok": False,
                        "language": language.value,
                        "error": str(exc).strip(),
                        "line": 0,
                    }
            return {"ok": True, "language": language.value, "error": "", "line": 0}
        return {
            "ok": True,
            "language": language.value,
            "error": "",
            "line": 0,
            "note": "syntax checking is only implemented for Python",
        }

    def supported_languages(self) -> list[dict[str, Any]]:
        return [
            {"id": lang.value, "name": lang.display, "compiled": lang.is_compiled}
            for lang in sorted(EXEC_LANGUAGES | {Language.ARDUINO}, key=lambda item: item.value)
        ]

    def tool_status(self) -> dict[str, dict[str, str]]:
        return self.engine.tools.describe()

    # ---------------------------------------------------------------- history
    def _remember(self, request: ExecutionRequest, result: ExecutionResult) -> None:
        self._runs.append(result)
        self._history.append(request)
        if len(self._runs) > 200:
            del self._runs[:-200]
            del self._history[:-200]
        self._persist(request, result)

    def _persist(self, request: ExecutionRequest, result: ExecutionResult) -> None:
        try:
            from ecc.data.models import ExecutionRun
            from ecc.data.repositories.base import BaseRepository

            database = self.container.require("database") if self.container else None
            if database is None:
                return
            with database.session() as session:
                BaseRepository(ExecutionRun, session).add(
                    ExecutionRun(
                        language=result.language.value,
                        command=" ".join(result.command),
                        exit_code=result.exit_code,
                        duration_ms=result.duration_ms,
                        peak_memory_kb=result.peak_memory_kb,
                        timed_out=result.status is RunStatus.TIMEOUT,
                        status=result.status.value,
                        stdout=result.stdout[-20000:],
                        stderr=result.stderr[-20000:],
                        meta={"source": str(request.source), "label": request.label},
                    )
                )
        except Exception as exc:  # noqa: BLE001 - history is best effort
            _log.debug("execution.persist_failed error=%s", exc)

    @property
    def recent_runs(self) -> list[ExecutionResult]:
        return list(self._runs)

    def clear_history(self) -> None:
        self._runs.clear()
        self._history.clear()

    def kill_all(self) -> int:
        return 0


def _error_line(exc: Exception) -> int:
    text = str(exc)
    for token in ("line ", "第"):
        if token in text:
            tail = text.split(token, 1)[1]
            digits = "".join(c for c in tail if c.isdigit())
            if digits:
                return int(digits)
    return 0