"""Execution engine and execution-module tests."""

from __future__ import annotations

import os
import shutil
import textwrap
from pathlib import Path

import pytest

from ecc.core.errors import ExecutionError, ToolNotFoundError
from ecc.core.events import Event, EventBus, Topic
from ecc.modules.execution.engine import (
    ExecutionEngine,
    ExecutionRequest,
    ExecutionService,
    Language,
    RunStatus,
    ToolchainLocator,
    detect_language,
)


@pytest.fixture
def engine(bus: EventBus) -> ExecutionEngine:
    return ExecutionEngine(bus)


def write(base: Path, name: str, body: str) -> Path:
    """Write a dedented source file at ``base/name`` (base may be a file's dir)."""
    base = Path(base)
    path = base / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def working_compiler(*candidates: str) -> str | None:
    """Return the first compiler that can actually build a trivial program.

    Presence on PATH is not enough - a half-installed or mismatched toolchain
    (a common state for MinGW packages) exits non-zero without diagnostics, and
    such a compiler must not be mistaken for a code error.
    """
    import subprocess
    import tempfile

    for name in candidates:
        binary = shutil.which(name)
        if not binary:
            continue
        tmp = Path(tempfile.mkdtemp())
        is_cpp = "++" in name
        src = tmp / ("probe.cpp" if is_cpp else "probe.c")
        src.write_text("int main(){return 0;}", encoding="utf-8")
        try:
            proc = subprocess.run(  # noqa: S603
                [binary, str(src), "-o", str(tmp / "probe.out")],
                capture_output=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0:
            return binary
    return None


@pytest.fixture(scope="session")
def c_compiler() -> str:
    compiler = working_compiler("gcc", "cc", "clang")
    if not compiler:
        pytest.skip("no working C compiler on this machine")
    return compiler


@pytest.fixture(scope="session")
def cpp_compiler() -> str:
    compiler = working_compiler("g++", "c++", "clang++")
    if not compiler:
        pytest.skip("no working C++ compiler on this machine")
    return compiler


@pytest.fixture(scope="session")
def compiled_binaries_run(c_compiler: str) -> None:
    """Skip when the OS refuses to launch freshly compiled programs.

    Windows Smart App Control / WDAC blocks unsigned executables built in a
    temp directory (WinError 4551).  That is a machine policy, not an ECC bug,
    so tests that need to *run* a compiled program skip with the reason.
    """
    import subprocess
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    src = tmp / "probe.c"
    src.write_text("int main(void){return 0;}", encoding="utf-8")
    exe = tmp / ("probe.exe" if os.name == "nt" else "probe")
    subprocess.run([c_compiler, str(src), "-o", str(exe)], capture_output=True, timeout=60, check=False)  # noqa: S603
    try:
        subprocess.run([str(exe)], capture_output=True, timeout=30, check=False)  # noqa: S603
    except OSError as exc:
        pytest.skip(f"OS blocks running compiled programs: {exc}")


@pytest.fixture(scope="session")
def node_binary() -> str:
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        pytest.skip("node not installed")
    return node


def _fake_binary(tmp_path: Path) -> str:
    """A path that exists but is not a runnable program."""
    path = tmp_path / ("not-a-program.exe" if os.name == "nt" else "not-a-program")
    path.write_bytes(b"\x00\x01\x02\x03")
    return str(path)


def _failing_binary(tmp_path: Path) -> str:
    """A program that runs and exits non-zero without writing anything."""
    if os.name == "nt":
        path = tmp_path / "failing.bat"
        path.write_text("@exit /b 1\n", encoding="ascii")
    else:
        path = tmp_path / "failing.sh"
        path.write_text("#!/bin/sh\nexit 1\n", encoding="ascii")
        path.chmod(0o755)
    return str(path)


# --------------------------------------------------------------- detection
class TestLanguageDetection:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("a.py", Language.PYTHON),
            ("a.C", Language.C),
            ("a.hpp", Language.CPP),
            ("a.ino", Language.ARDUINO),
            ("a.js", Language.JAVASCRIPT),
            ("a.ts", Language.TYPESCRIPT),
            ("a.sh", Language.SHELL),
            ("a.unknown", Language.PYTHON),
        ],
    )
    def test_by_extension(self, name: str, expected: Language):
        assert detect_language(name) is expected

    def test_enums_are_unique(self):
        values = [lang.value for lang in Language]
        assert len(values) == len(set(values))

    def test_compiled_flag(self):
        assert Language.CPP.is_compiled
        assert not Language.PYTHON.is_compiled

    def test_display_names(self):
        assert all(lang.display for lang in Language)


# ------------------------------------------------------------- tool locator
class TestToolchainLocator:
    def test_finds_python(self):
        locator = ToolchainLocator()
        assert Path(locator.python()).exists()

    def test_require_missing_tool(self):
        with pytest.raises(ToolNotFoundError):
            ToolchainLocator().require("definitely-not-a-real-binary-xyz")

    def test_override_wins_when_valid(self, tmp_path: Path):
        fake = tmp_path / "mytool"
        fake.write_text("#!/bin/sh\n")
        locator = ToolchainLocator({"python": str(fake)})
        assert locator.find("python") == str(fake)

    def test_ignored_override_falls_back(self):
        locator = ToolchainLocator({"python": "C:/nonexistent/python.exe"})
        assert locator.find("python") != "C:/nonexistent/python.exe"

    def test_describe_returns_snapshot(self):
        snapshot = ToolchainLocator().describe()
        assert "python" in snapshot and "git" in snapshot
        assert snapshot["python"]["path"]

    def test_version_of_missing_binary(self):
        assert ToolchainLocator().version("definitely-not-real-xyz") == ""


# ------------------------------------------------------------------ running
class TestPythonExecution:
    def test_stdout(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "hello.py", "print('hello world')")
        result = engine.run(ExecutionRequest(source=src))
        assert result.ok
        assert "hello world" in result.stdout
        assert result.exit_code == 0
        assert result.language is Language.PYTHON

    def test_stderr_captured_separately(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "err.py", "import sys; sys.stderr.write('bad'); sys.exit(3)")
        result = engine.run(ExecutionRequest(source=src))
        assert not result.ok
        assert "bad" in result.stderr
        assert "bad" not in result.stdout
        assert result.exit_code == 3

    def test_exit_code(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "code.py", "raise SystemExit(42)")
        assert engine.run(ExecutionRequest(source=src)).exit_code == 42

    def test_syntax_error_reports_line(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "broken.py", "def x(:\n    pass")
        result = engine.run(ExecutionRequest(source=src))
        assert result.status is RunStatus.ERROR
        assert "SyntaxError" in result.stderr

    def test_stdin_is_delivered(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "echo.py", "print(input().upper())")
        result = engine.run(ExecutionRequest(source=src, stdin="shout"))
        assert "SHOUT" in result.stdout

    def test_args_are_passed(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "args.py", "import sys; print(sys.argv[1:])")
        result = engine.run(ExecutionRequest(source=src, args=["a", "b"]))
        assert "'a'" in result.stdout and "'b'" in result.stdout

    def test_timing_measured(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "slow.py", "import time; time.sleep(0.15)")
        result = engine.run(ExecutionRequest(source=src))
        assert result.duration_ms >= 140

    def test_command_line_is_list_not_string(self, engine: ExecutionEngine, tmp_path: Path):
        """Shell metacharacters in args must be inert."""
        src = write(tmp_path, "args.py", "import sys; print(len(sys.argv))")
        result = engine.run(
            ExecutionRequest(source=src, args=["; rm -rf /", "$(whoami)", "`id`"])
        )
        assert result.ok
        assert all(isinstance(part, str) for part in result.command)

    def test_unicode_output(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "uni.py", "print('héllo — wörld ✓')")
        assert "héllo" in engine.run(ExecutionRequest(source=src)).stdout


class TestTimeout:
    def test_timeout_kills_process(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "hang.py", "import time\nwhile True: time.sleep(0.05)")
        result = engine.run(ExecutionRequest(source=src, timeout=0.6))
        assert result.status is RunStatus.TIMEOUT
        assert "timed out" in result.stderr.lower()
        assert result.exit_code is None

    def test_child_process_is_killed(self, engine: ExecutionEngine, tmp_path: Path):
        """A spawned grandchild must die with the parent on timeout."""
        src = write(
            tmp_path,
            "spawn.py",
            """
            import subprocess, sys, time
            marker = sys.argv[1]
            code = (
                "import time, pathlib; time.sleep(2); "
                "pathlib.Path(sys.argv[1]).write_text('x')"
            )
            subprocess.Popen([sys.executable, "-c", code, marker])
            print("spawned", flush=True)
            time.sleep(30)
            """,
        )
        marker = tmp_path / "still_running.txt"
        result = engine.run(
            ExecutionRequest(source=src, args=[str(marker)], timeout=0.8, sandbox=False)
        )
        assert result.status is RunStatus.TIMEOUT, result.stderr

        import time as _t

        _t.sleep(3)
        assert not marker.exists(), "grandchild survived the timeout"


class TestCompiledExecution:
    def test_c_program(
        self, engine: ExecutionEngine, c_compiler: str, compiled_binaries_run: None, tmp_path: Path
    ):
        src = write(
            tmp_path, "main.c", '#include <stdio.h>\nint main(void){puts("hi from C");return 0;}'
        )
        result = engine.run(ExecutionRequest(source=src))
        assert result.ok, result.stderr
        assert "hi from C" in result.stdout

    def test_c_compile_error(self, engine: ExecutionEngine, c_compiler: str, tmp_path: Path):
        src = write(tmp_path, "bad.c", "int main(void) { this is not c; }")
        result = engine.run(ExecutionRequest(source=src))
        assert result.status is RunStatus.COMPILE_ERROR
        assert result.message == "Compilation failed"
        assert result.stderr

    def test_cpp_program(
        self, engine: ExecutionEngine, cpp_compiler: str, compiled_binaries_run: None, tmp_path: Path
    ):
        src = write(
            tmp_path,
            "main.cpp",
            '#include <iostream>\nint main(){std::cout << "cpp ok" << std::endl;}',
        )
        result = engine.run(ExecutionRequest(source=src))
        assert result.ok, result.stderr
        assert "cpp ok" in result.stdout

    def test_compiled_program_receives_args(
        self, engine: ExecutionEngine, c_compiler: str, compiled_binaries_run: None, tmp_path: Path
    ):
        src = write(tmp_path, "args.c", '#include <stdio.h>\nint main(int c,char**v){printf("%s\\n",v[1]);}')
        result = engine.run(ExecutionRequest(source=src, args=["hello-arg"]))
        assert result.ok and "hello-arg" in result.stdout

    def test_unlaunchable_compiler_reports_tool_missing(
        self, bus: EventBus, tmp_path: Path
    ):
        """A toolchain that cannot be launched must surface as TOOL_MISSING."""
        engine = ExecutionEngine(bus, tools=ToolchainLocator({"g++": _fake_binary(tmp_path)}))
        result = engine.run(ExecutionRequest(source=write(tmp_path, "m.cpp", "int main(){}")))
        assert result.status is RunStatus.TOOL_MISSING
        assert "C++" in result.message

    def test_missing_compiler_reports_tool_missing(self, bus: EventBus, tmp_path: Path):
        engine = ExecutionEngine(bus, tools=ToolchainLocator({"gcc": "C:/nope/none.exe"}))
        result = engine.run(ExecutionRequest(source=write(tmp_path, "m.c", "int main(){}")))
        # falls back to a real compiler on PATH, or reports the tool as missing
        if result.status is RunStatus.ERROR and "Windows blocked" in result.stderr:
            pytest.skip("OS policy blocks running compiled programs")
        assert result.status in (RunStatus.OK, RunStatus.COMPILE_ERROR, RunStatus.TOOL_MISSING)

    def test_silent_compiler_failure_gets_a_message(
        self, bus: EventBus, tmp_path: Path
    ):
        """Compilers that fail without diagnostics still get a readable error."""
        engine = ExecutionEngine(bus, tools=ToolchainLocator({"g++": _failing_binary(tmp_path)}))
        result = engine.run(ExecutionRequest(source=write(tmp_path, "x.cpp", "int main(){}")))
        assert result.status is RunStatus.COMPILE_ERROR
        assert result.stderr.strip()


class TestJavaScriptExecution:
    def test_node_program(self, engine: ExecutionEngine, node_binary: str, tmp_path: Path):
        src = write(tmp_path, "m.js", "console.log('js works');")
        result = engine.run(ExecutionRequest(source=src))
        assert result.ok and "js works" in result.stdout


class TestUnsupportedLanguages:
    def test_rejected_language(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "m.rs", "fn main(){}")
        result = engine.run(ExecutionRequest(source=src))
        assert result.status is RunStatus.REJECTED

    def test_missing_source(self, engine: ExecutionEngine, tmp_path: Path):
        with pytest.raises((ExecutionError, OSError, FileNotFoundError)):
            engine.run(ExecutionRequest(source=tmp_path / "nope.py"))


class TestSandbox:
    def test_original_tree_not_modified(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "writer.py", "open('side_effect.txt','w').write('x')")
        before = set(p.name for p in tmp_path.iterdir())
        result = engine.run(ExecutionRequest(source=src, sandbox=True))
        assert result.ok
        assert not (tmp_path / "side_effect.txt").exists()
        assert set(p.name for p in tmp_path.iterdir()) == before

    def test_sandboxed_run_can_still_write(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "writer2.py", "open('side_effect.txt','w').write('x')")
        result = engine.run(ExecutionRequest(source=src, sandbox=True))
        assert result.ok
        assert "Traceback" not in result.stderr

    def test_secrets_stripped_from_child_env(self, engine: ExecutionEngine, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("ECC_SECRET_TEST_KEY", "super-secret-value")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
        src = write(
            tmp_path,
            "env.py",
            """
            import os
            leak = [k for k in os.environ if k.startswith(('ECC_SECRET_', 'OPENAI_'))]
            print("LEAKED" if leak else "clean")
            """,
        )
        result = engine.run(ExecutionRequest(source=src, sandbox=True))
        assert "clean" in result.stdout

    def test_env_overrides_reach_child(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "env2.py", "import os; print(os.environ.get('ECC_TEST', 'missing'))")
        result = engine.run(
            ExecutionRequest(source=src, sandbox=True, env={"ECC_TEST": "present"})
        )
        assert "present" in result.stdout

    def test_relative_imports_still_work(self, engine: ExecutionEngine, tmp_path: Path):
        """Staged copies must keep sibling modules resolvable."""
        (tmp_path / "pkg").mkdir(exist_ok=True)
        (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (tmp_path / "pkg" / "helper.py").write_text("VALUE = 7\n", encoding="utf-8")
        src = write(tmp_path / "pkg", "main.py", "from pkg.helper import VALUE\nprint(VALUE)")
        result = engine.run(ExecutionRequest(source=src, sandbox=True))
        assert result.ok, result.stderr
        assert "7" in result.stdout

    def test_sibling_data_files_are_staged(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "reader.py", "print(open('data.txt').read().strip())")
        (tmp_path / "data.txt").write_text("staged", encoding="utf-8")
        result = engine.run(ExecutionRequest(source=src, sandbox=True))
        assert result.ok and "staged" in result.stdout


class TestOutputLimits:
    def test_large_output_truncated(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "big.py", "print('x' * 5_000_000)")
        result = engine.run(ExecutionRequest(source=src))
        assert result.truncated
        assert "truncated" in result.stdout
        assert len(result.stdout) < 3_000_000

    def test_moderate_output_not_truncated(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "med.py", "print('y' * 1000)")
        assert not engine.run(ExecutionRequest(source=src)).truncated


class TestEvents:
    def test_started_and_finished_published(self, bus: EventBus, tmp_path: Path):
        seen: list[str] = []
        bus.subscribe(Topic.CODE_RUN_STARTED, lambda e: seen.append("start"))
        bus.subscribe(Topic.CODE_RUN_FINISHED, lambda e: seen.append("finish"))
        src = write(tmp_path, "e.py", "print(1)")
        ExecutionEngine(bus).run(ExecutionRequest(source=src))
        assert seen == ["start", "finish"]

    def test_finished_payload_is_serialisable(self, bus: EventBus, tmp_path: Path):
        import json

        captured: list[Event] = []
        bus.subscribe(Topic.CODE_RUN_FINISHED, captured.append)
        src = write(tmp_path, "e2.py", "print(1)")
        ExecutionEngine(bus).run(ExecutionRequest(source=src))
        json.dumps(captured[0].payload)  # must not raise

    def test_secrets_redacted_in_event_payload(self, bus: EventBus, tmp_path: Path):
        captured: list[Event] = []
        bus.subscribe(Topic.CODE_RUN_FINISHED, captured.append)
        src = write(tmp_path, "leak.py", "print('token=ghp_abcdefghijklmnopqrstuv')")
        ExecutionEngine(bus).run(ExecutionRequest(source=src))
        assert "ghp_abcdefghijklmnopqrstuv" not in captured[0].payload["stdout"]

    def test_events_even_on_failure(self, bus: EventBus, tmp_path: Path):
        captured: list[Event] = []
        bus.subscribe(Topic.CODE_RUN_FINISHED, captured.append)
        src = write(tmp_path, "f.py", "raise ValueError('nope')")
        ExecutionEngine(bus).run(ExecutionRequest(source=src))
        assert captured and captured[0].payload["status"] == "error"


# ------------------------------------------------------------------ service
class TestExecutionService:
    @pytest.fixture
    def service(self, container, bus) -> ExecutionService:
        return ExecutionService(container, bus)

    def test_run_source(self, service: ExecutionService):
        result = service.run_source("print('from source')", Language.PYTHON)
        assert "from source" in result.stdout

    def test_run_source_detects_language(self, service: ExecutionService):
        result = service.run_source("print(1)", "python")
        assert result.language is Language.PYTHON

    def test_run_file(self, service: ExecutionService, tmp_path: Path):
        src = write(tmp_path, "f.py", "print('file')")
        assert "file" in service.run_file(src).stdout

    def test_run_args(self, service: ExecutionService, tmp_path: Path):
        src = write(tmp_path, "a.py", "import sys; print(sys.argv[1])")
        assert service.run_args(src, ["first"]).stdout.strip() == "first"

    def test_history_is_tracked(self, service: ExecutionService):
        service.run_source("print(1)")
        service.run_source("print(2)")
        assert len(service.recent_runs) == 2
        service.clear_history()
        assert service.recent_runs == []

    def test_check_source_passes(self, service: ExecutionService, tmp_path: Path):
        src = write(tmp_path, "ok.py", "x = 1\n")
        assert service.check_source(src)["ok"]

    def test_check_source_fails_with_line(self, service: ExecutionService, tmp_path: Path):
        src = write(tmp_path, "bad.py", "x = 1\ndef f(:\n")
        result = service.check_source(src)
        assert not result["ok"]
        assert result["error"]
        assert result["line"] >= 1

    def test_check_source_non_python_is_permissive(self, service: ExecutionService, tmp_path: Path):
        src = write(tmp_path, "x.c", "int main(){")
        result = service.check_source(src)
        assert result["ok"] and "note" in result

    def test_supported_languages_listed(self, service: ExecutionService):
        names = {item["id"] for item in service.supported_languages()}
        assert {"python", "c", "cpp", "javascript"} <= names

    def test_tool_status(self, service: ExecutionService):
        status = service.tool_status()
        assert status["python"]["path"]

    def test_runs_persisted_when_database_registered(self, container, bus, database, tmp_path):
        from ecc.data.models import ExecutionRun
        from ecc.data.repositories.base import BaseRepository

        container.register(database, "database")
        service = ExecutionService(container, bus)
        service.run_source("print('persist me')")
        with database.session() as s:
            assert BaseRepository(ExecutionRun, s).count() == 1

    def test_persistence_is_best_effort(self, container, bus, tmp_path):
        """A database failure must not break running code."""
        service = ExecutionService(container, bus)  # no database registered
        result = service.run_source("print('fine')")
        assert result.ok
        assert "fine" in result.stdout


class TestRunJson:
    def test_json_protocol(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(
            tmp_path,
            "proto.py",
            """
            import json, sys
            req = json.loads(sys.stdin.read() or "{}")
            print(json.dumps({"ok": True, "sum": req.get("a", 0) + req.get("b", 0)}))
            """,
        )
        assert engine.run_json(src, {"a": 2, "b": 3})["sum"] == 5

    def test_non_json_output_raises(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "bad_proto.py", "print('not json')")
        with pytest.raises(ExecutionError):
            engine.run_json(src)

    def test_nonzero_exit_raises(self, engine: ExecutionEngine, tmp_path: Path):
        src = write(tmp_path, "fail_proto.py", "import sys; sys.exit(1)")
        with pytest.raises(ExecutionError):
            engine.run_json(src)


class TestResultShape:
    def test_summary_strings(self, engine: ExecutionEngine, tmp_path: Path):
        ok = engine.run(ExecutionRequest(source=write(tmp_path, "o.py", "print(1)")))
        assert "exit code 0" in ok.summary()
        bad = engine.run(ExecutionRequest(source=write(tmp_path, "b.py", "raise SystemExit(1)")))
        assert "exit 1" in bad.summary()
        assert bad.error_line

    def test_to_dict_keys(self, engine: ExecutionEngine, tmp_path: Path):
        result = engine.run(ExecutionRequest(source=write(tmp_path, "d.py", "print(1)")))
        payload = result.to_dict()
        for key in ("status", "language", "exit_code", "stdout", "stderr", "duration_ms"):
            assert key in payload

    def test_status_enum_values(self):
        assert RunStatus.OK.value == "ok"
        assert {s.value for s in RunStatus} >= {"ok", "error", "timeout", "tool_missing"}


def test_module_metadata():
    from ecc.modules.execution import __all__

    assert "ExecutionService" in __all__
    assert "Language" in __all__