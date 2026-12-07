"""Shared pytest fixtures.

Every test runs against a temporary ``ECC_HOME`` so nothing touches the real
user profile, and a fresh SQLite file per test.  GUI tests are marked and are
skipped automatically when no display is available.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Safety net: conftest is imported before any test module, so this runs before
# anything can import ``ecc``.  Without it, code that resolves paths at import
# time (or a test that forgets the ``ecc_home`` fixture) would read and write
# the developer's real profile under %LOCALAPPDATA%\ecc.  Per-test fixtures
# still override this with their own temporary directory.
_SESSION_HOME = Path(tempfile.mkdtemp(prefix="ecc-test-home-"))
os.environ["ECC_HOME"] = str(_SESSION_HOME)
os.environ["ECC_PROFILE"] = "test"
os.environ.pop("ECC_DATABASE", None)


#: Whole files whose tests spawn real processes (git, compilers, interpreters).
SLOW_FILES = {"test_git_client.py", "test_execution.py"}
#: Individual slow tests elsewhere (each runs real subprocesses for seconds).
SLOW_TESTS = {
    "test_modules.py::TestDSAService::test_solutions_persisted",
    "test_modules.py::TestDSAService::test_submit_correct_solution",
    "test_modules.py::TestDSAService::test_submit_wrong_solution",
    "test_modules.py::TestMonitorService::test_processes",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark process-spawning tests ``slow``.

    ``python -m pytest -m "not slow"`` is the quick inner-loop run; CI and a
    plain ``python -m pytest`` still run everything.
    """
    slow = pytest.mark.slow
    for item in items:
        filename = item.path.name
        short_id = f"{filename}::{item.nodeid.split('::', 1)[-1]}"
        if filename in SLOW_FILES or short_id in SLOW_TESTS:
            item.add_marker(slow)


def _has_display() -> bool:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False
    return True


requires_display = pytest.mark.skipif(
    not _has_display(), reason="no display available for Qt tests"
)


@pytest.fixture
def ecc_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated ECC home; also resets the paths singleton."""
    from ecc.core.paths import get_paths, reset_paths

    home = tmp_path / "ecc-home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ECC_HOME", str(home))
    monkeypatch.setenv("ECC_PROFILE", "test")
    monkeypatch.delenv("ECC_DATABASE", raising=False)
    reset_paths()
    paths = get_paths().ensure()
    yield paths.root
    reset_paths()


@pytest.fixture(scope="session")
def _schema_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A database file with the full schema, built once per test session.

    Creating 41 tables and 180 indexes costs ~1.2 s; copying the finished file
    costs a few milliseconds.  Every ``database`` fixture starts from a copy,
    so tests stay fully isolated from one another.
    """
    from ecc.data.db import Database
    from ecc.data.migrations import ensure_schema

    path = tmp_path_factory.mktemp("schema") / "template.db"
    db = Database(path)
    ensure_schema(db)  # the same create-and-stamp path a first launch takes
    db.dispose()
    return path


@pytest.fixture
def database(ecc_home: Path, _schema_template: Path):
    """A ready database with the full schema created (a fresh copy per test)."""
    from ecc.data.db import Database
    from ecc.data.models import Base

    target = ecc_home / "test.db"
    shutil.copyfile(_schema_template, target)
    db = Database(target)
    # The schema is already there; this only marks the handle ready (every
    # CREATE is skipped by checkfirst) so behaviour matches the old fixture.
    db.create_all(Base.metadata)
    yield db
    db.dispose()


@pytest.fixture
def session(database):
    """An open session whose changes are committed on success.

    Committing eagerly means other connections (and ``database.stats()``) see
    the same rows.  Tests that need to assert on a constraint failure use the
    local ``session_nested`` helper to roll back cleanly.
    """
    s = database.session_factory()()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


@pytest.fixture
def bus() -> EventBus:  # noqa: F821
    from ecc.core.events import EventBus

    return EventBus()


@pytest.fixture
def container(bus):
    from ecc.core.services import ServiceContainer

    return ServiceContainer(bus)


@pytest.fixture
def temp_workspace(tmp_path: Path) -> Path:
    """A small source tree used by project/execution tests."""
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "main.py").write_text(
        "def add(a, b):\n    return a + b\n\n\nif __name__ == '__main__':\n    print(add(2, 3))\n",
        encoding="utf-8",
    )
    (root / "src" / "lib.c").write_text(
        "#include <stdio.h>\nint main(void){ printf(\"hello from C\\n\"); return 0; }\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Test project\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "junk.js").write_text("// ignored\n", encoding="utf-8")
    return root


@pytest.fixture
def git_repo(temp_workspace: Path) -> Path:
    """A git repository with one commit on ``main``."""
    import subprocess

    def run(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=temp_workspace,
            capture_output=True,
            check=True,
            env={**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
                 "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"},
        )

    if shutil.which("git") is None:  # pragma: no cover
        pytest.skip("git is not installed")
    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "Test")
    run("add", ".")
    run("commit", "-q", "-m", "Initial commit")
    return temp_workspace


@pytest.fixture
def qapp(ecc_home: Path, request):
    """A single QApplication for the whole test session."""
    pytest.importorskip("pytestqt")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


@pytest.fixture
def project(session, temp_workspace: Path):
    from ecc.data.repositories import ProjectRepository

    return ProjectRepository(session).create("Test Project", temp_workspace)


# ------------------------------------------------------------------ firmware
#: Stands in for arduino-cli: same arguments, same kind of output, same exit codes.
FAKE_ARDUINO_CLI = textwrap.dedent('''
    import os, sys, time
    args = sys.argv[1:]
    sketch = args[-1]
    name = os.path.basename(sketch)
    if args[0] == "compile":
        print("> fake compile " + args[args.index("--fqbn") + 1], flush=True)
        source = open(os.path.join(sketch, name + ".ino"), encoding="utf-8").read()
        if "SLOW" in source:
            for i in range(600):
                print("compiling %d" % i, flush=True)
                time.sleep(0.05)
        if "BROKEN" in source:
            print(os.path.join(sketch, name + ".ino") + ":3:5: error: 'BROKEN' was not declared in this scope")
            print("Error during build: exit status 1")
            sys.exit(1)
        print("Sketch uses 924 bytes (2%) of program storage space. Maximum is 32256 bytes.")
        print("Global variables use 9 bytes (0%) of dynamic memory, leaving 2039 bytes for local "
              "variables. Maximum is 2048 bytes.")
        print("PYTHONPATH=" + os.environ.get("PYTHONPATH", "<unset>"))
    elif args[0] == "upload":
        port = args[args.index("-p") + 1] if "-p" in args else "<none>"
        print("uploading to " + port, flush=True)
        sys.stdout.write("Writing | 50%\\rWriting | 100%\\n")
        if os.environ.get("FAKE_UPLOAD_FAIL"):
            print("avrdude: stk500_recv(): programmer is not responding")
            sys.exit(1)
        print("avrdude done.  Thank you.")
''')


@pytest.fixture
def fake_arduino_cli(tmp_path):
    script = tmp_path / "fake_arduino_cli.py"
    script.write_text(FAKE_ARDUINO_CLI, encoding="utf-8")
    from ecc.modules.embedded.firmware import Tool

    return Tool("arduino-cli", (sys.executable, str(script)), "settings")
