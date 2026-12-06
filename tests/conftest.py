"""Shared pytest fixtures.

Every test runs against a temporary ``ECC_HOME`` so nothing touches the real
user profile, and a fresh SQLite file per test.  GUI tests are marked and are
skipped automatically when no display is available.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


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


@pytest.fixture
def database(ecc_home: Path):
    """A ready database with the full schema created."""
    from ecc.data.db import Database
    from ecc.data.migrations import ensure_schema
    from ecc.data.models import Base

    db = Database(ecc_home / "test.db")
    db.create_all(Base.metadata)
    ensure_schema(db)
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