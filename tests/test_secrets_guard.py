"""The net that keeps one device's router address and key out of the repository.

Fake secrets are assembled at run time so this file itself holds nothing the
scanner would flag.  Real git repositories in a temp folder prove the part
that matters: a secret added in one commit and removed in the next is still
caught, because it is still in what gets pushed.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_secrets", ROOT / "tools" / "check_secrets.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_secrets"] = module
    spec.loader.exec_module(module)
    return module


cs = _load_checker()

FAKE_KEY = "sk-" + "a1b2c3d4" * 4
FAKE_URL = "https://" + "my-private-router" + ".example.net/v1"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch):
    """A scratch git repository the checker is pointed at."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "T")
    monkeypatch.setattr(cs, "ROOT", tmp_path)

    def commit(name: str, text: str, message: str = "change") -> str:
        (tmp_path / name).write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-q", "-m", message)
        return git("rev-parse", "HEAD")

    repo.git, repo.commit, repo.path = git, commit, tmp_path
    return repo


# ------------------------------------------------------------------ shapes
@pytest.mark.parametrize(
    "line",
    [
        f'KEY = "{FAKE_KEY}"',
        "token = " + "ghp_" + "A1b2C3d4" * 5,
        "aws = " + "AKIA" + "ABCDEFGHIJKLMNOP",
        "-----BEGIN " + "RSA PRIVATE KEY-----",
        "Authorization: Bearer " + "x" * 40,
    ],
)
def test_key_shapes_are_flagged(line: str):
    assert cs.scan_lines("f.py", [(1, line)], {})


@pytest.mark.parametrize(
    "line",
    [
        "task-scheduler and risk-assessment-framework-for-everything-here",
        'placeholder = "sk-your-key-here"',
        "Authorization: Bearer {token}",
        f'FAKE = "{FAKE_KEY}"  # secrets-ok',
        "http://localhost:20128/v1",
    ],
)
def test_ordinary_text_and_marked_lines_pass(line: str):
    assert cs.scan_lines("f.py", [(1, line)], {}) == []


def test_findings_never_contain_the_secret():
    secrets = {"your saved router key": FAKE_KEY}
    findings = cs.scan_lines("f.py", [(7, f"x = '{FAKE_KEY}'")], secrets)
    assert findings
    for finding in findings:
        assert FAKE_KEY not in str(finding) and FAKE_KEY not in repr(finding)
    assert "f.py:7" in str(findings[0])


def test_saved_values_are_found_even_when_they_look_ordinary():
    secrets = {"your saved router address": FAKE_URL}
    assert cs.scan_lines("README.md", [(3, f"use {FAKE_URL} for AI")], secrets)
    assert not cs.scan_lines("README.md", [(3, "use your own router")], secrets)


@pytest.mark.parametrize(
    ("path", "bad"),
    [(".env", True), ("cfg/.env.local", True), ("deploy/server.pem", True),
     ("id_rsa", True), (".env.example", False), ("src/app.py", False)],
)
def test_secret_bearing_file_names(path: str, bad: bool):
    assert cs.forbidden_file(path) is bad


# ----------------------------------------------------------- device secrets
def test_device_secrets_come_from_this_machine(monkeypatch):
    monkeypatch.setenv("ECC_ROUTER_URL", FAKE_URL)
    monkeypatch.setenv("ECC_SECRET_ROUTER_API_KEY", FAKE_KEY)
    found = cs.device_secrets()
    assert FAKE_KEY in found.values()
    assert FAKE_URL in found.values()
    assert "my-private-router.example.net" in found.values()  # the bare host too


def test_a_router_on_this_machine_is_not_a_secret(monkeypatch):
    monkeypatch.setenv("ECC_ROUTER_URL", "http://localhost:20128/v1")
    assert all("localhost" not in value for value in cs.device_secrets().values())


# ---------------------------------------------------------------- history
def test_a_secret_added_then_removed_is_still_caught(repo):
    repo.commit("app.py", "x = 1\n")
    first = repo.git("rev-parse", "HEAD")
    repo.commit("app.py", f'KEY = "{FAKE_KEY}"\n', "add the key")
    repo.commit("app.py", "x = 1\n", "remove it again")

    findings = cs.scan_commits([f"{first}..HEAD"], {})

    assert [f.rule for f in findings] == ["looks like a API key (sk-...)"]
    assert findings[0].where.endswith("app.py") and findings[0].line == 1
    assert FAKE_KEY not in str(findings[0])


def test_a_saved_secret_in_a_commit_message_is_caught(repo):
    repo.commit("a.txt", "hi\n")
    base = repo.git("rev-parse", "HEAD")
    repo.commit("a.txt", "hello\n", f"connect to {FAKE_URL}")
    findings = cs.scan_commits([f"{base}..HEAD"], {"your saved router address": FAKE_URL})
    assert findings and "message" in findings[0].where


def test_adding_a_dotenv_file_is_caught(repo):
    repo.commit("a.txt", "hi\n")
    base = repo.git("rev-parse", "HEAD")
    repo.commit(".env", "SOMETHING=1\n")
    assert any(".env" in f.where for f in cs.scan_commits([f"{base}..HEAD"], {}))


def test_a_clean_history_passes(repo):
    repo.commit("a.py", "print('hello')\n")
    assert cs.scan_commits(["HEAD"], {}) == []


def test_tracked_files_are_scanned_as_they_are_now(repo):
    repo.commit("notes.md", f"router: {FAKE_URL}\n")
    findings = cs.scan_tracked({"your saved router address": FAKE_URL})
    assert [(f.where, f.line) for f in findings] == [("notes.md", 1)]


def test_pre_push_scans_what_the_remote_lacks(repo):
    repo.commit("a.py", "x = 1\n")
    old = repo.git("rev-parse", "HEAD")
    new = repo.commit("a.py", f'KEY = "{FAKE_KEY}"\n')
    zeros = "0" * 40
    line = f"refs/heads/main {new} refs/heads/main {old}"
    assert cs.scan_pre_push("origin", [line], {})
    # Deleting a branch sends no commits, so there is nothing to scan.
    assert cs.scan_pre_push("origin", [f"(delete) {zeros} refs/heads/x {old}"], {}) == []


def test_command_line_exit_codes(repo, monkeypatch, capsys):
    repo.commit("a.py", "print(1)\n")
    assert cs.main(["--tracked"]) == 0
    repo.commit("b.py", f'K = "{FAKE_KEY}"\n')
    assert cs.main(["--tracked"]) == 1
    err = capsys.readouterr().err
    assert "b.py:1" in err and FAKE_KEY not in err


# ------------------------------------------------------- the repo itself
def test_this_repository_is_clean():
    """What is tracked right now must hold no key shapes and no forbidden files."""
    assert cs.scan_tracked({}) == []


def test_a_fresh_install_has_no_router_configured():
    """Whoever pulls the project supplies their own router."""
    from ecc.core.config import AppConfig

    assert AppConfig().ai.router_url == ""
    shipped = list((ROOT / "src" / "ecc" / "core" / "data").glob("*.json"))
    assert all("router_url" not in p.read_text(encoding="utf-8") or
               '"router_url": ""' in p.read_text(encoding="utf-8") for p in shipped)


def test_hook_files_are_in_place():
    hook = ROOT / "tools" / "hooks" / "pre-push"
    assert hook.is_file() and hook.read_text(encoding="utf-8").startswith("#!/bin/sh")
    assert b"\r\n" not in hook.read_bytes(), "a CRLF hook cannot run under sh"
