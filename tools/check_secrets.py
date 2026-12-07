"""Keep device-only secrets out of what gets pushed.

ECC's AI router address and key belong to one machine: they live in the user's
ECC home and credential store, never in the repository.  Anyone who pulls the
project connects their own router.  This check is the net under that rule.  It
looks for:

* the values saved on *this* machine - the router address and key, and any
  ``ECC_SECRET_*`` environment variable - read at check time, so no secret is
  ever written into this script or the repository to be searched for;
* common key shapes (``sk-…``, GitHub tokens, AWS and Google keys, private-key
  blocks, long ``Bearer`` literals) and files that should never be tracked
  (``.env``, ``*.pem`` …).

Usage (stdlib only, run from anywhere inside the repository)::

    python tools/check_secrets.py --tracked             # every tracked file
    python tools/check_secrets.py --range origin/main..HEAD
    python tools/check_secrets.py --pre-push REMOTE URL  # git's pre-push hook

Install the hook with ``python tools/install_hooks.py``.  Findings name the file
and line but never print the secret.  A line that is safe on purpose (a
documented placeholder) carries the marker ``secrets-ok``.  Exit status: 0 clean,
1 findings, 2 the check itself could not run.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]

#: Credential-store name of the router key (see ecc.modules.ai.router).
ROUTER_KEY_NAME = "router_api_key"
#: A line carrying this marker is skipped.
ALLOW_MARKER = "secrets-ok"
#: Never worth flagging: they are the machine itself, not a deployment.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", ""})
#: Shorter values are too likely to match by accident.
MIN_SECRET_LENGTH = 8
MAX_FILE_BYTES = 2_000_000

PATTERNS: dict[str, re.Pattern[str]] = {
    "API key (sk-...)": re.compile(r"\bsk-[A-Za-z0-9_-]{24,}"),
    "GitHub token": re.compile(
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"
    ),
    "AWS access key id": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "Private key block": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "Bearer token literal": re.compile(r"Bearer\s+[A-Za-z0-9._~+/-]{32,}"),
}

#: File names that hold secrets by convention.
FORBIDDEN_FILES = (".env", ".env.*", "*.pem", "*.pfx", "*.p12", "*.key", "id_rsa*", "id_ed25519*")
ALLOWED_FILES = (".env.example", ".env.sample", ".env.template")


@dataclass(frozen=True)
class Finding:
    """One problem.  Never carries the secret itself."""

    where: str
    line: int
    rule: str

    def __str__(self) -> str:
        spot = f"{self.where}:{self.line}" if self.line else self.where
        return f"  {spot}  -  {self.rule}"


# ------------------------------------------------------------------ secrets
def device_secrets() -> dict[str, str]:
    """Values saved on this machine that must never leave it: ``label -> value``."""
    found: dict[str, str] = {}

    def add(label: str, value: str | None) -> None:
        value = (value or "").strip()
        if len(value) >= MIN_SECRET_LENGTH:
            found[label] = value

    def add_url(url: str | None) -> None:
        url = (url or "").strip()
        host = (urlsplit(url).hostname or "") if "://" in url else url.split("/")[0]
        if host in LOCAL_HOSTS:
            return  # a router on this very machine is not a secret
        add("your saved router address", url)
        add("your saved router host", host)

    add_url(os.environ.get("ECC_ROUTER_URL"))
    for name, value in os.environ.items():
        if name.startswith("ECC_SECRET_"):
            add(f"the {name} environment variable", value)

    try:
        sys.path.insert(0, str(ROOT / "src"))
        from ecc.core.config import config_store
        from ecc.core.security import CredentialService

        add_url(config_store.load().ai.router_url)
        add("your saved router key", CredentialService().get(ROUTER_KEY_NAME))
    except Exception as exc:  # noqa: BLE001 - tools run where ECC is not installed (CI)
        print(f"note: saved router details not checked ({type(exc).__name__})", file=sys.stderr)
    return found


# ----------------------------------------------------------------- scanning
def scan_lines(where: str, lines: list[tuple[int, str]], secrets: dict[str, str]) -> list[Finding]:
    """Findings in ``(line number, text)`` pairs."""
    findings: list[Finding] = []
    for number, text in lines:
        if ALLOW_MARKER in text:
            continue
        for label, value in secrets.items():
            if value in text:
                findings.append(Finding(where, number, f"contains {label}"))
        for rule, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append(Finding(where, number, f"looks like a {rule}"))
    return findings


def forbidden_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    if name in ALLOWED_FILES:
        return False
    return any(fnmatch.fnmatch(name, pattern) for pattern in FORBIDDEN_FILES)


def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)


def scan_tracked(secrets: dict[str, str]) -> list[Finding]:
    """Every file git tracks, as it is in the working tree."""
    listing = _git("ls-files", "-z")
    if listing.returncode:
        raise RuntimeError(listing.stderr.decode(errors="replace").strip() or "git ls-files failed")
    findings: list[Finding] = []
    for raw in listing.stdout.split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8", errors="replace")
        if forbidden_file(path):
            findings.append(Finding(path, 0, "a file that normally holds secrets is tracked"))
            continue
        file = ROOT / path
        try:
            if not file.is_file() or file.stat().st_size > MAX_FILE_BYTES:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8000]:
            continue  # binary
        text = data.decode("utf-8", errors="replace")
        findings += scan_lines(path, list(enumerate(text.splitlines(), 1)), secrets)
    return findings


_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)")
_COMMIT_START = "\x00COMMIT "
_BODY_END = "\x00BODYEND"


def scan_commits(revs: list[str], secrets: dict[str, str]) -> list[Finding]:
    """Messages and added lines of every commit in *revs* (history, not just the tip).

    A secret added in one commit and removed in the next is still in what gets
    pushed, so each commit's own patch is read.
    """
    result = _git(
        "log", "-p", "-U0", "--no-color", "--no-ext-diff", "--text",
        "--format=%x00COMMIT %H%n%B%x00BODYEND", *revs,  # %x00: git writes the NUL itself
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip() or "git log failed")
    output = result.stdout.decode("utf-8", errors="replace")
    findings: list[Finding] = []
    for chunk in output.split(_COMMIT_START)[1:]:
        header, _, rest = chunk.partition(_BODY_END)
        sha, _, message = header.partition("\n")
        short = sha[:9]
        findings += scan_lines(
            f"commit {short} message", list(enumerate(message.splitlines(), 1)), secrets
        )
        path, number = "", 0
        for text in rest.splitlines():
            if text.startswith("+++ "):
                path = text[4:].removeprefix("b/") if text != "+++ /dev/null" else ""
                if path and forbidden_file(path):
                    findings.append(
                        Finding(f"commit {short} {path}", 0,
                                "a file that normally holds secrets is being added")
                    )
            elif text.startswith("@@"):
                match = _HUNK.match(text)
                number = int(match.group(1)) if match else 0
            elif text.startswith("+") and not text.startswith("+++") and path:
                findings += scan_lines(f"commit {short} {path}", [(number, text[1:])], secrets)
                number += 1
    return findings


def scan_pre_push(remote: str, stdin_lines: list[str], secrets: dict[str, str]) -> list[Finding]:
    """What git is about to send: its pre-push hook feeds ``ref sha ref sha`` lines."""
    findings: list[Finding] = []
    for line in stdin_lines:
        parts = line.split()
        if len(parts) != 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = parts
        if set(local_sha) == {"0"}:
            continue  # deleting a branch sends no commits
        new_branch = [local_sha, "--not", f"--remotes={remote}"]
        revs = new_branch if set(remote_sha) == {"0"} else [f"{remote_sha}..{local_sha}"]
        try:
            findings += scan_commits(revs, secrets)
        except RuntimeError:
            # The remote's commit is not known locally; scan everything it lacks.
            findings += scan_commits(new_branch, secrets)
    return findings


# --------------------------------------------------------------------- CLI
ADVICE = """
Something that belongs to this device is about to be pushed (or is tracked).
  * Remove it. If it is already committed, rewrite that commit before pushing
    (git commit --amend, or git rebase -i) - deleting it in a later commit
    does not help, because the old commit is part of what gets pushed.
  * The router address and key stay on your machine. Anyone who pulls this
    project connects their own in Tools > AI router.
  * A deliberate placeholder can carry the marker 'secrets-ok' on its line.
  * If a key was ever pushed or shared, treat it as leaked and rotate it.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keep device-only secrets out of the repository.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tracked", action="store_true", help="scan every tracked file")
    mode.add_argument("--range", nargs="+", metavar="REV", help="scan the commits in a git range")
    mode.add_argument("--pre-push", nargs="*", metavar="ARG", help="run as git's pre-push hook")
    args = parser.parse_args(argv)

    secrets = device_secrets()
    try:
        if args.tracked:
            findings = scan_tracked(secrets)
        elif args.range:
            findings = scan_commits(args.range, secrets)
        else:
            remote = args.pre_push[0] if args.pre_push else "origin"
            findings = scan_pre_push(remote, sys.stdin.read().splitlines(), secrets)
    except (RuntimeError, OSError) as exc:
        print(f"check_secrets: could not run the check: {exc}", file=sys.stderr)
        return 2

    if not findings:
        print(f"check_secrets: clean ({len(secrets)} saved secret(s) checked).")
        return 0
    print(f"check_secrets: {len(findings)} problem(s) found:", file=sys.stderr)
    for finding in findings:
        print(finding, file=sys.stderr)
    print(ADVICE, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
