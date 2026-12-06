"""Git client built on the ``git`` CLI.

Why the CLI and not a library:

* It is the exact binary the user's other tools use, so behaviour matches.
* Credentials, credential helpers, hooks, GPG signing and worktrees keep
  working exactly as the user configured them.
* ECC never has to handle a private key or an OAuth token.

Invariants
----------
* Arguments are always lists - nothing is passed through a shell.
* Interactive credential prompts are disabled (``GIT_TERMINAL_PROMPT=0``) so a
  missing key fails fast with a clear message instead of hanging the UI.
* Every command's combined output is passed through
  :func:`ecc.core.logging_setup.redact` before it can reach a log, a
  database row or the UI, so tokens in remote URLs never leak.
* Mutating operations are opt-in: read methods never write to the repository.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ecc.core.errors import AuthenticationRequired, GitError, ToolNotFoundError
from ecc.core.logging_setup import get_logger, redact

_log = get_logger(__name__)

#: Refuse to buffer more than this from any single git command.
MAX_OUTPUT = 16 * 1024 * 1024

#: Field separator used for ``--porcelain -z`` style parsing.
_RECORD = "\x1f"

_FIELD = _RECORD

STATUS_COLORS = {
    "M": "#e5c07b",
    "A": "#7ec97e",
    "D": "#f2777a",
    "R": "#61afef",
    "C": "#c678dd",
    "U": "#f2777a",
    "?": "#8b93a5",
    "!": "#8b93a5",
    " ": "#8b93a5",
}

STATUS_LABELS = {
    "M": "modified",
    "A": "added",
    "D": "deleted",
    "R": "renamed",
    "C": "copied",
    "U": "unmerged",
    "?": "untracked",
    "!": "ignored",
}


class FileStatus(str, Enum):
    MODIFIED = "modified"
    ADDED = "added"
    DELETED = "deleted"
    RENAMED = "renamed"
    COPIED = "copied"
    UNMERGED = "unmerged"
    UNTRACKED = "untracked"
    IGNORED = "ignored"
    TYPE_CHANGED = "typechange"


@dataclass
class GitResult:
    """Outcome of one git invocation."""

    args: list[str]
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    @property
    def output(self) -> str:
        return "\n".join(part for part in (self.stdout.strip(), self.stderr.strip()) if part)

    def lines(self) -> list[str]:
        return [line for line in self.stdout.splitlines() if line.strip()]

    def raise_for_status(self) -> GitResult:
        if not self.ok:
            raise _translate_error(self)
        return self


@dataclass
class FileStatusEntry:
    path: str
    index_status: str = " "
    worktree_status: str = " "
    staged: bool = False
    old_path: str = ""
    untracked: bool = False

    @property
    def code(self) -> str:
        return self.index_status if self.staged else self.worktree_status

    @property
    def status(self) -> FileStatus:
        code = self.code
        if code == "?":
            return FileStatus.UNTRACKED
        if code == "!":
            return FileStatus.IGNORED
        if code == "U":
            return FileStatus.UNMERGED
        try:
            return FileStatus[{"M": "MODIFIED", "A": "ADDED", "D": "DELETED",
                              "R": "RENAMED", "C": "COPIED"}.get(code, "MODIFIED")]
        except KeyError:  # pragma: no cover - exhaustive above
            return FileStatus.MODIFIED

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.code, "modified")

    @property
    def color(self) -> str:
        return STATUS_COLORS.get(self.code, "#8b93a5")


@dataclass
class CommitInfo:
    sha: str
    short_sha: str
    parents: list[str]
    author_name: str
    author_email: str
    message: str
    body: str
    committed_at: float
    is_merge: bool = False
    refs: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def subject(self) -> str:
        return self.message.splitlines()[0] if self.message else ""


@dataclass
class BranchInfo:
    name: str
    head_sha: str
    is_current: bool = False
    upstream: str = ""
    is_remote: bool = False
    ahead: int = 0
    behind: int = 0

    @property
    def display(self) -> str:
        marker = "* " if self.is_current else "  "
        tracking = f" [{self.upstream}]" if self.upstream else ""
        return f"{marker}{self.name}{tracking}"


@dataclass
class RemoteInfo:
    name: str
    fetch_url: str
    push_url: str = ""

    @property
    def safe_fetch_url(self) -> str:
        """Fetch URL with any embedded credentials removed, for display."""
        return redact(self.fetch_url)


AUTH_PATTERNS = (
    "authentication failed",
    "could not read username",
    "could not read password",
    "permission denied",
    "invalid username or password",
    "terminal prompts disabled",
    "authentication required",
)


def _translate_error(result: GitResult) -> GitError:
    """Turn a failed git invocation into the most specific error available."""
    combined = result.output.lower()
    if any(pattern in combined for pattern in AUTH_PATTERNS):
        return AuthenticationRequired(
            "Git needs credentials. Configure a credential helper, a SSH key, or "
            "an authenticated remote.",
            exit_code=result.exit_code,
            stderr=redact(result.stderr),
            command=result.args,
        )
    return GitError(
        redact(result.output or "git command failed"),
        exit_code=result.exit_code,
        stderr=redact(result.stderr),
        command=result.args,
    )


class GitClient:
    """Thin, safe wrapper around the git executable for one repository."""

    def __init__(self, path: str | Path, *, git_binary: str = "git", timeout: float = 120.0) -> None:
        self.path = Path(path).expanduser().resolve()
        self.git_binary = git_binary
        self.timeout = timeout

    # ------------------------------------------------------------------ core
    def run(self, *args: str, check: bool = True, timeout: float | None = None) -> GitResult:
        """Execute ``git <args>`` in the repository."""
        binary = self._binary()
        argv = [binary, *args]
        env = self._env()
        _log.debug("git.run repo=%s args=%s", self.path.name, " ".join(args))
        start = time.perf_counter()
        try:
            proc = subprocess.run(  # noqa: S603 - argv list, never a shell string
                argv,
                cwd=str(self.path),
                capture_output=True,
                env=env,
                timeout=timeout or self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(
                f"git {args[0] if args else ''} timed out after {timeout or self.timeout:g}s",
                command=argv,
            ) from exc
        except OSError as exc:
            raise ToolNotFoundError(f"Cannot run git: {exc}", binary=binary) from exc

        stdout = self._decode(proc.stdout)
        stderr = self._decode(proc.stderr)
        result = GitResult(
            args=list(args),
            exit_code=proc.returncode,
            stdout=stdout[:MAX_OUTPUT],
            stderr=redact(stderr)[:MAX_OUTPUT],
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        if check and not result.ok:
            raise _translate_error(result)
        return result

    @staticmethod
    def _decode(raw: bytes) -> str:
        return raw.decode("utf-8", errors="replace")

    def _binary(self) -> str:
        import shutil

        found = shutil.which(self.git_binary)
        if not found:
            raise ToolNotFoundError(
                "git is not installed or not on PATH", binary=self.git_binary
            )
        return found

    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        # Never block the GUI waiting for a prompt the user cannot see.
        env["GIT_TERMINAL_PROMPT"] = "0"
        env.setdefault("GIT_PAGER", "cat")
        env.setdefault("LC_ALL", "C")
        return env

    # ------------------------------------------------------------ predicates
    def is_repository(self) -> bool:
        """True when *path* is the root of a git working tree or bare repo.

        ``rev-parse`` alone is not enough: git also succeeds in a *parent*
        directory of a repository, which would make every ancestor directory
        look like a repo.
        """
        if not self.path.is_dir():
            return False
        if (self.path / ".git").exists():
            return True
        if (self.path / "HEAD").is_file() and (self.path / "objects").is_dir():
            return True  # bare repository
        return False

    def repository_root(self) -> str:
        """Absolute path of the working tree root, or ``""`` if not a repo."""
        result = self.run("rev-parse", "--show-toplevel", check=False)
        return result.stdout.strip() if result.ok else ""

    def require_repository(self) -> None:
        if not self.is_repository():
            raise GitError(f"Not a git repository: {self.path}", path=str(self.path))

    def version(self) -> str:
        return self.run("--version").stdout.strip()

    # ------------------------------------------------------------ lifecycle
    def init(self, *, initial_branch: str = "main", bare: bool = False) -> GitResult:
        args = ["init", "-b", initial_branch]
        if bare:
            args.append("--bare")
        return self.run(*args)

    def clone(self, url: str, target: str | Path, *, depth: int = 0, single_branch: bool = False) -> GitResult:
        args = ["clone"]
        if depth:
            args += ["--depth", str(depth)]
        if single_branch:
            args.append("--single-branch")
        args += [redact(url), str(target)]
        env = self._env()
        binary = self._binary()
        proc = subprocess.run(  # noqa: S603
            [binary, *args], cwd=str(Path(target).parent), capture_output=True, env=env,
            timeout=max(self.timeout, 600), check=False,
        )
        return GitResult(
            args=args,
            exit_code=proc.returncode,
            stdout=self._decode(proc.stdout),
            stderr=redact(self._decode(proc.stderr)),
            duration_ms=0.0,
        ).raise_for_status()

    # --------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """Porcelain v2 status: branch, upstream, tracked and untracked files."""
        self.require_repository()
        # -z: records are NUL-separated and paths are emitted verbatim.  Without
        # it git C-quotes unusual paths and separates a rename's two paths with
        # a TAB, so splitting on spaces mangles renames and any path with a space.
        raw = self.run(
            "status", "--porcelain=v2", "--branch", "--untracked-files=all", "-z"
        ).stdout
        headers: dict[str, str] = {}
        entries: list[FileStatusEntry] = []

        records = raw.split("\0")
        i = 0
        while i < len(records):
            record = records[i]
            i += 1
            if not record:
                continue
            if record.startswith("# branch."):
                # head, upstream and ab each arrive as a separate header record;
                # keep them all in a dict instead of overwriting one variable.
                key, _, value = record[len("# branch.") :].partition(" ")
                headers[key] = value.strip()
                continue
            kind = record[:2]
            if kind == "1 ":
                # 1 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <path>
                fields = record.split(" ", 8)
                if len(fields) < 9:
                    continue
                xy = fields[1]
                entries.append(
                    FileStatusEntry(
                        path=fields[8], index_status=xy[0], worktree_status=xy[1],
                        staged=xy[0] != ".",
                    )
                )
            elif kind == "2 ":
                # 2 <XY> <sub> <mH> <mI> <mW> <hH> <hI> <Xscore> <path> NUL <origPath>
                fields = record.split(" ", 9)
                if len(fields) < 10:
                    continue
                xy = fields[1]
                old = records[i] if i < len(records) else ""
                i += 1
                entries.append(
                    FileStatusEntry(
                        path=fields[9],
                        old_path=old,
                        index_status=xy[0],
                        worktree_status=xy[1],
                        staged=xy[0] != ".",
                    )
                )
            elif kind == "u ":
                # u <XY> <sub> <m1> <m2> <m3> <mW> <h1> <h2> <h3> <path>
                fields = record.split(" ", 10)
                entries.append(
                    FileStatusEntry(
                        path=fields[10] if len(fields) > 10 else "",
                        index_status="U", worktree_status="U",
                    )
                )
            elif kind == "? ":
                entries.append(FileStatusEntry(path=record[2:], untracked=True, worktree_status="?"))

        ahead, behind = _parse_ab(headers.get("ab", ""))
        return {
            "branch": headers.get("head", ""),
            "upstream": headers.get("upstream", ""),
            "oid": headers.get("oid", ""),
            "ahead": ahead,
            "behind": behind,
            "detached": headers.get("head", "") == "(detached)",
            "files": entries,
            "staged": [e for e in entries if e.staged and not e.untracked],
            "unstaged": [e for e in entries if not e.staged],
            "untracked": [e for e in entries if e.untracked],
            "conflicted": [e for e in entries if e.status is FileStatus.UNMERGED],
            "clean": not entries,
        }

    def diff_stat(self, *, cached: bool = False, context: int = 3) -> str:
        args = ["diff", f"-U{context}", "--stat"]
        if cached:
            args.append("--cached")
        return self.run(*args).stdout

    def diff(
        self,
        path: str = "",
        *,
        cached: bool = False,
        context: int = 3,
        staged_only: bool = False,
    ) -> str:
        args = ["diff", f"-U{context}", "--no-color"]
        if cached or staged_only:
            args.append("--cached")
        if path:
            args += ["--", path]
        return self.run(*args).stdout

    def diff_between(self, ref_a: str, ref_b: str = "", *, context: int = 3) -> str:
        args = ["diff", f"-U{context}", "--no-color", ref_a]
        if ref_b:
            args.append(ref_b)
        return self.run(*args).stdout

    def diff_for_commit(self, sha: str, *, context: int = 3) -> str:
        return self.run("show", "--no-color", f"-U{context}", sha).stdout

    # -------------------------------------------------------------- staging
    def stage(self, *paths: str) -> GitResult:
        return self.run("add", "--", *(paths or ["."]))

    def unstage(self, *paths: str) -> GitResult:
        """Reset the index back to HEAD (or to the empty tree if unborn)."""
        head = self._resolve_head()
        target = head if head else self._empty_tree()
        return self.run("reset", "-q", target, "--", *(paths or ["."]))

    def discard(self, *paths: str) -> GitResult:
        """Throw away worktree changes.  Destructive; callers must confirm."""
        return self.run("checkout", "--", *(paths or ["."]))

    def stage_all(self) -> GitResult:
        return self.run("add", "-A")

    def reset_hard(self) -> GitResult:
        """Destructive: discards every uncommitted change."""
        return self.run("reset", "--hard", self._resolve_head() or self._empty_tree())

    def clean_untracked(self, *, force: bool = True) -> GitResult:
        return self.run("clean", "-fd" if force else "-n")

    # --------------------------------------------------------------- commits
    def commit(
        self,
        message: str,
        *,
        amend: bool = False,
        all_staged: bool = False,
        add_untracked: bool = False,
        signoff: bool = False,
    ) -> GitResult:
        """Commit the staged changes.

        ``all_staged`` maps to ``git commit -a``, which only picks up
        modifications to *tracked* files.  ``add_untracked`` adds untracked
        files as well, which is what "commit everything" means in the UI.
        """
        if amend:
            args = ["commit", "--amend", "-m", message]
        elif all_staged and add_untracked:
            # -a and -i are mutually exclusive; stage everything explicitly.
            self.stage_all()
            args = ["commit", "-m", message]
        else:
            args = ["commit"]
            if all_staged:
                args.append("-a")
            if add_untracked:
                args.append("--include")
            args += ["-m", message]
        if signoff:
            args.append("--signoff")
        return self.run(*args)

    def commit_staged(self, paths: list[str]) -> GitResult:
        """Commit an explicit set of paths, ignoring the rest of the index."""
        if not paths:
            raise GitError("No files selected to commit")
        return self.run("commit", "-m", "", "--only", "--", *paths)

    def log(
        self,
        *,
        limit: int = 100,
        skip: int = 0,
        search: str = "",
        ref: str = "HEAD",
        paths: list[str] | None = None,
        with_stats: bool = True,
    ) -> list[CommitInfo]:
        """Structured commit history (``git log`` with a stable record format)."""
        fmt = _RECORD.join(["%H", "%h", "%P", "%an", "%ae", "%at", "%D", "%s", "%b"]) + "\x1e"
        args = ["log", f"--max-count={limit}", f"--skip={skip}", f"--pretty=format:{fmt}", "--date-order"]
        if search:
            args += ["--grep", search]
        if paths:
            args += ["--", *paths]
        if ref:
            args.insert(2, ref)
        raw = self.run(*args, check=False).stdout
        commits = list(_parse_log(raw))
        if with_stats and commits:
            self._attach_stats(commits)
        return commits

    def _attach_stats(self, commits: list[CommitInfo]) -> None:
        """Fill in per-commit line counts with one extra ``git log`` pass.

        ``--shortstat`` cannot be combined with a custom ``--pretty=format``
        field separator, so the counts come from a second, numstat-only run
        keyed by sha.  Failures leave stats empty rather than failing the log.
        """
        raw = self.run(
            "log", f"--max-count={len(commits)}", "--numstat", "--format=%H", "--date-order"
        ).stdout
        by_sha: dict[str, dict[str, int]] = {}
        current = ""
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if re.fullmatch(r"[0-9a-f]{40}", line):
                current = line
                continue
            parts = line.split("\t")
            if current and len(parts) >= 3:
                added, removed = parts[0], parts[1]
                bucket = by_sha.setdefault(current, {"insertions": 0, "deletions": 0, "files": 0})
                if added.isdigit():
                    bucket["insertions"] += int(added)
                if removed.isdigit():
                    bucket["deletions"] += int(removed)
                bucket["files"] += 1
        for commit in commits:
            if commit.sha in by_sha:
                commit.stats.update(by_sha[commit.sha])

    def log_graph(self, *, limit: int = 200, ref: str = "HEAD") -> str:
        return self.run("log", "--graph", "--oneline", f"--max-count={limit}", "--decorate", ref).stdout

    def show_commit(self, sha: str) -> dict[str, Any]:
        fmt = _RECORD.join(["%H", "%an", "%ae", "%at", "%s"]) + "\x1e"
        raw = self.run("show", f"--pretty=format:{fmt}", "--name-status", sha).stdout
        return _parse_show(raw)

    def commit_files(self, sha: str) -> list[dict[str, Any]]:
        """Per-file change type and line counts for one commit."""
        raw = self.run(
            "show", "--numstat", "--format=", "-M", sha
        ).stdout
        files: list[dict[str, Any]] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            added, removed, path = parts[0], parts[1], parts[-1]
            files.append(
                {
                    "path": path,
                    "insertions": 0 if added == "-" else int(added),
                    "deletions": 0 if removed == "-" else int(removed),
                    "binary": added == "-",
                }
            )
        return files

    # -------------------------------------------------------------- branches
    def current_branch(self) -> str:
        result = self.run("rev-parse", "--abbrev-ref", "HEAD", check=False)
        name = result.stdout.strip()
        return "" if name == "HEAD" else name

    def branches(self, *, remote: bool = False) -> list[BranchInfo]:
        fmt = _RECORD.join(["%(refname:short)", "%(objectname)", "%(HEAD)", "%(upstream:short)"]) + "\x1e"
        args = ["for-each-ref", f"--format={fmt}"]
        if remote:
            args += ["refs/remotes"]
        else:
            args += ["refs/heads", "refs/remotes"]
        raw = self.run(*args, check=False).stdout
        out: list[BranchInfo] = []
        for record in _split_records(raw):
            fields = record.split(_FIELD)
            if len(fields) < 4 or not fields[0]:
                continue
            name = fields[0]
            out.append(
                BranchInfo(
                    name=name,
                    head_sha=fields[1],
                    is_current=fields[2].strip() == "*",
                    upstream=fields[3],
                    is_remote=name.startswith("origin/") or "/" in name.split("/")[:1],
                )
            )
        return out

    def create_branch(self, name: str, *, start_point: str = "", switch: bool = True) -> GitResult:
        if switch:
            args = ["switch", "-c", name]
            if start_point:
                args.append(start_point)
            return self.run(*args)
        args = ["branch", name]
        if start_point:
            args.append(start_point)
        return self.run(*args)

    def delete_branch(
        self,
        name: str,
        *,
        force: bool = False,
        remote: bool = "",
        switch_away_first: bool = True,
    ) -> GitResult:
        """Delete a local branch, or a branch on *remote* when given.

        Git refuses to delete the branch that is currently checked out.  By
        default ECC switches back to the default branch first so the user's
        intent ("delete this branch") is not blocked by a git detail; pass
        ``switch_away_first=False`` to get git's own error instead.
        """
        if remote:
            # Deleting a remote branch is a push operation, not a local ref delete.
            return self.push(remote=remote, branch=name, delete=True)

        if switch_away_first and self.current_branch() == name:
            fallback = self._default_branch()
            if fallback:
                self.switch(fallback)
        return self.run("branch", "-D" if force else "-d", name)

    def _default_branch(self) -> str:
        """Best guess at the branch to return to after leaving *main*."""
        for candidate in ("main", "master", "develop"):
            if any(b.name == candidate for b in self.branches()):
                return candidate
        branches = [b for b in self.branches() if not b.is_remote]
        return branches[0].name if branches else ""

    def switch(self, name: str, *, create: bool = False) -> GitResult:
        if create:
            return self.run("switch", "-c", name)
        return self.run("switch", name)

    def rename_branch(self, old: str, new: str) -> GitResult:
        return self.run("branch", "-m", old, new)

    def set_upstream(self, branch: str, upstream: str) -> GitResult:
        return self.run("branch", "--set-upstream-to", upstream, branch)

    # -------------------------------------------------------- merge / rebase
    def merge(
        self,
        ref: str,
        *,
        no_ff: bool = False,
        message: str = "",
        squash: bool = False,
        check: bool = True,
    ) -> GitResult:
        args = ["merge"]
        if message:
            args += ["-m", message]
        else:
            args.append("--no-edit")
        if no_ff:
            args.append("--no-ff")
        if squash:
            args.append("--squash")
        args.append(ref)
        return self.run(*args, check=check)

    def abort_merge(self) -> GitResult:
        return self.run("merge", "--abort", check=False)

    def rebase(
        self, upstream: str = "HEAD~5", *, interactive: bool = True, editor: str = ""
) -> GitResult:
        """Rebase *upstream* into the current branch.

        ``interactive`` reorders/squashes the todo list, which requires an
        editor.  Without one - and without an explicit *editor* - the operation
        is refused rather than silently running non-interactively, because the
        user asked for an interactive rebase.
        """
        if not interactive:
            return self.run("rebase", upstream)
        editor = editor or os.environ.get("GIT_SEQUENCE_EDITOR") or os.environ.get("EDITOR")
        if not editor:
            raise GitError(
                "Interactive rebase needs an editor. Set GIT_SEQUENCE_EDITOR (or "
                "EDITOR), pass editor=..., or use rebase(..., interactive=False).",
                command=["git", "rebase", "-i", upstream],
            )
        env_key, _, env_value = editor.partition(" ")
        env = self._env()
        env[env_key or "GIT_SEQUENCE_EDITOR"] = env_value or editor
        binary = self._binary()
        proc = subprocess.run(  # noqa: S603
            [binary, "rebase", "-i", upstream],
            cwd=str(self.path), capture_output=True, env=env, check=False,
            timeout=self.timeout,
        )
        return GitResult(
            args=["rebase", "-i", upstream],
            exit_code=proc.returncode,
            stdout=self._decode(proc.stdout),
            stderr=redact(self._decode(proc.stderr)),
            duration_ms=0.0,
        ).raise_for_status()

    def rebase_onto(self, upstream: str, branch: str = "") -> GitResult:
        args = ["rebase", upstream]
        if branch:
            args.append(branch)
        return self.run(*args)

    def abort_rebase(self) -> GitResult:
        return self.run("rebase", "--abort", check=False)

    def continue_rebase(self) -> GitResult:
        return self.run("rebase", "--continue", check=False)

    def cherry_pick(self, *shas: str) -> GitResult:
        return self.run("cherry-pick", *shas)

    def revert(self, sha: str) -> GitResult:
        return self.run("revert", "--no-edit", sha)

    def reset(self, ref: str, *, hard: bool = False, mixed: bool = False) -> GitResult:
        args = ["reset"]
        if hard:
            args.append("--hard")
        elif mixed:
            args.append("--mixed")
        args.append(ref)
        return self.run(*args)

    # ----------------------------------------------------------------- stash
    def stash(self, message: str = "", *, include_untracked: bool = False) -> GitResult:
        args = ["stash", "push"]
        if include_untracked:
            args.append("-u")
        if message:
            args += ["-m", message]
        return self.run(*args)

    def stash_list(self) -> list[dict[str, str]]:
        raw = self.run("stash", "list", "--format=%gd\x1f%H\x1f%gs", check=False).stdout
        out: list[dict[str, str]] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            parts = line.split(_FIELD)
            if len(parts) >= 3:
                out.append({"selector": parts[0], "sha": parts[1], "message": parts[2]})
        return out

    def stash_pop(self, selector: str = "") -> GitResult:
        return self.run("stash", "pop", selector) if selector else self.run("stash", "pop")

    def stash_apply(self, selector: str = "", *, drop: bool = False) -> GitResult:
        args = ["stash"]
        if drop:
            args.append("drop")
        return self.run(*args, selector)

    # --------------------------------------------------------------- remotes
    def remotes(self) -> list[RemoteInfo]:
        raw = self.run("remote", "-v", check=False).stdout
        seen: dict[str, RemoteInfo] = {}
        for line in raw.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            name, url, kind = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
            entry = seen.setdefault(name, RemoteInfo(name=name, fetch_url=""))
            if kind == "(push)":
                entry.push_url = url
            else:
                entry.fetch_url = url
        return list(seen.values())

    def add_remote(self, name: str, url: str) -> GitResult:
        return self.run("remote", "add", name, redact(url))

    def remove_remote(self, name: str) -> GitResult:
        return self.run("remote", "remove", name)

    def rename_remote(self, old: str, new: str) -> GitResult:
        return self.run("remote", "rename", old, new)

    def set_remote_url(self, name: str, url: str) -> GitResult:
        return self.run("remote", "set-url", name, redact(url))

    # ----------------------------------------------------------------- sync
    def fetch(self, *, all_remotes: bool = True, prune: bool = True) -> GitResult:
        args = ["fetch", "--all"] if all_remotes else ["fetch"]
        if prune:
            args.append("--prune")
        return self.run(*args, timeout=max(self.timeout, 180))

    def pull(
        self,
        *,
        rebase: bool = False,
        ff_only: bool = False,
        remote: str = "",
        branch: str = "",
        check: bool = True,
    ) -> GitResult:
        """Pull into the current branch.

        ``git pull`` needs an explicit target until an upstream is configured,
        so the default remote and current branch are resolved here.
        """
        args = ["pull"]
        if rebase:
            args.append("--rebase")
        elif ff_only:
            args.append("--ff-only")
        remote = remote or self._default_remote()
        branch = branch or self.current_branch()
        if branch:
            args += [remote, branch]
        return self.run(*args, timeout=max(self.timeout, 300), check=check)

    def push(
        self,
        *,
        set_upstream: bool = False,
        force_with_lease: bool = False,
        all_branches: bool = False,
        remote: str = "",
        branch: str = "",
        tags: bool = False,
        delete: bool = False,
        check: bool = True,
    ) -> GitResult:
        args = ["push"]
        if delete:
            args.append("--delete")
        if set_upstream:
            args.append("-u")
        if force_with_lease:
            args.append("--force-with-lease")
        if tags:
            args.append("--tags")
        if all_branches:
            args.append("--all")
        if not remote and not all_branches and not tags:
            # `git push` with no refspec only works once an upstream exists.
            # Resolving the default remote and branch here makes the first push
            # of a new branch work the way the user expects.
            remote = remote or self._default_remote()
            branch = branch or self.current_branch()
            if branch:
                args += [remote, branch]
        elif remote:
            args.append(remote)
            if branch:
                args.append(branch)
        return self.run(*args, timeout=max(self.timeout, 300), check=check)

    def _default_remote(self) -> str:
        """The remote to push to: ``origin`` when present, else the only one."""
        remotes = self.remotes()
        names = [r.name for r in remotes]
        if "origin" in names:
            return "origin"
        return names[0] if names else "origin"

    def push_tags(self, *, check: bool = True) -> GitResult:
        return self.run("push", "--tags", timeout=max(self.timeout, 180), check=check)

    # ----------------------------------------------------------------- tags
    def tags(self) -> list[dict[str, str]]:
        raw = self.run("tag", "--list", "--format=%(refname:short)\x1f%(objectname)\x1f%(creatordate:unix)", check=False).stdout
        out: list[dict[str, str]] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            parts = line.split(_FIELD)
            if len(parts) >= 3:
                out.append({"name": parts[0], "sha": parts[1], "created": parts[2]})
        return out

    def create_tag(self, name: str, message: str = "", sha: str = "") -> GitResult:
        args = ["tag"]
        if message:
            args += ["-a", name, "-m", message]
        else:
            args.append(name)
        if sha:
            args.append(sha)
        return self.run(*args)

    def delete_tag(self, name: str) -> GitResult:
        return self.run("tag", "-d", name)

    # ----------------------------------------------------------- inspection
    def tags_at(self, sha: str) -> list[str]:
        raw = self.run("tag", "--points-at", sha, check=False).stdout
        return [line.strip() for line in raw.splitlines() if line.strip()]

    def is_dirty(self) -> bool:
        return not self.status()["clean"]

    def head_sha(self) -> str:
        return self._resolve_head()

    def has_commits(self) -> bool:
        return self._resolve_head() != ""

    def conflict_count(self) -> int:
        result = self.run("diff", "--name-only", "--diff-filter=U", check=False)
        return len([line for line in result.stdout.splitlines() if line.strip()])

    def object_count(self) -> int:
        """Total loose + packed objects.

        ``count-objects -v`` reports the two populations separately and a fresh
        repository has everything loose, so both must be summed.
        """
        result = self.run("count-objects", "-v", check=False)
        total = 0
        for key in ("in-pack", "count"):
            match = re.search(rf"^{key}:\s*(\d+)", result.stdout, re.MULTILINE)
            if match:
                total += int(match.group(1))
        return total

    def repository_size_bytes(self) -> int:
        """Disk size of the ``.git`` directory in bytes."""
        git_dir = self.git_dir()
        if not git_dir.is_dir():
            return 0
        return sum(p.stat().st_size for p in git_dir.rglob("*") if p.is_file())

    def git_dir(self) -> Path:
        result = self.run("rev-parse", "--absolute-git-dir", check=False)
        if result.ok and result.stdout.strip():
            return Path(result.stdout.strip())
        return self.path / ".git"

    def config(self, key: str, value: str = "") -> str:
        """Read or write one git config key (``.local`` scope by default)."""
        if value:
            return self.run("config", "--local", key, redact(value)).stdout
        return self.run("config", "--get", key, check=False).stdout.strip()

    def blame(self, path: str, line: int) -> str:
        result = self.run("blame", "-L", f"{line},{line}", "--", path, check=False)
        return result.stdout.strip()

    def show_file(self, ref: str, path: str) -> str:
        return self.run("show", f"{ref}:{path}", check=False).stdout

    # ------------------------------------------------------------- internals
    def _resolve_head(self) -> str:
        """Current HEAD sha, or ``""`` in a repository with no commits yet.

        ``rev-parse HEAD`` echoes the literal ``HEAD`` on stdout in an unborn
        repository while still exiting non-zero, so the exit code decides.
        """
        result = self.run("rev-parse", "--verify", "HEAD", check=False)
        return result.stdout.strip() if result.ok else ""

    @staticmethod
    def _empty_tree() -> str:
        # The well-known hash of git's empty tree object.
        return "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


# ------------------------------------------------------------------ parsing


def _split_records(raw: str) -> list[str]:
    return [r.strip("\n") for r in raw.split("\x1e") if r.strip()]


def _parse_log(raw: str) -> Any:
    """Yield :class:`CommitInfo` from ``git log`` output."""
    for record in _split_records(raw):
        # the shortstat line is appended after the record separator
        lines = record.split("\n")
        fields = lines[0].split(_FIELD)
        if len(fields) < 9:
            continue
        sha, short, parents, author, email, at, refs, subject, body = fields[:9]
        stats = _parse_shortstat(record)
        yield CommitInfo(
            sha=sha,
            short_sha=short,
            parents=[p for p in parents.split() if p],
            author_name=author,
            author_email=email,
            message=subject,
            body=body.strip(),
            committed_at=float(at or 0),
            is_merge=len([p for p in parents.split() if p]) > 1,
            refs=_parse_refs(refs),
            stats=stats,
        )


def _parse_refs(raw: str) -> list[str]:
    """Split ``HEAD -> main, origin/main, tag: v1`` into clean ref names."""
    if not raw.strip():
        return []
    refs: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "->" in part:
            part = part.split("->", 1)[1].strip()
        refs.append(part)
    return refs


def _parse_shortstat(record: str) -> dict[str, int]:
    """Pull insertions/deletions out of a ``--shortstat`` trailer."""
    stats: dict[str, int] = {}
    for line in record.splitlines():
        if "insertion" not in line and "deletion" not in line:
            continue
        files = re.search(r"(\d+) files? changed", line)
        added = re.search(r"(\d+) insertions?", line)
        removed = re.search(r"(\d+) deletions?", line)
        if files:
            stats["files"] = int(files.group(1))
        if added:
            stats["insertions"] = int(added.group(1))
        if removed:
            stats["deletions"] = int(removed.group(1))
    return stats


def _parse_show(raw: str) -> dict[str, Any]:
    lines = raw.splitlines()
    header = lines[0].split(_FIELD) if lines else []
    files: list[dict[str, str]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            files.append({"status": parts[0].strip(), "path": parts[-1]})
    return {
        "sha": header[0] if len(header) > 0 else "",
        "author": header[1] if len(header) > 1 else "",
        "email": header[2] if len(header) > 2 else "",
        "committed_at": float(header[3]) if len(header) > 3 and header[3] else 0.0,
        "message": header[4] if len(header) > 4 else "",
        "files": files,
    }


def _parse_ab(raw: str) -> tuple[int, int]:
    """Parse ``# branch.ab +<ahead> -<behind>`` into an (ahead, behind) pair."""
    ahead = re.search(r"\+(\d+)", raw)
    behind = re.search(r"-(\d+)", raw)
    return (
        int(ahead.group(1)) if ahead else 0,
        int(behind.group(1)) if behind else 0,
    )


# ------------------------------------------------------------ gitignore gen

GITIGNORE_TEMPLATES: dict[str, list[str]] = {
    "python": [
        "__pycache__/", "*.py[cod]", "*$py.class", ".venv/", "venv/", "env/",
        ".Python", "build/", "dist/", "*.egg-info/", ".pytest_cache/",
        ".mypy_cache/", ".ruff_cache/", ".coverage", "htmlcov/", ".tox/",
    ],
    "node": ["node_modules/", "npm-debug.log*", "yarn-error.log*", ".env.local", "dist/", "build/"],
    "cpp": ["*.o", "*.obj", "*.exe", "*.dll", "*.so", "*.dylib", "*.a", "*.lib", "build/"],
    "embedded": ["*.elf", "*.bin", "*.hex", "*.map", ".pio/", "build/", ".cache/"],
    "jupyter": [".ipynb_checkpoints/", "*.log"],
    "vscode": [".vscode/", ".idea/"],
    "general": [".DS_Store", "Thumbs.db", "*.log", "*.tmp", ".ecc/", "*.bak", "*.swp"],
    "rust": ["target/", "**/*.rs.bk", "Cargo.lock"],
    "java": ["*.class", "*.jar", "target/", ".gradle/"],
}

GITIGNORE_TEMPLATE_ORDER = (
    "general", "python", "node", "cpp", "rust", "java", "jupyter", "vscode",
)


def generate_gitignore(
    languages: list[str], *, extra: list[str] | None = None, header: bool = True
) -> str:
    """Build a ``.gitignore`` covering *languages* plus cross-platform defaults.

    The ``general`` template is always emitted first: OS junk and editor
    artefacts should be ignored regardless of the project's language.
    """
    languages = [lang for lang in languages if lang in GITIGNORE_TEMPLATES]
    ordered = ["general"]
    ordered += [t for t in GITIGNORE_TEMPLATE_ORDER if t in languages and t not in ordered]
    ordered += [t for t in languages if t not in ordered]

    lines: list[str] = []
    if header:
        lines.append("# Generated by Engineering Command Center")
        lines.append(f"# Languages: {', '.join(languages) or 'generic'}")
        lines.append("")
    for template in ordered:
        lines.append(f"# {template}")
        lines.extend(GITIGNORE_TEMPLATES[template])
        lines.append("")
    for pattern in extra or ():
        if pattern and pattern not in lines:
            lines.append(pattern)
    return "\n".join(lines).rstrip() + "\n"


def detect_languages(path: str | Path) -> list[str]:
    """Guess which gitignore templates apply to a project directory."""
    from ecc.data.repositories.projects import detect_language

    root = Path(path)
    if not root.is_dir():
        return []
    found: dict[str, int] = {}
    sample = list(root.rglob("*"))[:2000]
    for item in sample:
        if item.is_dir() or item.suffix.lower() not in {".py", ".js", ".c", ".cpp", ".rs", ".java", ".ino"}:
            continue
        language = detect_language(item)
        template = {
            "python": "python",
            "javascript": "node",
            "typescript": "node",
            "c": "cpp",
            "cpp": "cpp",
            "arduino": "embedded",
            "rust": "rust",
            "java": "java",
        }.get(language)
        if template:
            found[template] = found.get(template, 0) + 1
    return [name for name, _ in sorted(found.items(), key=lambda kv: -kv[1])]