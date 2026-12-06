"""Git service: repository lifecycle, status cache and history, all headless.

:class:`GitClient` (in :mod:`.client`) speaks to the ``git`` binary.  This
service adds the parts the UI needs:

* which repository is *active* (usually derived from the workspace project),
* a cached status snapshot so the sidebar badge never blocks on a subprocess,
* history/branch/stash persistence through the repositories layer, so the log
  view, the graph and the dashboard work offline,
* event publication for every state change,
* long operations (fetch/pull/push/clone) that run on a worker thread and
  report progress through the bus.

No Qt widgets are imported here - not even ``QtCore`` signals.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecc.core.errors import ECCError, GitError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger, redact
from ecc.data.models import GitFileChange
from ecc.data.repositories.git import (
    GitBranchRepository,
    GitCommitRepository,
    GitFileChangeRepository,
    GitRepositoryStore,
    GitStashRepository,
)

from .client import (
    BranchInfo,
    CommitInfo,
    FileStatusEntry,
    GitClient,
    generate_gitignore,
)

_log = get_logger(__name__)


@dataclass
class ActiveRepository:
    """The repository the Git module is currently showing."""

    path: Path
    client: GitClient
    branch: str = ""
    ahead: int = 0
    behind: int = 0
    staged: int = 0
    unstaged: int = 0
    untracked: int = 0
    conflicted: int = 0
    clean: bool = True
    updated_at: float = 0.0


class GitService:
    """Owns the active repository and the cached git state."""

    name = "git"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()
        self._active: ActiveRepository | None = None
        self._lock = threading.RLock()
        self._status_cache: dict[str, dict[str, Any]] = {}
        self._busy: set[str] = set()
        self._subs: list[Any] = []

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        workspace = self.container.get("workspace") if self.container else None
        root = getattr(workspace, "project_root", None) if workspace else None
        if root is not None:
            try:
                self.open(root)
            except GitError as exc:
                _log.debug("git.autodetect_failed error=%s", exc)
        # Follow the workspace: opening another folder switches the repository.
        if not self._subs:
            self._subs = [
                self.events.subscribe(Topic.PROJECT_OPENED, self._on_project_opened),
                self.events.subscribe(Topic.PROJECT_CLOSED, self._on_project_closed),
            ]

    def stop(self) -> None:
        for sub in self._subs:
            self.events.unsubscribe(sub.id)
        self._subs = []
        with self._lock:
            self._active = None
            self._status_cache.clear()

    def _on_project_opened(self, event: Any) -> None:
        root = event.get("root") if hasattr(event, "get") else None
        if not root:
            return
        try:
            self.open(root)
        except GitError as exc:
            # The folder is not a git repository: show no repository rather
            # than the previous project's.
            _log.debug("git.folder_not_a_repository root=%s error=%s", root, exc)
            self._on_project_closed(event)

    def _on_project_closed(self, _event: Any = None) -> None:
        with self._lock:
            had_repository = self._active is not None
            self._active = None
            self._status_cache.clear()
        if had_repository:
            self.events.publish(Topic.GIT_STATUS_CHANGED, path="")

    # --------------------------------------------------------------- opening
    @property
    def active(self) -> ActiveRepository | None:
        with self._lock:
            return self._active

    @property
    def active_path(self) -> Path | None:
        active = self.active
        return active.path if active else None

    def open(self, path: str | Path, *, project_id: int | None = None) -> ActiveRepository:
        """Make *path* the active repository and refresh its cache."""
        client = GitClient(path)
        client.require_repository()
        root = Path(client.repository_root() or str(client.path)).resolve()
        client = GitClient(root)
        active = ActiveRepository(path=root, client=client)
        with self._lock:
            self._active = active
        db = self._db()
        if db is not None:
            with db.session() as session:
                store = GitRepositoryStore(session)
                store.register(str(root), project_id)
        return self.refresh()

    def discover(self, start: str | Path) -> Path | None:
        """Walk up from *start* looking for a repository root."""
        current = Path(start).expanduser().resolve()
        if current.is_file():
            current = current.parent
        for candidate in (current, *current.parents):
            if GitClient(candidate).is_repository():
                return candidate
        return None

    def open_for_file(self, path: str | Path) -> ActiveRepository | None:
        """Open the repository containing *path*, if there is one."""
        root = self.discover(path)
        if root is None:
            return None
        return self.open(root)

    def init(self, path: str | Path, *, initial_branch: str = "main") -> ActiveRepository:
        target = Path(path).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        GitClient(target).init(initial_branch=initial_branch)
        self.events.publish(Topic.GIT_OPERATION_FINISHED, operation="init", path=str(target))
        return self.open(target)

    def clone(self, url: str, target: str | Path) -> ActiveRepository:
        """Clone *url* into *target* (blocks; the view runs this on a Worker)."""
        self.events.publish(Topic.GIT_OPERATION_STARTED, operation="clone", url=redact(url))
        try:
            GitClient(Path(target).parent).clone(url, target)
        finally:
            self.events.publish(Topic.GIT_OPERATION_FINISHED, operation="clone", url=redact(url))
        return self.open(target)

    # ---------------------------------------------------------------- status
    def refresh(self) -> ActiveRepository:
        """Re-read status + branches into the cache and publish the change."""
        with self._lock:
            active = self._active
        if active is None:
            raise GitError("No repository is open")
        snapshot = active.client.status()
        with self._lock:
            active.branch = snapshot.get("branch", "")
            active.ahead = snapshot.get("ahead", 0)
            active.behind = snapshot.get("behind", 0)
            active.staged = len(snapshot.get("staged", ()))
            active.unstaged = len(snapshot.get("unstaged", ()))
            active.untracked = len(snapshot.get("untracked", ()))
            active.conflicted = len(snapshot.get("conflicted", ()))
            active.clean = snapshot.get("clean", True)
            active.updated_at = time.time()
            self._status_cache[str(active.path)] = snapshot
        self._persist_status(active, snapshot)
        self.events.publish(
            Topic.GIT_STATUS_CHANGED,
            path=str(active.path),
            branch=active.branch,
            staged=active.staged,
            unstaged=active.unstaged,
            untracked=active.untracked,
            conflicted=active.conflicted,
            clean=active.clean,
        )
        return active

    def status(self) -> dict[str, Any]:
        """The cached status snapshot (refreshes first when stale)."""
        active = self.active
        if active is None:
            return {
                "branch": "", "files": [], "staged": [], "unstaged": [],
                "untracked": [], "conflicted": [], "clean": True,
            }
        cached = self._status_cache.get(str(active.path))
        if cached is None or time.time() - active.updated_at > 5:
            try:
                self.refresh()
                cached = self._status_cache.get(str(active.path), {})
            except GitError as exc:
                _log.debug("git.refresh_failed error=%s", exc)
        return cached or {}

    def files(self) -> list[FileStatusEntry]:
        return list(self.status().get("files", ()))

    # ------------------------------------------------------------ operations
    def _mutating(self, operation: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        active = self.active
        if active is None:
            raise GitError("No repository is open")
        key = f"{active.path}:{operation}"
        with self._lock:
            if key in self._busy:
                raise GitError(f"Git is already running {operation} here", operation=operation)
            self._busy.add(key)
        self.events.publish(Topic.GIT_OPERATION_STARTED, operation=operation, path=str(active.path))
        try:
            result = fn(*args, **kwargs)
        finally:
            with self._lock:
                self._busy.discard(key)
            self.events.publish(
                Topic.GIT_OPERATION_FINISHED, operation=operation, path=str(active.path)
            )
        try:
            self.refresh()
        except GitError as exc:  # noqa: BLE001 - refresh failure must not mask the result
            _log.debug("git.post_refresh_failed operation=%s error=%s", operation, exc)
        return result

    def is_busy(self, operation: str = "") -> bool:
        with self._lock:
            if not operation:
                return bool(self._busy)
            return any(key.endswith(f":{operation}") for key in self._busy)

    # staging
    def stage(self, *paths: str) -> Any:
        active = self.require_active()
        return self._mutating("stage", active.client.stage, *paths)

    def unstage(self, *paths: str) -> Any:
        active = self.require_active()
        return self._mutating("unstage", active.client.unstage, *paths)

    def discard(self, *paths: str) -> Any:
        active = self.require_active()
        return self._mutating("discard", active.client.discard, *paths)

    def stage_all(self) -> Any:
        active = self.require_active()
        return self._mutating("stage_all", active.client.stage_all)

    def reset_hard(self) -> Any:
        active = self.require_active()
        return self._mutating("reset_hard", active.client.reset_hard)

    def clean_untracked(self) -> Any:
        active = self.require_active()
        return self._mutating("clean", active.client.clean_untracked)

    # commits
    def commit(self, message: str, **kwargs: Any) -> Any:
        active = self.require_active()
        self._validate_message(message)
        result = self._mutating("commit", active.client.commit, message, **kwargs)
        self._record_commit_cache(active)
        self.events.publish(Topic.GIT_COMMIT, path=str(active.path), message=message[:120])
        return result

    def commit_staged(self, paths: list[str], message: str) -> Any:
        active = self.require_active()
        self._validate_message(message)
        staged = active.client.run("commit", "-m", message, "--only", "--", *paths)
        self._mutating("refresh", lambda: None)
        self._record_commit_cache(active)
        self.events.publish(Topic.GIT_COMMIT, path=str(active.path), message=message[:120])
        return staged

    @staticmethod
    def _validate_message(message: str) -> None:
        if not message or not message.strip():
            raise GitError("Commit message cannot be empty")
        if len(message.strip().splitlines()[0]) > 100:
            raise GitError(
                "Commit subject should stay under ~100 characters "
                f"(got {len(message.strip().splitlines()[0])})"
            )

    # branches
    def branches(self) -> list[BranchInfo]:
        return self.require_active().client.branches()

    def current_branch(self) -> str:
        active = self.active
        return active.client.current_branch() if active else ""

    def create_branch(self, name: str, **kwargs: Any) -> Any:
        active = self.require_active()
        result = self._mutating("branch", active.client.create_branch, name, **kwargs)
        self.events.publish(Topic.GIT_BRANCH_CHANGED, path=str(active.path), branch=name)
        return result

    def switch(self, name: str) -> Any:
        active = self.require_active()
        result = self._mutating("switch", active.client.switch, name)
        self.events.publish(Topic.GIT_BRANCH_CHANGED, path=str(active.path), branch=name)
        return result

    def delete_branch(self, name: str, **kwargs: Any) -> Any:
        active = self.require_active()
        return self._mutating("branch_delete", active.client.delete_branch, name, **kwargs)

    def rename_branch(self, old: str, new: str) -> Any:
        active = self.require_active()
        return self._mutating("branch_rename", active.client.rename_branch, old, new)

    # merge / rebase / cherry-pick / reset
    def merge(self, ref: str, **kwargs: Any) -> Any:
        active = self.require_active()
        return self._mutating("merge", active.client.merge, ref, **kwargs)

    def abort_merge(self) -> Any:
        active = self.require_active()
        return self._mutating("merge_abort", active.client.abort_merge)

    def rebase(self, upstream: str = "", *, interactive: bool = False, **kwargs: Any) -> Any:
        active = self.require_active()
        target = upstream or f"origin/{active.branch}" if active.branch else "HEAD~5"
        return self._mutating("rebase", active.client.rebase, target, interactive=interactive, **kwargs)

    def abort_rebase(self) -> Any:
        active = self.require_active()
        return self._mutating("rebase_abort", active.client.abort_rebase)

    def continue_rebase(self) -> Any:
        active = self.require_active()
        return self._mutating("rebase_continue", active.client.continue_rebase)

    def cherry_pick(self, *shas: str) -> Any:
        active = self.require_active()
        return self._mutating("cherry_pick", active.client.cherry_pick, *shas)

    def revert(self, sha: str) -> Any:
        active = self.require_active()
        return self._mutating("revert", active.client.revert, sha)

    def reset(self, ref: str, **kwargs: Any) -> Any:
        active = self.require_active()
        return self._mutating("reset", active.client.reset, ref, **kwargs)

    # stash
    def stash(self, message: str = "", **kwargs: Any) -> Any:
        active = self.require_active()
        result = self._mutating("stash", active.client.stash, message, **kwargs)
        self._record_stash_cache(active)
        return result

    def stash_list(self) -> list[dict[str, str]]:
        active = self.active
        return active.client.stash_list() if active else []

    def stash_pop(self, selector: str = "") -> Any:
        active = self.require_active()
        result = self._mutating("stash_pop", active.client.stash_pop, selector)
        self._record_stash_cache(active)
        return result

    # remotes
    def remotes(self) -> list[Any]:
        active = self.active
        return active.client.remotes() if active else []

    def add_remote(self, name: str, url: str) -> Any:
        active = self.require_active()
        return self._mutating("remote_add", active.client.add_remote, name, url)

    def remove_remote(self, name: str) -> Any:
        active = self.require_active()
        return self._mutating("remote_remove", active.client.remove_remote, name)

    def rename_remote(self, old: str, new: str) -> Any:
        active = self.require_active()
        return self._mutating("remote_rename", active.client.rename_remote, old, new)

    def set_remote_url(self, name: str, url: str) -> Any:
        active = self.require_active()
        return self._mutating("remote_set_url", active.client.set_remote_url, name, url)

    # sync
    def fetch(self) -> Any:
        active = self.require_active()
        result = self._mutating("fetch", active.client.fetch)
        self._touch(active, "fetch")
        return result

    def pull(self, **kwargs: Any) -> Any:
        active = self.require_active()
        result = self._mutating("pull", active.client.pull, **kwargs)
        self._touch(active, "pull")
        return result

    def push(self, **kwargs: Any) -> Any:
        active = self.require_active()
        result = self._mutating("push", active.client.push, **kwargs)
        self._touch(active, "push")
        return result

    # tags
    def tags(self) -> list[dict[str, str]]:
        active = self.active
        return active.client.tags() if active else []

    def create_tag(self, name: str, message: str = "", sha: str = "") -> Any:
        active = self.require_active()
        return self._mutating("tag", active.client.create_tag, name, message, sha)

    def delete_tag(self, name: str) -> Any:
        active = self.require_active()
        return self._mutating("tag_delete", active.client.delete_tag, name)

    # --------------------------------------------------------------- history
    def log(self, *, limit: int = 100, search: str = "", ref: str = "", **kwargs: Any) -> list[CommitInfo]:
        active = self.require_active()
        commits = active.client.log(limit=limit, search=search, ref=ref or "HEAD", **kwargs)
        self.events.publish(Topic.GIT_LOG, path=str(active.path), count=len(commits))
        return commits

    def log_graph(self, *, limit: int = 200) -> str:
        return self.require_active().client.log_graph(limit=limit)

    def commit_graph(self, *, limit: int = 300) -> list[dict[str, Any]]:
        """Lane-assigned rows for the graph widget, from the cached commits."""
        db = self._db()
        active = self.require_active()
        if db is None:
            return []
        with db.session() as session:
            store = GitRepositoryStore(session)
            repo = store.find_one(path=str(active.path))
            if repo is None:
                return []
            from ecc.data.repositories.git import GitCommitRepository

            return GitCommitRepository(session).graph(repo.id, limit=limit)

    def diff(self, path: str = "", *, cached: bool = False) -> str:
        return self.require_active().client.diff(path, cached=cached)

    def diff_for_commit(self, sha: str) -> str:
        return self.require_active().client.diff_for_commit(sha)

    def commit_files(self, sha: str) -> list[dict[str, Any]]:
        return self.require_active().client.commit_files(sha)

    def blame(self, path: str, line: int) -> str:
        return self.require_active().client.blame(path, line)

    # -------------------------------------------------------------- gitignore
    def suggest_gitignore(self, languages: list[str] | None = None) -> str:
        from .client import detect_languages

        active = self.active
        detected = detect_languages(active.path) if active else []
        return generate_gitignore(sorted(set(detected) | set(languages or ())))

    def write_gitignore(self, languages: list[str] | None = None) -> Path:
        active = self.require_active()
        target = active.path / ".gitignore"
        target.write_text(self.suggest_gitignore(languages), encoding="utf-8")
        self.refresh()
        return target

    # ------------------------------------------------------------------ misc
    def require_active(self) -> ActiveRepository:
        active = self.active
        if active is None:
            raise GitError("No repository is open - open a project folder first")
        return active

    def summary(self) -> dict[str, Any]:
        """One dict for the dashboard: branch, counts, remotes, head."""
        active = self.active
        if active is None:
            return {"open": False}
        try:
            head = active.client.head_sha()
            dirty = active.client.is_dirty()
        except GitError:
            head, dirty = "", True
        return {
            "open": True,
            "path": str(active.path),
            "branch": active.branch,
            "ahead": active.ahead,
            "behind": active.behind,
            "staged": active.staged,
            "unstaged": active.unstaged,
            "untracked": active.untracked,
            "conflicted": active.conflicted,
            "clean": active.clean,
            "head": head[:12],
            "dirty": dirty,
            "remotes": [r.name for r in self.remotes()],
        }

    def ai_commit_message(self, *, branch: str = "", diff: str = "") -> str:
        """Ask the AI service for a commit message; '' when AI is unavailable."""
        ai = self.container.get("ai") if self.container else None
        if ai is None:
            return ""
        active = self.active
        try:
            if not diff and active is not None:
                diff = active.client.diff(cached=True)[:8000] or active.client.diff()[:8000]
            result = ai.commit_message(branch or (active.branch if active else ""), diff)
            text = getattr(result, "text", "") or str(result or "")
            return self._first_message_line(text)
        except ECCError as exc:
            _log.debug("git.ai_commit_failed error=%s", exc)
            return ""

    @staticmethod
    def _first_message_line(text: str) -> str:
        for line in text.strip().splitlines():
            line = line.strip().strip("`\"'")
            if line and not line.startswith("#"):
                return line[:120]
        return ""

    # -------------------------------------------------------------- cache
    def _persist_status(self, active: ActiveRepository, snapshot: dict[str, Any]) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                store = GitRepositoryStore(session)
                repo = store.register(str(active.path))
                repo.default_branch = active.branch or repo.default_branch
        except ECCError as exc:
            _log.debug("git.cache_status_failed error=%s", exc)

    def _record_commit_cache(self, active: ActiveRepository, *, limit: int = 60) -> None:
        db = self._db()
        if db is None:
            return
        try:
            commits = active.client.log(limit=limit)
            with db.session() as session:
                store = GitRepositoryStore(session)
                repo = store.register(str(active.path))
                commit_repo = GitCommitRepository(session)
                for commit in commits:
                    row = commit_repo.upsert(
                        repo.id,
                        {
                            "sha": commit.sha,
                            "short_sha": commit.short_sha,
                            "parents": list(commit.parents),
                            "author_name": commit.author_name,
                            "author_email": commit.author_email,
                            "message": commit.message,
                            "body": commit.body,
                            "committed_at": commit.committed_at,
                            "is_merge": commit.is_merge,
                            "stats": dict(commit.stats),
                        },
                    )
                    files_repo = GitFileChangeRepository(session)
                    files_repo.delete_where(commit_id=row.id)
                    for entry in active.client.commit_files(commit.sha):
                        files_repo.add(
                            GitFileChange(
                                commit_id=row.id,
                                repository_id=repo.id,
                                path=entry["path"],
                                change_type="modified",
                                insertions=entry.get("insertions", 0),
                                deletions=entry.get("deletions", 0),
                                binary=entry.get("binary", False),
                            )
                        )
                branch_repo = GitBranchRepository(session)
                branch_repo.sync(
                    repo.id,
                    [
                        {
                            "name": b.name,
                            "head_sha": b.head_sha,
                            "upstream": b.upstream,
                            "is_current": b.is_current,
                            "is_remote": b.is_remote,
                            "ahead": b.ahead,
                            "behind": b.behind,
                        }
                        for b in active.client.branches()
                    ],
                )
        except (ECCError, GitError) as exc:
            _log.debug("git.cache_commits_failed error=%s", exc)

    def _record_stash_cache(self, active: ActiveRepository) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                store = GitRepositoryStore(session)
                repo = store.register(str(active.path))
                GitStashRepository(session).sync(
                    repo.id,
                    [
                        {
                            "selector": s.get("selector", ""),
                            "message": s.get("message", ""),
                            "sha": s.get("sha", ""),
                            "branch": active.branch,
                        }
                        for s in active.client.stash_list()
                    ],
                )
        except ECCError as exc:
            _log.debug("git.cache_stash_failed error=%s", exc)

    def _touch(self, active: ActiveRepository, kind: str) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                store = GitRepositoryStore(session)
                repo = store.register(str(active.path))
                if kind == "fetch":
                    store.touch_fetch(repo)
                elif kind == "pull":
                    store.touch_pull(repo)
                elif kind == "push":
                    store.touch_push(repo)
        except ECCError as exc:
            _log.debug("git.touch_failed error=%s", exc)

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            db = self.container.get("database")
            if db is not None:
                return db
        try:
            from ecc.data.db import db as default_db

            return default_db
        except Exception as exc:  # noqa: BLE001 - run without persistence, but say so
            _log.warning("%s.database_unavailable error=%s", self.name, exc)
            return None


__all__ = ["ActiveRepository", "GitService"]
