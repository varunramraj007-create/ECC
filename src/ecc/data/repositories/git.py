"""Git-related persistence.

Commits, branches and per-commit file changes are cached so the history view and
the activity dashboard work offline and stay fast.  The cache is refreshed
after every mutating git operation by the Git service.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from ecc.data.models import GitBranch, GitCommit, GitFileChange, GitRepository, GitStash
from ecc.data.repositories.base import BaseRepository


@dataclass(frozen=True)
class CommitStats:
    total: int = 0
    this_week: int = 0
    this_month: int = 0
    authors: int = 0
    insertions: int = 0
    deletions: int = 0


class GitRepositoryStore(BaseRepository[GitRepository]):
    model = GitRepository
    default_order = ("path",)
    search_fields = ("path", "remote_url")

    def register(self, path: str | Path, project_id: int | None = None) -> GitRepository:
        resolved = str(Path(path).expanduser().resolve())
        repo = self.find_one(path=resolved)
        if repo is None:
            repo = GitRepository(
                path=resolved, project_id=project_id, default_branch="main"
            )
            self.add(repo)
        elif project_id is not None and repo.project_id != project_id:
            self.update(repo, project_id=project_id)
        return repo

    def touch_fetch(self, repo: GitRepository) -> None:
        repo.last_fetch_at = time.time()
        self.session.flush()

    def touch_pull(self, repo: GitRepository) -> None:
        repo.last_pull_at = time.time()
        self.session.flush()

    def touch_push(self, repo: GitRepository) -> None:
        repo.last_push_at = time.time()
        self.session.flush()

    def recent_activity(self, limit: int = 10) -> list[GitCommit]:
        return list(
            self.session.execute(
                select(GitCommit).order_by(GitCommit.committed_at.desc()).limit(limit)
            ).scalars()
        )

    def dirty(self) -> list[GitRepository]:
        """Repos not fetched within the stale window."""
        cutoff = time.time() - 900
        return [
            repo
            for repo in self.find_all()
            if (repo.last_fetch_at or 0) < cutoff
        ]


class GitCommitRepository(BaseRepository[GitCommit]):
    model = GitCommit
    default_order = ("committed_at",)
    search_fields = ("message", "short_sha", "author_name", "author_email")

    def upsert(self, repo_id: int, payload: dict) -> GitCommit:  # type: ignore[override]
        existing = self.find_one(repository_id=repo_id, sha=payload["sha"])
        if existing is None:
            commit = GitCommit(repository_id=repo_id, **payload)
            return self.add(commit)
        self.update(existing, **{k: v for k, v in payload.items() if k != "sha"})
        return existing

    def history(
        self, repo_id: int, *, limit: int = 300, search: str = "", branch: str = ""
    ) -> list[GitCommit]:
        stmt = select(GitCommit).where(GitCommit.repository_id == repo_id)
        if search:
            stmt = stmt.where(GitCommit.message.ilike(f"%{search}%"))
        if branch:
            commits = {c.sha: c for c in self.find_all(repository_id=repo_id)}
            reachable = _reachable(commits, branch)
            if reachable is not None:
                stmt = stmt.where(GitCommit.sha.in_(reachable))
        return list(
            self.session.execute(
                stmt.order_by(GitCommit.committed_at.desc()).limit(limit)
            ).scalars()
        )

    def since(self, repo_id: int, timestamp: float) -> list[GitCommit]:
        return list(
            self.session.execute(
                select(GitCommit)
                .where(GitCommit.repository_id == repo_id, GitCommit.committed_at > timestamp)
                .order_by(GitCommit.committed_at)
            ).scalars()
        )

    def stats(self, repo_id: int | None = None, *, days: int = 30) -> CommitStats:
        """Aggregate commit counts and churn over a rolling window.

        Every aggregate reads from a *labelled* subquery so each metric is one
        scalar pass over the same filtered row set, and no outer query has to
        re-reference a base column (which SQLAlchemy would resolve as a cross
        join).
        """
        now = time.time()
        week_ago, month_ago = now - 7 * 86400, now - days * 86400

        def scoped(min_ts: float | None = None) -> Any:
            stmt = select(GitCommit)
            if repo_id is not None:
                stmt = stmt.where(GitCommit.repository_id == repo_id)
            if min_ts is not None:
                stmt = stmt.where(GitCommit.committed_at > min_ts)
            return stmt

        def scalar(stmt: Any) -> int:
            return int(self.session.execute(stmt).scalar_one() or 0)

        def count(min_ts: float | None = None) -> int:
            return scalar(select(func.count()).select_from(scoped(min_ts).subquery()))

        def json_total(key: str) -> int:
            """Sum one integer out of the ``stats`` JSON column."""
            sub = scoped(month_ago).with_only_columns(
                func.coalesce(func.json_extract(GitCommit.stats, f"$.{key}"), 0).label("v")
            ).subquery()
            return scalar(select(func.coalesce(func.sum(sub.c.v), 0)).select_from(sub))

        authors_sub = scoped(month_ago).with_only_columns(
            GitCommit.author_email.label("email")
        ).subquery()

        return CommitStats(
            total=count(),
            this_week=count(week_ago),
            this_month=count(month_ago),
            authors=scalar(
                select(func.count(func.distinct(authors_sub.c.email))).select_from(authors_sub)
            ),
            insertions=json_total("insertions"),
            deletions=json_total("deletions"),
        )

    def graph(self, repo_id: int, *, limit: int = 300) -> list[dict]:
        """Rows for the commit-graph widget.

        Walks history newest-first while maintaining a list of occupied lanes
        (each lane holds the sha whose node must still be drawn on the next
        row).  The commit is drawn on the first free lane at or below its
        parent's lane, which is what produces the familiar branching look.

        Returns dicts with ``lane``, ``merge_lanes`` (extra lanes to draw
        connector lines into) and ``commit``.
        """
        commits = self.history(repo_id, limit=limit)
        lanes: list[str | None] = []
        rows: list[dict] = []
        for commit in commits:
            parents = [p for p in (commit.parents or [])]
            parent_shas = {p: index for index, p in enumerate(parents)}

            if commit.sha in lanes:
                lane = lanes.index(commit.sha)
                lanes[lane] = None
            else:
                lane = 0
                while lane < len(lanes) and lanes[lane] is not None:
                    lane += 1
                if lane >= len(lanes):
                    lanes.append(None)
                lanes[lane] = None

            # lane 0 always continues through the first parent
            lanes[lane] = parents[0] if parents else None

            # additional parents get their own lanes; record them for drawing
            merge_lanes: list[int] = []
            for extra in parents[1:]:
                if extra in lanes:
                    idx = lanes.index(extra)
                else:
                    idx = len(lanes)
                    lanes.append(extra)
                merge_lanes.append(idx)

            # trim trailing empty lanes
            while lanes and lanes[-1] is None:
                lanes.pop()

            rows.append(
                {
                    "lane": lane,
                    "merge_lanes": merge_lanes,
                    "lane_count": max(len(lanes), lane + 1),
                    "parent_lane": parent_shas.get(parents[0]) if parents else None,
                    "commit": {
                        "id": commit.id,
                        "sha": commit.sha,
                        "short": commit.short_sha or commit.sha[:7],
                        "parents": parents,
                        "author": commit.author_name,
                        "email": commit.author_email,
                        "message": commit.message.splitlines()[0] if commit.message else "",
                        "committed_at": commit.committed_at,
                        "is_merge": len(parents) > 1,
                        "stats": commit.stats or {},
                    },
                }
            )
        return rows


def _reachable(commits: dict[str, GitCommit], branch: str) -> set[str] | None:
    """Walk parents from a branch head; ``None`` if the head is unknown."""
    tip = branch if branch in commits else None
    if tip is None:
        for commit in commits.values():
            if branch in (commit.short_sha, commit.sha[: len(branch)]) or branch in (
                commit.message or ""
            ):
                tip = commit.sha
                break
    if tip is None:
        return None
    seen: set[str] = set()
    stack = [tip]
    while stack:
        sha = stack.pop()
        if sha in seen or sha not in commits:
            continue
        seen.add(sha)
        stack.extend(commits[sha].parents or [])
    return seen


class GitBranchRepository(BaseRepository[GitBranch]):
    model = GitBranch
    default_order = ("name",)

    def sync(self, repo_id: int, branches: list[dict]) -> list[GitBranch]:
        """Replace cached branches for a repository."""
        self.delete_where(repository_id=repo_id)
        rows = [
            GitBranch(repository_id=repo_id, **{k: v for k, v in b.items() if k != "name"} | {"name": b["name"]})
            for b in branches
        ]
        return self.add_all(rows) if rows else []

    def current(self, repo_id: int) -> GitBranch | None:
        return self.find_one(repository_id=repo_id, is_current=True)


class GitFileChangeRepository(BaseRepository[GitFileChange]):
    model = GitFileChange
    default_order = ("path",)

    def for_commit(self, commit_id: int) -> list[GitFileChange]:
        return list(
            self.session.execute(
                select(GitFileChange)
                .where(GitFileChange.commit_id == commit_id)
                .order_by(GitFileChange.path)
            ).scalars()
        )

    def churn(self, repo_id: int, days: int = 30) -> dict[str, int]:
        """Per-path churn, for the "hot files" widget."""
        cutoff = time.time() - days * 86400
        rows = self.session.execute(
            select(GitFileChange.path, func.count())
            .join(GitCommit, GitFileChange.commit_id == GitCommit.id)
            .where(GitCommit.repository_id == repo_id, GitCommit.committed_at > cutoff)
            .group_by(GitFileChange.path)
            .order_by(func.count().desc())
            .limit(20)
        ).all()
        return {path: int(count) for path, count in rows}


class GitStashRepository(BaseRepository[GitStash]):
    model = GitStash
    default_order = ("created_at",)

    def sync(self, repo_id: int, stashes: list[dict]) -> list[GitStash]:
        self.delete_where(repository_id=repo_id)
        rows = [GitStash(repository_id=repo_id, **s) for s in stashes]
        return self.add_all(rows) if rows else []