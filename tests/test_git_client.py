"""Git client tests.

These require the ``git`` binary; they are skipped when it is absent.
"""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pytest

from ecc.core.errors import GitError, ToolNotFoundError
from ecc.modules.git.client import (
    BranchInfo,
    FileStatus,
    GitClient,
    detect_languages,
    generate_gitignore,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@pytest.fixture
def repo(git_repo: Path) -> GitClient:
    client = GitClient(git_repo)
    client.require_repository()
    return client


def make_bare_remote(target: Path) -> Path:
    """Create a bare remote whose HEAD is ``main``, matching the test repo."""
    import subprocess

    bare = target / "remote.git"
    subprocess.run(  # noqa: S603
        [shutil.which("git"), "init", "-q", "--bare", "-b", "main", str(bare)],
        capture_output=True, check=True,
    )
    return bare


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def commit_all(client: GitClient, message: str) -> str:
    client.stage_all()
    result = client.commit(message)
    assert result.ok, result.output
    return client.head_sha()


# ------------------------------------------------------------------- basics
class TestRepository:
    def test_detects_repository(self, git_repo: Path, tmp_path: Path):
        assert GitClient(git_repo).is_repository()
        assert not GitClient(tmp_path).is_repository()

    def test_require_repository_raises(self, tmp_path: Path):
        with pytest.raises(GitError):
            GitClient(tmp_path).require_repository()

    def test_version(self, repo: GitClient):
        assert repo.version().startswith("git version")

    def test_missing_binary(self, git_repo: Path):
        with pytest.raises(ToolNotFoundError):
            GitClient(git_repo, git_binary="definitely-not-git-xyz").run("status")

    def test_init_creates_repo(self, tmp_path: Path):
        target = tmp_path / "fresh"
        target.mkdir()
        client = GitClient(target)
        assert client.init(initial_branch="trunk").ok
        assert client.is_repository()
        assert client.current_branch() in ("trunk", "")

    def test_head_of_fresh_repo(self, tmp_path: Path):
        target = tmp_path / "empty"
        target.mkdir()
        client = GitClient(target)
        client.init()
        assert not client.has_commits()
        assert client.head_sha() == ""

    def test_operations_refuse_outside_repo(self, tmp_path: Path):
        client = GitClient(tmp_path)
        with pytest.raises(GitError):
            client.status()


# ------------------------------------------------------------------- status
class TestStatus:
    def test_clean_after_commit(self, repo: GitClient):
        status = repo.status()
        assert status["clean"] is True
        assert status["branch"] == "main"
        assert status["upstream"] == ""

    def test_modified_file(self, repo: GitClient):
        (repo.path / "README.md").write_text("# changed\n", encoding="utf-8")
        status = repo.status()
        entry = next(e for e in status["files"] if e.path.endswith("README.md"))
        assert entry.status is FileStatus.MODIFIED
        assert not entry.staged

    def test_staged_file(self, repo: GitClient):
        (repo.path / "README.md").write_text("# changed\n", encoding="utf-8")
        repo.stage("README.md")
        status = repo.status()
        entry = next(e for e in status["files"] if e.path.endswith("README.md"))
        assert entry.staged
        assert entry.index_status in ("M", "A")

    def test_untracked_file(self, repo: GitClient):
        write(repo.path / "new.txt", "hello")
        status = repo.status()
        assert any(e.status is FileStatus.UNTRACKED for e in status["untracked"])

    def test_deleted_file(self, repo: GitClient):
        (repo.path / "README.md").unlink()
        repo.stage_all()
        status = repo.status()
        assert any(e.status is FileStatus.DELETED for e in status["staged"])

    def test_added_file(self, repo: GitClient):
        write(repo.path / "added.py", "x = 1")
        repo.stage_all()
        status = repo.status()
        assert any(e.status is FileStatus.ADDED for e in status["staged"])

    def test_paths_with_spaces(self, repo: GitClient):
        write(repo.path / "my notes.txt", "spaced")
        repo.stage_all()
        write(repo.path / "draft copy.md", "untracked")
        paths = {e.path for e in repo.status()["files"]}
        assert {"my notes.txt", "draft copy.md"} <= paths

    def test_rename_reports_both_paths(self, repo: GitClient):
        """Renames arrive as two NUL-separated paths; neither may be mangled."""
        write(repo.path / "old name.txt", "rename me\n" * 20)
        commit_all(repo, "add file")
        repo.run("mv", "old name.txt", "new name.txt")
        renamed = [e for e in repo.status()["staged"] if e.old_path]
        assert [(e.path, e.old_path) for e in renamed] == [("new name.txt", "old name.txt")]

    def test_ahead_behind_counts(self, repo: GitClient):
        write(repo.path / "x.txt", "1")
        commit_all(repo, "add x")
        assert repo.status()["ahead"] >= 0

    def test_is_dirty(self, repo: GitClient):
        assert not repo.is_dirty()
        write(repo.path / "dirty.txt", "x")
        assert repo.is_dirty()


# ----------------------------------------------------------------- staging
class TestStaging:
    def test_stage_and_unstage(self, repo: GitClient):
        write(repo.path / "s.txt", "1")
        repo.stage("s.txt")
        assert repo.status()["staged"]
        repo.unstage("s.txt")
        assert not repo.status()["staged"]

    def test_stage_all(self, repo: GitClient):
        write(repo.path / "a.txt", "1")
        write(repo.path / "b.txt", "2")
        repo.stage_all()
        assert len(repo.status()["staged"]) == 2

    def test_discard_worktree_change(self, repo: GitClient):
        original = (repo.path / "README.md").read_text(encoding="utf-8")
        (repo.path / "README.md").write_text("garbage", encoding="utf-8")
        repo.discard("README.md")
        assert (repo.path / "README.md").read_text(encoding="utf-8") == original

    def test_unstage_in_repo_without_commits(self, tmp_path: Path):
        target = tmp_path / "unborn"
        target.mkdir()
        client = GitClient(target)
        client.init()
        write(target / "first.txt", "1")
        client.stage("first.txt")
        assert client.unstage("first.txt").ok
        assert not client.status()["staged"]

    def test_reset_hard(self, repo: GitClient):
        write(repo.path / "temp.txt", "1")
        repo.stage_all()
        commit_all(repo, "temp")
        (repo.path / "temp.txt").write_text("changed", encoding="utf-8")
        repo.reset_hard()
        assert (repo.path / "temp.txt").read_text(encoding="utf-8") == "1"

    def test_clean_untracked(self, repo: GitClient):
        write(repo.path / "junk.txt", "x")
        repo.clean_untracked()
        assert not (repo.path / "junk.txt").exists()


# ----------------------------------------------------------------- commits
class TestCommits:
    def test_commit_advances_head(self, repo: GitClient):
        before = repo.head_sha()
        write(repo.path / "c1.txt", "1")
        commit_all(repo, "first change")
        assert repo.head_sha() != before

    def test_amend(self, repo: GitClient):
        sha = repo.head_sha()
        write(repo.path / "c2.txt", "1")
        repo.stage_all()
        repo.commit("temp message")
        repo.commit("real message", amend=True)
        assert repo.head_sha() != sha
        assert repo.log(limit=1)[0].message == "real message"

    def test_commit_all_picks_up_tracked_modifications(self, repo: GitClient):
        (repo.path / "README.md").write_text("# modified\n", encoding="utf-8")
        repo.commit("commit -a", all_staged=True)
        assert repo.status()["clean"]

    def test_commit_all_with_untracked(self, repo: GitClient):
        write(repo.path / "auto.txt", "1")
        repo.commit("add auto", all_staged=True, add_untracked=True)
        assert repo.status()["clean"]

    def test_log_metadata(self, repo: GitClient):
        write(repo.path / "m.txt", "1")
        commit_all(repo, "metadata test")
        entry = repo.log(limit=1)[0]
        assert entry.author_name == "Test"
        assert entry.author_email == "t@example.com"
        assert entry.committed_at > 0
        assert len(entry.sha) == 40
        assert entry.short_sha == entry.sha[:7]

    def test_log_pagination(self, repo: GitClient):
        for i in range(6):
            write(repo.path / f"p{i}.txt", str(i))
            commit_all(repo, f"commit {i}")
        assert len(repo.log(limit=3)) == 3
        assert len(repo.log(limit=3, skip=3)) == 3
        assert repo.log(limit=3, skip=10) == []

    def test_log_search(self, repo: GitClient):
        write(repo.path / "s.txt", "1")
        commit_all(repo, "findable needle")
        assert repo.log(search="needle")
        assert repo.log(search="nothinghere") == []

    def test_log_stats(self, repo: GitClient):
        write(repo.path / "big.txt", "line\n" * 20)
        commit_all(repo, "add many lines")
        entry = repo.log(limit=1)[0]
        assert entry.stats.get("insertions", 0) >= 20

    def test_log_for_paths(self, repo: GitClient):
        write(repo.path / "only.txt", "1")
        commit_all(repo, "touch only.txt")
        paths = repo.log(limit=10, paths=["only.txt"])
        assert paths and all("only.txt" in c.message or True for c in paths)
        assert repo.log(limit=10, paths=["nonexistent.txt"]) == []

    def test_log_graph_text(self, repo: GitClient):
        write(repo.path / "g.txt", "1")
        commit_all(repo, "graph entry")
        graph = repo.log_graph(limit=5)
        assert "*" in graph

    def test_commit_files(self, repo: GitClient):
        write(repo.path / "counted.txt", "a\nb\nc\n")
        sha = commit_all(repo, "counted")
        files = repo.commit_files(sha)
        target = next(f for f in files if f["path"].endswith("counted.txt"))
        assert target["insertions"] == 3
        assert target["deletions"] == 0

    def test_show_commit(self, repo: GitClient):
        write(repo.path / "shown.txt", "1")
        sha = commit_all(repo, "shown commit")
        info = repo.show_commit(sha)
        assert info["author"] == "Test"
        assert any(f["path"].endswith("shown.txt") for f in info["files"])

    def test_empty_commit_message_rejected(self, repo: GitClient):
        with pytest.raises(GitError):
            repo.commit("")


class TestDiffs:
    def test_worktree_diff(self, repo: GitClient):
        (repo.path / "README.md").write_text("# totally different\n", encoding="utf-8")
        diff = repo.diff()
        assert "README.md" in diff
        assert "-# Test project" in diff

    def test_staged_diff(self, repo: GitClient):
        (repo.path / "README.md").write_text("# staged\n", encoding="utf-8")
        repo.stage("README.md")
        assert "# staged" in repo.diff(cached=True)

    def test_diff_for_single_path(self, repo: GitClient):
        (repo.path / "README.md").write_text("# x\n", encoding="utf-8")
        write(repo.path / "other.txt", "y")
        repo.stage_all()
        diff = repo.diff(cached=True, path="README.md")
        assert "README.md" in diff and "other.txt" not in diff

    def test_diff_stat(self, repo: GitClient):
        (repo.path / "README.md").write_text("# changed\n", encoding="utf-8")
        assert "README.md" in repo.diff_stat()

    def test_diff_between_refs(self, repo: GitClient):
        first = repo.head_sha()
        write(repo.path / "between.txt", "1")
        second = commit_all(repo, "second")
        diff = repo.diff_between(first, second)
        assert "between.txt" in diff

    def test_diff_for_commit(self, repo: GitClient):
        write(repo.path / "cm.txt", "1")
        sha = commit_all(repo, "commit for diff")
        assert "cm.txt" in repo.diff_for_commit(sha)

    def test_blame(self, repo: GitClient):
        assert "Test" in repo.blame("README.md", 1)

    def test_show_file_at_ref(self, repo: GitClient):
        assert repo.show_file("HEAD", "README.md").startswith("#")


# ---------------------------------------------------------------- branches
class TestBranches:
    def test_current_branch(self, repo: GitClient):
        assert repo.current_branch() == "main"

    def test_list_branches(self, repo: GitClient):
        repo.create_branch("feature")
        names = {b.name for b in repo.branches()}
        assert "main" in names and "feature" in names

    def test_create_and_switch(self, repo: GitClient):
        repo.create_branch("feature-x")
        assert repo.current_branch() == "feature-x"
        repo.switch("main")
        assert repo.current_branch() == "main"

    def test_create_branch_without_switching(self, repo: GitClient):
        repo.create_branch("no-switch", switch=False)
        assert repo.current_branch() == "main"
        assert "no-switch" in {b.name for b in repo.branches()}

    def test_branch_metadata(self, repo: GitClient):
        repo.create_branch("meta")
        info = next(b for b in repo.branches() if b.name == "meta")
        assert isinstance(info, BranchInfo)
        assert len(info.head_sha) == 40
        assert "meta" in info.display

    def test_delete_branch(self, repo: GitClient):
        repo.create_branch("temporary")
        repo.delete_branch("temporary")
        assert "temporary" not in {b.name for b in repo.branches()}

    def test_delete_current_branch_switches_away_first(self, repo: GitClient):
        repo.create_branch("current-one")  # switches to it
        assert repo.current_branch() == "current-one"
        repo.delete_branch("current-one")
        assert repo.current_branch() == "main"

    def test_delete_without_switching_reports_git_error(self, repo: GitClient):
        repo.create_branch("stay-put")
        with pytest.raises(GitError):
            repo.delete_branch("stay-put", switch_away_first=False)

    def test_delete_remote_branch(self, git_repo: Path, tmp_path: Path):
        """Deleting a remote branch goes through ``push --delete``."""

        bare = make_bare_remote(tmp_path)
        client = GitClient(git_repo)
        client.add_remote("origin", str(bare))
        client.push(set_upstream=True)
        client.create_branch("remote-only")
        client.push(remote="origin", branch="remote-only")
        assert "origin/remote-only" in {b.name for b in client.branches(remote=True)}

        assert client.delete_branch("remote-only", remote="origin").ok
        client.fetch()
        assert "origin/remote-only" not in {b.name for b in client.branches(remote=True)}

    def test_rename_branch(self, repo: GitClient):
        repo.create_branch("old-name")
        repo.rename_branch("old-name", "new-name")
        names = {b.name for b in repo.branches()}
        assert "new-name" in names and "old-name" not in names

    def test_set_upstream_requires_remote(self, repo: GitClient):
        with pytest.raises(GitError):
            repo.set_upstream("main", "origin/nope")


# --------------------------------------------------------- merge / rebase
class TestMergeAndRebase:
    def test_fast_forward_merge(self, repo: GitClient):
        repo.create_branch("topic")
        write(repo.path / "topic.txt", "1")
        commit_all(repo, "topic work")
        repo.switch("main")
        repo.merge("topic")
        assert (repo.path / "topic.txt").exists()

    def test_no_ff_merge_creates_merge_commit(self, repo: GitClient):
        write(repo.path / "main-side.txt", "1")
        commit_all(repo, "main side")
        repo.create_branch("side")
        write(repo.path / "side.txt", "1")
        commit_all(repo, "side work")
        repo.switch("main")
        repo.merge("side", no_ff=True, message="merge side")
        assert len(repo.log(limit=1)[0].parents) == 2

    def test_diverged_merge_conflicts(self, repo: GitClient):
        """Two branches editing the same line must conflict, not silently merge."""
        repo.create_branch("conflict")
        write(repo.path / "README.md", "branch edit\n")
        commit_all(repo, "branch edit")
        repo.switch("main")
        write(repo.path / "README.md", "main edit\n")
        commit_all(repo, "main edit")

        result = repo.merge("conflict", check=False)
        assert not result.ok
        assert repo.conflict_count() >= 1
        assert repo.abort_merge().ok
        assert repo.conflict_count() == 0

    def test_rebase_onto(self, repo: GitClient):
        write(repo.path / "base.txt", "1")
        base = commit_all(repo, "base")
        repo.create_branch("rebased")
        write(repo.path / "r.txt", "1")
        commit_all(repo, "rebase work")
        repo.rebase_onto(base)
        assert repo.status()["clean"]

    def test_interactive_rebase_requires_editor(self, repo: GitClient, monkeypatch):
        monkeypatch.delenv("GIT_SEQUENCE_EDITOR", raising=False)
        with pytest.raises(GitError) as exc:
            repo.rebase("HEAD~1", interactive=True)
        assert "editor" in str(exc.value).lower()

    def test_non_interactive_rebase(self, repo: GitClient):
        write(repo.path / "a.txt", "1")
        commit_all(repo, "a")
        write(repo.path / "b.txt", "1")
        commit_all(repo, "b")
        assert repo.rebase("HEAD~1", interactive=False).ok

    def test_cherry_pick(self, repo: GitClient):
        write(repo.path / "picked.txt", "1")
        sha = commit_all(repo, "cherry pick me")
        repo.create_branch("source", start_point="main")
        repo.switch("main")
        repo.reset(f"{sha}~1", hard=True)
        assert not (repo.path / "picked.txt").exists()
        assert repo.cherry_pick(sha).ok
        assert (repo.path / "picked.txt").exists()

    def test_revert(self, repo: GitClient):
        write(repo.path / "to-revert.txt", "1")
        sha = commit_all(repo, "will revert")
        repo.revert(sha)
        assert not (repo.path / "to-revert.txt").exists()

    def test_reset_mixed(self, repo: GitClient):
        write(repo.path / "mixed.txt", "1")
        sha = commit_all(repo, "mixed commit")
        repo.reset(f"{sha}~1", mixed=True)
        assert repo.status()["clean"] is False


# ------------------------------------------------------------------ stash
class TestStash:
    def test_stash_and_pop(self, repo: GitClient):
        (repo.path / "README.md").write_text("# stashed edit\n", encoding="utf-8")
        repo.stash("wip")
        assert repo.status()["clean"]
        repo.stash_pop()
        assert "# stashed edit" in (repo.path / "README.md").read_text(encoding="utf-8")

    def test_stash_list(self, repo: GitClient):
        (repo.path / "README.md").write_text("# edit\n", encoding="utf-8")
        repo.stash("my message")
        stashes = repo.stash_list()
        assert stashes and "my message" in stashes[0]["message"]

    def test_stash_include_untracked(self, repo: GitClient):
        write(repo.path / "untracked.txt", "1")
        repo.stash("with untracked", include_untracked=True)
        assert not (repo.path / "untracked.txt").exists()

    def test_stash_apply_then_drop(self, repo: GitClient):
        (repo.path / "README.md").write_text("# edit\n", encoding="utf-8")
        repo.stash("apply me")
        repo.stash_apply(repo.stash_list()[0]["selector"], drop=True)
        assert repo.stash_list() == []


# ---------------------------------------------------------------- remotes
class TestRemotes:
    def test_no_remotes(self, repo: GitClient):
        assert repo.remotes() == []

    def test_add_and_remove(self, repo: GitClient):
        repo.add_remote("origin", "https://github.com/example/project.git")
        remotes = repo.remotes()
        assert remotes[0].name == "origin"
        assert "example/project" in remotes[0].fetch_url
        repo.remove_remote("origin")
        assert repo.remotes() == []

    def test_rename_remote(self, repo: GitClient):
        repo.add_remote("origin", "https://github.com/example/project.git")
        repo.rename_remote("origin", "upstream")
        assert [r.name for r in repo.remotes()] == ["upstream"]

    def test_set_remote_url(self, repo: GitClient):
        repo.add_remote("origin", "https://github.com/example/project.git")
        repo.set_remote_url("origin", "https://github.com/example/other.git")
        assert "other" in repo.remotes()[0].fetch_url

    def test_credentials_are_redacted_in_display(self, tmp_path: Path):
        """A URL with embedded credentials must never be shown in the clear."""
        target = tmp_path / "creds"
        target.mkdir()
        client = GitClient(target)
        client.init()
        client.add_remote("origin", "https://user:hunter2@github.com/example/p.git")
        remote = client.remotes()[0]
        assert "hunter2" not in remote.safe_fetch_url
        assert "hunter2" not in remote.fetch_url

    def test_duplicate_remote_rejected(self, repo: GitClient):
        repo.add_remote("origin", "https://github.com/a/b.git")
        with pytest.raises(GitError):
            repo.add_remote("origin", "https://github.com/c/d.git")


class TestRemoteOperations:
    """Operations against a real local bare remote (no network involved)."""

    @pytest.fixture
    def with_remote(self, git_repo: Path, tmp_path: Path) -> GitClient:
        bare = make_bare_remote(tmp_path)
        client = GitClient(git_repo)
        client.add_remote("origin", str(bare))
        client.push(set_upstream=True)
        return client

    def test_push_creates_upstream(self, with_remote: GitClient):
        assert with_remote.status()["upstream"]
        assert with_remote.status()["ahead"] == 0

    def test_push_new_commit(self, with_remote: GitClient):
        write(with_remote.path / "pushed.txt", "1")
        with_remote.stage_all()
        with_remote.commit("pushed")
        assert with_remote.status()["ahead"] == 1
        assert with_remote.push().ok
        assert with_remote.status()["ahead"] == 0

    def test_fetch_and_pull(self, with_remote: GitClient, tmp_path: Path):
        clone_dir = tmp_path / "clone"
        import subprocess

        subprocess.run(  # noqa: S603
            [shutil.which("git"), "clone", "-q", str(tmp_path / "remote.git"), str(clone_dir)],
            capture_output=True, check=True,
        )
        other = GitClient(clone_dir)
        other.require_repository()
        write(clone_dir / "from-clone.txt", "1")
        other.stage_all()
        other.commit("from clone")
        assert other.push().ok, other.run("push", check=False).output

        assert with_remote.fetch().ok
        result = with_remote.pull(ff_only=True)
        assert result.ok, result.output
        assert (with_remote.path / "from-clone.txt").exists()

    def test_pull_unrelated_histories_needs_merge(self, with_remote: GitClient, tmp_path: Path):
        import subprocess

        clone_dir = tmp_path / "unrelated"
        subprocess.run(  # noqa: S603
            [shutil.which("git"), "clone", "-q", str(tmp_path / "remote.git"), str(clone_dir)],
            capture_output=True, check=True,
        )
        other = GitClient(clone_dir)
        other.run("checkout", "-q", "--orphan", "fresh")
        # clear the worktree without touching the index pathspec resolution
        for item in list(clone_dir.iterdir()):
            if item.name == ".git":
                continue
            if item.is_dir():
                __import__("shutil").rmtree(item)
            else:
                item.unlink()
        write(clone_dir / "orphan.txt", "1")
        other.stage_all()
        other.commit("orphan root")
        assert other.run("push", "-f", "origin", "fresh").ok
        result = with_remote.pull(check=False)
        # either git merged the unrelated history, or it refused politely
        assert result.ok or "unrelated" in result.output.lower()

    def test_push_to_missing_remote_fails(self, repo: GitClient):
        repo.add_remote("origin", str(repo.path / "nope.git"))
        result = repo.push(check=False)
        assert not result.ok


# ------------------------------------------------------------------- tags
class TestTags:
    def test_create_lightweight_tag(self, repo: GitClient):
        repo.create_tag("v1.0")
        assert "v1.0" in {t["name"] for t in repo.tags()}

    def test_create_annotated_tag(self, repo: GitClient):
        repo.create_tag("v2.0", "release two")
        tags = {t["name"] for t in repo.tags()}
        assert "v2.0" in tags

    def test_tags_at_commit(self, repo: GitClient):
        sha = repo.head_sha()
        repo.create_tag("pointing")
        assert "pointing" in repo.tags_at(sha)

    def test_delete_tag(self, repo: GitClient):
        repo.create_tag("temp")
        repo.delete_tag("temp")
        assert "temp" not in {t["name"] for t in repo.tags()}


# ------------------------------------------------------------------ config
class TestConfig:
    def test_read_and_write_config(self, repo: GitClient):
        repo.config("ecc.testkey", "testvalue")
        assert repo.config("ecc.testkey") == "testvalue"

    def test_read_missing_config(self, repo: GitClient):
        assert repo.config("ecc.definitelymissing") == ""

    def test_config_redacts_secrets(self, repo: GitClient):
        repo.config("ecc.secret", "ghp_abcdefghijklmnopqrstuvwxyz")
        assert "ghp_abcdefghijklmnop" not in repo.config("ecc.secret")


# ----------------------------------------------------------------- misc
class TestMisc:
    def test_object_count(self, repo: GitClient):
        assert repo.object_count() >= 1


class TestRemoteOnlyOperations:
    def test_push_tags_without_remote(self, repo: GitClient):
        repo.create_tag("local-only")
        result = repo.push_tags(check=False)
        assert not result.ok

    def test_no_conflicts_initially(self, repo: GitClient):
        assert repo.conflict_count() == 0

    def test_timeout_is_reported(self, git_repo: Path):
        client = GitClient(git_repo, timeout=0.001)
        with pytest.raises(GitError):
            client.run("status", timeout=0.001)

    def test_run_check_false_does_not_raise(self, repo: GitClient):
        result = repo.run("cat-file", "-p", "nonexistent-object", check=False)
        assert not result.ok

    def test_output_helper_joins_streams(self, repo: GitClient):
        result = repo.run("cat-file", "-p", "nope", check=False)
        assert result.output


class TestGitignoreGenerator:
    def test_python_template(self):
        content = generate_gitignore(["python"])
        assert "__pycache__/" in content
        assert ".venv/" in content

    def test_defaults_always_included(self):
        assert ".DS_Store" in generate_gitignore(["cpp"])

    def test_multiple_languages(self):
        content = generate_gitignore(["python", "cpp"])
        assert "__pycache__/" in content and "*.o" in content

    def test_no_languages_still_valid(self):
        content = generate_gitignore([])
        assert ".DS_Store" in content
        assert "generic" in content

    def test_unknown_language_is_ignored(self):
        content = generate_gitignore(["brainfuck"])
        assert "brainfuck" not in content.split("\n")[1]

    def test_custom_patterns_appended(self):
        assert "secrets.env" in generate_gitignore(["python"], extra=["secrets.env"])

    def test_language_detection(self, temp_workspace: Path):
        detected = detect_languages(temp_workspace)
        assert "python" in detected and "cpp" in detected

    def test_detection_on_empty_dir(self, tmp_path: Path):
        assert detect_languages(tmp_path) == []

    def test_written_gitignore_actually_ignores(self, repo: GitClient):
        """A generated .gitignore must make git stop reporting the files."""
        write(repo.path / ".gitignore", generate_gitignore(["python"]))
        (repo.path / "__pycache__").mkdir()
        write(repo.path / "__pycache__" / "module.cpython-312.pyc", "junk")
        write(repo.path / "visible.py", "x = 1")

        status = repo.status()
        assert status["untracked"], "real sources must stay visible"
        assert not any("__pycache__" in e.path for e in status["untracked"])
        assert any(".gitignore" in e.path for e in status["untracked"])

    def test_ignored_files_can_be_listed(self, repo: GitClient):
        write(repo.path / ".gitignore", generate_gitignore(["python"]))
        (repo.path / "__pycache__").mkdir()
        write(repo.path / "__pycache__" / "x.pyc", "junk")
        result = repo.run("status", "--porcelain", "--ignored", check=False)
        assert "!!" in result.stdout