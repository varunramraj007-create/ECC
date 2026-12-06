"""Service tests for the shell-era modules.

Projects, tasks, notes, learning, git service, DSA service, home, database,
monitor and settings - all exercised headlessly against the ``database`` and
``container`` fixtures from ``conftest.py``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from ecc.core.errors import ConfigurationError, ECCError, GitError, StorageError
from ecc.core.services import ServiceContainer


@pytest.fixture
def services(container: ServiceContainer, database):
    """A container with the database plus every new service registered."""
    from ecc.modules.dsa.service import DSAService
    from ecc.modules.embedded.service import EmbeddedService
    from ecc.modules.git.service import GitService
    from ecc.modules.home.service import HomeService
    from ecc.modules.learning.service import LearningService
    from ecc.modules.monitor.service import MonitorService
    from ecc.modules.notes.service import NotesService
    from ecc.modules.projects.service import ProjectsService
    from ecc.modules.settings.service import SettingsService
    from ecc.modules.tasks.service import TasksService
    from ecc.modules.workspace.service import WorkspaceService

    container.register(database, "database", replace=True)
    from ecc.modules.execution.engine import ExecutionService

    container.register(WorkspaceService(container, container.events), "workspace", replace=True)
    container.register(ExecutionService(container, container.events), "execution", replace=True)
    # The database *module* wraps the raw Database but keeps .session() working.
    from ecc.modules.database import register as register_database

    out: dict[str, Any] = {}
    out["database"] = register_database(container, container.events)
    for cls, key in [
        (ProjectsService, "projects"), (TasksService, "tasks"),
        (NotesService, "notes"), (LearningService, "learning"),
        (GitService, "git"), (DSAService, "dsa"), (HomeService, "home"),
        (MonitorService, "monitor"), (SettingsService, "settings"),
        # Home's dashboard fans out to these; without them every section
        # silently degrades to its default and the test proves nothing.
        (EmbeddedService, "embedded"), (WorkspaceService, "workspace"),
    ]:
        out[key] = cls(container, container.events)
        container.register(out[key], key, replace=True)
    return out


# ------------------------------------------------------------------ projects
class TestProjectsService:
    def test_create_list_open(self, services, tmp_path: Path):
        projects = services["projects"]
        created = projects.create("Demo", tmp_path / "demo", description="hi")
        assert created["name"] == "Demo" and created["is_active"]
        assert any(p["id"] == created["id"] for p in projects.list())
        assert projects.active()["id"] == created["id"]
        assert projects.count() == 1

    def test_create_validates_name(self, services, tmp_path: Path):
        with pytest.raises(StorageError):
            services["projects"].create("   ", tmp_path / "x")

    def test_create_makes_directory(self, services, tmp_path: Path):
        target = tmp_path / "new-dir" / "proj"
        created = services["projects"].create("P", target)
        assert target.is_dir() and created["root_path"] == str(target.resolve())

    def test_rename_and_update(self, services, tmp_path: Path):
        projects = services["projects"]
        created = projects.create("Old", tmp_path / "o")
        assert projects.rename(created["id"], "New")["name"] == "New"
        assert projects.update(created["id"], description="d")["description"] == "d"
        with pytest.raises(StorageError):
            projects.rename(created["id"], "  ")

    def test_open_switches_active(self, services, tmp_path: Path):
        projects = services["projects"]
        a = projects.create("A", tmp_path / "a")
        b = projects.create("B", tmp_path / "b")
        assert projects.active()["id"] == b["id"]
        projects.open(a["id"])
        assert projects.active()["id"] == a["id"]

    def test_stats(self, services, tmp_path: Path):
        projects = services["projects"]
        created = projects.create("S", tmp_path / "s")
        (tmp_path / "s" / "a.py").write_text("x = 1\n", encoding="utf-8")
        projects.sync_files(created["id"])
        stats = projects.stats(created["id"])
        assert stats["files"] == 1 and stats["lines"] == 1
        assert stats["languages"].get("python") == 1

    def test_delete(self, services, tmp_path: Path):
        projects = services["projects"]
        created = projects.create("Gone", tmp_path / "g")
        assert projects.delete(created["id"]) is True
        assert projects.get(created["id"]) is None
        assert projects.delete(99999) is False
        # files on disk are kept by default
        assert (tmp_path / "g").is_dir()

    def test_search(self, services, tmp_path: Path):
        projects = services["projects"]
        projects.create("Alpha", tmp_path / "alpha")
        projects.create("Beta", tmp_path / "beta")
        assert len(projects.list(search="alp")) == 1


# -------------------------------------------------------------------- tasks
class TestTasksService:
    def test_create_and_board(self, services):
        tasks = services["tasks"]
        first = tasks.create("Write tests", priority=1)
        tasks.create("Review", status="doing")
        board = tasks.board()
        assert any(t["id"] == first["id"] for t in board["todo"])
        assert len(board["doing"]) == 1

    def test_create_validates(self, services):
        with pytest.raises(StorageError):
            services["tasks"].create("  ")
        with pytest.raises(StorageError):
            services["tasks"].create("X", status="nope")

    def test_move_and_complete(self, services):
        tasks = services["tasks"]
        created = tasks.create("Move me")
        assert tasks.move(created["id"], "doing")["status"] == "doing"
        assert tasks.complete(created["id"])["status"] == "done"
        with pytest.raises(StorageError):
            tasks.move(created["id"], "nope")

    def test_add_time(self, services):
        tasks = services["tasks"]
        created = tasks.create("Timed")
        assert tasks.add_time(created["id"], 2.5)["spent_hours"] == 2.5
        with pytest.raises(StorageError):
            tasks.add_time(created["id"], -1)

    def test_overdue_and_upcoming(self, services):
        tasks = services["tasks"]
        tasks.create("Late", due_at=time.time() - 100)
        tasks.create("Soon", due_at=time.time() + 100)
        tasks.create("Far", due_at=time.time() + 100 * 86400)
        assert len(tasks.overdue()) == 1
        # overdue-but-undone tasks still need attention, so they are upcoming too
        assert {t["title"] for t in tasks.upcoming(days=1)} == {"Late", "Soon"}
        assert tasks.counts()["todo"] == 3

    def test_update_and_delete(self, services):
        tasks = services["tasks"]
        created = tasks.create("Edit me")
        assert tasks.update(created["id"], title="Edited")["title"] == "Edited"
        assert tasks.delete(created["id"]) is True
        assert tasks.get(created["id"]) is None
        with pytest.raises(StorageError):
            tasks.update(created["id"], title="  ")


# -------------------------------------------------------------------- notes
class TestNotesService:
    def test_create_list_get(self, services):
        notes = services["notes"]
        created = notes.create("Shopping", "eggs and milk")
        assert created["word_count"] == 3
        assert notes.get(created["id"])["title"] == "Shopping"
        assert any(n["id"] == created["id"] for n in notes.list())

    def test_update_recounts_words(self, services):
        notes = services["notes"]
        created = notes.create("T", "one two")
        assert notes.update(created["id"], body="one two three four")["word_count"] == 4

    def test_search_ranks_title_first(self, services):
        notes = services["notes"]
        notes.create("Embedded systems", "nothing relevant")
        notes.create("Unrelated", "lots of embedded talk here")
        hits = notes.search("embedded")
        assert hits and hits[0]["title"] == "Embedded systems"

    def test_pin_and_delete(self, services):
        notes = services["notes"]
        created = notes.create("Pinned?")
        assert notes.toggle_pin(created["id"])["pinned"] is True
        assert notes.list()[0]["id"] == created["id"]  # pinned first
        assert notes.delete(created["id"]) is True
        assert notes.delete(created["id"]) is False

    def test_links_and_backlinks(self, services):
        notes = services["notes"]
        a = notes.create("A")
        b = notes.create("B")
        notes.link(a["id"], b["id"])
        assert [n["id"] for n in notes.backlinks(b["id"])] == [a["id"]]
        with pytest.raises(StorageError):
            notes.link(a["id"], a["id"])

    def test_tags(self, services):
        notes = services["notes"]
        notes.create("A", tags=["ml", "cv"])
        notes.create("B", tags=["ml"])
        assert dict(notes.tags())["ml"] == 2


# ----------------------------------------------------------------- learning
class TestLearningService:
    def test_subject_crud(self, services):
        learning = services["learning"]
        subject = learning.add_subject("CS101", "Intro")
        assert subject["progress"] == 0.0
        with pytest.raises(StorageError):
            learning.add_subject("CS101", "Duplicate")
        assert learning.update_subject(subject["id"], instructor="Dr X")["instructor"] == "Dr X"
        assert len(learning.subjects()) == 1
        learning.archive_subject(subject["id"])
        assert learning.subjects() == []
        assert len(learning.subjects(include_archived=True)) == 1
        assert learning.delete_subject(subject["id"]) is True

    def test_topics_and_mastery(self, services):
        learning = services["learning"]
        subject = learning.add_subject("CS102", "DS")
        a = learning.add_topic(subject["id"], "Arrays")
        learning.add_topic(subject["id"], "Sorting")
        assert learning.progress(subject["id"]) == 0.0
        learning.toggle_mastered(a["id"])
        assert learning.progress(subject["id"]) == 0.5
        assert learning.delete_topic(a["id"]) is True
        with pytest.raises(StorageError):
            learning.toggle_mastered(99999)

    def test_study_and_streak(self, services):
        learning = services["learning"]
        subject = learning.add_subject("CS103", "OS")
        payload = learning.record_study(subject["id"], 3600, activity="coding")
        assert payload["duration_seconds"] == 3600
        assert learning.weekly_hours() == 1.0
        streak = learning.current_streak()
        assert streak["current"] == 1
        with pytest.raises(StorageError):
            learning.record_study(subject["id"], 0)

    def test_goals(self, services):
        learning = services["learning"]
        goal = learning.add_goal("Finish chapter 3")
        with pytest.raises(StorageError):
            learning.add_goal("   ")
        updated = learning.goal_progress(goal["id"], 1.0)
        assert updated["status"] == "done"
        assert learning.set_goal_status(goal["id"], "archived")["status"] == "archived"
        with pytest.raises(StorageError):
            learning.set_goal_status(goal["id"], "nope")
        assert learning.delete_goal(goal["id"]) is True

    def test_achievements_unlock(self, services):
        learning = services["learning"]
        subject = learning.add_subject("CS104", "Nets")
        assert learning.total_points() == 0
        learning.record_study(subject["id"], 60)
        unlocked = [a["code"] for a in learning.achievements() if a["unlocked"]]
        assert "first-session" in unlocked
        assert learning.total_points() > 0

    def test_curriculum_orders_weakest_first(self, services):
        learning = services["learning"]
        learning.add_goal("Read papers")
        curriculum = learning.curriculum()
        assert any(item["kind"] == "goal" for item in curriculum)

    def test_import_semester_json(self, services, tmp_path: Path):
        import json

        learning = services["learning"]
        payload = [
            {"code": "CS201", "name": "Algo", "topics": ["Sort", "Graphs"]},
            {"code": "CS202", "name": "DB", "topics": []},
        ]
        target = tmp_path / "semester.json"
        target.write_text(json.dumps(payload), encoding="utf-8")
        counts = learning.import_semester(target)
        assert counts == {"subjects": 2, "topics": 2}
        with pytest.raises(StorageError):
            learning.import_semester(tmp_path / "semester.xml")


# ---------------------------------------------------------------------- git
class TestGitService:
    def test_open_and_status(self, services, git_repo: Path):
        git = services["git"]
        active = git.open(git_repo)
        assert active.branch == "main" and active.clean
        assert git.summary()["open"] is True

    def test_open_rejects_non_repo(self, services, tmp_path: Path):
        with pytest.raises(GitError):
            services["git"].open(tmp_path)

    def test_commit_flow(self, services, git_repo: Path):
        git = services["git"]
        git.open(git_repo)
        (git_repo / "new.txt").write_text("hello", encoding="utf-8")
        git.stage("new.txt")
        assert git.active.staged == 1
        git.commit("Add new.txt")
        assert git.active.clean
        assert git.log(limit=1)[0].message == "Add new.txt"

    def test_empty_commit_rejected(self, services, git_repo: Path):
        git = services["git"]
        git.open(git_repo)
        with pytest.raises(GitError):
            git.commit("   ")

    def test_branch_lifecycle(self, services, git_repo: Path):
        git = services["git"]
        git.open(git_repo)
        git.create_branch("feature")
        assert git.current_branch() == "feature"
        git.switch("main")
        assert git.current_branch() == "main"
        git.delete_branch("feature")
        assert "feature" not in {b.name for b in git.branches()}

    def test_stash_roundtrip(self, services, git_repo: Path):
        git = services["git"]
        git.open(git_repo)
        (git_repo / "README.md").write_text("# changed\n", encoding="utf-8")
        git.stash("wip")
        assert git.active.clean
        git.stash_pop()
        assert "# changed" in (git_repo / "README.md").read_text(encoding="utf-8")

    def test_gitignore(self, services, git_repo: Path, temp_workspace: Path):
        git = services["git"]
        git.open(git_repo)
        content = git.suggest_gitignore(["python"])
        assert "__pycache__/" in content and ".DS_Store" in content
        target = git.write_gitignore(["python"])
        assert target.exists()

    def test_history_cached(self, services, git_repo: Path, database):
        git = services["git"]
        git.open(git_repo)
        (git_repo / "cached.txt").write_text("1", encoding="utf-8")
        git.stage_all()
        git.commit("Cached commit")
        from ecc.data.repositories.git import GitCommitRepository

        with database.session() as session:
            rows = GitCommitRepository(session).find_all()
            assert any(c.message == "Cached commit" for c in rows)
        assert git.commit_graph(limit=10)

    def test_operations_require_open_repo(self, services):
        with pytest.raises(GitError):
            services["git"].commit("no repo")


# ---------------------------------------------------------------------- dsa
class TestDSAService:
    def test_seed_and_listing(self, services):
        dsa = services["dsa"]
        dsa.start()
        assert dsa.stats()["total"] >= 60
        assert dsa.listing(search="two sum")
        assert dsa.listing(difficulty=1)
        assert dsa.topics()

    def test_submit_correct_solution(self, services):
        dsa = services["dsa"]
        dsa.start()
        # The bank's own reference solution must pass its own judge.
        result = dsa.submit("two-sum", dsa.reference("two-sum"), "python")
        assert result.passed, result.first_failure
        assert dsa.stats()["solved"] >= 1

    def test_submit_wrong_solution(self, services):
        dsa = services["dsa"]
        dsa.start()
        result = dsa.submit("two-sum", "print(0)", "python")
        assert not result.passed
        assert result.verdict == "wrong_answer"

    def test_submit_unknown_problem(self, services):
        dsa = services["dsa"]
        with pytest.raises(StorageError):
            dsa.submit("no-such-problem", "print(1)")

    def test_hints_and_reference(self, services):
        dsa = services["dsa"]
        dsa.start()
        assert dsa.hint("two-sum", 1)
        assert dsa.hint("two-sum", 99)  # clamps to the last hint
        assert dsa.reference("two-sum")
        assert dsa.has_reference("two-sum") is True

    def test_solutions_persisted(self, services):
        dsa = services["dsa"]
        dsa.start()
        dsa.submit("two-sum", "print(0)", "python")
        solutions = dsa.solutions("two-sum")
        assert solutions and solutions[0]["code"] == "print(0)"
        assert dsa.latest_result("two-sum")["total"] > 0
        assert dsa.delete_solution(solutions[0]["id"]) is True

    def test_status_and_reset(self, services):
        dsa = services["dsa"]
        dsa.start()
        dsa.set_status("two-sum", "attempted")
        assert dsa.problem_by_slug("two-sum")["status"] == "attempted"
        with pytest.raises(StorageError):
            dsa.set_status("two-sum", "nope")
        assert dsa.reset_progress() >= 60
        assert dsa.stats()["solved"] == 0

    def test_streak_shape(self, services):
        dsa = services["dsa"]
        streak = dsa.streak()
        assert {"current", "longest", "today"} <= set(streak)


# --------------------------------------------------------------------- home
class TestHomeService:
    def test_summary_never_raises(self, services, tmp_path: Path):
        home = services["home"]
        summary = home.summary()
        assert {"tasks", "git", "dsa", "study", "system", "activity"} <= set(summary)
        # with projects/tasks populated it reflects them
        services["projects"].create("Home", tmp_path / "home")
        services["tasks"].create("Something")
        summary = home.summary()
        assert summary["project"] is not None
        assert len(summary["tasks"]["open"]) == 1

    def test_summary_has_no_silently_failing_sections(self, services, caplog, tmp_path: Path):
        """``_safe`` swallows every exception, so a bad call yields a blank card.

        A wrong argument count used to cost the whole Overdue and Devices
        sections, and calling the ``project`` *property* as a method cost the
        Project card - with nothing but a DEBUG line to show for either.
        """
        import logging

        with caplog.at_level(logging.DEBUG, logger="ecc.modules.home.service"):
            empty = services["home"].summary()
        failures = [r.getMessage() for r in caplog.records if "section_failed" in r.getMessage()]
        assert not failures, failures
        for key in (
            "project", "recent_files", "tasks", "git", "dsa",
            "study", "devices", "system", "activity", "ai",
        ):
            assert key in empty, key

        # Re-check with a project open: a property that only misbehaves when
        # set would otherwise pass the empty case.
        root = tmp_path / "opened"
        root.mkdir()
        services["workspace"].create_project("Demo", root)
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="ecc.modules.home.service"):
            populated = services["home"].summary()
        failures = [r.getMessage() for r in caplog.records if "section_failed" in r.getMessage()]
        assert not failures, failures
        # The Project card must actually show the open project.
        assert populated["project"] is not None
        assert getattr(populated["project"], "name", None) == "Demo"

    def test_overdue_and_devices_sections_are_reachable(self, services):
        """These were called with a limit their methods do not accept."""
        import inspect

        assert not inspect.signature(services["tasks"].overdue).parameters
        assert not inspect.signature(services["embedded"].device_cards).parameters

        summary = services["home"].summary()
        assert isinstance(summary["tasks"]["overdue"], list)
        assert isinstance(summary["devices"], list)

    def test_layout_roundtrip(self, services):
        home = services["home"]
        default = home.layout()
        assert "tasks" in default
        reversed_layout = list(reversed(default))
        assert home.save_layout(reversed_layout) == reversed_layout
        assert home.layout()[0] == default[-1]


# ----------------------------------------------------------------- database
class TestDatabaseModule:
    def test_stats_and_tables(self, services):
        database = services.get("database")
        assert database is not None
        stats = database.stats()
        assert "project" in stats["tables"]
        tables = {t["name"]: t for t in database.tables()}
        assert tables["project"]["rows"] >= 0
        assert "name" in tables["project"]["columns"]

    def test_rows_and_query(self, services):
        database = services["database"]
        page = database.rows("project", limit=5)
        assert page["total"] >= 0 and isinstance(page["rows"], list)
        outcome = database.query("SELECT COUNT(*) AS n FROM project")
        assert outcome["columns"] == ["n"]
        with pytest.raises(StorageError):
            database.query("DELETE FROM project")
        with pytest.raises(StorageError):
            database.query("SELECT * FROM nope_missing")

    def test_integrity_and_revision(self, services):
        database = services["database"]
        assert database.integrity_check()["ok"] is True
        assert database.revision()

    def test_backup_roundtrip(self, services):
        # ECC_HOME points at tmp_path in tests, so backups land there - never
        # in the real user profile.
        database = services["database"]
        info = database.backup()
        assert info["verified"] is True
        assert len(database.backups()) == 1
        assert database.verify(info["path"])["ok"] is True

    def test_schema_models(self, services):
        database = services["database"]
        models = {m["table"]: m for m in database.schema_models()}
        assert "project" in models and "task" in models


# ------------------------------------------------------------------ monitor
class TestMonitorService:
    def test_sample_shape(self, services):
        monitor = services["monitor"]
        snapshot = monitor.sample()
        assert snapshot["cpu_percent"] >= 0
        assert snapshot["ram_total_mb"] > 0
        assert snapshot["disk_total_gb"] > 0
        assert monitor.current() == snapshot
        assert len(monitor.history()) == 1

    def test_processes(self, services):
        monitor = services["monitor"]
        rows = monitor.processes(limit=5)
        # PID 0 (System Idle Process) exists on Windows - just check shape
        assert rows and all({"pid", "name", "cpu_percent"} <= set(r) for r in rows)
        assert monitor.processes(sort_by="memory", limit=3)

    def test_kill_refuses_sensitive_pids(self, services):
        import os

        monitor = services["monitor"]
        with pytest.raises(ECCError):
            monitor.kill(os.getpid())
        with pytest.raises(ECCError):
            monitor.kill(1)

    def test_persist_and_prune(self, services):
        monitor = services["monitor"]
        monitor.sample(persist=True)
        from ecc.data.repositories.activity import MetricRepository

        with services["database"].session() as session:
            assert MetricRepository(session).count() >= 1


# ----------------------------------------------------------------- settings
class TestSettingsService:
    def test_sections_and_values(self, services):
        settings = services["settings"]
        assert "ui" in settings.sections()
        assert settings.get_section("ui")["theme"] in ("dark", "light")
        settings.set_value("ui", "theme", "light")
        assert settings.get_section("ui")["theme"] == "light"
        settings.set_value("ui", "theme", "dark")
        with pytest.raises(ConfigurationError):
            settings.get_section("nope")

    def test_describe_shapes(self, services):
        described = services["settings"].describe()
        kinds = {entry["kind"] for entries in described.values() for entry in entries}
        assert {"bool", "int", "float", "str", "list"} <= kinds

    def test_reset_section(self, services):
        settings = services["settings"]
        settings.set_value("editor", "font_size", 99)
        settings.reset_section("editor")
        assert settings.get_section("editor")["font_size"] != 99

    def test_credentials_env_backed(self, services, monkeypatch):
        monkeypatch.setenv("ECC_SECRET_OPENAI_API_KEY", "sk-test-1234567890")
        settings = services["settings"]
        entries = {e["key"]: e for e in settings.credential_list()}
        assert entries["openai_api_key"]["status"] == "set"
        assert "sk-test-1234567890" not in entries["openai_api_key"]["masked"]
        with pytest.raises(ConfigurationError):
            settings.set_credential("nope", "x")

    def test_tool_detection(self, services):
        settings = services["settings"]
        snapshot = settings.detect_tools()
        assert snapshot["python"]["path"]
        assert any(t["tool"] == "python" for t in settings.tools())
        assert "database" in settings.paths()

    def test_tools_read_does_not_probe(self, services, monkeypatch):
        """Reading the survey must never shell out - the widget blocks on it."""
        settings = services["settings"]
        settings.detect_tools()  # persist a survey so there is something to read

        def explode():
            raise AssertionError("tools() probed the machine")

        monkeypatch.setattr(settings, "detect_tools", explode)
        rows = settings.tools()
        assert rows, "the persisted survey should still be readable"
        # An explicit rescan is the only thing allowed to probe.
        with pytest.raises(AssertionError):
            settings.tools(rescan=True)

    def test_credential_change_announces_on_the_bus(self, services, bus, monkeypatch):
        """A new key must invalidate the AI module's cached probe verdicts."""
        from ecc.core.events import Topic

        settings = services["settings"]
        # The test profile uses the read-only env store; swap in a fake so the
        # write path is exercised without touching real secrets.
        fake = type(
            "FakeCredentials",
            (),
            {
                "values": {},
                "get": lambda self, key, default=None: self.values.get(key, default),
                "set": lambda self, key, value: self.values.__setitem__(key, value),
                "delete": lambda self, key: self.values.pop(key, None) is not None,
                "list_keys": lambda self: sorted(self.values),
                "mask": lambda self, key: "***",
            },
        )()
        monkeypatch.setattr(settings, "_credentials", lambda: fake)

        seen: list[str] = []
        sub = bus.subscribe(
            Topic.AI_CREDENTIALS_CHANGED, lambda e: seen.append(e.payload.get("credential", ""))
        )
        try:
            settings.set_credential("openai_api_key", "sk-test-value")
            assert seen == ["openai_api_key"], "set_credential did not announce"
            assert fake.values["openai_api_key"] == "sk-test-value"
            seen.clear()
            settings.delete_credential("openai_api_key")
            assert seen == ["openai_api_key"], "delete_credential did not announce"
        finally:
            sub.unsubscribe()


# -------------------------------------------------------------- open folder
class TestOpenFolder:
    """File > Open Folder: any folder on disk becomes the working project."""

    def test_new_folder_is_used_in_place(self, services, tmp_path: Path):
        workspace = services["workspace"]
        folder = tmp_path / "blinky"
        folder.mkdir()
        (folder / "main.py").write_text("print('hi')\n", encoding="utf-8")

        project, created = workspace.open_folder(folder)

        assert created is True
        assert project.name == "blinky"
        assert workspace.project_root == folder.resolve()
        assert [Path(f.path).name for f in workspace.project_files()] == ["main.py"]
        assert (folder / "main.py").read_text(encoding="utf-8") == "print('hi')\n"

    def test_reopening_keeps_the_same_project(self, services, tmp_path: Path):
        workspace = services["workspace"]
        folder = tmp_path / "robot"
        folder.mkdir()
        first, created_first = workspace.open_folder(folder)
        other = tmp_path / "other"
        other.mkdir()
        workspace.open_folder(other)
        again, created_again = workspace.open_folder(folder)

        assert (created_first, created_again) == (True, False)
        assert again.id == first.id

    def test_not_a_folder_is_refused(self, services, tmp_path: Path):
        from ecc.core.errors import StorageError

        with pytest.raises(StorageError):
            services["workspace"].open_folder(tmp_path / "missing")
        (tmp_path / "file.txt").write_text("x", encoding="utf-8")
        with pytest.raises(StorageError):
            services["workspace"].open_folder(tmp_path / "file.txt")
        assert services["workspace"].project is None

    def test_recent_folders(self, services, tmp_path: Path):
        import shutil
        import time

        workspace = services["workspace"]
        names = ["one", "two", "three"]
        for name in names:
            (tmp_path / name).mkdir()
            workspace.open_folder(tmp_path / name)
            time.sleep(0.01)  # distinct updated_at
        shutil.rmtree(tmp_path / "two")

        recent = workspace.recent_folders()

        # The open folder ("three") and the deleted one ("two") are not offered.
        assert [r["name"] for r in recent] == ["one"]
        assert recent[0]["path"] == str((tmp_path / "one").resolve())

    def test_git_follows_the_open_folder(self, services, git_repo: Path, tmp_path: Path):
        workspace, git = services["workspace"], services["git"]
        git.start()
        try:
            workspace.open_folder(git_repo)
            assert git.active_path == git_repo.resolve()

            plain = tmp_path / "plain"
            plain.mkdir()
            workspace.open_folder(plain)
            assert git.active is None, "git still shows the previous folder's repository"

            workspace.open_folder(git_repo)
            assert git.active_path == git_repo.resolve()
            workspace.close_project()
            assert git.active is None
        finally:
            git.stop()
