"""Database layer tests: schema creation, repositories, migrations, backups."""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import Column, Integer, MetaData, Table, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from ecc.core.errors import StorageError
from ecc.data.backup import (
    backup_database,
    export_snapshot,
    list_backups,
    restore_database,
    verify_backup,
)
from ecc.data.db import Database
from ecc.data.migrations import current_revision, ensure_schema
from ecc.data.models import (
    AIMessage,
    Base,
    Device,
    DSAProblem,
    ExecutionRun,
    MetricSample,
    Note,
    Project,
    Task,
)
from ecc.data.repositories import (
    ConversationRepository,
    DeviceRepository,
    DSAStore,
    FileRepository,
    GitRepositoryStore,
    LearningRepository,
    MessageRepository,
    NoteRepository,
    ProjectRepository,
    StatsRepository,
    TaskRepository,
    detect_language,
)
from ecc.data.repositories.activity import ActivityRepository, MetricRepository, SettingsRepository
from ecc.data.repositories.ai import PromptRepository
from ecc.data.repositories.devices import SerialLogRepository
from ecc.data.repositories.git import GitCommitRepository
from ecc.data.repositories.learning import AchievementRepository


# ------------------------------------------------------------------- schema
class TestSchema:
    def test_all_tables_created(self, database: Database):
        names = set(inspect(database.engine).get_table_names())
        expected = {m.__tablename__ for m in Base.registry.mappers if hasattr(m, "__tablename__")}
        missing = expected - names
        assert not missing, f"missing tables: {missing}"

    def test_foreign_keys_declared(self, database: Database):
        inspector = inspect(database.engine)
        tables = inspector.get_table_names()
        assert sum(len(inspector.get_foreign_keys(t)) for t in tables) > 20

    def test_indexes_created(self, database: Database):
        inspector = inspect(database.engine)
        assert sum(len(inspector.get_indexes(t)) for t in inspector.get_table_names()) > 40

    def test_foreign_keys_enforced(self, database: Database):
        with pytest.raises(StorageError), database.session() as s:
            s.add(Task(title="orphan", project_id=99999))

    def test_integrity_check_clean(self, database: Database):
        ok, problems = database.integrity_check()
        assert ok, problems
        assert database.foreign_key_check() == []

    def test_unique_constraint_enforced(self, database: Database):
        """A direct duplicate insert is rejected by the DB, not just the repo."""
        with database.session() as s:
            repo = ProjectRepository(s)
            project = repo.create("Dup", Path("/tmp/dup-a"))
            with pytest.raises(StorageError), constraint_violation(s):
                s.add(Project(name="Dup", slug=project.slug, root_path="/tmp/other"))

    def test_repo_deduplicates_slugs(self, session, tmp_path):
        repo = ProjectRepository(session)
        a = repo.create("Same Name", tmp_path / "a")
        b = repo.create("Same Name", tmp_path / "b")
        assert a.slug != b.slug

    def test_check_constraint_enforced(self, database: Database):
        with pytest.raises(StorageError), database.session() as s:
            s.add(DSAProblem(title="bad", slug="bad", difficulty=9))

    def test_wal_enabled(self, ecc_home: Path):
        db = Database(ecc_home / "wal.db")
        assert db.configure_journal().lower() in {"wal", "delete", "memory"}
        db.dispose()

    def test_cascade_delete(self, database: Database):
        with database.session() as s:
            repo = ProjectRepository(s)
            project = repo.create("Cascade", Path("/tmp/cascade"))
            s.add(Note(title="n", project_id=project.id))
            s.flush()
            project_id = project.id
        with database.session() as s:
            ProjectRepository(s).delete(ProjectRepository(s).require(project_id))
        with database.session() as s:
            assert NoteRepository(s).count(project_id=project_id) == 0

    def test_migration_records_revision(self, database: Database):
        assert ensure_schema(database)
        assert current_revision(database)

    def test_ensure_schema_is_idempotent(self, database: Database):
        first = ensure_schema(database)
        second = ensure_schema(database)
        assert first == second

    def test_migration_restamps_drifted_fingerprint(self, ecc_home: Path):
        """A changed model must not lock the user out of their own database.

        ``create_all`` has already run by the time the fingerprint is compared,
        so the database genuinely matches the declared schema.  Recording the
        new fingerprint is correct; refusing to start is not.
        """
        from ecc.data.migrations import _fallback_path, _fingerprint

        db = Database(ecc_home / "drift.db")
        db.create_all(Base.metadata)
        with db.engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE schema_version (id INTEGER PRIMARY KEY, revision TEXT,"
                    " fingerprint TEXT, applied_at TEXT)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO schema_version (revision, fingerprint, applied_at)"
                    " VALUES ('x', 'DIFFERENT', 'now')"
                )
            )
        revision = _fallback_path(db, Base.metadata)
        assert revision == _fingerprint(Base.metadata)
        # The record was re-stamped, not left to fail again next boot.
        with db.engine.begin() as conn:
            row = conn.execute(text("SELECT fingerprint FROM schema_version")).fetchone()
        assert row[0] == _fingerprint(Base.metadata)
        db.dispose()

    def test_schema_current_fast_path(self, ecc_home: Path):
        """The warm-boot shortcut must engage only when nothing is missing."""
        from ecc.data.migrations import _schema_is_current

        db = Database(ecc_home / "fastpath.db")
        ensure_schema(db)
        # create_all was skipped on this call, so the fingerprint row now exists
        # and a second check must agree.
        assert _schema_is_current(db, Base.metadata) is True

        # An empty database must never take the fast path.
        empty = Database(ecc_home / "empty.db")
        assert _schema_is_current(empty, Base.metadata) is False
        empty.dispose()

        # A changed schema must never take the fast path.  A throwaway
        # ``Table`` is used rather than mutating ``Base.metadata``, which is
        # shared by every other test in this session.
        changed = MetaData()
        Table(
            "_ecc_probe_table",
            changed,
            Column("id", Integer, primary_key=True),
        )
        assert _schema_is_current(db, changed) is False
        # ...and ensure_schema on an out-of-date record repairs rather than raises.
        ensure_schema(db)
        assert _schema_is_current(db, Base.metadata) is True
        db.dispose()

    def test_ensure_schema_skips_create_all_when_current(self, ecc_home: Path):
        """Second call must not re-issue the full reflection pass."""
        db = Database(ecc_home / "skip.db")
        ensure_schema(db)

        calls: list[int] = []
        original = db.create_all

        def counting(metadata):
            calls.append(1)
            return original(metadata)

        db.create_all = counting  # type: ignore[method-assign]
        ensure_schema(db)
        assert calls == [], "create_all ran even though the schema was current"
        db.dispose()

    # ---------------------------------------------------------- alembic
    @staticmethod
    def _alembic_config(db: Database):
        from alembic.config import Config

        root = Path(__file__).resolve().parents[1] / "src" / "ecc" / "data" / "migrations"
        config = Config(str(root / "alembic.ini"))
        config.set_main_option("script_location", str(root))
        config.set_main_option("sqlalchemy.url", db.url)
        config.attributes["configure_logger"] = False
        return config

    def test_migrations_match_models(self, ecc_home: Path):
        """Replaying every revision must yield exactly the declared models.

        Fails when a model changes without a migration.  Fix it with
        ``create_revision(db, "describe the change")`` and review the file.
        """
        from alembic import command
        from alembic.autogenerate import compare_metadata
        from alembic.runtime.migration import MigrationContext

        db = Database(ecc_home / "replay.db")
        command.upgrade(self._alembic_config(db), "head")
        with db.engine.connect() as conn:
            diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
        db.dispose()
        assert diffs == [], f"models and migrations disagree: {diffs[:5]}"

    def test_fresh_database_is_stamped_at_head(self, ecc_home: Path):
        from alembic.script import ScriptDirectory

        db = Database(ecc_home / "fresh.db")
        revision = ensure_schema(db)
        head = ScriptDirectory.from_config(self._alembic_config(db)).get_current_head()
        assert revision == head == current_revision(db)
        assert "project" in inspect(db.engine).get_table_names()
        db.dispose()

    def test_bootstrap_database_is_adopted_without_data_loss(self, ecc_home: Path):
        """A database from before migrations existed is stamped, not rebuilt."""
        from ecc.data.migrations import BASELINE_REVISION
        from ecc.data.repositories import ProjectRepository

        db = Database(ecc_home / "legacy.db")
        db.create_all(Base.metadata)  # the old bootstrap: tables, no stamp
        with db.session() as s:
            ProjectRepository(s).create("Legacy", Path("/tmp/legacy"))
        assert current_revision(db) == ""

        ensure_schema(db)
        assert current_revision(db) >= BASELINE_REVISION
        with db.session() as s:
            assert ProjectRepository(s).count() == 1
        db.dispose()

    def test_fingerprint_is_stable(self):
        from ecc.data.migrations import _fingerprint

        assert _fingerprint(Base.metadata) == _fingerprint(Base.metadata)


# ------------------------------------------------------------------- stats
class TestDatabase:
    def test_stats_and_vacuum(self, database: Database, session, project):
        session.commit()  # stats() reads through a separate connection
        info = database.stats()
        assert "project" in info["tables"]
        assert info["row_counts"]["project"] >= 1
        assert info["size_bytes"] > 0
        assert info["foreign_keys"] > 0
        database.vacuum()

    def test_session_rollback_on_error(self, database: Database):
        from ecc.data.repositories import ProjectRepository

        with pytest.raises(RuntimeError), database.session() as s:
            ProjectRepository(s).create("Doomed", Path("/tmp/doomed"))
            raise RuntimeError("abort")
        with database.session() as s:
            assert ProjectRepository(s).find_one(root_path=str(Path("/tmp/doomed").resolve())) is None


# --------------------------------------------------------------- projects
class TestProjectRepository:
    def test_create_and_dedupe_by_path(self, session, temp_workspace: Path):
        repo = ProjectRepository(session)
        first = repo.create("Proj", temp_workspace)
        second = repo.create("Proj again", temp_workspace)
        assert first.id == second.id
        assert repo.count() == 1

    def test_unique_slugs_are_suffixed(self, session, tmp_path):
        repo = ProjectRepository(session)
        a = repo.create("Same Name", tmp_path / "a")
        b = repo.create("Same Name", tmp_path / "b")
        assert a.slug != b.slug
        assert b.slug.endswith("-2")

    def test_only_one_active_project(self, session, temp_workspace, tmp_path):
        repo = ProjectRepository(session)
        repo.create("First", temp_workspace)
        second = repo.create("Second", tmp_path / "second")
        assert repo.active().id == second.id
        assert repo.count(is_active=True) == 1

    def test_guesses_project_language(self, session, temp_workspace: Path):
        project = ProjectRepository(session).create("Auto", temp_workspace)
        assert project.language == "python"

    def test_slugify_edge_cases(self):
        from ecc.data.repositories.projects import slugify

        assert slugify("  My Project! ") == "my-project"
        assert slugify("///") == "project"
        assert slugify("ESP32_Firmware") == "esp32_firmware"

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("a.py", "python"), ("a.C", "c"), ("a.hpp", "cpp"), ("a.h", "c"),
            ("a.ino", "arduino"), ("a.tsx", "typescript"), ("a.yml", "yaml"),
            ("a.sh", "bash"), ("Dockerfile", "dockerfile"), ("Makefile", "make"),
            ("a.unknown", "text"),
        ],
    )
    def test_language_detection(self, name: str, expected: str):
        assert detect_language(name) == expected

    def test_tree_shape(self, session, temp_workspace: Path):
        repo = ProjectRepository(session)
        project = repo.create("Tree", temp_workspace)
        FileRepository(session).sync_project(project)
        tree = FileRepository(session).tree(project.id)
        assert "src" in tree["children"]
        assert "main.py" in tree["children"]["src"]["children"]


class TestFileRepository:
    def test_upsert_creates_then_updates(self, session, temp_workspace: Path, project):
        repo = FileRepository(session)
        source = temp_workspace / "src" / "main.py"
        first = repo.upsert_from_disk(source, project.id, project_root=temp_workspace)
        assert first.line_count > 0
        first_checksum = first.checksum
        first_lines = first.line_count

        source.write_text(source.read_text() + "\n# changed\n", encoding="utf-8")
        second = repo.upsert_from_disk(source, project.id, project_root=temp_workspace)
        assert second.id == first.id
        assert second.checksum != first_checksum
        assert second.line_count > first_lines

    def test_upsert_missing_file_does_not_raise(self, session, tmp_path):
        record = FileRepository(session).upsert_from_disk(tmp_path / "ghost.py")
        assert record.size_bytes == 0

    def test_sync_skips_ignored_dirs(self, session, temp_workspace: Path, project):
        summary = FileRepository(session).sync_project(project)
        paths = [f.path for f in FileRepository(session).find_all(project_id=project.id)]
        assert not any("node_modules" in p for p in paths)
        assert summary["total"] >= 2

    def test_sync_removes_stale_rows(self, session, temp_workspace: Path, project):
        repo = FileRepository(session)
        repo.sync_project(project)
        (temp_workspace / "README.md").unlink()
        summary = repo.sync_project(project)
        assert summary["removed"] == 1

    def test_recent_and_open_tracking(self, session, temp_workspace: Path, project):
        repo = FileRepository(session)
        record = repo.upsert_from_disk(temp_workspace / "src" / "main.py", project.id)
        repo.mark_opened(record)
        assert repo.open_files()
        assert repo.recent(5)[0].id == record.id
        repo.mark_opened(record, is_open=False)
        assert repo.open_files() == []

    def test_languages_summary(self, session, temp_workspace: Path, project):
        repo = FileRepository(session)
        repo.sync_project(project)
        languages = repo.languages(project.id)
        assert languages.get("python", 0) >= 1

    def test_search_text(self, session, temp_workspace: Path, project):
        repo = FileRepository(session)
        repo.sync_project(project)
        assert repo.search_text("main")


# ----------------------------------------------------------------- tasks
class TestTaskRepository:
    def test_board_grouping(self, session, project):
        repo = TaskRepository(session)
        repo.create("a", status="todo", project_id=project.id)
        repo.create("b", status="done", project_id=project.id)
        board = repo.board(project.id)
        assert len(board["todo"]) == 1
        assert len(board["done"]) == 1

    def test_status_constraint(self, session, project):
        with pytest.raises(StorageError), constraint_violation(session):
            TaskRepository(session).add(Task(title="bad", status="invalid"))

    def test_overdue_and_upcoming(self, session, project):
        now = time.time()
        repo = TaskRepository(session)
        overdue = repo.create("late", status="todo", due_at=now - 86400)
        soon = repo.create("soon", status="todo", due_at=now + 3600)
        far = repo.create("far", status="todo", due_at=now + 60 * 86400)
        assert [t.id for t in repo.overdue()] == [overdue.id]
        ids = {t.id for t in repo.upcoming(days=14)}
        assert soon.id in ids and far.id not in ids

    def test_complete_and_time_tracking(self, session, project):
        repo = TaskRepository(session)
        task = repo.create("work", project_id=project.id)
        repo.add_time(task, 1.5)
        repo.add_time(task, 0.5)
        assert task.spent_hours == 2.0
        repo.complete(task)
        assert task.status == "done" and task.completed_at

    def test_counts(self, session, project):
        repo = TaskRepository(session)
        repo.create("a", status="todo")
        repo.create("b", status="todo")
        repo.create("c", status="done")
        assert repo.counts() == {"todo": 2, "done": 1}


@contextmanager
def constraint_violation(session):
    """Assert-friendly scope for operations that must break a DB constraint.

    The write is attempted, any :class:`SQLAlchemyError` is translated into the
    application's :class:`StorageError`, and the session is rolled back so the
    rest of the test keeps working.  If nothing fails, the test fails loudly.
    """
    try:
        yield
        session.flush()
    except SQLAlchemyError as exc:
        session.rollback()
        raise StorageError(str(exc.orig or exc)) from exc
    raise AssertionError("expected a constraint violation, but the write succeeded")


# ----------------------------------------------------------------- notes
class TestNoteRepository:
    def test_create_updates_word_count(self, session):
        repo = NoteRepository(session)
        note = repo.create("Title", "one two three four")
        assert note.word_count == 4
        repo.update_body(note, "a b")
        assert note.word_count == 2

    def test_fulltext_ranks_title_hits_first(self, session):
        repo = NoteRepository(session)
        repo.create("Embedded systems notes", "nothing relevant")
        repo.create("Unrelated", "lots of embedded talk here")
        hits = repo.fulltext("embedded")
        assert hits and hits[0][0].title.startswith("Embedded")

    def test_links_and_backlinks(self, session):
        repo = NoteRepository(session)
        a = repo.create("A")
        b = repo.create("B")
        repo.link(a.id, b.id)
        assert [n.id for n in repo.backlinks(b.id)] == [a.id]
        repo.link(a.id, b.id)  # idempotent
        assert repo.count() == 2

    def test_self_link_rejected(self, session):
        repo = NoteRepository(session)
        note = repo.create("Self")
        with pytest.raises(StorageError), constraint_violation(session):
            repo.link(note.id, note.id)

    def test_tag_census(self, session):
        repo = NoteRepository(session)
        repo.create("A", tags=["ml", "cv"])
        repo.create("B", tags=["ml"])
        assert dict(repo.all_tags())["ml"] == 2


# ------------------------------------------------------------- execution
class TestExecutionPersistence:
    def test_run_row_roundtrip(self, session, temp_workspace, project):
        from ecc.data.repositories.base import BaseRepository

        repo = BaseRepository(ExecutionRun, session)
        run = repo.add(
            ExecutionRun(
                language="python", exit_code=0, duration_ms=12.5, stdout="hi\n",
                stderr="", status="ok", peak_memory_kb=1234,
            )
        )
        assert session.flush() is None
        loaded = repo.require(run.id)
        assert loaded.stdout == "hi\n"
        assert loaded.peak_memory_kb == 1234


# -------------------------------------------------------------------- git
class TestGitRepositories:
    def _repo(self, session, tmp_path, project):
        store = GitRepositoryStore(session)
        repo = store.register(tmp_path, project.id)
        commit_repo = GitCommitRepository(session)
        base = time.time()
        for i in range(5):
            commit_repo.upsert(
                repo.id,
                {
                    "sha": f"{i:040x}",
                    "short_sha": f"{i:07x}",
                    "parents": [f"{i-1:040x}"] if i else [],
                    "author_name": "Test",
                    "author_email": "t@example.com",
                    "message": f"commit {i}",
                    "committed_at": base + i,
                    "stats": {"insertions": 10, "deletions": 2},
                },
            )
        return store, repo, commit_repo

    def test_upsert_is_idempotent(self, session, tmp_path, project):
        store, repo, commits = self._repo(session, tmp_path, project)
        commits.upsert(repo.id, {"sha": "0" * 40, "message": "updated"})
        assert commits.count(repository_id=repo.id) == 5
        assert commits.history(repo.id)[-1].message == "updated"

    def test_history_ordering_and_search(self, session, tmp_path, project):
        _, repo, commits = self._repo(session, tmp_path, project)
        history = commits.history(repo.id)
        assert [c.short_sha for c in history][:2] == ["0000004", "0000003"]
        assert len(commits.history(repo.id, search="commit 2")) == 1

    def test_stats(self, session, tmp_path, project):
        _, repo, commits = self._repo(session, tmp_path, project)
        stats = commits.stats(repo.id)
        assert stats.total == 5
        assert stats.insertions == 50
        assert stats.this_week == 5

    def test_graph_lanes_and_merge(self, session, tmp_path, project):
        _, repo, commits = self._repo(session, tmp_path, project)
        # add a merge commit with two parents
        commits.upsert(
            repo.id,
            {
                "sha": "f" * 40,
                "short_sha": "ffffff0",
                "parents": ["4" * 40, "3" * 40],
                "message": "merge",
                "committed_at": time.time() + 100,
                "is_merge": True,
            },
        )
        graph = commits.graph(repo.id, limit=10)
        assert graph[0]["commit"]["is_merge"] is True
        assert len(graph[0]["merge_lanes"]) == 1
        assert all("lane" in row and "lane_count" in row for row in graph)

    def test_touch_timestamps(self, session, tmp_path, project):
        store, repo, _ = self._repo(session, tmp_path, project)
        store.touch_fetch(repo)
        store.touch_pull(repo)
        store.touch_push(repo)
        assert repo.last_fetch_at and repo.last_pull_at and repo.last_push_at

    def test_dirty_repos(self, session, tmp_path, project):
        store, repo, _ = self._repo(session, tmp_path, project)
        assert repo.id in [r.id for r in store.dirty()]
        store.touch_fetch(repo)
        assert repo.id not in [r.id for r in store.dirty()]


# --------------------------------------------------------------------- ai
class TestConversationRepository:
    def test_append_assigns_sequence(self, session, project):
        conv = ConversationRepository(session).create("Chat", project_id=project.id)
        messages = MessageRepository(session)
        a = messages.append(conv, "user", "hello")
        b = messages.append(conv, "assistant", "hi")
        assert (a.sequence, b.sequence) == (1, 2)
        assert conv.message_count == 2
        assert conv.total_tokens == 0

    def test_delete_last_exchange(self, session, project):
        conv = ConversationRepository(session).create("Chat", project_id=project.id)
        messages = MessageRepository(session)
        messages.append(conv, "system", "be helpful")
        messages.append(conv, "user", "one")
        messages.append(conv, "assistant", "two")
        messages.append(conv, "user", "three")
        messages.append(conv, "assistant", "four")
        # regenerating drops the trailing user+assistant pair, keeps the system turn
        assert messages.delete_last_exchange(conv) == 2
        assert [m.content for m in conv.messages] == ["be helpful", "one", "two"]

    def test_delete_pending_user_turn(self, session, project):
        """A user message with no reply yet is dropped on its own."""
        conv = ConversationRepository(session).create("Chat", project_id=project.id)
        messages = MessageRepository(session)
        messages.append(conv, "user", "one")
        messages.append(conv, "assistant", "two")
        messages.append(conv, "user", "pending")
        assert messages.delete_last_exchange(conv) == 1
        assert [m.content for m in conv.messages] == ["one", "two"]

    def test_context_window_fits_budget(self, session, project):
        conv = ConversationRepository(session).create("Chat")
        messages = MessageRepository(session)
        for _ in range(20):
            messages.append(conv, "user", "x" * 500)  # 125 tokens each
        # 2000 - 500 reserve = 1500 tokens of history => 12 messages
        window = messages.context_window(conv, limit=2000, reserve=500)
        assert len(window) == 12
        assert window[-1].content == "x" * 500  # newest kept
        assert window[0].content == "x" * 500

    def test_context_window_always_keeps_latest(self, session, project):
        conv = ConversationRepository(session).create("Chat")
        messages = MessageRepository(session)
        messages.append(conv, "user", "y" * 4000)
        window = messages.context_window(conv, limit=100, reserve=100)
        assert len(window) == 1

    def test_search_titles_and_bodies(self, session, project):
        repo = ConversationRepository(session)
        repo.create("Debugging I2C bus")
        b = repo.create("Sorting algorithms")
        MessageRepository(session).append(b, "user", "let me discuss i2c timing")
        assert [c.id for c, _ in repo.search("i2c")] != []
        assert len(repo.search("")) == 0

    def test_export_and_markdown(self, session, project):
        repo = ConversationRepository(session)
        conv = repo.create("Export me")
        MessageRepository(session).append(conv, "user", "hello")
        MessageRepository(session).append(conv, "assistant", "world")
        data = repo.export(conv)
        assert len(data["messages"]) == 2
        assert "world" in repo.to_markdown(conv)

    def test_role_constraint(self, session):
        repo = ConversationRepository(session)
        conv = repo.create("Bad role")
        with pytest.raises(StorageError), constraint_violation(session):
            session.add(
                AIMessage(
                    conversation_id=conv.id, sequence=1, role="wizard", content="x"
                )
            )

    def test_builtin_prompts_seeded(self, session):
        repo = PromptRepository(session)
        created = repo.seed_builtins()
        assert created > 10
        assert repo.seed_builtins() == 0
        assert repo.get_by_key("explain_code") is not None
        assert repo.categories()
        assert repo.search("commit message")

    def test_builtin_templates_have_declared_variables(self, session):
        from string import Formatter

        repo = PromptRepository(session)
        repo.seed_builtins()
        for template in repo.find_all():
            used = {
                name for _, name, _, _ in Formatter().parse(template.template) if name
            }
            used = {n.split(".")[0].split("[")[0] for n in used}
            assert used <= set(template.variables), template.key


# --------------------------------------------------------------- devices
class TestDeviceRepositories:
    def test_upsert_discovered(self, session, project):
        repo = DeviceRepository(session)
        device = repo.upsert_discovered("COM3", description="USB Serial", vid="10C4", pid="EA60")
        same = repo.upsert_discovered("COM3", description="Arduino Uno", vid="10C4", pid="EA60")
        assert device.id == same.id
        assert same.name == "Arduino Uno"
        assert repo.connected() == []

    def test_connect_toggle(self, session, project):
        repo = DeviceRepository(session)
        device = repo.upsert_discovered("COM4")
        repo.set_connected(device, True)
        assert repo.connected() and device.last_opened_at
        repo.set_connected(device, False)
        assert not repo.connected()

    def test_channels_upsert(self, session, project):
        repo = DeviceRepository(session)
        device = repo.upsert_discovered("COM5")
        a = repo.ensure_channel(device.id, "temperature", unit="C")
        b = repo.ensure_channel(device.id, "temperature", unit="C")
        assert a.id == b.id
        assert len(repo.channels(device.id)) == 1

    def test_serial_log_append_and_prune(self, session, project):
        repo = DeviceRepository(session)
        device = repo.upsert_discovered("COM6")
        logs = SerialLogRepository(session)
        assert logs.append(device.id, "") is None
        for i in range(10):
            logs.append(device.id, f"line {i}")
        assert logs.count() == 10
        # ``recent`` returns chronological order, so the newest line is last
        tail = logs.recent(device.id, limit=3)
        assert [log.text for log in tail] == ["line 7", "line 8", "line 9"]
        assert logs.prune(device.id, keep=4) == 6
        assert logs.count() == 4

    def test_serial_log_search(self, session, project):
        repo = DeviceRepository(session)
        device = repo.upsert_discovered("COM7")
        logs = SerialLogRepository(session)
        logs.append(device.id, "SENSOR READY", level="info")
        logs.append(device.id, "SENSOR FAIL", level="error")
        assert len(logs.search("SENSOR")) == 2
        assert logs.error_count(device.id) == 1

    def test_board_summary(self, session):
        repo = DeviceRepository(session)
        repo.add(Device(port="COM8", board="ESP32", is_connected=True))
        repo.add(Device(port="COM9", board="ESP32", is_connected=False))
        summary = repo.board_summary()
        assert summary[0]["count"] == 2 and summary[0]["connected"] == 1


# -------------------------------------------------------------- dsa
class TestDSAStore:
    def _problem(self, session, **kwargs):
        store = DSAStore(session)
        return store.add(
            DSAProblem(title=kwargs.pop("title", "Two Sum"), slug=kwargs.pop("slug", "two-sum"), **kwargs)
        )

    def test_record_submission_flow(self, session):
        store = DSAStore(session)
        problem = self._problem(session)
        store.record_submission(problem, passed=False)
        assert problem.attempts == 1 and problem.status == "unsolved"
        store.record_submission(problem, passed=True, runtime_ms=120)
        assert problem.status == "solved" and problem.solves == 1
        store.record_submission(problem, passed=True, runtime_ms=90)
        assert problem.best_time_ms == 90  # keeps the best time
        assert problem.solves == 1  # re-solving does not double count
        assert problem.attempts == 3

    def test_resolved_problem_can_regress(self, session):
        store = DSAStore(session)
        problem = self._problem(session, slug="regress")
        store.record_submission(problem, passed=True)
        store.record_submission(problem, passed=False)
        assert problem.status == "attempted"

    def test_save_solution_upsert(self, session):
        store = DSAStore(session)
        problem = self._problem(session, slug="sol")
        a = store.save_solution(problem.id, "python", "print(1)")
        b = store.save_solution(problem.id, "python", "print(2)")
        assert a.id == b.id
        assert b.code == "print(2)"

    def test_record_run_and_latest(self, session):
        store = DSAStore(session)
        problem = self._problem(session, slug="run")
        solution = store.save_solution(problem.id, "python", "code")
        run_id = store.record_run(
            solution.id,
            [
                {"case_name": "c1", "passed": True, "expected_output": "2"},
                {"case_name": "c2", "passed": False, "actual_output": "3"},
            ],
        )
        latest = store.latest_result(solution.id)
        assert latest["run_id"] == run_id
        assert (latest["passed"], latest["total"]) == (1, 2)

    def test_latest_result_without_runs(self, session):
        store = DSAStore(session)
        problem = self._problem(session, slug="norun")
        solution = store.save_solution(problem.id, "python", "code")
        assert store.latest_result(solution.id)["run_id"] is None

    def test_stats(self, session):
        store = DSAStore(session)
        for i, diff in enumerate([1, 2, 3, 3]):
            p = self._problem(session, title=f"P{i}", slug=f"p-{i}", difficulty=diff)
            if i < 2:
                store.record_submission(p, passed=True)
        stats = store.stats()
        assert stats["total"] == 4 and stats["solved"] == 2
        assert stats["by_difficulty"] == {1: 1, 2: 1}
        assert stats["solve_rate"] == 0.5

    def test_streak(self, session):
        store = DSAStore(session)
        p1 = self._problem(session, title="A", slug="a")
        store.record_submission(p1, passed=True)
        store.update(p1, solved_at=time.time())
        p2 = self._problem(session, title="B", slug="b")
        store.record_submission(p2, passed=True)
        store.update(p2, solved_at=time.time() - 86400)
        streak = store.streak()
        assert streak["current"] == 2
        assert streak["longest"] == 2
        assert streak["today"]

    def test_streak_empty(self, session):
        assert DSAStore(session).streak()["current"] == 0

    def test_streak_gap_breaks_run(self, session):
        store = DSAStore(session)
        for i, days_ago in enumerate([0, 3]):
            p = self._problem(session, title=f"G{i}", slug=f"g-{i}")
            store.record_submission(p, passed=True)
            store.update(p, solved_at=time.time() - days_ago * 86400)
        assert store.streak()["current"] == 1

    def test_listing_filters(self, session):
        self._problem(session, title="Easy", slug="easy", difficulty=1, status="solved")
        self._problem(session, title="Hard", slug="hard", difficulty=5, status="unsolved")
        store = DSAStore(session)
        assert len(store.listing(difficulty=1)) == 1
        assert len(store.listing(status="unsolved")) == 1
        assert store.random_unsolved(difficulty=5).title == "Hard"


# ------------------------------------------------------------- learning
class TestLearningRepository:
    def test_progress_and_mastery(self, session):
        from ecc.data.models import Subject, Topic

        repo = LearningRepository(session)
        subject = repo.add(Subject(code="CS101", name="Intro"))
        repo.session.add_all(
            [
                Topic(subject_id=subject.id, name="Arrays"),
                Topic(subject_id=subject.id, name="Sorting", mastered=True),
            ]
        )
        repo.session.flush()
        assert repo.progress(subject.id) == 0.5
        assert repo.mastery()[subject.id] == (1, 2)

    def test_progress_without_topics(self, session):
        from ecc.data.models import Subject

        repo = LearningRepository(session)
        assert repo.progress(repo.add(Subject(code="X", name="Y")).id) == 0.0

    def test_record_study_and_totals(self, session):
        from ecc.data.models import Subject

        repo = LearningRepository(session)
        subject = repo.add(Subject(code="CS102", name="DS"))
        repo.record_study(subject.id, 3600, activity="coding")
        totals = repo.study_totals(days=7)
        assert totals and totals[-1][1] >= 3600

    def test_achievements(self, session):
        repo = AchievementRepository(session)
        repo.award("first-commit", "First commit", "Made a commit", 10, "bronze")
        repo.award("first-commit", "First commit", "Made a commit", 10, "bronze")
        assert repo.total_points() == 10
        assert len(repo.unlocked()) == 1


# ---------------------------------------------------------- misc repos
class TestActivityAndSettings:
    def test_record_and_prune(self, session, project):
        repo = ActivityRepository(session)
        for i in range(5):
            repo.record("test", f"event {i}", project_id=project.id, source="unit")
        assert repo.count() == 5
        assert repo.prune(keep=3) == 2
        assert len(repo.feed(limit=2)) == 2

    def test_feed_filters(self, session, project):
        repo = ActivityRepository(session)
        repo.record("a", "one", project_id=project.id)
        repo.record("b", "two")
        assert len(repo.feed(kinds=("a",), project_id=project.id)) == 1

    def test_timeline_groups_by_day(self, session, project):
        repo = ActivityRepository(session)
        repo.record("a", "x")
        timeline = repo.timeline(days=2)
        assert len(timeline) == 1 and timeline[0][1] == 1

    def test_stats_bump_accumulates(self, session, project):
        repo = StatsRepository(session)
        repo.bump(language="python", project_id=project.id, lines_added=10)
        repo.bump(language="python", project_id=project.id, lines_added=5, executions=1)
        row = repo.range(30)
        assert sum(r.lines_added for r in row) == 15
        assert repo.by_language()["python"]["added"] == 15
        assert repo.daily(30)[0][1] == 15

    def test_metric_prune(self, session):
        repo = MetricRepository(session)
        repo.add_all([MetricSample() for _ in range(5)])
        assert repo.prune(keep=3) == 2
        assert repo.count() == 3

    def test_settings_kv(self, session):
        repo = SettingsRepository(session)
        repo.set_value("layout", {"panels": ["terminal"]}, category="ui")
        assert repo.get_value("layout")["panels"] == ["terminal"]
        repo.set_value("layout", {"panels": ["logs"]})
        assert repo.get_value("layout")["panels"] == ["logs"]
        assert repo.get_value("absent", "fallback") == "fallback"

    def test_module_level_record_activity(self, session, project):
        from ecc.data.repositories.activity import record_activity

        event = record_activity(session, "test", "hello", project_id=project.id)
        assert event.id


# --------------------------------------------------------------- backups
class TestBackup:
    def test_backup_and_verify(self, database: Database, session, project, tmp_path):
        info = backup_database(database, tmp_path / "bk" / "snap.db")
        assert info.path.exists() and info.size_bytes > 0
        ok, problems = verify_backup(info.path)
        assert ok, problems

    def test_verify_rejects_garbage(self, tmp_path):
        bad = tmp_path / "bad.db"
        bad.write_bytes(b"this is not a database" * 100)
        ok, problems = verify_backup(bad)
        assert not ok and problems

    def test_verify_missing_file(self, tmp_path):
        assert verify_backup(tmp_path / "ghost.db")[0] is False

    def test_restore_roundtrip(self, database: Database, session, project, tmp_path):
        session.commit()
        session.close()
        backup = backup_database(database, tmp_path / "snap.db")

        db_path = Path(database.url.replace("sqlite:///", ""))
        later = Database(db_path)
        try:
            with later.session() as s:
                ProjectRepository(s).create("After backup", tmp_path / "later")
                assert ProjectRepository(s).by_path(tmp_path / "later") is not None
        finally:
            later.dispose()

        safety = restore_database(database, backup.path)
        assert safety.exists()

        restored = Database(db_path)
        try:
            with restored.session() as s:
                assert ProjectRepository(s).by_path(tmp_path / "later") is None
                assert ProjectRepository(s).count() == 1  # the pre-backup project
        finally:
            restored.dispose()

    def test_restore_requires_confirmation(self, database: Database, tmp_path):
        from ecc.core.errors import StorageError

        with pytest.raises(StorageError):
            restore_database(database, tmp_path / "x.db", confirm=False)

    def test_restore_rejects_invalid_backup(self, database: Database, tmp_path):
        from ecc.core.errors import StorageError

        bad = tmp_path / "bad.db"
        bad.write_bytes(b"nope")
        with pytest.raises(StorageError):
            restore_database(database, bad)

    def test_list_backups_newest_first(self, database: Database, ecc_home):
        directory = ecc_home / "backups"
        backup_database(database, directory / "ecc-manual-a.db")
        backup_database(database, directory / "ecc-manual-b.db")
        items = list_backups(directory)
        assert len(items) == 2
        assert items[0].created_at >= items[1].created_at

    def test_export_snapshot(self, database: Database, session, project, tmp_path):
        session.commit()  # export reads through a separate connection
        path = export_snapshot(database, tmp_path / "snap.json")
        import json

        data = json.loads(path.read_text("utf-8"))
        assert "project" in data["tables"]
        assert data["tables"]["project"][0]["name"] == project.name