"""SQLAlchemy ORM models.

Normalisation rules applied throughout:

* Natural keys are modelled explicitly (``external_id``, ``slug``) instead of
  being smuggled into JSON blobs.
* Repeating groups (commits, log lines, detections, test cases) are their own
  tables rather than JSON arrays, so they can be queried and indexed.
* JSON is only used where the shape is genuinely free-form and never queried
  (``metadata``, ``payload``, ``settings``).
* Every foreign key has ``ondelete`` behaviour and most have an index, because
  almost every query filters or joins on them.
* Timestamps are stored as UTC epoch seconds (``Float``) - SQLite has no
  timezone-aware datetime type and epoch seconds sort correctly forever.

Naming: singular table names via ``__tablename__`` explicitly set, plural is
avoided so repository code reads naturally.
"""

from __future__ import annotations

import time
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base with helpers shared by every table."""

    type_annotation_map = {dict[str, Any]: JSON, list[str]: JSON}

    def to_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}

    def update(self, **values: Any) -> Base:
        for key, value in values.items():
            setattr(self, key, value)
        return self


def _now() -> float:
    return time.time()


class TimestampMixin:
    created_at: Mapped[float] = mapped_column(Float, default=_now, nullable=False, index=True)
    updated_at: Mapped[float] = mapped_column(Float, default=_now, onupdate=_now, nullable=False)


# ===========================================================================
# Projects, files and workspaces
# ===========================================================================


class Project(Base, TimestampMixin):
    __tablename__ = "project"
    __table_args__ = (
        CheckConstraint("length(trim(name)) > 0", name="ck_project_name_nonempty"),
        Index("ix_project_language_kind", "language", "kind"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(180), nullable=False, unique=True)
    root_path: Mapped[str] = mapped_column(String(1024), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(40), default="python", index=True)
    kind: Mapped[str] = mapped_column(String(32), default="project", index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    files: Mapped[list[FileRecord]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    tasks: Mapped[list[Task]] = relationship(back_populates="project", cascade="all, delete-orphan")
    repos: Mapped[list[GitRepository]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    devices: Mapped[list[Device]] = relationship(back_populates="project", cascade="all, delete-orphan")
    conversations: Mapped[list[Conversation]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )

    __repr_args__ = ("id", "name", "root_path")

    def __repr__(self) -> str:
        return f"<Project {self.id}:{self.name}>"


class FileRecord(Base, TimestampMixin):
    """Metadata for a file that ECC has seen.  Content lives on disk."""

    __tablename__ = "file_record"
    __table_args__ = (
        Index("ix_file_project_path", "project_id", "path", unique=True),
        Index("ix_file_recent", "last_opened_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    rel_path: Mapped[str] = mapped_column(String(512), default="")
    name: Mapped[str] = mapped_column(String(255), index=True)
    extension: Mapped[str] = mapped_column(String(32), default="", index=True)
    language: Mapped[str] = mapped_column(String(40), default="text", index=True)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    line_count: Mapped[int] = mapped_column(Integer, default=0)
    checksum: Mapped[str] = mapped_column(String(64), default="", index=True)
    is_generated: Mapped[bool] = mapped_column(Boolean, default=False)
    is_open: Mapped[bool] = mapped_column(Boolean, default=False)
    last_opened_at: Mapped[float | None] = mapped_column(Float)
    last_modified: Mapped[float] = mapped_column(Float, default=0.0)

    project: Mapped[Project | None] = relationship(back_populates="files")
    symbols: Mapped[list[CodeSymbol]] = relationship(
        back_populates="file", cascade="all, delete-orphan"
    )
    executions: Mapped[list[ExecutionRun]] = relationship(
        back_populates="file", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<FileRecord {self.id}:{self.rel_path or self.name}>"


class CodeSymbol(Base, TimestampMixin):
    """Cached symbol table powering "go to symbol" and code outlines."""

    __tablename__ = "code_symbol"
    __table_args__ = (
        Index("ix_symbol_name_kind", "name", "kind"),
        Index("ix_symbol_file_line", "file_id", "line"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("file_record.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    qualified_name: Mapped[str] = mapped_column(String(512), default="")
    kind: Mapped[str] = mapped_column(String(32), default="function", index=True)
    language: Mapped[str] = mapped_column(String(40), default="")
    line: Mapped[int] = mapped_column(Integer, default=1)
    end_line: Mapped[int | None] = mapped_column(Integer)
    column: Mapped[int] = mapped_column(Integer, default=0)
    signature: Mapped[str] = mapped_column(String(512), default="")
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("code_symbol.id", ondelete="CASCADE")
    )
    docstring: Mapped[str] = mapped_column(Text, default="")

    file: Mapped[FileRecord] = relationship(back_populates="symbols")


# ===========================================================================
# Code execution
# ===========================================================================


class ExecutionRun(Base, TimestampMixin):
    __tablename__ = "execution_run"
    __table_args__ = (Index("ix_run_language_created", "language", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    file_id: Mapped[int | None] = mapped_column(
        ForeignKey("file_record.id", ondelete="SET NULL"), index=True
    )
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    language: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    command: Mapped[str] = mapped_column(Text, default="")
    exit_code: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    peak_memory_kb: Mapped[int | None] = mapped_column(Integer)
    timed_out: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(24), default="ok", index=True)
    stdout: Mapped[str] = mapped_column(Text, default="")
    stderr: Mapped[str] = mapped_column(Text, default="")
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    file: Mapped[FileRecord | None] = relationship(back_populates="executions")
    test_results: Mapped[list[TestResult]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class TestResult(Base, TimestampMixin):
    __tablename__ = "test_result"
    __table_args__ = (Index("ix_test_run_status", "run_id", "status"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int | None] = mapped_column(
        ForeignKey("execution_run.id", ondelete="CASCADE"), index=True
    )
    case_name: Mapped[str] = mapped_column(String(255), default="", index=True)
    status: Mapped[str] = mapped_column(String(16), default="passed", index=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    traceback: Mapped[str] = mapped_column(Text, default="")

    run: Mapped[ExecutionRun | None] = relationship(back_populates="test_results")


# ===========================================================================
# Terminal
# ===========================================================================


class TerminalSession(Base, TimestampMixin):
    __tablename__ = "terminal_session"
    __table_args__ = (Index("ix_terminal_project_opened", "project_id", "last_used_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(120), default="Terminal")
    shell: Mapped[str] = mapped_column(String(255), default="")
    cwd: Mapped[str] = mapped_column(String(1024), default="")
    env_overrides: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)
    last_used_at: Mapped[float] = mapped_column(Float, default=_now, index=True)

    commands: Mapped[list[CommandHistory]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )


class CommandHistory(Base, TimestampMixin):
    __tablename__ = "command_history"
    __table_args__ = (Index("ix_cmd_session_time", "session_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("terminal_session.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="SET NULL"), index=True
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    cwd: Mapped[str] = mapped_column(String(1024), default="")
    shell: Mapped[str] = mapped_column(String(255), default="")
    exit_code: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    output_bytes: Mapped[int] = mapped_column(Integer, default=0)
    favorite: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    explained: Mapped[bool] = mapped_column(Boolean, default=False)

    session: Mapped[TerminalSession | None] = relationship(back_populates="commands")


# ===========================================================================
# Git
# ===========================================================================


class GitRepository(Base, TimestampMixin):
    __tablename__ = "git_repository"
    __table_args__ = (
        UniqueConstraint("path", name="uq_repo_path"),
        CheckConstraint("length(trim(path)) > 0", name="ck_repo_path_nonempty"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    default_branch: Mapped[str] = mapped_column(String(255), default="main")
    remote_url: Mapped[str] = mapped_column(String(1024), default="")
    upstream: Mapped[str] = mapped_column(String(255), default="")
    last_fetch_at: Mapped[float | None] = mapped_column(Float)
    last_pull_at: Mapped[float | None] = mapped_column(Float)
    last_push_at: Mapped[float | None] = mapped_column(Float)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    project: Mapped[Project | None] = relationship(back_populates="repos")
    commits: Mapped[list[GitCommit]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )
    branches: Mapped[list[GitBranch]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )


class GitCommit(Base, TimestampMixin):
    __tablename__ = "git_commit"
    __table_args__ = (
        UniqueConstraint("repository_id", "sha", name="uq_commit_repo_sha"),
        Index("ix_commit_committed", "repository_id", "committed_at"),
        Index("ix_commit_author", "author_email"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        ForeignKey("git_repository.id", ondelete="CASCADE"), index=True
    )
    sha: Mapped[str] = mapped_column(String(64), nullable=False)
    short_sha: Mapped[str] = mapped_column(String(12), default="")
    parents: Mapped[list[str]] = mapped_column(JSON, default=list)
    author_name: Mapped[str] = mapped_column(String(255), default="")
    author_email: Mapped[str] = mapped_column(String(255), default="")
    message: Mapped[str] = mapped_column(Text, default="")
    body: Mapped[str] = mapped_column(Text, default="")
    committed_at: Mapped[float] = mapped_column(Float, default=_now)
    is_merge: Mapped[bool] = mapped_column(Boolean, default=False)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    ai_generated: Mapped[bool] = mapped_column(Boolean, default=False)

    repository: Mapped[GitRepository] = relationship(back_populates="commits")
    changed_files: Mapped[list[GitFileChange]] = relationship(
        back_populates="commit", cascade="all, delete-orphan"
    )


class GitBranch(Base, TimestampMixin):
    __tablename__ = "git_branch"
    __table_args__ = (UniqueConstraint("repository_id", "name", name="uq_branch_repo_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        ForeignKey("git_repository.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    head_sha: Mapped[str] = mapped_column(String(64), default="")
    upstream: Mapped[str] = mapped_column(String(255), default="")
    is_current: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    is_remote: Mapped[bool] = mapped_column(Boolean, default=False)
    ahead: Mapped[int] = mapped_column(Integer, default=0)
    behind: Mapped[int] = mapped_column(Integer, default=0)

    repository: Mapped[GitRepository] = relationship(back_populates="branches")


class GitFileChange(Base, TimestampMixin):
    __tablename__ = "git_file_change"
    __table_args__ = (Index("ix_change_commit_path", "commit_id", "path"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    commit_id: Mapped[int | None] = mapped_column(
        ForeignKey("git_commit.id", ondelete="CASCADE"), index=True
    )
    repository_id: Mapped[int | None] = mapped_column(
        ForeignKey("git_repository.id", ondelete="CASCADE"), index=True
    )
    path: Mapped[str] = mapped_column(String(1024), nullable=False)
    old_path: Mapped[str | None] = mapped_column(String(1024))
    change_type: Mapped[str] = mapped_column(String(16), default="modified", index=True)
    insertions: Mapped[int] = mapped_column(Integer, default=0)
    deletions: Mapped[int] = mapped_column(Integer, default=0)
    binary: Mapped[bool] = mapped_column(Boolean, default=False)
    old_mode: Mapped[str] = mapped_column(String(16), default="")
    new_mode: Mapped[str] = mapped_column(String(16), default="")

    commit: Mapped[GitCommit | None] = relationship(back_populates="changed_files")


class GitStash(Base, TimestampMixin):
    __tablename__ = "git_stash"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    repository_id: Mapped[int] = mapped_column(
        ForeignKey("git_repository.id", ondelete="CASCADE"), index=True
    )
    selector: Mapped[str] = mapped_column(String(32), default="stash@{0}")
    message: Mapped[str] = mapped_column(Text, default="")
    sha: Mapped[str] = mapped_column(String(64), default="")
    branch: Mapped[str] = mapped_column(String(255), default="")


# ===========================================================================
# Tasks / notes / learning
# ===========================================================================


class Task(Base, TimestampMixin):
    __tablename__ = "task"
    __table_args__ = (
        CheckConstraint(
            "status IN ('todo','doing','blocked','done','cancelled')", name="ck_task_status"
        ),
        Index("ix_task_status_due", "status", "due_at"),
        Index("ix_task_project_status", "project_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    parent_id: Mapped[int | None] = mapped_column(ForeignKey("task.id", ondelete="SET NULL"))
    title: Mapped[str] = mapped_column(String(400), nullable=False, index=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="todo", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=3, index=True)  # 1=high 5=low
    estimate_hours: Mapped[float] = mapped_column(Float, default=0.0)
    spent_hours: Mapped[float] = mapped_column(Float, default=0.0)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    due_at: Mapped[float | None] = mapped_column(Float, index=True)
    started_at: Mapped[float | None] = mapped_column(Float)
    completed_at: Mapped[float | None] = mapped_column(Float)
    position: Mapped[int] = mapped_column(Integer, default=0)

    project: Mapped[Project | None] = relationship(back_populates="tasks")
    parent: Mapped[Task | None] = relationship(back_populates="subtasks", remote_side=[id])
    subtasks: Mapped[list[Task]] = relationship(back_populates="parent", cascade="all, delete-orphan")


class Note(Base, TimestampMixin):
    __tablename__ = "note"
    __table_args__ = (Index("ix_note_updated", "updated_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="SET NULL"), index=True
    )
    title: Mapped[str] = mapped_column(String(400), default="Untitled", index=True)
    body: Mapped[str] = mapped_column(Text, default="")
    body_format: Mapped[str] = mapped_column(String(16), default="markdown")
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    pinned: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    word_count: Mapped[int] = mapped_column(Integer, default=0)


class NoteLink(Base, TimestampMixin):
    """Backlink / related-note graph (many-to-many, self-referential)."""

    __tablename__ = "note_link"
    __table_args__ = (
        UniqueConstraint("source_id", "target_id", name="uq_note_link"),
        CheckConstraint("source_id <> target_id", name="ck_note_link_not_self"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("note.id", ondelete="CASCADE"), index=True)
    target_id: Mapped[int] = mapped_column(ForeignKey("note.id", ondelete="CASCADE"), index=True)
    relation: Mapped[str] = mapped_column(String(32), default="related")


class Subject(Base, TimestampMixin):
    __tablename__ = "subject"
    __table_args__ = (CheckConstraint("credit_hours > 0", name="ck_subject_credits"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    semester: Mapped[str] = mapped_column(String(40), default="", index=True)
    instructor: Mapped[str] = mapped_column(String(255), default="")
    credit_hours: Mapped[int] = mapped_column(Integer, default=3)
    color: Mapped[str] = mapped_column(String(16), default="#4c8dff")
    archived: Mapped[bool] = mapped_column(Boolean, default=False)

    topics: Mapped[list[Topic]] = relationship(back_populates="subject", cascade="all, delete-orphan")
    sessions: Mapped[list[StudySession]] = relationship(
        back_populates="subject", cascade="all, delete-orphan"
    )


class Topic(Base, TimestampMixin):
    __tablename__ = "topic"
    __table_args__ = (UniqueConstraint("subject_id", "name", name="uq_topic_subject_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    subject_id: Mapped[int] = mapped_column(ForeignKey("subject.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    difficulty: Mapped[int] = mapped_column(Integer, default=1)
    mastered: Mapped[bool] = mapped_column(Boolean, default=False)

    subject: Mapped[Subject] = relationship(back_populates="topics")


class StudySession(Base, TimestampMixin):
    __tablename__ = "study_session"
    __table_args__ = (Index("ix_study_date", "subject_id", "started_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey("subject.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="SET NULL")
    )
    started_at: Mapped[float] = mapped_column(Float, default=_now, index=True)
    ended_at: Mapped[float | None] = mapped_column(Float)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    activity: Mapped[str] = mapped_column(String(64), default="reading", index=True)
    notes: Mapped[str] = mapped_column(Text, default="")

    subject: Mapped[Subject | None] = relationship(back_populates="sessions")
    project: Mapped[Project | None] = relationship()


class LearningGoal(Base, TimestampMixin):
    __tablename__ = "learning_goal"
    __table_args__ = (CheckConstraint("target_progress >= 0 AND target_progress <= 1", name="ck_goal_range"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    subject_id: Mapped[int | None] = mapped_column(
        ForeignKey("subject.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(400), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    target_date: Mapped[float | None] = mapped_column(Float)
    target_progress: Mapped[float] = mapped_column(Float, default=1.0)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="active", index=True)


class Achievement(Base, TimestampMixin):
    __tablename__ = "achievement"
    __table_args__ = (UniqueConstraint("code", name="uq_achievement_code"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    tier: Mapped[str] = mapped_column(String(16), default="bronze", index=True)
    points: Mapped[int] = mapped_column(Integer, default=10)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    unlocked_at: Mapped[float | None] = mapped_column(Float, index=True)


# ===========================================================================
# DSA
# ===========================================================================


class DSATopic(Base, TimestampMixin):
    __tablename__ = "dsa_topic"
    __table_args__ = (UniqueConstraint("slug", name="uq_dsa_topic_slug"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(80), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    category: Mapped[str] = mapped_column(String(80), default="", index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    icon: Mapped[str] = mapped_column(String(16), default="")
    difficulty_weight: Mapped[int] = mapped_column(Integer, default=1)

    problems: Mapped[list[DSAProblem]] = relationship(
        back_populates="topic", cascade="all, delete-orphan"
    )


class DSAProblem(Base, TimestampMixin):
    __tablename__ = "dsa_problem"
    __table_args__ = (
        CheckConstraint("difficulty BETWEEN 1 AND 5", name="ck_problem_difficulty"),
        Index("ix_problem_difficulty", "difficulty", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    external_id: Mapped[str] = mapped_column(String(64), default="", index=True)
    topic_id: Mapped[int | None] = mapped_column(
        ForeignKey("dsa_topic.id", ondelete="SET NULL"), index=True
    )
    title: Mapped[str] = mapped_column(String(400), nullable=False, index=True)
    slug: Mapped[str] = mapped_column(String(440), nullable=False, unique=True)
    statement: Mapped[str] = mapped_column(Text, default="")
    difficulty: Mapped[int] = mapped_column(Integer, default=3, index=True)
    status: Mapped[str] = mapped_column(String(16), default="unsolved", index=True)
    platform: Mapped[str] = mapped_column(String(80), default="local", index=True)
    link: Mapped[str] = mapped_column(String(1024), default="")
    constraints: Mapped[str] = mapped_column(Text, default="")
    examples: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    hints: Mapped[list[str]] = mapped_column(JSON, default=list)
    tags: Mapped[list[str]] = mapped_column(JSON, default=list)
    time_limit_ms: Mapped[int] = mapped_column(Integer, default=2000)
    #: Content hash of the shipped bank entry this row was last seeded from.
    #: When the shipped entry changes, start-up refreshes the row and its
    #: bank-owned test cases (see ``problem_bank.seed``).  Empty for problems
    #: that never came from the bank, and for rows seeded before hashing.
    bank_hash: Mapped[str] = mapped_column(String(64), default="", server_default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    #: Number of *distinct* times this problem was solved - mirrors the
    #: "solves" counter of competitive platforms; repeats do not increment it.
    solves: Mapped[int] = mapped_column(Integer, default=0)
    best_time_ms: Mapped[int | None] = mapped_column(Integer)
    last_attempt_at: Mapped[float | None] = mapped_column(Float)
    solved_at: Mapped[float | None] = mapped_column(Float, index=True)

    topic: Mapped[DSATopic | None] = relationship(back_populates="problems")
    solutions: Mapped[list[DSASolution]] = relationship(
        back_populates="problem", cascade="all, delete-orphan"
    )


class DSASolution(Base, TimestampMixin):
    __tablename__ = "dsa_solution"
    __table_args__ = (Index("ix_solution_problem_lang", "problem_id", "language"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    problem_id: Mapped[int] = mapped_column(
        ForeignKey("dsa_problem.id", ondelete="CASCADE"), index=True
    )
    language: Mapped[str] = mapped_column(String(32), default="python", index=True)
    code: Mapped[str] = mapped_column(Text, default="")
    approach: Mapped[str] = mapped_column(Text, default="")
    complexity_time: Mapped[str] = mapped_column(String(64), default="")
    complexity_space: Mapped[str] = mapped_column(String(64), default="")
    is_reference: Mapped[bool] = mapped_column(Boolean, default=False)
    ai_generated: Mapped[bool] = mapped_column(Boolean, default=False)

    problem: Mapped[DSAProblem] = relationship(back_populates="solutions")
    test_results: Mapped[list[DSATestResult]] = relationship(
        back_populates="solution", cascade="all, delete-orphan"
    )


class DSATestCase(Base, TimestampMixin):
    __tablename__ = "dsa_test_case"
    __table_args__ = (Index("ix_dsa_case_problem", "problem_id", "is_sample"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    problem_id: Mapped[int] = mapped_column(
        ForeignKey("dsa_problem.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255), default="case")
    input_data: Mapped[str] = mapped_column(Text, default="")
    expected_output: Mapped[str] = mapped_column(Text, default="")
    is_sample: Mapped[bool] = mapped_column(Boolean, default=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    hidden: Mapped[bool] = mapped_column(Boolean, default=False)
    #: True for cases written by the shipped bank.  Only these are replaced
    #: when the bank changes; cases a user added are never touched.
    from_bank: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())


class DSATestResult(Base):
    """One test-case outcome for one judge run.

    ``run_id`` groups all rows produced by a single submission; it is not part
    of the primary key so SQLite's rowid autoincrement still works.
    """

    __tablename__ = "dsa_test_result"
    __table_args__ = (Index("ix_dsa_result_run", "run_id", "case_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(Integer, index=True)
    solution_id: Mapped[int | None] = mapped_column(
        ForeignKey("dsa_solution.id", ondelete="CASCADE"), index=True
    )
    case_name: Mapped[str] = mapped_column(String(255), default="")
    passed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    actual_output: Mapped[str] = mapped_column(Text, default="")
    expected_output: Mapped[str] = mapped_column(Text, default="")
    runtime_ms: Mapped[float] = mapped_column(Float, default=0.0)
    memory_kb: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str] = mapped_column(Text, default="")

    solution: Mapped[DSASolution | None] = relationship(back_populates="test_results")


class CodingStat(Base):
    """One aggregated coding-activity bucket (day x language)."""

    __tablename__ = "coding_stat"
    __table_args__ = (
        UniqueConstraint("day", "language", "project_id", name="uq_stat_day_lang_project"),
        Index("ix_stat_day", "day"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    day: Mapped[str] = mapped_column(String(10), nullable=False, index=True)  # YYYY-MM-DD
    language: Mapped[str] = mapped_column(String(40), default="", index=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    lines_added: Mapped[int] = mapped_column(Integer, default=0)
    lines_removed: Mapped[int] = mapped_column(Integer, default=0)
    commits: Mapped[int] = mapped_column(Integer, default=0)
    executions: Mapped[int] = mapped_column(Integer, default=0)
    focus_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    problems_solved: Mapped[int] = mapped_column(Integer, default=0)


# ===========================================================================
# AI assistant
# ===========================================================================


class Conversation(Base, TimestampMixin):
    __tablename__ = "conversation"
    __table_args__ = (Index("ix_conversation_updated", "updated_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(400), default="New conversation", index=True)
    provider: Mapped[str] = mapped_column(String(40), default="", index=True)
    model: Mapped[str] = mapped_column(String(120), default="")
    kind: Mapped[str] = mapped_column(String(32), default="chat", index=True)
    is_pinned: Mapped[bool] = mapped_column(Boolean, default=False)
    message_count: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    project: Mapped[Project | None] = relationship(back_populates="conversations")
    messages: Mapped[list[AIMessage]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="AIMessage.sequence",
    )


class AIMessage(Base):
    __tablename__ = "ai_message"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence", name="uq_msg_conv_seq"),
        CheckConstraint("role IN ('system','user','assistant','tool')", name="ck_msg_role"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversation.id", ondelete="CASCADE"), index=True
    )
    sequence: Mapped[int] = mapped_column(Integer, default=0)
    role: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, default="")
    reasoning: Mapped[str] = mapped_column(Text, default="")
    provider: Mapped[str] = mapped_column(String(40), default="")
    model: Mapped[str] = mapped_column(String(120), default="")
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    finish_reason: Mapped[str] = mapped_column(String(32), default="")
    is_cached: Mapped[bool] = mapped_column(Boolean, default=False)
    context_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=_now, index=True)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class AIPromptTemplate(Base, TimestampMixin):
    __tablename__ = "ai_prompt_template"
    __table_args__ = (UniqueConstraint("key", name="uq_prompt_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(80), nullable=False)
    title: Mapped[str] = mapped_column(String(200), default="")
    category: Mapped[str] = mapped_column(String(60), default="general", index=True)
    template: Mapped[str] = mapped_column(Text, default="")
    variables: Mapped[list[str]] = mapped_column(JSON, default=list)
    system_role: Mapped[str] = mapped_column(Text, default="")
    requires_context: Mapped[bool] = mapped_column(Boolean, default=False)
    builtin: Mapped[bool] = mapped_column(Boolean, default=False)


# ===========================================================================
# Embedded devices
# ===========================================================================


class Device(Base, TimestampMixin):
    __tablename__ = "device"
    __table_args__ = (UniqueConstraint("port", name="uq_device_port"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), default="", index=True)
    port: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    board: Mapped[str] = mapped_column(String(80), default="", index=True)
    vendor_id: Mapped[str] = mapped_column(String(16), default="")
    product_id: Mapped[str] = mapped_column(String(16), default="")
    serial_number: Mapped[str] = mapped_column(String(80), default="")
    baudrate: Mapped[int] = mapped_column(Integer, default=115200)
    firmware: Mapped[str] = mapped_column(String(64), default="")
    protocol: Mapped[str] = mapped_column(String(32), default="serial")
    is_connected: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    last_seen_at: Mapped[float | None] = mapped_column(Float)
    last_opened_at: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str] = mapped_column(Text, default="")
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    project: Mapped[Project | None] = relationship(back_populates="devices")
    logs: Mapped[list[SerialLog]] = relationship(back_populates="device", cascade="all, delete-orphan")
    channels: Mapped[list[DeviceChannel]] = relationship(
        back_populates="device", cascade="all, delete-orphan"
    )


class SerialLog(Base):
    __tablename__ = "serial_log"
    __table_args__ = (Index("ix_serial_device_time", "device_id", "timestamp"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    device_id: Mapped[int | None] = mapped_column(
        ForeignKey("device.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[int | None] = mapped_column(Integer, index=True)
    timestamp: Mapped[float] = mapped_column(Float, default=_now, index=True)
    direction: Mapped[str] = mapped_column(String(8), default="rx", index=True)  # rx | tx
    level: Mapped[str] = mapped_column(String(12), default="info", index=True)
    text: Mapped[str] = mapped_column(Text, default="")
    raw: Mapped[bytes | None] = mapped_column(LargeBinary)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    device: Mapped[Device | None] = relationship(back_populates="logs")


class DeviceChannel(Base, TimestampMixin):
    """A named numeric/analog channel plotted by the dashboard."""

    __tablename__ = "device_channel"
    __table_args__ = (UniqueConstraint("device_id", "name", name="uq_channel_device_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    device_id: Mapped[int] = mapped_column(ForeignKey("device.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    unit: Mapped[str] = mapped_column(String(24), default="")
    color: Mapped[str] = mapped_column(String(16), default="#4c8dff")
    min_value: Mapped[float | None] = mapped_column(Float)
    max_value: Mapped[float | None] = mapped_column(Float)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    last_value: Mapped[float | None] = mapped_column(Float)
    visible: Mapped[bool] = mapped_column(Boolean, default=True)

    device: Mapped[Device] = relationship(back_populates="channels")


class DeviceCommand(Base):
    __tablename__ = "device_command"
    __table_args__ = (Index("ix_devicecmd_device_time", "device_id", "timestamp"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    device_id: Mapped[int | None] = mapped_column(
        ForeignKey("device.id", ondelete="CASCADE"), index=True
    )
    timestamp: Mapped[float] = mapped_column(Float, default=_now)
    direction: Mapped[str] = mapped_column(String(8), default="tx")
    text: Mapped[str] = mapped_column(Text, default="")
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)


# ===========================================================================
# Computer vision / OCR
# ===========================================================================


class CVPipeline(Base, TimestampMixin):
    __tablename__ = "cv_pipeline"
    __table_args__ = (Index("ix_pipeline_project", "project_id", "is_active"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(255), default="camera:0")
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    roi: Mapped[list[int]] = mapped_column(JSON, default=list)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    run_count: Mapped[int] = mapped_column(Integer, default=0)
    last_run_at: Mapped[float | None] = mapped_column(Float)


class CVRun(Base, TimestampMixin):
    __tablename__ = "cv_run"
    __table_args__ = (Index("ix_cvrun_pipeline_time", "pipeline_id", "started_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_id: Mapped[int | None] = mapped_column(
        ForeignKey("cv_pipeline.id", ondelete="CASCADE"), index=True
    )
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="SET NULL"), index=True
    )
    started_at: Mapped[float] = mapped_column(Float, default=_now, index=True)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    fps: Mapped[float] = mapped_column(Float, default=0.0)
    frame_count: Mapped[int] = mapped_column(Integer, default=0)
    frame_path: Mapped[str] = mapped_column(String(1024), default="")
    thumb_path: Mapped[str] = mapped_column(String(1024), default="")
    status: Mapped[str] = mapped_column(String(16), default="ok", index=True)
    error: Mapped[str] = mapped_column(Text, default="")
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class CVDetection(Base):
    __tablename__ = "cv_detection"
    __table_args__ = (Index("ix_detection_run_label", "run_id", "label"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("cv_run.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(80), default="", index=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    x: Mapped[int] = mapped_column(Integer, default=0)
    y: Mapped[int] = mapped_column(Integer, default=0)
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    tracker_id: Mapped[int | None] = mapped_column(Integer, index=True)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class OCRResult(Base):
    __tablename__ = "ocr_result"
    __table_args__ = (Index("ix_ocr_run_lang", "run_id", "language"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("cv_run.id", ondelete="CASCADE"), index=True
    )
    language: Mapped[str] = mapped_column(String(16), default="eng")
    engine: Mapped[str] = mapped_column(String(32), default="tesseract", index=True)
    text: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    word_count: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0)
    boxes: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=_now, index=True)


# ===========================================================================
# System / app state
# ===========================================================================


class ActivityEvent(Base):
    __tablename__ = "activity_event"
    __table_args__ = (
        Index("ix_activity_kind_time", "kind", "created_at"),
        Index("ix_activity_project", "project_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(
        ForeignKey("project.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(64), default="", index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=_now, index=True)


class MetricSample(Base):
    __tablename__ = "metric_sample"
    __table_args__ = (Index("ix_metric_time", "sampled_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sampled_at: Mapped[float] = mapped_column(Float, default=_now, index=True)
    cpu_percent: Mapped[float] = mapped_column(Float, default=0.0)
    cpu_per_core: Mapped[list[float]] = mapped_column(JSON, default=list)
    ram_percent: Mapped[float] = mapped_column(Float, default=0.0)
    ram_used_mb: Mapped[float] = mapped_column(Float, default=0.0)
    swap_percent: Mapped[float] = mapped_column(Float, default=0.0)
    disk_percent: Mapped[float] = mapped_column(Float, default=0.0)
    disk_read_bps: Mapped[float] = mapped_column(Float, default=0.0)
    disk_write_bps: Mapped[float] = mapped_column(Float, default=0.0)
    net_sent_bps: Mapped[float] = mapped_column(Float, default=0.0)
    net_recv_bps: Mapped[float] = mapped_column(Float, default=0.0)
    temperature_c: Mapped[float | None] = mapped_column(Float)
    process_count: Mapped[int] = mapped_column(Integer, default=0)
    ecc_process_rss_mb: Mapped[float] = mapped_column(Float, default=0.0)


class AppSetting(Base, TimestampMixin):
    """Persisted key/value app state (window geometry, widget layout, flags)."""

    __tablename__ = "app_setting"
    __table_args__ = (UniqueConstraint("key", name="uq_setting_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    category: Mapped[str] = mapped_column(String(60), default="general", index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    is_secret: Mapped[bool] = mapped_column(Boolean, default=False)


class ToolPreference(Base, TimestampMixin):
    """Detected external tools (git, gcc, python, tesseract) and their paths."""

    __tablename__ = "tool_preference"
    __table_args__ = (UniqueConstraint("tool", name="uq_tool_name"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tool: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    path: Mapped[str] = mapped_column(String(512), default="")
    version: Mapped[str] = mapped_column(String(64), default="")
    available: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    preferred: Mapped[bool] = mapped_column(Boolean, default=True)
    last_checked_at: Mapped[float | None] = mapped_column(Float)
    notes: Mapped[str] = mapped_column(Text, default="")


#: Convenience export used by the schema viewer in the Database module.
ALL_MODELS = [
    Project,
    FileRecord,
    CodeSymbol,
    ExecutionRun,
    TestResult,
    TerminalSession,
    CommandHistory,
    GitRepository,
    GitCommit,
    GitBranch,
    GitFileChange,
    GitStash,
    Task,
    Note,
    NoteLink,
    Subject,
    Topic,
    StudySession,
    LearningGoal,
    Achievement,
    DSATopic,
    DSAProblem,
    DSASolution,
    DSATestCase,
    DSATestResult,
    CodingStat,
    Conversation,
    AIMessage,
    AIPromptTemplate,
    Device,
    SerialLog,
    DeviceChannel,
    DeviceCommand,
    CVPipeline,
    CVRun,
    CVDetection,
    OCRResult,
    ActivityEvent,
    MetricSample,
    AppSetting,
    ToolPreference,
]