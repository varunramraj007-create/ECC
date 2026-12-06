"""Tasks, notes, learning (subjects/study/achievements) and DSA persistence."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Integer, cast, func, or_, select

from ecc.data.models import (
    Achievement,
    DSAProblem,
    DSASolution,
    DSATestCase,
    DSATestResult,
    DSATopic,
    LearningGoal,
    Note,
    NoteLink,
    StudySession,
    Subject,
    Task,
    Topic,
)
from ecc.data.repositories.base import BaseRepository

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)


class TaskRepository(BaseRepository[Task]):
    model = Task
    default_order = ("priority", "due_at")
    search_fields = ("title", "notes")

    def board(self, project_id: int | None = None) -> dict[str, list[Task]]:
        """Grouped by status, ordered for a kanban board."""
        stmt = select(Task).where(Task.parent_id.is_(None))
        if project_id is not None:
            stmt = stmt.where(Task.project_id == project_id)
        tasks = list(self.session.execute(stmt.order_by(Task.position, Task.created_at)).scalars())
        grouped: dict[str, list[Task]] = {
            "todo": [],
            "doing": [],
            "blocked": [],
            "done": [],
            "cancelled": [],
        }
        for task in tasks:
            grouped.setdefault(task.status, []).append(task)
        return grouped

    def open_tasks(self, limit: int = 20) -> list[Task]:
        return list(
            self.session.execute(
                select(Task)
                .where(Task.status.in_(("todo", "doing", "blocked")))
                .order_by(Task.due_at.asc().nulls_last(), Task.priority)
                .limit(limit)
            ).scalars()
        )

    def overdue(self) -> list[Task]:
        now = time.time()
        return list(
            self.session.execute(
                select(Task).where(
                    Task.due_at.isnot(None), Task.due_at < now, Task.status != "done"
                )
            ).scalars()
        )

    def upcoming(self, days: int = 14, limit: int = 20) -> list[Task]:
        horizon = time.time() + days * 86400
        return list(
            self.session.execute(
                select(Task)
                .where(
                    Task.due_at.isnot(None),
                    Task.due_at <= horizon,
                    Task.status.notin_(("done", "cancelled")),
                )
                .order_by(Task.due_at)
                .limit(limit)
            ).scalars()
        )

    def counts(self) -> dict[str, int]:
        rows = self.session.execute(select(Task.status, func.count()).group_by(Task.status)).all()
        return {status: int(count) for status, count in rows}

    def complete(self, task: Task) -> Task:
        task.status = "done"
        task.completed_at = time.time()
        self.session.flush()
        return task

    def add_time(self, task: Task, hours: float) -> Task:
        task.spent_hours = (task.spent_hours or 0.0) + hours
        self.session.flush()
        return task

    def create(self, title: str, **kwargs: Any) -> Task:  # type: ignore[override]
        return self.add(Task(title=title, **kwargs))


class NoteRepository(BaseRepository[Note]):
    model = Note
    default_order = ("updated_at",)
    search_fields = ("title", "body", "tags")

    def fulltext(self, query: str, limit: int = 50) -> list[tuple[Note, float]]:
        """Rank notes by title hit, body hits and recency."""
        if not query.strip():
            return []
        words = [w for w in WORD_RE.findall(query.lower()) if len(w) > 1][:8]
        stmt = select(Note).where(
            or_(*[Note.title.ilike(f"%{w}%") for w in words] + [Note.body.ilike(f"%{w}%") for w in words])
        )
        notes = list(self.session.execute(stmt.limit(limit * 2)).scalars())
        now = time.time()
        scored: list[tuple[Note, float]] = []
        for note in notes:
            title_l = note.title.lower()
            body_l = note.body.lower()
            score = sum(6.0 for w in words if w in title_l)
            score += sum(1.0 for w in words if w in body_l)
            score += max(0.0, 2.0 - (now - note.updated_at) / 86400.0)
            scored.append((note, score))
        scored.sort(key=lambda item: -item[1])
        return scored[:limit]

    def create(self, title: str = "Untitled", body: str = "", **kwargs: Any) -> Note:  # type: ignore[override]
        return self.add(
            Note(title=title, body=body, word_count=len(WORD_RE.findall(body)), **kwargs)
        )

    def update_body(self, note: Note, body: str) -> Note:
        note.body = body
        note.word_count = len(WORD_RE.findall(body))
        self.session.flush()
        return note

    def link(self, source_id: int, target_id: int, relation: str = "related") -> NoteLink:
        existing = self.session.execute(
            select(NoteLink).where(NoteLink.source_id == source_id, NoteLink.target_id == target_id)
        ).scalar_one_or_none()
        if existing is None:
            existing = NoteLink(source_id=source_id, target_id=target_id, relation=relation)
            self.session.add(existing)
            self.session.flush()
        return existing

    def backlinks(self, note_id: int) -> list[Note]:
        stmt = (
            select(Note)
            .join(NoteLink, NoteLink.source_id == Note.id)
            .where(NoteLink.target_id == note_id)
        )
        return list(self.session.execute(stmt).scalars())

    def all_tags(self) -> list[tuple[str, int]]:
        counter: dict[str, int] = {}
        for note in self.find_all():
            for tag in note.tags or ():
                counter[tag] = counter.get(tag, 0) + 1
        return sorted(counter.items(), key=lambda kv: -kv[1])


class LearningRepository(BaseRepository[Subject]):
    model = Subject
    default_order = ("semester", "name")
    search_fields = ("code", "name", "instructor")

    def topics(self, subject_id: int | None = None) -> list[Topic]:
        stmt = select(Topic)
        if subject_id is not None:
            stmt = stmt.where(Topic.subject_id == subject_id)
        return list(self.session.execute(stmt.order_by(Topic.name)).scalars())

    def progress(self, subject_id: int) -> float:
        topics = self.topics(subject_id)
        if not topics:
            return 0.0
        return sum(1.0 for t in topics if t.mastered) / len(topics)

    def mastery(self) -> dict[int, tuple[int, int]]:
        """subject_id -> (mastered, total)."""
        rows = self.session.execute(
            select(
                Topic.subject_id,
                func.count(Topic.id),
                func.sum(cast(Topic.mastered, Integer)),
            ).group_by(Topic.subject_id)
        ).all()
        return {sid: (int(m or 0), int(total)) for sid, total, m in rows}

    def record_study(
        self,
        subject_id: int | None,
        duration_seconds: float,
        *,
        activity: str = "reading",
        project_id: int | None = None,
        notes: str = "",
    ) -> StudySession:
        session_row = StudySession(
            subject_id=subject_id,
            project_id=project_id,
            started_at=time.time() - duration_seconds,
            ended_at=time.time(),
            duration_seconds=duration_seconds,
            activity=activity,
            notes=notes,
        )
        self.session.add(session_row)
        self.session.flush()
        return session_row

    def study_totals(self, days: int = 30) -> list[tuple[str, float]]:
        cutoff = time.time() - days * 86400
        day = func.strftime("%Y-%m-%d", StudySession.started_at, "unixepoch")
        rows = self.session.execute(
            select(day, func.sum(StudySession.duration_seconds))
            .where(StudySession.started_at > cutoff)
            .group_by(day)
            .order_by(day)
        ).all()
        return [(str(row[0]), float(row[1] or 0)) for row in rows]

    def goals(self, status: str = "active") -> list[LearningGoal]:
        """Learning goals - queried directly, not through the Subject model."""
        stmt = select(LearningGoal).order_by(LearningGoal.target_date.asc().nulls_last())
        if status:
            stmt = stmt.where(LearningGoal.status == status)
        return list(self.session.execute(stmt).scalars())


class AchievementRepository(BaseRepository[Achievement]):
    model = Achievement
    default_order = ("points",)

    def unlocked(self) -> list[Achievement]:
        return [a for a in self.find_all() if a.unlocked_at]

    def award(self, code: str, title: str, description: str, points: int, tier: str) -> Achievement:
        achievement = self.find_one(code=code)
        if achievement is None:
            achievement = self.add(
                Achievement(code=code, title=title, description=description, points=points, tier=tier)
            )
        if achievement.unlocked_at is None:
            achievement.unlocked_at = time.time()
            self.session.flush()
        return achievement

    def total_points(self) -> int:
        return int(
            self.session.execute(
                select(func.coalesce(func.sum(Achievement.points), 0)).where(
                    Achievement.unlocked_at.isnot(None)
                )
            ).scalar_one()
        )


class DSAStore(BaseRepository[DSAProblem]):
    """Problem bank, solutions and the submission runner's results."""

    model = DSAProblem
    default_order = ("title",)
    search_fields = ("title", "slug", "tags")

    # -------------------------------------------------------------- problems
    def by_slug(self, slug: str) -> DSAProblem | None:
        return self.find_one(slug=slug)

    def listing(
        self,
        *,
        topic: str = "",
        difficulty: int | None = None,
        status: str = "",
        search: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> list[DSAProblem]:
        stmt = select(DSAProblem)
        if topic:
            stmt = stmt.join(DSATopic).where(DSATopic.slug == topic)
        if difficulty:
            stmt = stmt.where(DSAProblem.difficulty == difficulty)
        if status:
            stmt = stmt.where(DSAProblem.status == status)
        if search:
            escaped = search.replace("%", "")
            stmt = stmt.where(DSAProblem.title.ilike(f"%{escaped}%"))
        return list(
            self.session.execute(
                stmt.order_by(DSAProblem.difficulty, DSAProblem.title)
                .limit(limit)
                .offset(offset)
            ).scalars()
        )

    def random_unsolved(self, difficulty: int | None = None) -> DSAProblem | None:
        stmt = select(DSAProblem).where(DSAProblem.status == "unsolved")
        if difficulty:
            stmt = stmt.where(DSAProblem.difficulty == difficulty)
        return self.session.execute(stmt.order_by(func.random()).limit(1)).scalar_one_or_none()

    def test_cases(self, problem_id: int, *, include_hidden: bool = False) -> list[DSATestCase]:
        stmt = select(DSATestCase).where(DSATestCase.problem_id == problem_id)
        if not include_hidden:
            stmt = stmt.where(DSATestCase.hidden.is_(False))
        return list(self.session.execute(stmt.order_by(DSATestCase.id)).scalars())

    def save_solution(
        self,
        problem_id: int,
        language: str,
        code: str,
        *,
        approach: str = "",
        time_complexity: str = "",
        space_complexity: str = "",
        ai_generated: bool = False,
    ) -> DSASolution:
        solution = self.session.execute(
            select(DSASolution).where(
                DSASolution.problem_id == problem_id, DSASolution.language == language
            )
        ).scalar_one_or_none()
        if solution is None:
            solution = DSASolution(problem_id=problem_id, language=language)
            self.session.add(solution)
        solution.code = code
        solution.approach = approach
        solution.complexity_time = time_complexity
        solution.complexity_space = space_complexity
        solution.ai_generated = ai_generated
        self.session.flush()
        return solution

    def record_run(self, solution_id: int, results: Iterable[dict]) -> int:
        run_id = int(time.time() * 1000)
        rows = [
            DSATestResult(run_id=run_id, solution_id=solution_id, **result)
            for result in results
        ]
        self.session.add_all(rows)
        self.session.flush()
        return run_id

    def solutions(self, problem_id: int) -> list[DSASolution]:
        return list(
            self.session.execute(
                select(DSASolution)
                .where(DSASolution.problem_id == problem_id)
                .order_by(DSASolution.updated_at.desc())
            ).scalars()
        )

    def latest_result(self, solution_id: int) -> dict:
        last = self.session.execute(
            select(DSATestResult.run_id)
            .where(DSATestResult.solution_id == solution_id)
            .order_by(DSATestResult.run_id.desc())
            .limit(1)
        ).scalar()
        if last is None:
            return {"run_id": None, "passed": 0, "total": 0, "results": []}
        rows = list(
            self.session.execute(
                select(DSATestResult).where(DSATestResult.run_id == last).order_by(DSATestResult.id)
            ).scalars()
        )
        return {
            "run_id": last,
            "passed": sum(1 for r in rows if r.passed),
            "total": len(rows),
            "results": [
                {
                    "case": r.case_name,
                    "passed": r.passed,
                    "actual": r.actual_output,
                    "expected": r.expected_output,
                    "runtime_ms": r.runtime_ms,
                    "error": r.error,
                }
                for r in rows
            ],
        }

    # --------------------------------------------------------------- progress
    def record_submission(
        self, problem: DSAProblem, *, passed: bool, runtime_ms: int | None = None
    ) -> DSAProblem:
        problem.attempts = (problem.attempts or 0) + 1
        problem.last_attempt_at = time.time()
        if passed:
            if problem.status != "solved":
                problem.status = "solved"
                problem.solved_at = time.time()
                problem.solves = (problem.solves or 0) + 1
            if runtime_ms is not None and (
                problem.best_time_ms is None or runtime_ms < problem.best_time_ms
            ):
                problem.best_time_ms = runtime_ms
        elif problem.status == "solved":
            problem.status = "attempted"
        self.session.flush()
        return problem

    def stats(self) -> dict[str, Any]:
        total = self.count()
        solved = int(
            self.session.execute(
                select(func.count()).select_from(DSAProblem).where(DSAProblem.status == "solved")
            ).scalar_one()
        )
        attempted = int(
            self.session.execute(
                select(func.count())
                .select_from(DSAProblem)
                .where(DSAProblem.status == "attempted")
            ).scalar_one()
        )
        by_difficulty = {
            int(d): int(c)
            for d, c in self.session.execute(
                select(DSAProblem.difficulty, func.count())
                .where(DSAProblem.status == "solved")
                .group_by(DSAProblem.difficulty)
            ).all()
        }
        return {
            "total": total,
            "solved": solved,
            "attempted": attempted,
            "by_difficulty": by_difficulty,
            "solve_rate": (solved / total) if total else 0.0,
        }

    def streak(self) -> dict[str, Any]:
        """Current and longest run of consecutive days with a solve.

        Days are UTC throughout: the query groups with SQLite's
        ``strftime(..., 'unixepoch')``, which is UTC, so comparing against
        local-time strings would break the streak for any user whose local
        date differs from the UTC date.
        """
        day_col = func.strftime("%Y-%m-%d", DSAProblem.solved_at, "unixepoch")
        days = [
            row[0]
            for row in self.session.execute(
                select(day_col)
                .where(DSAProblem.solved_at.isnot(None))
                .distinct()
                .order_by(day_col)
            ).all()
            if row[0]
        ]
        if not days:
            return {"current": 0, "longest": 0, "last_solve": None, "today": False}

        day_set = set(days)
        today = utc_day(time.time())
        yesterday = utc_day(time.time() - 86400)

        current = 0
        cursor = today if today in day_set else yesterday if yesterday in day_set else None
        while cursor and cursor in day_set:
            current += 1
            cursor = utc_day(cursor_date(cursor) - 86400)

        longest = run = 0
        previous: str | None = None
        for day in days:
            if previous is not None and _day_gap(previous, day) == 1:
                run += 1
            else:
                run = 1
            longest = max(longest, run)
            previous = day

        return {
            "current": current,
            "longest": longest,
            "last_solve": days[-1],
            "today": today in day_set,
        }


def utc_day(timestamp: float) -> str:
    """``YYYY-MM-DD`` for a UTC epoch timestamp (matches SQLite's unixepoch)."""
    import datetime as _dt

    return _dt.datetime.fromtimestamp(timestamp, tz=_dt.UTC).strftime("%Y-%m-%d")


def cursor_date(day: str) -> float:
    """Epoch seconds at midnight UTC for a ``YYYY-MM-DD`` string."""
    import calendar
    import datetime as _dt

    year, month, day_of_month = (int(part) for part in day.split("-"))
    return calendar.timegm(_dt.date(year, month, day_of_month).timetuple())


def _day_gap(a: str, b: str) -> int:
    return int((cursor_date(b) - cursor_date(a)) // 86400)