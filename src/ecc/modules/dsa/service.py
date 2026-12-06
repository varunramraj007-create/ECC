"""DSA service: problem bank, judge orchestration and progress, all headless.

:class:`~ecc.modules.dsa.problem_bank` owns the seeded problems;
:mod:`~ecc.modules.dsa.judge` owns running code against test cases.  This
service adds what the UI needs on top:

* listing / filtering / search over :class:`DSAStore`,
* ``submit`` - judge, persist the solution and per-case rows, update progress,
  publish ``DSA_SUBMISSION`` / ``DSA_SOLVED`` / streak events,
* hints, reference solutions and AI explanations with graceful degradation
  when the AI module is not registered,
* topic mastery rollups for the dashboard.

No Qt widgets are imported here.
"""

from __future__ import annotations

import time
from typing import Any

from ecc.core.errors import ECCError, StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.repositories.activity import StatsRepository
from ecc.data.repositories.learning import DSAStore
from ecc.modules.dsa import judge
from ecc.modules.dsa.judge import JudgeResult
from ecc.modules.dsa.problem_bank import (
    ProblemSpec,
    all_specs,
    seed,
    spec_for,
)

_log = get_logger(__name__)


class DSAService:
    """Practice platform backend: bank + judge + progress."""

    name = "dsa"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()
        self._seeded = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                seed(session)
            self._seeded = True
        except ECCError as exc:
            _log.warning("dsa.seed_failed error=%s", exc)

    def stop(self) -> None:
        pass

    # ----------------------------------------------------------------- bank
    def ensure_seeded(self) -> int:
        """Seed the bank if it is empty; returns problems inserted."""
        db = self._db()
        if db is None:
            return 0
        with db.session() as session:
            store = DSAStore(session)
            if store.count():
                return 0
            return seed(session)["problems"]

    def topics(self) -> list[dict[str, Any]]:
        """All topics with solved/total counts attached."""
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            from ecc.data.models import DSATopic

            rows = session.query(DSATopic).order_by(DSATopic.name).all()
            mastery = self._topic_mastery(session)
            return [
                {
                    "id": t.id,
                    "slug": t.slug,
                    "name": t.name,
                    "category": t.category,
                    "description": t.description,
                    "icon": t.icon,
                    "solved": mastery.get(t.slug, (0, 0))[0],
                    "total": mastery.get(t.slug, (0, 0))[1],
                }
                for t in rows
            ]

    def listing(
        self,
        *,
        topic: str = "",
        difficulty: int | None = None,
        status: str = "",
        search: str = "",
        limit: int = 200,
        offset: int = 0,
    ) -> list[Any]:
        """Detached problem rows matching the filters."""
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            rows = DSAStore(session).listing(
                topic=topic, difficulty=difficulty, status=status,
                search=search, limit=limit, offset=offset,
            )
            return [self._detach_problem(r) for r in rows]

    def problem_by_slug(self, slug: str) -> dict[str, Any] | None:
        db = self._db()
        if db is None:
            return None
        with db.session() as session:
            row = DSAStore(session).by_slug(slug)
            return self._detach_problem(row) if row else None

    def require_problem(self, slug: str) -> dict[str, Any]:
        problem = self.problem_by_slug(slug)
        if problem is None:
            raise StorageError(f"No such problem: {slug!r}", slug=slug)
        return problem

    def random_problem(self, difficulty: int | None = None) -> dict[str, Any] | None:
        db = self._db()
        if db is None:
            return None
        with db.session() as session:
            row = DSAStore(session).random_unsolved(difficulty)
            return self._detach_problem(row) if row else None

    def spec(self, slug: str) -> ProblemSpec | None:
        return spec_for(slug)

    def all_specs(self) -> list[ProblemSpec]:
        return list(all_specs())

    # ------------------------------------------------------------------ run
    def tests(self, slug: str, *, include_hidden: bool = False) -> list[dict[str, Any]]:
        """The (visible) test cases for a problem, as plain dicts."""
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                return []
            return [
                {
                    "id": c.id,
                    "name": c.name,
                    "input": c.input_data,
                    "expected": c.expected_output,
                    "is_sample": c.is_sample,
                    "hidden": c.hidden,
                }
                for c in store.test_cases(problem.id, include_hidden=include_hidden)
            ]

    def add_test_case(
        self,
        slug: str,
        name: str,
        input_data: str,
        expected_output: str,
        *,
        hidden: bool = False,
        is_sample: bool = False,
    ) -> dict[str, Any]:
        from ecc.data.models import DSATestCase

        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                raise StorageError(f"No such problem: {slug!r}", slug=slug)
            row = DSATestCase(
                problem_id=problem.id, name=name, input_data=input_data,
                expected_output=expected_output, hidden=hidden, is_sample=is_sample,
            )
            session.add(row)
            session.flush()
            return {
                "id": row.id, "name": row.name, "input": row.input_data,
                "expected": row.expected_output, "hidden": row.hidden,
            }

    def submit(
        self, slug: str, code: str, language: str = "python", *, run_hidden: bool = True
    ) -> JudgeResult:
        """Judge *code* against a problem and record everything.

        Never raises for a bad submission - the verdict is in the result.  Only
        infrastructure failures (no database, no execution service) raise.
        """
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        execution = self._execution()
        started = time.time()
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                raise StorageError(f"No such problem: {slug!r}", slug=slug)
            result = judge.check_submission(
                problem, code, language, execution=execution, include_hidden=run_hidden
            )
            solution = store.save_solution(problem.id, language, code)
            store.record_run(
                solution.id,
                [
                    {
                        "case_name": case.name,
                        "passed": case.passed,
                        "actual_output": case.actual,
                        "expected_output": case.expected,
                        "runtime_ms": case.runtime_ms,
                        "error": case.error,
                    }
                    for case in result.cases
                ],
            )
            was_solved = problem.status == "solved"
            store.record_submission(
                problem, passed=result.passed,
                runtime_ms=int(result.runtime_ms) if result.passed else None,
            )
            StatsRepository(session).bump(
                language=language, problems_solved=1 if result.passed and not was_solved else 0,
                executions=1,
            )
            payload = {
                "slug": slug, "language": language, "passed": result.passed,
                "verdict": result.verdict, "total": result.total,
                "duration_ms": (time.time() - started) * 1000,
            }
        self.events.publish(Topic.DSA_SUBMISSION, **payload)
        if result.passed and not was_solved:
            self.events.publish(Topic.DSA_SOLVED, slug=slug, language=language)
            self.events.publish(Topic.STREAK_UPDATED, **self.streak())
        return result

    def dry_run(
        self, slug: str, code: str, language: str = "python"
    ) -> JudgeResult:
        """Run against the visible samples only (fast feedback while editing)."""
        execution = self._execution()
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        with db.session() as session:
            problem = DSAStore(session).by_slug(slug)
            if problem is None:
                raise StorageError(f"No such problem: {slug!r}", slug=slug)
            return judge.check_submission(
                problem, code, language, execution=execution, include_hidden=False
            )

    # -------------------------------------------------------------- solutions
    def solutions(self, slug: str) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                return []
            return [
                {
                    "id": s.id, "language": s.language,
                    "code": s.code, "approach": s.approach,
                    "complexity_time": s.complexity_time,
                    "complexity_space": s.complexity_space,
                    "ai_generated": s.ai_generated,
                }
                for s in store.solutions(problem.id)
            ]

    def load_solution(self, slug: str, language: str = "python") -> str:
        """The most recent saved code for a problem+language, or ''."""
        for solution in self.solutions(slug):
            if solution["language"] == language:
                return solution["code"]
        return ""

    def delete_solution(self, solution_id: int) -> bool:
        from ecc.data.models import DSASolution

        db = self._db()
        if db is None:
            return False
        with db.session() as session:
            row = session.get(DSASolution, solution_id)
            if row is None:
                return False
            session.delete(row)
            return True

    def latest_result(self, slug: str, language: str = "python") -> dict[str, Any]:
        db = self._db()
        if db is None:
            return {"run_id": None, "passed": 0, "total": 0, "results": []}
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                return {"run_id": None, "passed": 0, "total": 0, "results": []}
            solutions = store.solutions(problem.id)
            target = next((s for s in solutions if s.language == language), None)
            if target is None:
                return {"run_id": None, "passed": 0, "total": 0, "results": []}
            return store.latest_result(target.id)

    # --------------------------------------------------------------- progress
    def stats(self) -> dict[str, Any]:
        db = self._db()
        if db is None:
            return {"total": 0, "solved": 0, "attempted": 0, "by_difficulty": {}, "solve_rate": 0.0}
        with db.session() as session:
            return DSAStore(session).stats()

    def streak(self) -> dict[str, Any]:
        db = self._db()
        if db is None:
            return {"current": 0, "longest": 0, "last_solve": None, "today": False}
        with db.session() as session:
            return DSAStore(session).streak()

    def topic_mastery(self) -> dict[str, tuple[int, int]]:
        """topic slug -> (solved, total)."""
        db = self._db()
        if db is None:
            return {}
        with db.session() as session:
            return self._topic_mastery(session)

    def set_status(self, slug: str, status: str) -> dict[str, Any]:
        if status not in ("unsolved", "attempted", "solved"):
            raise StorageError(f"Unknown problem status: {status!r}", status=status)
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        with db.session() as session:
            store = DSAStore(session)
            problem = store.by_slug(slug)
            if problem is None:
                raise StorageError(f"No such problem: {slug!r}", slug=slug)
            problem.status = status
            if status == "solved" and problem.solved_at is None:
                problem.solved_at = time.time()
            return self._detach_problem(problem)

    def reset_progress(self) -> int:
        """Mark every problem unsolved and clear attempts.  Returns the count."""
        db = self._db()
        if db is None:
            return 0
        with db.session() as session:
            from ecc.data.models import DSAProblem

            rows = session.query(DSAProblem).all()
            for row in rows:
                row.status = "unsolved"
                row.attempts = 0
                row.solves = 0
                row.solved_at = None
                row.best_time_ms = None
            return len(rows)

    # ----------------------------------------------------------------- help
    def hint(self, slug: str, level: int = 1) -> str:
        """Progressive hint *level* (1-based); '' when exhausted."""
        problem = self.require_problem(slug)
        hints = list(problem.get("hints", ()))
        if not hints:
            return ""
        return hints[min(max(level, 1), len(hints)) - 1]

    def reference(self, slug: str) -> str:
        self.require_problem(slug)  # validates the slug before consulting the bank
        return judge.reference_solution(slug)

    def has_reference(self, slug: str) -> bool:
        return judge.has_reference(slug)

    def explain(self, slug: str) -> str:
        """Explain the approach, preferring AI when it is available."""
        problem = self.require_problem(slug)
        ai = self.container.get("ai") if self.container else None
        if ai is not None:
            try:
                result = ai.suggest_algorithm(problem["statement"], problem.get("constraints", ""))
                text = getattr(result, "text", "") or str(result or "")
                if text.strip():
                    return text
            except ECCError as exc:
                _log.debug("dsa.ai_explain_failed error=%s", exc)
        hints = problem.get("hints", ())
        return hints[0] if hints else "Think about the brute force first, then look for repeated work to eliminate."

    def self_check(self, slug: str) -> JudgeResult:
        """Judge the shipped reference solution - the bank's own smoke test."""
        execution = self._execution()
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        with db.session() as session:
            problem = DSAStore(session).by_slug(slug)
            if problem is None:
                raise StorageError(f"No such problem: {slug!r}", slug=slug)
            return judge.self_check(problem, execution=execution)

    # -------------------------------------------------------------- internals
    def _topic_mastery(self, session: Any) -> dict[str, tuple[int, int]]:
        from sqlalchemy import func, select

        from ecc.data.models import DSAProblem, DSATopic

        totals = {
            slug: int(total)
            for slug, total in session.execute(
                select(DSATopic.slug, func.count(DSAProblem.id))
                .join(DSAProblem, DSAProblem.topic_id == DSATopic.id)
                .group_by(DSATopic.slug)
            ).all()
        }
        solved = {
            slug: int(count)
            for slug, count in session.execute(
                select(DSATopic.slug, func.count(DSAProblem.id))
                .join(DSAProblem, DSAProblem.topic_id == DSATopic.id)
                .where(DSAProblem.status == "solved")
                .group_by(DSATopic.slug)
            ).all()
        }
        return {slug: (solved.get(slug, 0), total) for slug, total in totals.items()}

    @staticmethod
    def _detach_problem(row: Any) -> dict[str, Any]:
        return {
            "id": row.id,
            "slug": row.slug,
            "title": row.title,
            "topic": getattr(row.topic, "slug", "") if getattr(row, "topic", None) else "",
            "topic_name": getattr(row.topic, "name", "") if getattr(row, "topic", None) else "",
            "difficulty": row.difficulty,
            "status": row.status,
            "statement": row.statement,
            "constraints": row.constraints,
            "examples": list(row.examples or ()),
            "hints": list(row.hints or ()),
            "tags": list(row.tags or ()),
            "time_limit_ms": row.time_limit_ms,
            "platform": row.platform,
            "link": row.link,
            "attempts": row.attempts,
            "solves": row.solves,
            "best_time_ms": row.best_time_ms,
            "solved_at": row.solved_at,
        }

    def _execution(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            execution = self.container.get("execution")
            if execution is not None:
                return execution
        raise StorageError("Execution service is not registered - cannot judge code")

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


__all__ = ["DSAService"]
