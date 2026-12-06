"""Learning service: subjects, topics, study time, goals and achievements.

The headless backend for the LMS side of ECC.  Study sessions, goals and
achievements all live in the database through the repositories layer; the
service adds streak math, the achievement catalogue with its predicates, and
event publication.  No Qt widgets are imported here.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

from sqlalchemy import Integer, cast, func

from ecc.core.errors import ECCError, StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.models import Achievement, LearningGoal
from ecc.data.repositories.activity import StatsRepository
from ecc.data.repositories.learning import (
    AchievementRepository,
    LearningRepository,
)

_log = get_logger(__name__)


def _utc_day(timestamp: float) -> str:
    import datetime as _dt

    return _dt.datetime.fromtimestamp(timestamp, tz=_dt.UTC).strftime("%Y-%m-%d")


class LearningService:
    """Subjects, study tracking, goals and achievements."""

    name = "learning"

    #: (code, title, description, tier, points) - predicates live in _CHECKS.
    ACHIEVEMENTS: tuple[tuple[str, str, str, str, int], ...] = (
        ("first-session", "First session", "Log your first study session.", "bronze", 10),
        ("studious-5h", "Getting serious", "Study for 5 hours in total.", "bronze", 15),
        ("marathon-25h", "Marathon", "Study for 25 hours in total.", "silver", 30),
        ("scholar-100h", "Scholar", "Study for 100 hours in total.", "gold", 60),
        ("streak-3", "On a roll", "Study 3 days in a row.", "bronze", 15),
        ("streak-7", "Unstoppable", "Study 7 days in a row.", "silver", 30),
        ("streak-30", "Machine", "Study 30 days in a row.", "gold", 80),
        ("subject-mastered", "Mastered", "Master every topic of a subject.", "silver", 25),
        ("goal-crusher", "Goal crusher", "Complete a learning goal.", "bronze", 15),
        ("goal-setter", "Planner", "Keep 3 goals active at once.", "bronze", 10),
        ("polyglot-subjects", "Polyglot", "Study 3 different subjects.", "bronze", 15),
        ("deep-diver", "Deep diver", "Log a 3+ hour session in one sitting.", "silver", 20),
        ("early-bird-week", "Consistent", "Study on 5 of the last 7 days.", "silver", 25),
    )

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()

    def start(self) -> None:
        self._ensure_catalogue()

    def stop(self) -> None:
        pass

    # --------------------------------------------------------------- subjects
    def subjects(self, *, include_archived: bool = False) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            repo = LearningRepository(session)
            rows = repo.find_all() if include_archived else repo.find_all(archived=False)
            mastery = repo.mastery()
            out = []
            for subject in rows:
                mastered, total = mastery.get(subject.id, (0, 0))
                out.append(self._detach_subject(subject, mastered, total))
            return out

    def add_subject(self, code: str, name: str, **kwargs: Any) -> dict[str, Any]:
        from ecc.data.models import Subject

        db = self._require_db()
        with db.session() as session:
            repo = LearningRepository(session)
            if repo.find_one(code=code):
                raise StorageError(f"Subject {code!r} already exists", code=code)
            subject = repo.add(Subject(code=code, name=name, **kwargs))
            return self._detach_subject(subject, 0, 0)

    def update_subject(self, subject_id: int, **values: Any) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            repo = LearningRepository(session)
            subject = repo.require(subject_id)
            repo.update(subject, **{k: v for k, v in values.items() if hasattr(subject, k)})
            mastered, total = repo.mastery().get(subject.id, (0, 0))
            return self._detach_subject(subject, mastered, total)

    def archive_subject(self, subject_id: int, *, archived: bool = True) -> None:
        self.update_subject(subject_id, archived=archived)

    def delete_subject(self, subject_id: int) -> bool:
        db = self._require_db()
        with db.session() as session:
            repo = LearningRepository(session)
            subject = repo.get(subject_id)
            if subject is None:
                return False
            repo.delete(subject)
            return True

    def progress(self, subject_id: int) -> float:
        db = self._db()
        if db is None:
            return 0.0
        with db.session() as session:
            return LearningRepository(session).progress(subject_id)

    # ----------------------------------------------------------------- topics
    def topics(self, subject_id: int | None = None) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            return [self._detach_topic(t) for t in LearningRepository(session).topics(subject_id)]

    def add_topic(self, subject_id: int, name: str, **kwargs: Any) -> dict[str, Any]:
        from ecc.data.models import Topic as TopicRow

        db = self._require_db()
        with db.session() as session:
            LearningRepository(session).require(subject_id)
            topic = TopicRow(subject_id=subject_id, name=name, **kwargs)
            session.add(topic)
            session.flush()
            return self._detach_topic(topic)

    def toggle_mastered(self, topic_id: int) -> dict[str, Any]:
        from ecc.data.models import Topic as TopicRow

        db = self._require_db()
        with db.session() as session:
            topic = session.get(TopicRow, topic_id)
            if topic is None:
                raise StorageError(f"No such topic: {topic_id}", topic_id=topic_id)
            topic.mastered = not topic.mastered
            session.flush()
            payload = self._detach_topic(topic)
        self.events.publish(Topic.LEARNING_PROGRESS, subject_id=payload["subject_id"])
        self.evaluate_achievements()
        return payload

    def update_topic(self, topic_id: int, **values: Any) -> dict[str, Any]:
        from ecc.data.models import Topic as TopicRow

        db = self._require_db()
        with db.session() as session:
            topic = session.get(TopicRow, topic_id)
            if topic is None:
                raise StorageError(f"No such topic: {topic_id}", topic_id=topic_id)
            for key, value in values.items():
                if hasattr(topic, key):
                    setattr(topic, key, value)
            session.flush()
            return self._detach_topic(topic)

    def delete_topic(self, topic_id: int) -> bool:
        from ecc.data.models import Topic as TopicRow

        db = self._require_db()
        with db.session() as session:
            topic = session.get(TopicRow, topic_id)
            if topic is None:
                return False
            session.delete(topic)
            return True

    # ------------------------------------------------------------------ study
    def record_study(
        self,
        subject_id: int | None,
        seconds: float,
        *,
        activity: str = "reading",
        project_id: int | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        if seconds <= 0:
            raise StorageError("Study duration must be positive", seconds=seconds)
        db = self._require_db()
        with db.session() as session:
            repo = LearningRepository(session)
            row = repo.record_study(
                subject_id, seconds, activity=activity, project_id=project_id, notes=notes
            )
            StatsRepository(session).bump(focus_seconds=seconds)
            payload = {
                "id": row.id, "subject_id": row.subject_id,
                "duration_seconds": row.duration_seconds, "activity": row.activity,
            }
        self.events.publish(
            Topic.LEARNING_PROGRESS, subject_id=subject_id,
            seconds=seconds, activity=activity,
        )
        self.evaluate_achievements()
        return payload

    def study_totals(self, days: int = 30) -> list[tuple[str, float]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            return LearningRepository(session).study_totals(days)

    def weekly_hours(self) -> float:
        return sum(seconds for _, seconds in self.study_totals(7)) / 3600

    def total_hours(self) -> float:
        return sum(seconds for _, seconds in self.study_totals(3650)) / 3600

    def study_days(self, days: int = 365) -> set[str]:
        """UTC days with at least one study session."""
        from sqlalchemy import func, select

        from ecc.data.models import StudySession

        db = self._db()
        if db is None:
            return set()
        cutoff = time.time() - days * 86400
        with db.session() as session:
            day = func.strftime("%Y-%m-%d", StudySession.started_at, "unixepoch")
            rows = session.execute(
                select(day).where(StudySession.started_at > cutoff).distinct()
            ).all()
            return {str(r[0]) for r in rows if r[0]}

    def current_streak(self) -> dict[str, Any]:
        """Consecutive UTC days studied, ending today or yesterday."""
        days = self.study_days()
        if not days:
            return {"current": 0, "last": None}
        today = _utc_day(time.time())
        cursor = today if today in days else _utc_day(time.time() - 86400)
        if cursor not in days:
            return {"current": 0, "last": max(days)}
        current = 0
        import calendar
        import datetime as _dt

        while cursor in days:
            current += 1
            year, month, day = (int(p) for p in cursor.split("-"))
            midnight = calendar.timegm(_dt.date(year, month, day).timetuple())
            cursor = _utc_day(midnight - 86400)
        self.events.publish(Topic.STREAK_UPDATED, kind="study", current=current)
        return {"current": current, "last": max(days)}

    # ------------------------------------------------------------------ goals
    def goals(self, status: str = "active") -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            return [self._detach_goal(g) for g in LearningRepository(session).goals(status)]

    def all_goals(self) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            return [self._detach_goal(g) for g in LearningRepository(session).find_all()]

    def add_goal(self, title: str, **kwargs: Any) -> dict[str, Any]:
        if not title.strip():
            raise StorageError("Goal title cannot be empty")
        db = self._require_db()
        with db.session() as session:
            goal = LearningGoal(title=title.strip(), **kwargs)
            session.add(goal)
            session.flush()
            return self._detach_goal(goal)

    def goal_progress(self, goal_id: int, delta: float) -> dict[str, Any]:
        db = self._require_db()
        with db.session() as session:
            goal = session.get(LearningGoal, goal_id)
            if goal is None:
                raise StorageError(f"No such goal: {goal_id}", goal_id=goal_id)
            goal.progress = min(max((goal.progress or 0.0) + delta, 0.0), goal.target_progress or 1.0)
            if goal.progress >= (goal.target_progress or 1.0):
                goal.status = "done"
            session.flush()
            payload = self._detach_goal(goal)
        if payload["status"] == "done":
            self.evaluate_achievements()
        return payload

    def set_goal_status(self, goal_id: int, status: str) -> dict[str, Any]:
        if status not in ("active", "done", "archived"):
            raise StorageError(f"Unknown goal status: {status!r}", status=status)
        db = self._require_db()
        with db.session() as session:
            goal = session.get(LearningGoal, goal_id)
            if goal is None:
                raise StorageError(f"No such goal: {goal_id}", goal_id=goal_id)
            goal.status = status
            session.flush()
            payload = self._detach_goal(goal)
        if status == "done":
            self.evaluate_achievements()
        return payload

    def delete_goal(self, goal_id: int) -> bool:
        db = self._require_db()
        with db.session() as session:
            goal = session.get(LearningGoal, goal_id)
            if goal is None:
                return False
            session.delete(goal)
            return True

    # ------------------------------------------------------------ achievements
    def achievements(self) -> list[dict[str, Any]]:
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            return [self._detach_achievement(a) for a in AchievementRepository(session).find_all()]

    def total_points(self) -> int:
        db = self._db()
        if db is None:
            return 0
        with db.session() as session:
            return AchievementRepository(session).total_points()

    def evaluate_achievements(self) -> list[dict[str, Any]]:
        """Award everything newly earned.  Returns the newly unlocked rows."""
        db = self._db()
        if db is None:
            return []
        with db.session() as session:
            repo = AchievementRepository(session)
            state = self._progress_state(session)
            newly = []
            for code, title, description, tier, points in self.ACHIEVEMENTS:
                check = _CHECKS.get(code)
                if check is None or not check(state):
                    continue
                row = repo.award(code, title, description, points, tier)
                if row.unlocked_at and time.time() - row.unlocked_at < 60:
                    newly.append(self._detach_achievement(row))
        for row in newly:
            self.events.publish(
                Topic.NOTIFY, kind="achievement",
                title=f"Achievement unlocked: {row['title']}", points=row["points"],
            )
        return newly

    def _ensure_catalogue(self) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with db.session() as session:
                repo = AchievementRepository(session)
                for code, title, description, tier, points in self.ACHIEVEMENTS:
                    if repo.find_one(code=code) is None:
                        repo.add(
                            Achievement(
                                code=code, title=title, description=description,
                                tier=tier, points=points,
                            )
                        )
        except ECCError as exc:
            _log.debug("learning.catalogue_failed error=%s", exc)

    def _progress_state(self, session: Any) -> dict[str, Any]:
        from sqlalchemy import select

        from ecc.data.models import StudySession, Subject, Topic

        total_seconds = session.execute(
            select(func.coalesce(func.sum(StudySession.duration_seconds), 0))
        ).scalar_one()
        studied_days = {
            str(r[0])
            for r in session.execute(
                select(func.strftime("%Y-%m-%d", StudySession.started_at, "unixepoch")).distinct()
            ).all()
            if r[0]
        }
        max_session = session.execute(
            select(func.coalesce(func.max(StudySession.duration_seconds), 0))
        ).scalar_one()
        subjects_studied = session.execute(
            select(func.count(func.distinct(StudySession.subject_id))).where(
                StudySession.subject_id.isnot(None)
            )
        ).scalar_one()
        active_goals = session.execute(
            select(func.count()).select_from(LearningGoal).where(LearningGoal.status == "active")
        ).scalar_one()
        done_goals = session.execute(
            select(func.count()).select_from(LearningGoal).where(LearningGoal.status == "done")
        ).scalar_one()
        mastered_any = (
            session.execute(
                select(Subject.id)
                .join(Topic, Topic.subject_id == Subject.id)
                .group_by(Subject.id)
                .having(func.sum(cast(Topic.mastered, Integer)) == func.count(Topic.id))
            ).first()
            is not None
        )
        recent = {d for d in studied_days if d >= _utc_day(time.time() - 7 * 86400)}
        return {
            "total_seconds": float(total_seconds or 0),
            "studied_days": studied_days,
            "max_session": float(max_session or 0),
            "subjects_studied": int(subjects_studied or 0),
            "active_goals": int(active_goals or 0),
            "done_goals": int(done_goals or 0),
            "mastered_any": mastered_any,
            "streak": self._streak_of(studied_days),
            "recent_days": len(recent),
        }

    @staticmethod
    def _streak_of(days: set[str]) -> int:
        import calendar
        import datetime as _dt

        if not days:
            return 0
        today = _utc_day(time.time())
        cursor = today if today in days else _utc_day(time.time() - 86400)
        if cursor not in days:
            return 0
        current = 0
        while cursor in days:
            current += 1
            year, month, day = (int(p) for p in cursor.split("-"))
            midnight = calendar.timegm(_dt.date(year, month, day).timetuple())
            cursor = _utc_day(midnight - 86400)
        return current

    # --------------------------------------------------------------- curriculum
    def curriculum(self, problem_slugs: list[str] | None = None) -> list[dict[str, Any]]:
        """Suggested study order: weakest DSA topics first, then open goals."""
        items: list[dict[str, Any]] = []
        dsa = self.container.get("dsa") if self.container else None
        if dsa is not None:
            try:
                for slug, (solved, total) in sorted(dsa.topic_mastery().items()):
                    rate = solved / total if total else 1.0
                    items.append(
                        {"kind": "dsa", "ref": slug, "title": f"Practice {slug}",
                         "priority": 1.0 - rate, "detail": f"{solved}/{total} solved"}
                    )
            except ECCError as exc:
                _log.debug("learning.curriculum_dsa_failed error=%s", exc)
        for goal in self.goals():
            items.append(
                {"kind": "goal", "ref": goal["id"], "title": goal["title"],
                 "priority": 0.7, "detail": f"{goal['progress']:.0%} complete"}
            )
        for topic in self.topics():
            if not topic["mastered"]:
                items.append(
                    {"kind": "topic", "ref": topic["id"], "title": f"Learn {topic['name']}",
                     "priority": 0.5, "detail": topic.get("subject_name", "")}
                )
        if problem_slugs:
            items = [i for i in items if i["kind"] != "dsa" or i["ref"] in problem_slugs]
        return sorted(items, key=lambda i: -i["priority"])

    def import_semester(self, path: str | Path) -> dict[str, int]:
        """Import subjects+topics from JSON or CSV.  Returns counts."""
        path = Path(path).expanduser()
        created = {"subjects": 0, "topics": 0}
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            entries = payload if isinstance(payload, list) else payload.get("subjects", [])
            for entry in entries:
                subject = self.add_subject(
                    entry["code"], entry["name"],
                    semester=entry.get("semester", ""), instructor=entry.get("instructor", ""),
                    credit_hours=int(entry.get("credit_hours", 3)),
                )
                created["subjects"] += 1
                for topic in entry.get("topics", []):
                    name = topic if isinstance(topic, str) else topic.get("name", "")
                    if name:
                        self.add_topic(subject["id"], name)
                        created["topics"] += 1
        elif path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if not row.get("code") or not row.get("name"):
                        continue
                    try:
                        subject = self.add_subject(
                            row["code"], row["subject"],
                            semester=row.get("semester", ""), instructor=row.get("instructor", ""),
                        )
                        created["subjects"] += 1
                    except StorageError:
                        subjects = [s for s in self.subjects(True) if s["code"] == row["code"]]
                        subject = subjects[0] if subjects else None
                    if subject and row.get("name"):
                        self.add_topic(subject["id"], row["name"])
                        created["topics"] += 1
        else:
            raise StorageError(f"Unsupported import format: {path.suffix}", path=str(path))
        return created

    # ------------------------------------------------------------------ detach
    @staticmethod
    def _detach_subject(subject: Any, mastered: int, total: int) -> dict[str, Any]:
        return {
            "id": subject.id, "code": subject.code, "name": subject.name,
            "semester": subject.semester, "instructor": subject.instructor,
            "credit_hours": subject.credit_hours, "color": subject.color,
            "archived": subject.archived, "mastered": mastered, "total": total,
            "progress": (mastered / total) if total else 0.0,
        }

    @staticmethod
    def _detach_topic(topic: Any) -> dict[str, Any]:
        return {
            "id": topic.id, "subject_id": topic.subject_id, "name": topic.name,
            "description": topic.description, "difficulty": topic.difficulty,
            "mastered": bool(topic.mastered),
            "subject_name": getattr(getattr(topic, "subject", None), "name", ""),
        }

    @staticmethod
    def _detach_goal(goal: Any) -> dict[str, Any]:
        return {
            "id": goal.id, "subject_id": goal.subject_id, "title": goal.title,
            "description": goal.description, "target_date": goal.target_date,
            "target_progress": goal.target_progress, "progress": goal.progress,
            "status": goal.status,
        }

    @staticmethod
    def _detach_achievement(row: Any) -> dict[str, Any]:
        return {
            "id": row.id, "code": row.code, "title": row.title,
            "description": row.description, "tier": row.tier, "points": row.points,
            "progress": row.progress, "unlocked_at": row.unlocked_at,
            "unlocked": row.unlocked_at is not None,
        }

    def _require_db(self) -> Any:
        db = self._db()
        if db is None:
            raise StorageError("Database is not available")
        return db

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


def _study_streak_at_least(days: int) -> Any:
    def check(state: dict[str, Any]) -> bool:
        return state["streak"] >= days

    return check


_CHECKS: dict[str, Any] = {
    "first-session": lambda s: s["total_seconds"] > 0,
    "studious-5h": lambda s: s["total_seconds"] >= 5 * 3600,
    "marathon-25h": lambda s: s["total_seconds"] >= 25 * 3600,
    "scholar-100h": lambda s: s["total_seconds"] >= 100 * 3600,
    "streak-3": _study_streak_at_least(3),
    "streak-7": _study_streak_at_least(7),
    "streak-30": _study_streak_at_least(30),
    "subject-mastered": lambda s: s["mastered_any"],
    "goal-crusher": lambda s: s["done_goals"] >= 1,
    "goal-setter": lambda s: s["active_goals"] >= 3,
    "polyglot-subjects": lambda s: s["subjects_studied"] >= 3,
    "deep-diver": lambda s: s["max_session"] >= 3 * 3600,
    "early-bird-week": lambda s: s["recent_days"] >= 5,
}


__all__ = ["LearningService"]
