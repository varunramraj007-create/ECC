"""The shipped DSA problem bank: topics, statements, examples and test cases.

The data itself lives in ``data/problem_bank.json``; this module loads it into
frozen dataclasses and holds the functions that move it in and out of the
database.  It imports no Qt and no other module's service, so it is usable from a
script, a migration or a test.

Judging convention
------------------
A problem is judged as a **stdin/stdout program**, not as a LeetCode-style
function signature.  That keeps one contract for every language the execution
engine can run:

* each test case's ``input_data`` is written verbatim to the program's stdin;
* the program writes its answer to stdout and nothing else;
* the harness normalises whitespace and compares.

Two output styles are accepted on the way back in (see
:mod:`ecc.modules.dsa.judge`): a JSON object with an ``output``/``result``/``answer``
key, or plain text.  Plain text is the default because it is what a beginner
writes first.

Accuracy matters more than size here: a wrong expected output teaches the wrong
lesson.  Every example and every hidden case below was written to be correct for
the stated input format, which is always spelled out in the ``Input``/``Output``
section of the statement.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

#: Returned by :func:`seed` when nothing new was written.
EMPTY_COUNTS: dict[str, int] = {"topics": 0, "problems": 0, "refreshed": 0, "test_cases": 0}


# ======================================================================
# Data shapes
# ======================================================================


@dataclass(frozen=True)
class TopicSpec:
    """One DSA topic (a family of problems)."""

    name: str
    slug: str
    category: str
    color: str
    description: str = ""
    difficulty_weight: int = 1
    icon: str = ""


@dataclass(frozen=True)
class Example:
    """A worked example shown in the problem statement."""

    input: str
    output: str
    explanation: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"input": self.input, "output": self.output, "explanation": self.explanation}


@dataclass(frozen=True)
class CaseSpec:
    """A hidden test case: same shape as an example, not shown in the UI."""

    name: str
    input: str
    output: str
    hidden: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "input": self.input, "output": self.output, "hidden": self.hidden}


@dataclass(frozen=True)
class ProblemSpec:
    """Everything needed to create one ``dsa_problem`` row and its cases."""

    title: str
    slug: str
    topic: str
    difficulty: int
    statement: str
    constraints: str = ""
    examples: tuple[Example, ...] = ()
    hints: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    time_limit_ms: int = 2000
    external_id: str = ""
    link: str = ""
    float_tolerance: float = 0.0
    cases: tuple[CaseSpec, ...] = ()

    def visible_cases(self) -> tuple[CaseSpec, ...]:
        """The examples, promoted to sample (non-hidden) test cases."""
        return tuple(
            CaseSpec(
                name=f"sample {index}",
                input=example.input,
                output=example.output,
                hidden=False,
            )
            for index, example in enumerate(self.examples, start=1)
        )

    def all_cases(self) -> tuple[CaseSpec, ...]:
        """Every test case, samples first."""
        return self.visible_cases() + tuple(self.cases)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable form, used by :func:`export_problems`."""
        return {
            "title": self.title,
            "slug": self.slug,
            "topic": self.topic,
            "difficulty": self.difficulty,
            "statement": self.statement,
            "constraints": self.constraints,
            "examples": [example.to_dict() for example in self.examples],
            "hints": list(self.hints),
            "tags": list(self.tags),
            "time_limit_ms": self.time_limit_ms,
            "external_id": self.external_id,
            "link": self.link,
            "float_tolerance": self.float_tolerance,
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ProblemSpec:
        """Rebuild a spec from :meth:`to_dict` output or an imported JSON file."""
        missing = [key for key in ("title", "slug", "statement") if not payload.get(key)]
        if missing:
            raise StorageError(
                f"Problem payload is missing {', '.join(missing)}", slug=str(payload.get("slug", ""))
            )
        difficulty = int(payload.get("difficulty") or 3)
        difficulty = max(1, min(5, difficulty))
        return cls(
            title=str(payload["title"]),
            slug=str(payload["slug"]),
            topic=str(payload.get("topic") or "arrays"),
            difficulty=difficulty,
            statement=str(payload["statement"]),
            constraints=str(payload.get("constraints") or ""),
            examples=tuple(
                Example(
                    input=str(item.get("input", "")),
                    output=str(item.get("output", "")),
                    explanation=str(item.get("explanation", "")),
                )
                for item in payload.get("examples") or ()
            ),
            hints=tuple(str(hint) for hint in payload.get("hints") or ()),
            tags=tuple(str(tag) for tag in payload.get("tags") or ()),
            time_limit_ms=int(payload.get("time_limit_ms") or 2000),
            external_id=str(payload.get("external_id") or ""),
            link=str(payload.get("link") or ""),
            float_tolerance=float(payload.get("float_tolerance") or 0.0),
            cases=tuple(
                CaseSpec(
                    name=str(item.get("name") or f"case {index}"),
                    input=str(item.get("input", "")),
                    output=str(item.get("output", "")),
                    hidden=bool(item.get("hidden", True)),
                )
                for index, item in enumerate(payload.get("cases") or (), start=1)
            ),
        )


def E(input_text: str, output_text: str, explanation: str = "") -> Example:
    """Short constructor for an :class:`Example`."""
    return Example(input=input_text, output=output_text, explanation=explanation)


def C(name: str, input_text: str, output_text: str, hidden: bool = True) -> CaseSpec:
    """Short constructor for a :class:`CaseSpec`."""
    return CaseSpec(name=name, input=input_text, output=output_text, hidden=hidden)


# ======================================================================
# Topics and problems (data lives in data/problem_bank.json)
# ======================================================================

#: The shipped bank.  Kept as JSON rather than Python literals so the data can
#: be read, diffed and corrected without touching code; the module still
#: exposes the same immutable tuples of frozen dataclasses.
BANK_FILE = Path(__file__).with_name("data") / "problem_bank.json"


def _load_bank(path: Path = BANK_FILE) -> tuple[tuple[TopicSpec, ...], tuple[ProblemSpec, ...]]:
    """Read the shipped topics and problems.  Raises if the file is missing or invalid."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StorageError(f"Cannot read the DSA problem bank: {exc}", path=str(path)) from exc
    topics = tuple(TopicSpec(**item) for item in payload["topics"])
    problems = tuple(ProblemSpec.from_dict(item) for item in payload["problems"])
    return topics, problems


SEED_TOPICS, SEED_PROBLEMS = _load_bank()


#: Slug index for the shipped bank, built once at import time.
_BY_SLUG: dict[str, ProblemSpec] = {spec.slug: spec for spec in SEED_PROBLEMS}


# ======================================================================
# Database seeding
# ======================================================================


def bank_hash(spec: ProblemSpec) -> str:
    """A fingerprint of everything :func:`seed` writes for *spec*.

    Stored on the problem row as ``bank_hash``; when the shipped entry changes
    (a corrected statement, example or test case) the fingerprint changes and
    the next start-up refreshes the row.
    """
    payload = json.dumps(spec.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seed(session: Any, *, replace: bool = False) -> dict[str, int]:
    """Insert the shipped topics, problems and test cases into an open session.

    Safe to call on every start-up.  A missing problem is inserted.  An existing
    problem whose stored ``bank_hash`` differs from the shipped entry's (or every
    existing problem, with ``replace=True``) is refreshed: its statement,
    examples and other shipped text are rewritten and its bank-owned test cases
    replaced.  That is how a bank fix reaches users who seeded an older copy.

    A refresh never touches what belongs to the user: status, attempts, solve
    counts, solutions, test results and any test case they added themselves.
    Topics are only inserted, unless ``replace=True``.

    Returns counts of what was written, keyed ``topics``, ``problems`` (new),
    ``refreshed`` (existing problems rewritten) and ``test_cases``.
    """
    from ecc.data.models import DSAProblem, DSATestCase, DSATopic
    from ecc.data.repositories.base import BaseRepository

    counts = dict(EMPTY_COUNTS)
    topics = BaseRepository(DSATopic, session)
    problems = BaseRepository(DSAProblem, session)
    cases_repo = BaseRepository(DSATestCase, session)

    # Topics first: problems reference them.
    for spec in SEED_TOPICS:
        existing = topics.find_one(slug=spec.slug)
        if existing is None:
            topics.add(
                DSATopic(
                    slug=spec.slug,
                    name=spec.name,
                    category=spec.category,
                    description=spec.description,
                    icon=spec.icon,
                    difficulty_weight=spec.difficulty_weight,
                )
            )
            counts["topics"] += 1
        elif replace:
            existing.name = spec.name
            existing.category = spec.category
            existing.description = spec.description
            counts["topics"] += 1

    topic_ids = {row.slug: row.id for row in topics.find_all()}

    for spec in SEED_PROBLEMS:
        digest = bank_hash(spec)
        existing = problems.find_one(slug=spec.slug)
        if existing is None:
            problem = DSAProblem(
                slug=spec.slug,
                title=spec.title,
                topic_id=topic_ids.get(spec.topic),
                difficulty=spec.difficulty,
                statement=spec.statement,
                constraints=spec.constraints,
                examples=[example.to_dict() for example in spec.examples],
                hints=list(spec.hints),
                tags=list(spec.tags),
                time_limit_ms=spec.time_limit_ms,
                external_id=spec.external_id,
                link=spec.link,
                platform="local",
                status="unsolved",
                bank_hash=digest,
            )
            problems.add(problem)
            counts["problems"] += 1
            _seed_cases(cases_repo, problem, spec, counts)
        elif replace or existing.bank_hash != digest:
            _refresh_problem(session, cases_repo, existing, spec, topic_ids.get(spec.topic), counts)
            existing.bank_hash = digest
            counts["refreshed"] += 1

    _log.info(
        "dsa.bank_seeded topics=%d problems=%d refreshed=%d test_cases=%d",
        counts["topics"], counts["problems"], counts["refreshed"], counts["test_cases"],
    )
    return counts


def _refresh_problem(
    session: Any,
    repo: Any,
    problem: Any,
    spec: ProblemSpec,
    topic_id: int | None,
    counts: dict[str, int],
) -> None:
    """Rewrite a stored problem's shipped content from *spec*, keeping user state.

    Only the cases the bank wrote (``from_bank``) are replaced.  Test results
    refer to cases by name, not by row, so replacing rows orphans nothing.
    """
    from sqlalchemy import delete

    from ecc.data.models import DSATestCase

    problem.title = spec.title
    problem.topic_id = topic_id
    problem.difficulty = spec.difficulty
    problem.statement = spec.statement
    problem.constraints = spec.constraints
    problem.examples = [example.to_dict() for example in spec.examples]
    problem.hints = list(spec.hints)
    problem.tags = list(spec.tags)
    problem.time_limit_ms = spec.time_limit_ms
    problem.external_id = spec.external_id
    problem.link = spec.link
    session.execute(
        delete(DSATestCase).where(
            DSATestCase.problem_id == problem.id, DSATestCase.from_bank.is_(True)
        )
    )
    _seed_cases(repo, problem, spec, counts)


def _seed_cases(repo: Any, problem: Any, spec: ProblemSpec, counts: dict[str, int]) -> None:
    """Attach the spec's cases to a freshly created problem row."""
    from ecc.data.models import DSATestCase

    for case in spec.all_cases():
        repo.add(
            DSATestCase(
                problem_id=problem.id,
                name=case.name,
                input_data=case.input,
                expected_output=case.output,
                is_sample=not case.hidden,
                hidden=case.hidden,
                weight=1.0 if not case.hidden else 2.0,
                from_bank=True,
            )
        )
        counts["test_cases"] += 1


# ======================================================================
# Import / export
# ======================================================================


def import_problems(
    json_path: str | Path,
    session: Any = None,
    *,
    replace: bool = False,
) -> dict[str, int]:
    """Load problems from a JSON file and add them to the bank.

    The file is a list of problem objects in the shape produced by
    :meth:`ProblemSpec.to_dict`, or an object with a ``"problems"`` key.  Unknown
    slugs are skipped when ``replace`` is false, which makes re-importing the
    same file harmless.

    When no *session* is given the process-wide database singleton is used, so
    the one-argument call works from a script.
    """
    path = Path(json_path).expanduser()
    try:
        raw = json.loads(path.read_text("utf-8"))
    except FileNotFoundError as exc:
        raise StorageError(f"No such problem file: {path}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise StorageError(f"{path} is not valid JSON: {exc}", path=str(path)) from exc
    except OSError as exc:
        raise StorageError(f"Cannot read {path}: {exc}", path=str(path)) from exc

    items = raw.get("problems") if isinstance(raw, Mapping) else raw
    if not isinstance(items, Sequence):
        raise StorageError(
            f"{path} must hold a list of problems or an object with a 'problems' key",
            path=str(path),
        )

    specs = [ProblemSpec.from_dict(item) for item in items if isinstance(item, Mapping)]
    _log.info("dsa.problems_imported file=%s problems=%d", path.name, len(specs))

    if session is not None:
        _insert_specs(session, specs, replace=replace)
    else:
        with _default_database().session() as owned:
            _insert_specs(owned, specs, replace=replace)
    return {"problems": len(specs)}


def _insert_specs(session: Any, specs: Sequence[ProblemSpec], *, replace: bool) -> None:
    """Persist specs and their cases, creating missing topics on the fly."""
    from ecc.data.models import DSAProblem, DSATestCase, DSATopic
    from ecc.data.repositories.base import BaseRepository

    topics = BaseRepository(DSATopic, session)
    problems = BaseRepository(DSAProblem, session)
    cases = BaseRepository(DSATestCase, session)

    topic_ids = {
        row.slug: row.id for row in topics.find_all()
    }
    for spec in specs:
        slug = spec.topic
        if slug not in topic_ids:
            row = topics.add(DSATopic(slug=slug, name=slug.replace("-", " ").title()))
            topic_ids[slug] = row.id
        row = problems.find_one(slug=spec.slug)
        if row is None:
            row = problems.add(
                DSAProblem(
                    slug=spec.slug,
                    title=spec.title,
                    topic_id=topic_ids.get(spec.topic),
                    difficulty=spec.difficulty,
                    statement=spec.statement,
                    constraints=spec.constraints,
                    examples=[example.to_dict() for example in spec.examples],
                    hints=list(spec.hints),
                    tags=list(spec.tags),
                    time_limit_ms=spec.time_limit_ms,
                    external_id=spec.external_id,
                    link=spec.link,
                    platform="local",
                    status="unsolved",
                )
            )
        elif replace:
            row.title = spec.title
            row.topic_id = topic_ids.get(spec.topic)
            row.difficulty = spec.difficulty
            row.statement = spec.statement
            row.constraints = spec.constraints
            row.examples = [example.to_dict() for example in spec.examples]
            row.hints = list(spec.hints)
            row.tags = list(spec.tags)
            row.time_limit_ms = spec.time_limit_ms
        if row is None:  # pragma: no cover - add() always returns the row
            continue
        for case in spec.all_cases():
            cases.add(
                DSATestCase(
                    problem_id=row.id,
                    name=case.name,
                    input_data=case.input,
                    expected_output=case.output,
                    is_sample=not case.hidden,
                    hidden=case.hidden,
                    weight=1.0 if not case.hidden else 2.0,
                )
            )


def export_problems(
    path: str | Path,
    filters: Mapping[str, Any] | None = None,
    session: Any = None,
) -> int:
    """Write the bank to a JSON file and return how many problems were written.

    *filters* accepts the same keys as :meth:`DSAService.problems`: ``topic``,
    ``difficulty``, ``status``, ``search`` and ``solved`` (a bool).
    """
    if session is not None:
        rows = _filtered_rows(session, filters or {})
        payload = _payload(rows)
    else:
        with _default_database().session() as owned:
            payload = _payload(_filtered_rows(owned, filters or {}))

    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log.info("dsa.problems_exported path=%s problems=%d", target.name, len(payload["problems"]))
    return len(payload["problems"])


def _filtered_rows(session: Any, filters: Mapping[str, Any]) -> list[Any]:
    from ecc.data.repositories.learning import DSAStore

    return DSAStore(session).listing(
        topic=str(filters.get("topic") or ""),
        difficulty=filters.get("difficulty"),
        status=str(filters.get("status") or ""),
        search=str(filters.get("search") or ""),
        limit=int(filters.get("limit") or 1000),
        offset=int(filters.get("offset") or 0),
    )


def _payload(rows: Iterable[Any]) -> dict[str, Any]:
    problems: list[dict[str, Any]] = []
    for row in rows:
        spec = _BY_SLUG.get(row.slug)
        problems.append(
            {
                "title": row.title,
                "slug": row.slug,
                "topic": row.topic.slug if getattr(row, "topic", None) is not None else "arrays",
                "difficulty": row.difficulty,
                "statement": row.statement,
                "constraints": row.constraints or "",
                "examples": list(row.examples or []),
                "hints": list(row.hints or []),
                "tags": list(row.tags or []),
                "time_limit_ms": row.time_limit_ms,
                "external_id": row.external_id or "",
                "link": row.link or "",
                "cases": [
                    {"name": case.name, "input": case.input_data, "output": case.expected_output,
                     "hidden": bool(case.hidden)}
                    for case in (spec.cases if spec is not None else ())
                ],
            }
        )
    return {"version": 1, "problems": problems}


def _default_database() -> Any:
    """The process-wide database, used when no session was supplied."""
    from ecc.data.db import db as default_db

    return default_db


# ======================================================================
# Lookup helpers (used by the judge and the service)
# ======================================================================


def spec_for(slug: str) -> ProblemSpec | None:
    """The shipped spec for *slug*, or ``None`` for a user-added problem."""
    return _BY_SLUG.get(slug)


def slug_of(problem: Any) -> str:
    """Best-effort slug for a problem row, spec or string."""
    if isinstance(problem, str):
        return problem
    if isinstance(problem, ProblemSpec):
        return problem.slug
    slug = getattr(problem, "slug", "")
    if slug:
        return str(slug)
    return str(getattr(problem, "title", ""))


def all_specs() -> tuple[ProblemSpec, ...]:
    """Every shipped problem spec."""
    return SEED_PROBLEMS


def field_sizes() -> dict[str, int]:
    """Diagnostics: how many problems, cases and topics ship."""
    return {
        "topics": len(SEED_TOPICS),
        "problems": len(SEED_PROBLEMS),
        "test_cases": sum(len(spec.all_cases()) for spec in SEED_PROBLEMS),
    }


def hidden_cases(slug: str) -> tuple[CaseSpec, ...]:
    """The hidden cases for one shipped problem."""
    spec = _BY_SLUG.get(slug)
    return tuple(spec.cases) if spec is not None else ()


def by_topic() -> dict[str, list[ProblemSpec]]:
    """Shipped problems grouped by topic slug."""
    grouped: dict[str, list[ProblemSpec]] = {}
    for spec in SEED_PROBLEMS:
        grouped.setdefault(spec.topic, []).append(spec)
    return grouped


__all__ = [
    "C",
    "EMPTY_COUNTS",
    "bank_hash",
    "E",
    "SEED_PROBLEMS",
    "SEED_TOPICS",
    "CaseSpec",
    "Example",
    "ProblemSpec",
    "TopicSpec",
    "all_specs",
    "by_topic",
    "export_problems",
    "field_sizes",
    "hidden_cases",
    "import_problems",
    "seed",
    "slug_of",
    "spec_for",
]