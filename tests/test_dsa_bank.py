"""The DSA problem bank against independent reference solutions.

Every example and hidden case in ``modules/dsa/data/problem_bank.json`` is
run through the matching reference in ``tests/dsa_reference/solutions.py``
and compared with the judge's own rules (whitespace normalisation and the
problem's float tolerance).  The references also check every count line
against the number of values that follow it.

When this fails, fix the bank data, not the reference: the references follow
each statement's Input/Output sections literally.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from dsa_reference.solutions import SOLUTIONS, BankFormatError, _counted

from ecc.modules.dsa import problem_bank as bank
from ecc.modules.dsa.judge import outputs_match

SLUGS = [spec.slug for spec in bank.SEED_PROBLEMS]


def test_every_problem_has_a_reference():
    assert sorted(SOLUTIONS) == sorted(SLUGS)


def test_count_lines_are_checked():
    """A reference must reject a count that disagrees with its values."""
    assert _counted("3", "1 2 3") == [1, 2, 3]
    with pytest.raises(BankFormatError):
        _counted("3", "1 2")


@pytest.mark.slow
@pytest.mark.parametrize("slug", SLUGS)
def test_cases_match_reference(slug: str):
    spec = bank.spec_for(slug)
    solve = SOLUTIONS[slug]
    failures = []
    for case in spec.all_cases():
        try:
            got = solve(case.input)
        except BankFormatError as exc:
            failures.append(f"{case.name}: malformed input ({exc}): {case.input!r}")
            continue
        if not outputs_match(case.output, got, spec.float_tolerance):
            failures.append(f"{case.name}: expected {case.output!r}, reference gives {got!r}")
    assert not failures, f"{slug}:\n" + "\n".join(failures)


# ------------------------------------------------------------ refresh
SLUG = "sliding-window-maximum"  # its first example was wrong before the audit
STALE_OUTPUT = "3 3 5 5 6 7"


@pytest.fixture
def dsa(container, database):
    from ecc.modules.dsa.service import DSAService

    container.register(database, "database", replace=True)
    return DSAService(container, container.events)


def _make_stale(database) -> None:
    """Turn the seeded problem into what an older release would have left.

    An older seed wrote the wrong expected output and no ``bank_hash``; the
    user has since attempted the problem, saved a solution and added a case.
    """
    from ecc.data.models import DSAProblem, DSASolution, DSATestCase

    with database.session() as s:
        problem = s.query(DSAProblem).filter_by(slug=SLUG).one()
        problem.bank_hash = ""
        problem.statement = "stale statement"
        problem.examples = [{"input": "x", "output": STALE_OUTPUT, "explanation": ""}]
        problem.status = "attempted"
        problem.attempts = 3
        for case in s.query(DSATestCase).filter_by(problem_id=problem.id):
            case.expected_output = STALE_OUTPUT
        s.add(DSATestCase(problem_id=problem.id, name="mine", input_data="1\n7\n1\n",
                          expected_output="7", is_sample=False, hidden=False))
        s.add(DSASolution(problem_id=problem.id, language="python", code="print('mine')"))


def test_startup_refreshes_a_stale_problem_and_keeps_user_state(dsa, database):
    from ecc.data.models import DSAProblem, DSASolution, DSATestCase

    dsa.start()
    _make_stale(database)
    dsa.start()  # the next launch, with the corrected bank

    spec = bank.spec_for(SLUG)
    with database.session() as s:
        problem = s.query(DSAProblem).filter_by(slug=SLUG).one()
        assert problem.statement == spec.statement
        assert problem.examples == [e.to_dict() for e in spec.examples]
        assert problem.bank_hash == bank.bank_hash(spec)
        # user state survives
        assert (problem.status, problem.attempts) == ("attempted", 3)
        assert s.query(DSASolution).filter_by(problem_id=problem.id).count() == 1
        cases = s.query(DSATestCase).filter_by(problem_id=problem.id).order_by(DSATestCase.id).all()
        mine = [c for c in cases if c.name == "mine"]
        assert len(mine) == 1 and not mine[0].from_bank
        shipped = [(c.name, c.input_data, c.expected_output) for c in cases if c.from_bank]
        assert shipped == [(c.name, c.input, c.output) for c in spec.all_cases()]
        assert STALE_OUTPUT not in {c.expected_output for c in cases}


def test_startup_leaves_current_problems_alone(dsa, database):
    from ecc.modules.dsa.problem_bank import seed

    dsa.start()
    with database.session() as s:
        counts = seed(s)
    assert counts["problems"] == counts["refreshed"] == counts["test_cases"] == 0


def test_migration_marks_legacy_seeded_cases_as_bank_owned(ecc_home):
    """Rows written before ``from_bank`` existed are classified by their shape."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    from ecc.data.db import Database

    root = Path(__file__).resolve().parents[1] / "src" / "ecc" / "data" / "migrations"
    db = Database(ecc_home / "legacy.db")
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root))
    config.set_main_option("sqlalchemy.url", db.url)
    config.attributes["configure_logger"] = False
    command.upgrade(config, "0001_baseline")

    with db.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO dsa_problem (id, title, slug, statement, difficulty, status, platform,"
            " link, constraints, examples, hints, tags, time_limit_ms, attempts, solves,"
            " external_id, created_at, updated_at)"
            " VALUES (1, 'T', 't', '', 1, 'unsolved', 'local', '', '', '[]', '[]', '[]',"
            " 2000, 0, 0, '', 0, 0)"
        ))
        for name, sample, hidden, weight in [
            ("sample 1", 1, 0, 1.0),  # seeded example
            ("edge", 0, 1, 2.0),  # seeded hidden case
            ("mine", 0, 0, 1.0),  # DSAService.add_test_case defaults
        ]:
            conn.execute(text(
                "INSERT INTO dsa_test_case (problem_id, name, input_data, expected_output,"
                " is_sample, hidden, weight, created_at, updated_at)"
                " VALUES (1, :n, '', '', :s, :h, :w, 0, 0)"
            ), {"n": name, "s": sample, "h": hidden, "w": weight})

    command.upgrade(config, "head")
    with db.engine.connect() as conn:
        rows = dict(conn.execute(text("SELECT name, from_bank FROM dsa_test_case")).all())
        hashes = conn.execute(text("SELECT bank_hash FROM dsa_problem")).scalars().all()
    db.dispose()
    assert rows == {"sample 1": 1, "edge": 1, "mine": 0}
    assert hashes == [""]  # so the next start-up refreshes it
