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
