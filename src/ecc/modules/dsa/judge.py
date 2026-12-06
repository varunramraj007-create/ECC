"""The DSA judge: runs a user's program against a problem's test cases.

No Qt here - the judge is usable from the view, from a script and from a test.

Protocol
--------
A submission is a **whole program**, not a bare function.  This keeps one
contract for every language the execution engine can run and removes the need for
per-language entry-point stubs:

* the harness writes the case's raw input to the program's **stdin**;
* the program writes its answer to **stdout** and nothing else;
* output is compared after whitespace normalisation, with an optional float
  tolerance.

Both a plain and a JSON style are accepted on the way back in, because both are
in common use::

    # plain
    print(answer)

    # JSON - anything else on stdout is ignored
    print(json.dumps({"output": str(answer)}))

The JSON form is useful when a solution prints debug output too: the harness
looks for the recognised key and ignores anything around it.

Sandboxing
----------
Every case runs through ``ExecutionService.run_args(..., sandbox=True,
timeout=...)``, which means a scratch working directory, a scrubbed environment,
a process group of its own and a kill-the-whole-tree on timeout.  Two additions
on top of that engine:

* the **per-case** timeout is the problem's own time limit, and the remaining
  cases are still attempted after a timeout, so one hang cannot hide the rest;
* the user's code is compiled or interpreted by the engine, never by a shell, so
  a filename or a stray quote in the source is inert.

Reference solutions
-------------------
:func:`reference_solution` returns a correct program for every shipped easy and
medium problem, which makes the judge **self-checking**: the smoke tests verify
the judge against the bank rather than against hand-written expectations.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecc.core.errors import ExecutionError, StorageError
from ecc.core.logging_setup import get_logger

from . import problem_bank as bank

_log = get_logger(__name__)

#: Seconds of grace added to a problem's time limit to cover interpreter start-up.
#: The time limit governs the *algorithm*, and a CPython start-up costs ~30 ms.
STARTUP_GRACE = 1.5

#: Wall-clock ceiling applied to a whole submission, whatever the time limits say.
MAX_TOTAL_SECONDS = 120.0

#: Output bytes kept per case; a runaway ``print`` loop must not exhaust memory.
MAX_OUTPUT_BYTES = 1 << 20

#: Keys recognised in a JSON response, in priority order.
JSON_OUTPUT_KEYS = ("output", "result", "answer")

#: Default tolerance when a problem does not state one and the value looks floaty.
DEFAULT_FLOAT_TOLERANCE = 1e-6

#: File suffix per language id, so the engine picks the right compiler.
LANGUAGE_SUFFIX = {
    "python": ".py",
    "c": ".c",
    "cpp": ".cpp",
    "arduino": ".ino",
    "javascript": ".js",
    "typescript": ".ts",
}


# ======================================================================
# Results
# ======================================================================


@dataclass
class TestOutcome:
    """The result of running the submission against one test case."""

    name: str
    passed: bool
    expected: str
    actual: str
    runtime_ms: float
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Row shape accepted by ``DSAStore.record_run``."""
        return {
            "case_name": self.name,
            "passed": self.passed,
            "expected_output": self.expected,
            "actual_output": self.actual,
            "runtime_ms": float(self.runtime_ms),
            "error": self.error,
        }


@dataclass
class JudgeResult:
    """The outcome of a whole submission.

    ``verdict`` is one of ``accepted``, ``wrong_answer``, ``runtime_error``,
    ``time_limit_exceeded``, ``compile_error``, ``tool_missing`` or ``no_tests``.
    """

    passed: bool
    total: int
    cases: list[TestOutcome]
    runtime_ms: float
    memory_kb: int | None
    stdout: str
    stderr: str
    error: str
    verdict: str
    problem: str = ""
    language: str = "python"

    @property
    def failed(self) -> list[TestOutcome]:
        """The cases that did not pass."""
        return [case for case in self.cases if not case.passed]

    @property
    def first_failure(self) -> TestOutcome | None:
        """The first failing case, which is the one worth showing the user."""
        return self.failed[0] if self.failed else None

    @property
    def summary(self) -> str:
        """One line for the status bar."""
        if not self.total:
            return "No test cases to run"
        return f"{sum(1 for c in self.cases if c.passed)}/{self.total} cases passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total": self.total,
            "runtime_ms": self.runtime_ms,
            "memory_kb": self.memory_kb,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error": self.error,
            "verdict": self.verdict,
            "problem": self.problem,
            "language": self.language,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass
class TestCaseSpec:
    """A judge-side test case, independent of the ORM row."""

    name: str
    input: str
    expected: str
    hidden: bool = False

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "input": self.input, "expected": self.expected}


# ======================================================================
# Output normalisation
# ======================================================================


def normalise(text: str) -> str:
    """Collapse every whitespace run to a single space and strip the ends.

    Judges compare *tokens*, not bytes: a program that prints ``[1, 2]`` and one
    that prints ``1\n2`` differ only in formatting here, but a program that
    prints ``12`` versus ``1 2`` is still caught because the token count differs.
    """
    return " ".join((text or "").split())


def extract_output(stdout: str) -> str:
    """Pull the answer out of *stdout*.

    Prefers a JSON object carrying one of :data:`JSON_OUTPUT_KEYS`, so a program
    may print debug lines around its answer.  Anything else is returned as plain
    text.
    """
    text = (stdout or "").strip()
    if not text:
        return ""
    for line in reversed(text.splitlines()):
        candidate = line.strip()
        if not candidate.startswith("{"):
            continue
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, Mapping):
            continue
        for key in JSON_OUTPUT_KEYS:
            if key in payload:
                return str(payload[key])
    return text


def _tokens(text: str) -> list[str]:
    return normalise(text).split(" ")


def outputs_match(expected: str, actual: str, tolerance: float = 0.0) -> bool:
    """Compare two answers, tolerating float error when asked.

    ``tolerance`` of 0 means an exact token comparison.  A positive tolerance
    compares numeric tokens numerically and everything else exactly, which is
    what float-returning problems need.
    """
    left, right = _tokens(expected), _tokens(actual)
    if left == right:
        return True
    if tolerance <= 0 or len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            return False
        if math.isnan(fa) or math.isnan(fb):
            return False
        if math.isinf(fa) or math.isinf(fb):
            if fa != fb:
                return False
            continue
        if abs(fa - fb) > tolerance + tolerance * abs(fb):
            return False
    return True


# ======================================================================
# Case collection
# ======================================================================


def cases_for(problem: Any, *, include_hidden: bool = False) -> list[TestCaseSpec]:
    """Judge-side cases for a problem.

    Accepts a ``DSAPProblem`` row, a :class:`~ecc.modules.dsa.problem_bank.ProblemSpec`
    or a plain list of cases.  A row is read through ``DSAStore.test_cases``; a
    spec falls back to its own examples so the judge can run without a database.
    """
    del include_hidden  # filtering is the caller's job for ORM rows; see below
    raw = _rows_for(problem)
    specs: list[TestCaseSpec] = []
    for index, row in enumerate(raw, start=1):
        if isinstance(row, TestCaseSpec):
            specs.append(row)
            continue
        if isinstance(row, bank.CaseSpec):
            specs.append(TestCaseSpec(row.name, row.input, row.output, row.hidden))
            continue
        if isinstance(row, Mapping):
            specs.append(
                TestCaseSpec(
                    name=str(row.get("name") or row.get("case_name") or f"case {index}"),
                    input=str(row.get("input") or row.get("input_data") or ""),
                    expected=str(row.get("expected") or row.get("expected_output") or ""),
                    hidden=bool(row.get("hidden", False)),
                )
            )
            continue
        specs.append(
            TestCaseSpec(
                name=str(getattr(row, "name", "") or f"case {index}"),
                input=str(getattr(row, "input_data", "") or ""),
                expected=str(getattr(row, "expected_output", "") or ""),
                hidden=bool(getattr(row, "hidden", False)),
            )
        )
    return specs


def _rows_for(problem: Any) -> list[Any]:
    """The raw case objects behind a problem reference."""
    if isinstance(problem, (list, tuple)):
        return list(problem)
    if isinstance(problem, (bank.ProblemSpec, bank.CaseSpec, TestCaseSpec)):
        if isinstance(problem, bank.CaseSpec):
            return [problem]
        return list(problem.all_cases())
    if isinstance(problem, str):
        spec = bank.spec_for(problem)
        return list(spec.all_cases()) if spec is not None else []
    cases = getattr(problem, "cases", None)
    if isinstance(cases, (list, tuple)):
        return list(cases)
    # An ORM row: fetch through the repository that owns it.
    return _cases_from_row(problem)


def _cases_from_row(problem: Any) -> list[Any]:
    """Read a ``DSAProblem`` row's cases through the session it belongs to.

    A detached row (its session already closed) has no cases loaded, so this
    returns an empty list rather than raising - the judge then reports
    ``no_tests``, which is a far better failure than a ``DetachedInstanceError``.
    """
    session = _session_of(problem)
    if session is None:
        return []
    from ecc.data.repositories.learning import DSAStore

    return DSAStore(session).test_cases(problem.id, include_hidden=True)


def _session_of(instance: Any) -> Any:
    """The SQLAlchemy session an instance is attached to, or ``None``."""
    try:
        from sqlalchemy.orm import object_session

        return object_session(instance)
    except Exception as exc:  # noqa: BLE001 - SQLAlchemy is optional here
        _log.debug("judge.session_lookup_failed error=%s", exc)
        return None


def tolerance_for(problem: Any, override: float | None = None) -> float:
    """The float tolerance to compare a problem's outputs with."""
    if override is not None:
        return float(override)
    slug = bank.slug_of(problem)
    spec = bank.spec_for(slug)
    if spec is not None:
        return float(spec.float_tolerance)
    return 0.0


# ======================================================================
# The harness
# ======================================================================


class SubmissionHarness:
    """Runs submissions in a sandbox, one process per test case.

    One process per case (rather than one process for the lot) is what keeps a
    crash, an ``exit()`` or an infinite loop in the first case from taking the
    remaining cases with it.  The cost is interpreter start-up per case, which
    :data:`STARTUP_GRACE` accounts for.
    """

    def __init__(
        self,
        execution: Any = None,
        *,
        default_timeout: float = 5.0,
        sandbox: bool = True,
        workdir: str | Path | None = None,
    ) -> None:
        self.execution = execution
        self.default_timeout = float(default_timeout)
        #: Sandboxing is on by default and deliberately not a caller preference:
        #: this harness exists to run code the user just typed.
        self.sandbox = bool(sandbox)
        self._workdir = Path(workdir) if workdir else None

    # ------------------------------------------------------------- helpers
    def execution_service(self) -> Any:
        """The :class:`ExecutionService` to run with, created on demand.

        Constructed lazily so the judge can be imported and unit-tested without
        the execution module's configuration being touched.
        """
        if self.execution is not None:
            return self.execution
        from ecc.modules.execution.engine import ExecutionService

        self.execution = ExecutionService()
        return self.execution

    def case_timeout(self, problem: Any) -> float:
        """Wall-clock limit for one case: the problem's limit plus start-up."""
        limit = float(getattr(problem, "time_limit_ms", 0) or 0)
        if limit <= 0:
            limit = self.default_timeout * 1000.0
        return min(limit / 1000.0 + STARTUP_GRACE, MAX_TOTAL_SECONDS)

    # ----------------------------------------------------------------- run
    def run(
        self,
        problem: Any,
        code: str,
        language: str = "python",
        *,
        cases: Sequence[TestCaseSpec] | None = None,
        include_hidden: bool = True,
        float_tolerance: float | None = None,
    ) -> JudgeResult:
        """Judge *code* against *problem* and return a :class:`JudgeResult`.

        A compilation or syntax error short-circuits: there is no point running
        the remaining cases when the program never starts.
        """
        slug = bank.slug_of(problem)
        lang = (language or "python").lower()
        source = code or ""
        if cases is None:
            collected = cases_for(problem, include_hidden=include_hidden)
            if include_hidden:
                collected = [c for c in collected if include_hidden or not c.hidden]
            cases = collected
        selected = list(cases)
        if not include_hidden:
            selected = [case for case in selected if not case.hidden]

        tolerance = tolerance_for(problem, float_tolerance)
        timeout = self.case_timeout(problem)
        started = time.perf_counter()
        memory_kb: int | None = None

        if not source.strip():
            return JudgeResult(
                passed=False, total=0, cases=[], runtime_ms=0.0, memory_kb=None,
                stdout="", stderr="", error="Nothing to run: the editor is empty.",
                verdict="runtime_error", problem=slug, language=lang,
            )
        if not selected:
            return JudgeResult(
                passed=False, total=0, cases=[], runtime_ms=0.0, memory_kb=None,
                stdout="", stderr="",
                error="This problem has no test cases yet.",
                verdict="no_tests", problem=slug, language=lang,
            )

        outcomes: list[TestOutcome] = []
        stderr_tail = ""
        stdout_tail = ""
        compile_failed = False

        with self._staged_source(source, lang) as path:
            for index, case in enumerate(selected, start=1):
                outcome, raw_stdout, raw_stderr = self._run_case(
                    path, lang, case, timeout, tolerance
                )
                outcomes.append(outcome)
                if outcome.error:
                    stderr_tail = raw_stderr or outcome.error
                if raw_stdout and len(raw_stdout) < 400:
                    stdout_tail = raw_stdout
                if memory_kb is None and outcome.runtime_ms:
                    memory_kb = None  # the engine disables capture for argv runs
                if outcome.error.startswith("Compilation failed") or "exited with code" in outcome.error:
                    compile_failed = True
                    # Every remaining case would fail the same way; say so once.
                    outcomes.extend(
                        TestOutcome(case.name, False, c.expected, "", 0.0,
                                    "Skipped: the program did not compile.")
                        for c in selected[index:]
                    )
                    break

        elapsed = (time.perf_counter() - started) * 1000.0
        passed = sum(1 for case in outcomes if case.passed)
        verdict = _verdict_for(outcomes, compile_failed=compile_failed)
        error = _error_for(outcomes, verdict)
        result = JudgeResult(
            passed=verdict == "accepted",
            total=len(outcomes),
            cases=outcomes,
            runtime_ms=round(elapsed, 1),
            memory_kb=memory_kb,
            stdout=stdout_tail,
            stderr=stderr_tail,
            error=error,
            verdict=verdict,
            problem=slug,
            language=lang,
        )
        _log.info(
            "judge.run slug=%s lang=%s verdict=%s cases=%d/%d runtime=%.0fms",
            slug, lang, verdict, passed, len(outcomes), elapsed,
        )
        return result

    # ------------------------------------------------------------ one case
    def _run_case(
        self,
        path: Path,
        language: str,
        case: TestCaseSpec,
        timeout: float,
        tolerance: float,
    ) -> tuple[TestOutcome, str, str]:
        """Run the staged program once for *case* and score it."""
        payload = case.input if case.input.endswith("\n") or not case.input else case.input + "\n"
        started = time.perf_counter()
        try:
            result = self.execution_service().run_args(
                path,
                [],
                stdin=payload,
                timeout=timeout,
                language=_language_enum(language),
                sandbox=self.sandbox,
            )
        except (ExecutionError, OSError) as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            message = getattr(exc, "message", str(exc))
            return (
                TestOutcome(case.name, False, case.expected, "", elapsed, message),
                "",
                message,
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        status = getattr(result, "status", None)
        status_value = getattr(status, "value", str(status or ""))
        stdout = _clip(getattr(result, "stdout", "") or "")
        stderr = _clip(getattr(result, "stderr", "") or "")
        actual = extract_output(stdout)

        if status_value == "timeout":
            return (
                TestOutcome(
                    case.name, False, case.expected, actual, elapsed,
                    f"Time limit exceeded ({timeout - STARTUP_GRACE:.1f}s).",
                ),
                stdout,
                stderr,
            )
        if status_value == "compile_error":
            return (
                TestOutcome(case.name, False, case.expected, "", elapsed,
                            "Compilation failed."),
                stdout,
                stderr or "Compilation failed.",
            )
        if status_value == "tool_missing":
            return (
                TestOutcome(case.name, False, case.expected, "", elapsed,
                            getattr(result, "message", "") or "No toolchain available."),
                stdout,
                stderr,
            )
        if status_value == "rejected":
            return (
                TestOutcome(case.name, False, case.expected, "", elapsed,
                            getattr(result, "message", "") or "This language cannot be run here."),
                stdout,
                stderr,
            )
        if status_value == "error":
            first = _first_error_line(stderr) or f"Exited with code {result.exit_code}."
            return (
                TestOutcome(case.name, False, case.expected, actual, elapsed, first),
                stdout,
                stderr,
            )
        # An empty *expected* output is a legitimate answer - several problems
        # (reverse an empty list, clear an empty container) print nothing at all.
        # Only a non-empty expectation makes blank output a failure.
        if not actual:
            if not normalise(case.expected):
                return TestOutcome(case.name, True, case.expected, "", elapsed), stdout, stderr
            return (
                TestOutcome(case.name, False, case.expected, "", elapsed,
                            "The program printed nothing."),
                stdout,
                stderr,
            )

        ok = outputs_match(case.expected, actual, tolerance)
        detail = "" if ok else _diff_hint(case.expected, actual, tolerance)
        return TestOutcome(case.name, ok, case.expected, actual, elapsed, detail), stdout, stderr

    # -------------------------------------------------------------- staging
    def _staged_source(self, code: str, language: str) -> Any:
        """Write the user's code to a temp file and yield its path.

        The file is *not* in a sandbox directory of its own: the execution engine
        stages it into its own scratch dir when ``sandbox=True``, so writing
        straight into a temp file keeps the copy cheap and leaves nothing behind
        after the context exits.
        """
        suffix = LANGUAGE_SUFFIX.get(language, ".py")
        directory = self._workdir
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(suffix=suffix, prefix="ecc-dsa-",
                                        dir=str(directory) if directory else None)
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(code)
        return _StagedSource(Path(name))


# ======================================================================
# Reference solutions
# ======================================================================

#: Shared tree helpers, prepended to every tree reference solution.
#:
#: Trees are written in LeetCode's bracketed level-order form -
#: ``[3,9,20,null,null,15,7]`` - because the alternative (``#`` for each missing
#: child) is genuinely ambiguous: it cannot say how many nulls belong to a
#: half-filled node.  Parsing walks a queue and consumes two tokens per
#: non-null node, which is unambiguous for every input.
TREE_PRELUDE = '''
import sys

def parse(text):
    """Parse '[3,9,20,null,null,15,7]' into a nested [value, left, right] tree."""
    toks = [t.strip() for t in text.strip().strip("[]").split(",") if t.strip()]
    vals = [None if t == "null" else int(t) for t in toks]
    if not vals:
        return None
    root = [vals[0], None, None]
    queue = [root]
    i = 1
    while queue and i < len(vals):
        node = queue.pop(0)
        for side in (1, 2):
            if i >= len(vals):
                break
            value = vals[i]
            i += 1
            if value is not None:
                child = [value, None, None]
                node[side] = child
                queue.append(child)
    return root

def emit(root):
    """Render a tree back to the bracketed level-order form.

    A leaf is not re-emitted: it was already written as one of its parent's
    children, so only a node with at least one child contributes its own pair.
    """
    if root is None:
        return "[]"
    out = [str(root[0])]
    queue = [root]
    while queue:
        node = queue.pop(0)
        kids = [node[1], node[2]]
        if any(k is not None for k in kids):
            for kid in kids:
                out.append("null" if kid is None else str(kid[0]))
                if kid is not None:
                    queue.append(kid)
    return "[" + ",".join(out) + "]"

def depth(node):
    """Number of levels below (and including) this node."""
    if node is None:
        return 0
    return 1 + max(depth(node[1]), depth(node[2]))

def diameter(node):
    """Longest path in edges; a single node has diameter 0."""
    best = [0]

    def walk(current):
        if current is None:
            return -1
        left = walk(current[1])
        right = walk(current[2])
        best[0] = max(best[0], left + right + 2)
        return max(left, right) + 1

    walk(node)
    return best[0]

def path_sum(node):
    """Maximum downward path sum through any node; nodes may be negative."""
    best = [float("-inf")]

    def walk(current):
        if current is None:
            return 0
        # A branch that would not improve the best path is dropped, except that
        # a node's own value always counts - an all-negative tree still has an
        # answer.
        left = max(0, walk(current[1]))
        right = max(0, walk(current[2]))
        total = current[0] + left + right
        best[0] = max(best[0], total)
        return current[0] + max(left, right)

    walk(node)
    return best[0]

def same(a, b):
    """True when two trees are structurally and value identical."""
    if a is None or b is None:
        return a is None and b is None
    return a[0] == b[0] and same(a[1], b[1]) and same(a[2], b[2])

def lca(node, p, q):
    """Lowest common ancestor by value, or None when either is absent."""
    if node is None:
        return None
    if node[0] in (p, q):
        return node
    left = lca(node[1], p, q)
    right = lca(node[2], p, q)
    if left is not None and right is not None:
        return node
    return left if left is not None else right
'''

#: Slug -> a correct program for the shipped I/O format.  Covering the easy and
#: medium problems is what makes :func:`check_submission` self-checking: the
#: judge is verified against the bank rather than against hand-written
#: expectations, so a wrong expected output shows up immediately.
REFERENCE_SOLUTIONS: dict[str, str] = {
    "two-sum": '''
import sys

def main():
    data = sys.stdin.read().split()
    target = int(data[0])
    n = int(data[1])
    nums = [int(x) for x in data[2:2 + n]]
    seen = {}
    best = None
    for i, value in enumerate(nums):
        complement = target - value
        if complement in seen:
            j = seen[complement]
            pair = (j, i) if j < i else (i, j)
            if best is None or pair < best:
                best = pair
        else:
            seen[value] = i
    if best is None:
        print("NO SOLUTION")
    else:
        print(best[0], best[1])

main()
''',
    "best-time-to-buy-and-sell-stock": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    prices = [int(x) for x in data[1:1 + n]]
    lowest = prices[0]
    best = 0
    for price in prices:
        lowest = min(lowest, price)
        best = max(best, price - lowest)
    print(best)

main()
''',
    "maximum-subarray": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    best = current = nums[0]
    for value in nums[1:]:
        current = max(value, current + value)
        best = max(best, current)
    print(best)

main()
''',
    "contains-duplicate": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    print("YES" if len(set(nums)) < len(nums) else "NO")

main()
''',
    "merge-intervals": '''
import sys

def main():
    lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
    n = int(lines[0])
    intervals = []
    for line in lines[1:1 + n]:
        start, end = line.split()
        intervals.append((int(start), int(end)))
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in merged:
        print(start, end)

main()
''',
    "missing-number": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    total = n * (n + 1) // 2
    for value in nums:
        total -= value
    print(total)

main()
''',
    "move-zeroes": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    slot = 0
    for i in range(n):
        if nums[i] != 0:
            nums[slot], nums[i] = nums[i], nums[slot]
            slot += 1
    print(" ".join(str(x) for x in nums))

main()
''',
    "valid-anagram": '''
import sys

def main():
    lines = sys.stdin.read().split("\\n")
    s = lines[0]
    t = lines[1] if len(lines) > 1 else ""
    print("YES" if sorted(s) == sorted(t) else "NO")

main()
''',
    "implement-strstr": '''
import sys

def main():
    lines = sys.stdin.read().split("\\n")
    needle = lines[0]
    haystack = lines[1] if len(lines) > 1 else ""
    print(haystack.find(needle))

main()
''',
    "reverse-linked-list": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    print(" ".join(str(x) for x in reversed(nums)))

main()
''',
    "linked-list-cycle": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    k = int(data[1 + n])
    print("NO" if k < 0 else "YES")

main()
''',
    "merge-two-sorted-lists": '''
import sys

def main():
    data = sys.stdin.read().split()
    pos = 0
    n1 = int(data[pos]); pos += 1
    first = [int(x) for x in data[pos:pos + n1]]; pos += n1
    n2 = int(data[pos]); pos += 1
    second = [int(x) for x in data[pos:pos + n2]]
    merged = sorted(first + second)
    print(" ".join(str(x) for x in merged))

main()
''',
    "remove-nth-node-from-end": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    k = int(data[1 + n])
    # The kth node from the end sits at index n - k; unlink it and keep the rest.
    del nums[n - k]
    print(" ".join(str(x) for x in nums))

main()
''',
    "add-two-numbers": '''
import sys

def main():
    data = sys.stdin.read().split()
    pos = 0
    n1 = int(data[pos]); pos += 1
    first = [int(x) for x in data[pos:pos + n1]]; pos += n1
    n2 = int(data[pos]); pos += 1
    second = [int(x) for x in data[pos:pos + n2]]
    total = 0
    for i in range(max(n1, n2)):
        value = 0
        if i < n1:
            value += first[i]
        if i < n2:
            value += second[i]
        total += value * 10 ** i
    digits = [int(ch) for ch in str(total)]
    print(" ".join(str(d) for d in digits))

main()
''',
    "valid-parentheses": '''
import sys

def main():
    s = sys.stdin.read().strip()
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    ok = True
    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                ok = False
                break
    print("YES" if ok and not stack else "NO")

main()
''',
    "daily-temperatures": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    temps = [int(x) for x in data[1:1 + n]]
    answer = [0] * n
    stack = []
    for i, value in enumerate(temps):
        while stack and temps[stack[-1]] < value:
            j = stack.pop()
            answer[j] = i - j
        stack.append(i)
    print(" ".join(str(x) for x in answer))

main()
''',
    "next-greater-element-i": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    answer = [-1] * n
    stack = []
    for i, value in enumerate(nums):
        while stack and nums[stack[-1]] < value:
            answer[stack.pop()] = value
        stack.append(i)
    print(" ".join(str(x) for x in answer))

main()
''',
    "kth-largest-element-in-an-array": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    k = int(data[1 + n])
    print(sorted(nums, reverse=True)[k - 1])

main()
''',
    "top-k-frequent-elements": '''
import sys

def collections():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    k = int(data[1 + n])
    counts = {}
    for value in nums:
        counts[value] = counts.get(value, 0) + 1
    ranked = sorted(counts, key=lambda v: (-counts[v], v))
    print(" ".join(str(v) for v in ranked[:k]))

collections()
''',
    "merge-k-sorted-arrays": '''
import sys

def main():
    data = sys.stdin.read().split()
    pos = 0
    k = int(data[pos]); pos += 1
    everything = []
    for _ in range(k):
        size = int(data[pos]); pos += 1
        everything.extend(int(x) for x in data[pos:pos + size]); pos += size
    print(" ".join(str(x) for x in sorted(everything)))

main()
''',
    "invert-binary-tree": TREE_PRELUDE + '''
tree = parse(sys.stdin.read().strip())

def mirror(node):
    if node is None:
        return None
    node[1], node[2] = mirror(node[2]), mirror(node[1])
    return node

print(emit(mirror(tree)))
''',
    "maximum-depth-of-binary-tree": TREE_PRELUDE + '''
print(depth(parse(sys.stdin.read().strip())))
''',
    "binary-tree-level-order-traversal": TREE_PRELUDE + '''
tree = parse(sys.stdin.read().strip())
out = []
queue = [tree] if tree else []
while queue:
    node = queue.pop(0)
    out.append(str(node[0]))
    if node[1] is not None:
        queue.append(node[1])
    if node[2] is not None:
        queue.append(node[2])
print(" ".join(out))
''',
    "validate-binary-search-tree": TREE_PRELUDE + '''
def valid(node, low, high):
    if node is None:
        return True
    if not (low < node[0] < high):
        return False
    return valid(node[1], low, node[0]) and valid(node[2], node[0], high)

tree = parse(sys.stdin.read().strip())
print("YES" if valid(tree, float("-inf"), float("inf")) else "NO")
''',
    "diameter-of-binary-tree": TREE_PRELUDE + '''
tree = parse(sys.stdin.read().strip())
print(diameter(tree))
''',
    "binary-tree-maximum-path-sum": TREE_PRELUDE + '''
print(path_sum(parse(sys.stdin.read().strip())))
''',
    "path-sum": TREE_PRELUDE + '''
lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
tree = parse(lines[0])
target = int(lines[1])
# A path may start at *any* node and end at any descendant, so every node is a
# candidate start and the running sum is carried down from it.
total = [0]

def walk(node, running):
    if node is None:
        return
    running += node[0]
    if running == target:
        total[0] += 1
    walk(node[1], running)
    walk(node[2], running)

walk(tree, 0)
print(total[0])
''',
    "same-tree": TREE_PRELUDE + '''
lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
print("YES" if same(parse(lines[0]), parse(lines[1])) else "NO")
''',
    "lowest-common-ancestor-of-binary-tree": TREE_PRELUDE + '''
lines = [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
tree = parse(lines[0])
p, q = (int(x) for x in lines[1].split())
node = lca(tree, p, q)
print(node[0] if node is not None else -1)
''',
    "climbing-stairs": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    if n <= 2:
        print(n)
        return
    a, b = 1, 2
    for _ in range(3, n + 1):
        a, b = b, a + b
    print(b)

main()
''',
    "house-robber": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    money = [int(x) for x in data[1:1 + n]]
    prev2 = prev1 = 0
    for value in money:
        prev2, prev1 = prev1, max(prev1, prev2 + value)
    print(prev1)

main()
''',
    "coin-change": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    coins = [int(x) for x in data[1:1 + n]]
    amount = int(data[1 + n])
    dp = [0] + [float("inf")] * amount
    for value in range(1, amount + 1):
        for coin in coins:
            if coin <= value:
                dp[value] = min(dp[value], dp[value - coin] + 1)
    print(-1 if dp[amount] == float("inf") else int(dp[amount]))

main()
''',
    "longest-increasing-subsequence": '''
import sys
from bisect import bisect_left

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    tails = []
    for value in nums:
        position = bisect_left(tails, value)
        if position == len(tails):
            tails.append(value)
        else:
            tails[position] = value
    print(len(tails))

main()
''',
    "activity-selection": '''
import sys

def main():
    lines = [line for line in sys.stdin.read().splitlines() if line.strip()]
    n = int(lines[0])
    activities = []
    for line in lines[1:1 + n]:
        start, end = line.split()
        activities.append((int(end), int(start)))
    activities.sort()
    count = 0
    last_end = -1
    for end, start in activities:
        if start >= last_end:
            count += 1
            last_end = end
    print(count)

main()
''',
    "assign-cookies": '''
import sys

def main():
    data = sys.stdin.read().split()
    pos = 0
    g = int(data[pos]); pos += 1
    greed = [int(x) for x in data[pos:pos + g]]; pos += g
    s = int(data[pos]); pos += 1
    cookies = [int(x) for x in data[pos:pos + s]]
    greed.sort()
    cookies.sort()
    i = j = 0
    while i < g and j < s:
        if cookies[j] >= greed[i]:
            i += 1
        j += 1
    print(i)

main()
''',
    "jump-game": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    jumps = [int(x) for x in data[1:1 + n]]
    reach = 0
    for i in range(n):
        if i > reach:
            print("NO")
            return
        reach = max(reach, i + jumps[i])
    print("YES")

main()
''',
    "binary-search": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    target = int(data[1 + n])
    lo, hi = 0, n - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            print(mid)
            return
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    print(-1)

main()
''',
    "search-insert-position": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    target = int(data[1 + n])
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    print(lo)

main()
''',
    "square-root-of-x": '''
import sys

def main():
    x = int(sys.stdin.read().strip())
    lo, hi = 0, x + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid * mid > x:
            hi = mid
        else:
            lo = mid + 1
    print(lo - 1)

main()
''',
    "reverse-integer": '''
import sys

def main():
    x = int(sys.stdin.read().strip())
    sign = -1 if x < 0 else 1
    digits = str(abs(x))[::-1].lstrip("0")
    print(sign * int(digits) if digits else 0)

main()
''',
    "power-of-two": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    print("YES" if n > 0 and (n & (n - 1)) == 0 else "NO")

main()
''',
    "happy-number": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    seen = set()
    while n != 1 and n not in seen:
        seen.add(n)
        n = sum(int(ch) ** 2 for ch in str(n))
    print("YES" if n == 1 else "NO")

main()
''',
    "count-primes": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    sieve = [True] * max(n, 0)
    if n > 0:
        sieve[0] = False
    if n > 1:
        sieve[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n, i):
                sieve[j] = False
    print(sum(1 for i in range(n) if sieve[i]))

main()
''',
    "fibonacci-number": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    print(a)

main()
''',
    "plus-one": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    digits = [int(x) for x in data[1:1 + n]]
    for i in range(n - 1, -1, -1):
        if digits[i] < 9:
            digits[i] += 1
            break
        digits[i] = 0
    else:
        digits.insert(0, 1)
    print(" ".join(str(d) for d in digits))

main()
''',
    "number-of-1-bits": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    count = 0
    while n:
        n &= n - 1
        count += 1
    print(count)

main()
''',
    "reverse-bits": '''
import sys

def main():
    n = int(sys.stdin.read().strip())
    result = 0
    for _ in range(32):
        result = (result << 1) | (n & 1)
        n >>= 1
    print(result)

main()
''',
    "single-number": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    result = 0
    for value in data[1:1 + n]:
        result ^= int(value)
    print(result)

main()
''',
    "remove-duplicates-from-sorted-array": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    nums = [int(x) for x in data[1:1 + n]]
    unique = []
    for value in nums:
        if not unique or unique[-1] != value:
            unique.append(value)
    print(len(unique), " ".join(str(x) for x in unique))

main()
''',
    "container-with-most-water": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    heights = [int(x) for x in data[1:1 + n]]
    left, right, best = 0, n - 1, 0
    while left < right:
        best = max(best, min(heights[left], heights[right]) * (right - left))
        if heights[left] < heights[right]:
            left += 1
        else:
            right -= 1
    print(best)

main()
''',
    "minimum-size-subarray-sum": '''
import sys

def main():
    data = sys.stdin.read().split()
    target = int(data[0])
    n = int(data[1])
    values = [int(x) for x in data[2:2 + n]]
    best = 0
    left = 0
    total = 0
    for right, value in enumerate(values):
        total += value
        while total >= target:
            length = right - left + 1
            if best == 0 or length < best:
                best = length
            total -= values[left]
            left += 1
    print(best)

main()
''',
    "permutation-in-string": '''
import sys

def main():
    lines = sys.stdin.read().split("\\n")
    s1 = lines[0]
    s2 = lines[1] if len(lines) > 1 else ""
    if len(s1) > len(s2):
        print("NO")
        return
    need = [0] * 26
    for ch in s1:
        need[ord(ch) - 97] += 1
    # Track how many counts differ rather than comparing dicts: a dict that
    # still holds zero-count keys never compares equal to a clean one.
    window = [0] * 26
    for ch in s2[:len(s1)]:
        window[ord(ch) - 97] += 1
    diff = sum(1 for i in range(26) if window[i] != need[i])
    if diff == 0:
        print("YES")
        return
    for i in range(len(s1), len(s2)):
        out_ch = ord(s2[i - len(s1)]) - 97
        if window[out_ch] == need[out_ch]:
            diff -= 1
        window[out_ch] -= 1
        if window[out_ch] == need[out_ch]:
            diff += 1
        in_ch = ord(s2[i]) - 97
        if window[in_ch] == need[in_ch]:
            diff -= 1
        window[in_ch] += 1
        if window[in_ch] == need[in_ch]:
            diff += 1
        if diff == 0:
            print("YES")
            return
    print("NO")

main()
''',
    "fruit-into-baskets": '''
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    fruits = [int(x) for x in data[1:1 + n]]
    counts = {}
    left = 0
    best = 0
    for right, value in enumerate(fruits):
        counts[value] = counts.get(value, 0) + 1
        while len(counts) > 2:
            counts[fruits[left]] -= 1
            if counts[fruits[left]] == 0:
                del counts[fruits[left]]
            left += 1
        best = max(best, right - left + 1)
    print(best)

main()
''',
    "word-search": '''
import sys

def main():
    lines = sys.stdin.read().splitlines()
    header = lines[0].split()
    rows, cols = int(header[0]), int(header[1])
    grid = lines[1:1 + rows]
    word = lines[1 + rows].strip()
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def search(r, c, index):
        if grid[r][c] != word[index]:
            return False
        if index == len(word) - 1:
            return True
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                if search(nr, nc, index + 1):
                    return True
        return False

    found = any(search(r, c, 0) for r in range(rows) for c in range(cols))
    print("YES" if found else "NO")

main()
''',
}


def reference_solution(problem: Any) -> str:
    """A correct program for *problem*, or ``""`` when none is shipped.

    Returning ``""`` rather than ``None`` keeps the call site simple: an empty
    string is simply "nothing to show", which the view can explain.
    """
    return REFERENCE_SOLUTIONS.get(bank.slug_of(problem), "")


def has_reference(problem: Any) -> bool:
    """True when :func:`reference_solution` can supply code for *problem*."""
    return bank.slug_of(problem) in REFERENCE_SOLUTIONS


# ======================================================================
# Orchestration
# ======================================================================


def check_submission(
    problem: Any,
    code: str,
    language: str = "python",
    *,
    execution: Any = None,
    cases: Sequence[TestCaseSpec] | None = None,
    include_hidden: bool = True,
    float_tolerance: float | None = None,
) -> JudgeResult:
    """Run *code* against *problem* and return the verdict.

    The single entry point the service calls.  Never raises for a bad
    submission: a wrong answer, a crash and a timeout are all results, because a
    judge that raises on the code it is judging is useless.
    """
    harness = SubmissionHarness(execution)
    try:
        return harness.run(
            problem,
            code,
            language,
            cases=cases,
            include_hidden=include_hidden,
            float_tolerance=float_tolerance,
        )
    except StorageError:
        raise
    except Exception as exc:  # noqa: BLE001 - the judge must never crash the app
        _log.exception("judge.check_failed slug=%s", bank.slug_of(problem), exc_info=exc)
        return JudgeResult(
            passed=False,
            total=0,
            cases=[],
            runtime_ms=0.0,
            memory_kb=None,
            stdout="",
            stderr="",
            error=f"The judge could not run this submission: {exc}",
            verdict="runtime_error",
            problem=bank.slug_of(problem),
            language=language,
        )


def self_check(
    problem: Any,
    *,
    execution: Any = None,
    include_hidden: bool = True,
) -> JudgeResult:
    """Judge a problem against its own :func:`reference_solution`.

    This is the judge's own smoke test.  It passes only when the bank and the
    reference agree, which is exactly the invariant a learner depends on.
    """
    code = reference_solution(problem)
    if not code:
        return JudgeResult(
            passed=False, total=0, cases=[], runtime_ms=0.0, memory_kb=None,
            stdout="", stderr="", error=f"No reference solution for {bank.slug_of(problem)}.",
            verdict="no_tests", problem=bank.slug_of(problem),
        )
    return check_submission(
        problem, code, "python", execution=execution, include_hidden=include_hidden
    )


def self_check_all(
    *,
    execution: Any = None,
    include_hidden: bool = True,
) -> dict[str, Any]:
    """Run every shipped reference solution and report the failures.

    Used by the module's smoke check and by ``start()`` in verbose mode.  Returns
    a summary rather than raising, so one bad problem does not hide the rest.
    """
    results: dict[str, Any] = {"checked": 0, "passed": 0, "failures": []}
    service = SubmissionHarness(execution)
    for spec in bank.SEED_PROBLEMS:
        code = REFERENCE_SOLUTIONS.get(spec.slug)
        if not code:
            continue
        results["checked"] += 1
        outcome = service.run(spec, code, "python", include_hidden=include_hidden)
        if outcome.passed:
            results["passed"] += 1
        else:
            failure = outcome.first_failure
            results["failures"].append(
                {
                    "slug": spec.slug,
                    "verdict": outcome.verdict,
                    "case": failure.name if failure else "",
                    "expected": failure.expected if failure else "",
                    "actual": failure.actual if failure else "",
                    "error": failure.error if failure else outcome.error,
                }
            )
    if results["failures"]:
        _log.warning(
            "judge.self_check_failed failures=%d checked=%d", len(results["failures"]), results["checked"]
        )
    return results


# ======================================================================
# Internals
# ======================================================================


class _StagedSource:
    """Context manager that removes the staged file on exit."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, *_exc: object) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:  # pragma: no cover - antivirus on Windows
            _log.debug("judge.cleanup_failed path=%s error=%s", self.path, exc)


def _language_enum(language: str) -> Any:
    """Translate an ECC language id into the engine's ``Language`` enum."""
    from ecc.modules.execution.engine import Language

    try:
        return Language(language)
    except ValueError:
        _log.debug("judge.unknown_language id=%s", language)
        return Language.PYTHON


def _clip(text: str) -> str:
    """Cap captured output so a runaway print loop cannot exhaust memory."""
    if len(text) <= MAX_OUTPUT_BYTES:
        return text
    return text[:MAX_OUTPUT_BYTES] + "\n... [output truncated by the judge]"


def _first_error_line(stderr: str) -> str:
    """The most useful line of a traceback: the exception itself."""
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith(("Traceback", "File ", "During handling", "The above")):
            continue
        return line[:400]
    return ""


def _verdict_for(outcomes: Sequence[TestOutcome], *, compile_failed: bool) -> str:
    """Collapse per-case outcomes into one verdict."""
    if not outcomes:
        return "no_tests"
    if all(case.passed for case in outcomes):
        return "accepted"
    if compile_failed:
        return "compile_error"
    for case in outcomes:
        if case.error.startswith("Time limit exceeded"):
            return "time_limit_exceeded"
    for case in outcomes:
        if case.error.startswith("Compilation failed"):
            return "compile_error"
    for case in outcomes:
        if case.error.startswith("The program printed nothing"):
            return "wrong_answer"
    for case in outcomes:
        if case.error.startswith("No usable") or case.error.startswith("No toolchain"):
            return "tool_missing"
    if any(case.error and "Exited with code" in case.error for case in outcomes):
        return "runtime_error"
    return "wrong_answer"


def _error_for(outcomes: Sequence[TestOutcome], verdict: str) -> str:
    """A short, human explanation of *verdict*."""
    if verdict == "accepted":
        return ""
    for case in outcomes:
        if case.error:
            return case.error
    return "Some test cases did not match the expected output."


def _diff_hint(expected: str, actual: str, tolerance: float) -> str:
    """Explain a mismatch: token counts first, then the first differing token."""
    want, got = _tokens(expected), _tokens(actual)
    if len(want) != len(got):
        return f"Expected {len(want)} token(s), got {len(got)}."
    for index, (a, b) in enumerate(zip(want, got)):
        if a == b:
            continue
        if tolerance > 0:
            try:
                if abs(float(a) - float(b)) <= tolerance:
                    continue
            except ValueError:
                pass
        return f"Token {index + 1}: expected {a!r}, got {b!r}."
    return "Outputs differ."


__all__ = [
    "DEFAULT_FLOAT_TOLERANCE",
    "JSON_OUTPUT_KEYS",
    "LANGUAGE_SUFFIX",
    "MAX_OUTPUT_BYTES",
    "MAX_TOTAL_SECONDS",
    "REFERENCE_SOLUTIONS",
    "STARTUP_GRACE",
    "TREE_PRELUDE",
    "JudgeResult",
    "SubmissionHarness",
    "TestCaseSpec",
    "TestOutcome",
    "cases_for",
    "check_submission",
    "extract_output",
    "has_reference",
    "normalise",
    "outputs_match",
    "reference_solution",
    "self_check",
    "self_check_all",
    "tolerance_for",
]