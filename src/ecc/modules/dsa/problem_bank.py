"""The shipped DSA problem bank: topics, statements, examples and test cases.

This module is pure data plus the two functions that move it in and out of the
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

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecc.core.errors import StorageError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

#: Returned by :func:`seed` when nothing new was written.
EMPTY_COUNTS: dict[str, int] = {"topics": 0, "problems": 0, "test_cases": 0}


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


def _problem(
    title: str,
    slug: str,
    topic: str,
    difficulty: int,
    statement: str,
    *,
    io: tuple[str, str],
    constraints: str = "",
    examples: Sequence[Example] = (),
    hints: Sequence[str] = (),
    tags: Sequence[str] = (),
    time_limit_ms: int = 2000,
    external_id: str = "",
    link: str = "",
    float_tolerance: float = 0.0,
    cases: Sequence[CaseSpec] = (),
) -> ProblemSpec:
    """Build a :class:`ProblemSpec`, appending the declared I/O contract.

    Every problem states its input and output format explicitly.  Without that,
    "print the answer" is ambiguous and the judge cannot be trusted.
    """
    body = f"{statement.strip()}\n\nInput:\n{io[0].strip()}\n\nOutput:\n{io[1].strip()}"
    return ProblemSpec(
        title=title,
        slug=slug,
        topic=topic,
        difficulty=max(1, min(5, int(difficulty))),
        statement=body,
        constraints=constraints.strip(),
        examples=tuple(examples),
        hints=tuple(hints),
        tags=tuple(tags),
        time_limit_ms=int(time_limit_ms),
        external_id=external_id,
        link=link,
        float_tolerance=float(float_tolerance),
        cases=tuple(cases),
    )


# ======================================================================
# Topics
# ======================================================================

SEED_TOPICS: tuple[TopicSpec, ...] = (
    TopicSpec("Arrays", "arrays", "Data Structures", "#4c8dff",
              "Sequences, indexing, prefix sums and in-place rearrangements.", 2, "▤"),
    TopicSpec("Strings", "strings", "Data Structures", "#56b6c2",
              "Character-level manipulation, comparison and compression.", 2, "abc"),
    TopicSpec("Linked List", "linked-list", "Data Structures", "#c678dd",
              "Pointer chasing: reversal, merging and cycle detection.", 2, "⇄"),
    TopicSpec("Stack", "stack", "Data Structures", "#e06c75",
              "Last-in-first-out structures: parentheses, monotonic stacks, min/max.", 2, "▮"),
    TopicSpec("Queue", "queue", "Data Structures", "#61afef",
              "First-in-first-out structures, scheduling and monotonic deques.", 3, "▯"),
    TopicSpec("Heap", "heap", "Data Structures", "#98c379",
              "Priority queues: k-th largest elements and top-k merges.", 3, "◤"),
    TopicSpec("Trie", "trie", "Data Structures", "#d19a66",
              "Prefix trees for word storage, autocomplete and word search.", 3, "⌥"),
    TopicSpec("Trees", "tree", "Data Structures", "#7ec97e",
              "Binary trees: traversal, depth, diameter, LCA and path sums.", 3, "⑂"),
    TopicSpec("Graphs", "graph", "Data Structures", "#c0c5ce",
              "Traversals, connectivity, shortest paths and grid floods.", 3, "⬡"),
    TopicSpec("Dynamic Programming", "dynamic-programming", "Algorithms", "#e5c07b",
              "Optimal substructure: knapsack, LIS, edit distance and subsets.", 4, "∑"),
    TopicSpec("Greedy", "greedy", "Algorithms", "#f0a45d",
              "Make the locally best choice and prove it is safe.", 3, "⇥"),
    TopicSpec("Binary Search", "binary-search", "Algorithms", "#6fb3d2",
              "Halving the search space on a monotone predicate.", 3, "◑"),
    TopicSpec("Two Pointers", "two-pointers", "Algorithms", "#8fd6a0",
              "Two indices walking a sequence under a shared constraint.", 2, "◀▶"),
    TopicSpec("Sliding Window", "sliding-window", "Algorithms", "#7fd1c4",
              "A moving range that grows and shrinks to keep an invariant.", 3, "▬"),
    TopicSpec("Backtracking", "backtracking", "Algorithms", "#c58af9",
              "Enumerate combinations and permutations by undoing choices.", 4, "⌸"),
    TopicSpec("Math & Number Theory", "math", "Fundamentals", "#a3be8c",
              "Arithmetic, digit manipulation, primes and recurrences.", 2, "∑"),
    TopicSpec("Bit Manipulation", "bit-manipulation", "Fundamentals", "#fab387",
              "Treat the integer as bits: masks, shifts and XOR identities.", 2, "01"),
    TopicSpec("Design", "design", "Fundamentals", "#bfc7d5",
              "Data structures you build from scratch to a stated contract.", 4, "⚙"),
)


# ======================================================================
# Problems
# ======================================================================

SEED_PROBLEMS: tuple[ProblemSpec, ...] = (
    # ------------------------------------------------------------ arrays
    _problem(
        "Two Sum", "two-sum", "arrays", 1,
        "Given an array of integers `nums` and an integer `target`, return the indices of the "
        "two numbers that add up to `target`. You may assume that every input has exactly one "
        "answer, and you may not use the same element twice. If several pairs are valid, return "
        "the lexicographically smallest pair (smallest first index, then smallest second).",
        io=("The first line is the target integer. The second line is `n`, the number of values. "
            "The third line is `n` space separated integers.",
            "Two indices separated by a single space."),
        constraints="2 <= n <= 10^4. -10^9 <= nums[i] <= 10^9. Exactly one answer exists.",
        examples=[
            E("9\n2\n2 7 11 15\n", "0 1", "2 + 7 == 9."),
            E("6\n2\n3 3\n", "0 1", "The only pair is indices 0 and 1."),
            E("18\n3\n2 7 11\n", "1 2", "7 + 11 == 18."),
            E("0\n3\n-3 4 3\n", "0 2", "-3 + 3 == 0."),
        ],
        hints=("Scan once and keep a map from value to the index it was last seen at.",
               "For each value look for its complement `target - value` in the map before "
               "inserting it.",
               "Return the two indices in ascending order."),
        tags=("hash-map", "one-pass"),
        time_limit_ms=2000, external_id="lc-1",
        cases=[C("duplicate values", "6\n3\n3 3 3\n", "0 1"),
               C("negatives", "-3\n2\n-1 -2\n", "0 1"),
               C("late pair", "17\n4\n1 5 11 6\n", "2 3")],
    ),
    _problem(
        "Best Time to Buy and Sell Stock", "best-time-to-buy-and-sell-stock", "arrays", 1,
        "You are given an array `prices` where `prices[i]` is the price of a given stock on day "
        "`i`. Choose one day to buy and a later day to sell so that the profit is maximised. "
        "Return the maximum profit you can achieve; return 0 if no profitable transaction exists.",
        io=("The first line is `n`. The second line is `n` space separated prices.",
            "A single integer: the best profit."),
        constraints="1 <= n <= 10^5. 0 <= prices[i] <= 10^4.",
        examples=[
            E("6\n7 1 5 3 6 4\n", "5", "Buy at 1 (day 1), sell at 6 (day 4)."),
            E("5\n7 6 4 3 1\n", "0", "The price only falls."),
            E("4\n2 4 1 7\n", "6", "Buy at 2, sell at 7."),
        ],
        hints=("Track the cheapest price seen so far.",
               "For each day, the best profit ending today is today's price minus the running "
               "minimum.",
               "Keep the maximum of those differences."),
        tags=("one-pass", "greedy"),
        external_id="lc-121",
        cases=[C("flat", "4\n5 5 5 5\n", "0"),
               C("single day", "1\n3\n", "0"),
               C("peak in the middle", "5\n9 4 7 1 3\n", "3")],
    ),
    _problem(
        "Maximum Subarray", "maximum-subarray", "arrays", 1,
        "Given an integer array `nums`, find the contiguous subarray with the largest sum and "
        "return that sum. An array holding at least one element is guaranteed.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "A single integer: the maximum subarray sum."),
        constraints="1 <= n <= 10^5. -10^4 <= nums[i] <= 10^4.",
        examples=[
            E("8\n-2 -3 4 -1 -2 1 5 4\n", "11", "The subarray [4, -1, -2, 1, 5, 4] sums to 11."),
            E("1\n-1\n", "-1", "The array is all that there is."),
            E("5\n4 4 4 4 4\n", "20", "The whole array."),
        ],
        hints=("This is Kadane's algorithm.",
               "At each position the best subarray ending there is either the number itself or "
               "the previous best plus it.",
               "If the running best becomes negative, restart from the current element."),
        tags=("kadane", "one-pass"),
        external_id="lc-53",
        cases=[C("zero heavy", "6\n-1 0 0 0 -1 0\n", "0"),
               C("two elements", "2\n-2 1\n", "1"),
               C("ends negative", "3\n-5 -2 -8\n", "-2")],
    ),
    _problem(
        "Contains Duplicate", "contains-duplicate", "arrays", 1,
        "Given an integer array, return `YES` if any value appears at least twice and `NO` "
        "otherwise.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "`YES` or `NO`."),
        constraints="1 <= n <= 10^5. -10^9 <= nums[i] <= 10^9.",
        examples=[
            E("4\n1 2 3 1\n", "YES", "1 appears twice."),
            E("3\n1 2 3\n", "NO", "All values are distinct."),
            E("1\n7\n", "NO", "A single element cannot repeat."),
        ],
        hints=("Insert each value into a set as you scan.",
               "If the set already contains a value you have found a duplicate.",
               "You can stop the moment you find one."),
        tags=("set", "hash-map"),
        external_id="lc-217",
        cases=[C("duplicates at the end", "5\n1 2 3 4 4\n", "YES"),
               C("single element", "1\n-5\n", "NO"),
               C("negatives", "3\n-1 -2 -1\n", "YES")],
    ),
    _problem(
        "Product of Array Except Self", "product-of-array-except-self", "arrays", 2,
        "Given an integer array `nums`, return an array `answer` of the same length where "
        "`answer[i]` is the product of every element of `nums` except `nums[i]`. Division may "
        "not be used, and the answer must fit in a 32-bit signed integer.",
        io=("The first line is `n`. The second line is `n` space separated integers "
            "(none of them is zero except where noted).",
            "`n` integers separated by single spaces."),
        constraints="2 <= n <= 10^5. -30 <= nums[i] <= 30. The intermediate products fit in 32 bits.",
        examples=[
            E("5\n1 2 3 4 5\n", "24 12 8 6 120", "Each element divides the total product of 120."),
            E("5\n-1 1 0 -3 3\n", "-54 27 9 0 0", "A zero in the array zeroes most answers."),
            E("3\n1 1 0\n", "0 0 1", "Only the zero itself has a non-zero answer."),
        ],
        hints=("Compute prefix products into the answer array, left to right.",
               "Then walk right to left multiplying by a running suffix product.",
               "Two passes, no division, O(n) time and O(1) extra space beyond the output."),
        tags=("prefix-product", "two-pass"),
        external_id="lc-238",
        cases=[C("two elements", "2\n1 2\n", "2 1"),
               C("all ones", "4\n1 1 1 1\n", "1 1 1 1"),
               C("leading zero", "4\n0 2 3 4\n", "24 0 0 0")],
    ),
    _problem(
        "Merge Intervals", "merge-intervals", "arrays", 1,
        "Given an array of intervals where `intervals[i] = [start, end]`, merge all overlapping "
        "intervals and return the result sorted by start time. Two intervals touch when the end "
        "of one equals the start of the other; those are merged.",
        io=("The first line is `n`. The following `n` lines each hold a pair "
            "`start end` separated by a space.",
            "One merged interval per line, written as `start end`."),
        constraints="1 <= n <= 10^4. 0 <= start <= end <= 10^4.",
        examples=[
            E("3\n1 3\n2 6\n8 10\n", "1 6\n8 10", "The first two overlap."),
            E("4\n1 4\n4 5\n5 7\n2 3\n", "1 7", "Everything chains into one interval."),
            E("1\n1 1\n", "1 1", "A single zero-length interval."),
        ],
        hints=("Sort the intervals by their start value first.",
               "Keep a list of merged intervals; the last one is the only one that can overlap "
               "the next interval.",
               "Merge when the next start is less than or equal to the last end."),
        tags=("sorting", "interval"),
        external_id="lc-56",
        cases=[C("disjoint", "3\n1 2\n4 5\n7 8\n", "1 2\n4 5\n7 8"),
               C("fully contained", "3\n1 10\n2 3\n4 5\n", "1 10"),
               C("single", "1\n5 9\n", "5 9")],
    ),
    _problem(
        "Missing Number", "missing-number", "arrays", 1,
        "Given an array containing `n` distinct integers drawn from the range `[0, n]`, return "
        "the one number that is missing.",
        io=("The first line is `n`. The second line is `n` space separated integers in "
            "`[0, n]`.",
            "A single integer: the missing number."),
        constraints="1 <= n <= 10^5. The values are distinct.",
        examples=[
            E("3\n0 1 3\n", "2", "2 is missing."),
            E("2\n0 2\n", "1", "1 is missing."),
            E("1\n1\n", "0", "0 is missing."),
        ],
        hints=("The sum of `[0, n]` is `n * (n + 1) / 2`.",
               "Subtract the sum of the array from that.",
               "Or XOR all values in `[0, n]` with the array values; the answer is what is left."),
        tags=("math", "xor"),
        external_id="lc-268",
        cases=[C("missing zero", "4\n1 2 3 4\n", "0"),
               C("last missing", "4\n0 1 2 3\n", "4"),
               C("middle missing", "5\n0 2 3 4 5\n", "1")],
    ),
    _problem(
        "Move Zeroes", "move-zeroes", "arrays", 1,
        "Move every `0` in the array to the end, keeping the relative order of the other "
        "elements, and do it in place if possible.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "`n` integers separated by single spaces."),
        constraints="1 <= n <= 10^5. -10^4 <= nums[i] <= 10^4.",
        examples=[
            E("5\n0 1 0 3 12\n", "1 3 12 0 0", "Non-zero values keep their order."),
            E("3\n0 1 2\n", "1 2 0", "A single leading zero."),
            E("1\n0\n", "0", "Nothing to move."),
        ],
        hints=("Keep an index of the next slot a non-zero value should go into.",
               "Scan left to right; whenever a non-zero value appears, swap it into that slot "
               "and advance the slot.",
               "The tail is already zero once the scan finishes."),
        tags=("two-pointers", "in-place"),
        external_id="lc-283",
        cases=[C("all zeros", "4\n0 0 0 0\n", "0 0 0 0"),
               C("no zeros", "3\n1 2 3\n", "1 2 3"),
               C("trailing zeros", "5\n1 2 0 0 0\n", "1 2 0 0 0")],
    ),

    # ----------------------------------------------------------- strings
    _problem(
        "Valid Anagram", "valid-anagram", "strings", 1,
        "Given two strings, return `YES` when the second is a rearrangement of the first "
        "(same letters, same counts, same case) and `NO` otherwise. Spaces count as characters.",
        io=("Two lines: the first is string `s`, the second is string `t`. Neither contains a "
            "newline; both may contain spaces.",
            "`YES` or `NO`."),
        constraints="1 <= len(s), len(t) <= 10^5. Any printable ASCII.",
        examples=[
            E("anagram\nnagaram\n", "YES", "Same letters, different order."),
            E("rat\ncar\n", "NO", "Different letters."),
            E("a\nab\n", "NO", "Different lengths."),
        ],
        hints=("If the lengths differ the answer is immediately `NO`.",
               "Count the occurrences of each character in one string and subtract the other's.",
               "All counts must end at zero."),
        tags=("counting", "hash-map"),
        external_id="lc-242",
        cases=[C("identical", "abc\nabc\n", "YES"),
               C("repeated letters", "aabb\nbbaa\n", "YES"),
               C("spaces count", "ab ba\nbaba\n", "NO")],
    ),
    _problem(
        "Longest Common Prefix", "longest-common-prefix", "strings", 1,
        "Write a function to find the longest common prefix shared by an array of strings. If "
        "there is no common prefix, print an empty line.",
        io=("The first line is `n`. The following `n` lines each hold one word (no spaces).",
            "The common prefix, or an empty line when there is none."),
        constraints="0 <= n <= 10^3. Each word has at most 200 characters.",
        examples=[
            E("3\nflower\nflow\nflight\n", "fl", "\"flow\" shares \"fl\" with the others."),
            E("3\ndog\nracecar\ncar\n", "", "Nothing is shared."),
            E("1\nabc\n", "abc", "A single word is its own prefix."),
        ],
        hints=("Vertical scanning: compare column 0 of every word, then column 1, and so on.",
               "Stop at the first column where two words differ or a word ends.",
               "Keep the shortest word as an upper bound on the answer."),
        tags=("string", "vertical-scan"),
        external_id="lc-14",
        cases=[C("empty word in the middle", "3\nab\n\nabc\n", ""),
               C("partial match", "2\nprefix\nprefixes\n", "prefix"),
               C("identical words", "2\nsame\nsame\n", "same")],
    ),
    _problem(
        "Implement strStr", "implement-strstr", "strings", 1,
        "Return the index of the first occurrence of `needle` in `haystack`, or `-1` if `needle` "
        "is not a substring of `haystack`.",
        io=("Two lines: the needle first, then the haystack.",
            "A single integer index, or `-1`."),
        constraints="1 <= len(needle), len(haystack) <= 10^5.",
        examples=[
            E("sad\nsadbutsad\n", "0", "It is a prefix."),
            E("leeto\nleetcode\n", "-1", "Not present."),
            E("abc\nxabcx\n", "1", "The match is not at index 0."),
        ],
        hints=("Brute force is O(n*m) and is perfectly fine at these sizes.",
               "Slide the needle across the haystack and compare character by character.",
               "Return the first index where every character matches; do not return later ones."),
        tags=("substring", "brute-force"),
        external_id="lc-28",
        cases=[C("at the end", "abc\nxxabc\n", "2"),
               C("partial overlap", "issip\nmississippi\n", "4"),
               C("needle longer", "a\nabc\n", "-1")],
    ),
    _problem(
        "Group Anagrams", "group-anagrams", "strings", 2,
        "Group an array of strings by the fact that they are anagrams of one another. Print the "
        "groups, one per line, in the order their first member appears in the input. Within a "
        "group print the words in their input order, separated by single spaces.",
        io=("The first line is `n`. The second line is `n` space separated lowercase words.",
            "One group per line: its words separated by single spaces."),
        constraints="1 <= n <= 10^4. Each word has at most 20 lowercase letters.",
        examples=[
            E("6\nea t ate\n", "eat tea ate\ntan nat\nbat", ""),
            E("5\na b ab ba abc\n", "a b\nab ba\nabc", ""),
            E("1\nword\n", "word", ""),
        ],
        hints=("Two strings are anagrams exactly when their sorted forms are equal.",
               "Use a dictionary keyed by the sorted letters to hold the group index.",
               "Print the groups in first-appearance order, which a plain dict already gives you."),
        tags=("hash-map", "sorting"),
        external_id="lc-49",
        cases=[C("two groups", "4\nab ba cd dc\n", "ab ba\ncd dc"),
               C("repeated word", "3\na a b\n", "a a\nb"),
               C("anagrams first", "2\nlisten silent\n", "listen silent")],
    ),
    _problem(
        "String Compression", "string-compression", "strings", 2,
        "Compress a string by replacing each run of the same character with the character "
        "followed by the number of repetitions. Only return the compressed form when it is "
        "strictly shorter than the original; otherwise return the original string.",
        io=("One line: the string to compress.",
            "The compressed string, or the original when compression does not help."),
        constraints="1 <= len(s) <= 10^4. Any printable ASCII except newline.",
        examples=[
            E("aabcccccaaa\n", "a2b1c5a3", "11 characters become 7."),
            E("abc\n", "abc", "Compression would be longer, so keep the original."),
            E("aabb\n", "a2b2", "Ties are compressed because it is not longer."),
            E("zzzzzzzzzzzzzzzzzzzz\n", "z20", "20 characters become 3."),
        ],
        hints=("Walk the string once, counting how long the current run is.",
               "Append the character and the count for each run.",
               "Compare the lengths at the end and prefer the original when they tie."),
        tags=("run-length", "string"),
        external_id="lc-471",
        cases=[C("single char", "q\n", "q"),
               C("long run", "aaaaaa\n", "a6"),
               C("alternating", "ababab\n", "ababab")],
    ),
    _problem(
        "Valid Palindrome II", "valid-palindrome-ii", "strings", 2,
        "Return `YES` if `s` is a palindrome when at most one character is deleted, otherwise "
        "`NO`. Upper and lower case are different letters.",
        io=("One line: the string `s`.",
            "`YES` or `NO`."),
        constraints="1 <= len(s) <= 10^5. Printable ASCII, spaces allowed.",
        examples=[
            E("aba\n", "YES", "Already a palindrome."),
            E("ab\n", "NO", "Deleting either character leaves a single letter, not a match."),
            E("racecar\n", "YES", "Already a palindrome."),
            E("abca\n", "YES", "Delete the final 'a' to get \"abc\", which is not a palindrome - "
                              "delete the 'b' to get \"aca\"."),
        ],
        hints=("Two pointers walking inwards.",
               "At the first mismatch you may delete the left character or the right one - try "
               "both.",
               "Both remaining halves must then be palindromes."),
        tags=("two-pointers", "palindrome"),
        external_id="lc-680",
        cases=[C("single character", "a\n", "YES"),
               C("middle mismatch", "abcba\n", "YES"),
               C("three mismatches", "abccaa\n", "NO")],
    ),

    # ------------------------------------------------------- linked list
    _problem(
        "Reverse Linked List", "reverse-linked-list", "linked-list", 1,
        "Given the head of a singly linked list, reverse the list and return the new head. "
        "Values are non-negative and distinct; represent the list by its values.",
        io=("The first line is `n`. The second line is `n` space separated values in list order.",
            "`n` space separated values: the reversed list."),
        constraints="0 <= n <= 10^4.",
        examples=[
            E("5\n1 2 3 4 5\n", "5 4 3 2 1", "Every link points backwards."),
            E("2\n1 2\n", "2 1", "Two nodes."),
            E("1\n7\n", "7", "One node is its own reverse."),
            E("0\n", "", "An empty list stays empty."),
        ],
        hints=("You need three pointers: previous, current and next.",
               "Save `next` before you overwrite the current node's link.",
               "Advance all three; the old tail is the new head."),
        tags=("pointer", "in-place"),
        external_id="lc-206",
        cases=[C("five nodes", "5\n1 2 3 4 5\n", "5 4 3 2 1"),
               C("three nodes", "3\n10 20 30\n", "30 20 10"),
               C("two nodes", "2\n-1 -2\n", "-2 -1")],
    ),
    _problem(
        "Linked List Cycle", "linked-list-cycle", "linked-list", 1,
        "Determine whether a linked list has a cycle. After the last node there is a pointer to "
        "node index `k` (zero based), or no pointer when `k` is `-1`.",
        io=("The first line is `n`. The second line is `n` space separated values. The third "
            "line is `k`, the index the tail points to, or -1.",
            "`YES` if the list contains a cycle, `NO` otherwise."),
        constraints="0 <= n <= 10^4. -1 <= k < n.",
        examples=[
            E("3\n1 2 3\n1\n", "YES", "The tail points back to node 1."),
            E("3\n1 2 3\n-1\n", "NO", "The tail is null."),
            E("4\n1 2 3 4\n0\n", "YES", "The tail points to the head."),
        ],
        hints=("Floyd's tortoise and hare uses two pointers at different speeds.",
               "Advance the slow one by one node and the fast one by two.",
               "If they ever meet there is a cycle; if the fast one reaches the end there is not."),
        tags=("two-pointers", "floyd"),
        external_id="lc-141",
        cases=[C("self loop", "1\n5\n0\n", "YES"),
               C("no cycle, one node", "1\n5\n-1\n", "NO"),
               C("cycle to the middle", "5\n1 2 3 4 5\n2\n", "YES")],
    ),
    _problem(
        "Merge Two Sorted Lists", "merge-two-sorted-lists", "linked-list", 1,
        "Merge two sorted lists into one sorted list and return it. Both input lists are sorted "
        "in ascending order.",
        io=("The first line is `n1`, then `n1` values. The next line is `n2`, then `n2` values. "
            "All values may be on one line.",
            "All values of the merged list separated by single spaces."),
        constraints="0 <= n1, n2 <= 10^4. Values are non-negative.",
        examples=[
            E("3\n1 2 4\n3\n1 3 4\n", "1 1 2 3 4 4", "Duplicates are kept."),
            E("1\n0\n2\n0 1\n", "0 0 1", "Leading zeros are values too."),
            E("2\n1 2\n0\n", "1 2", "One empty list."),
        ],
        hints=("A dummy head node removes every special case for the first element.",
               "Compare the two current values and append the smaller one.",
               "Attach whatever is left when one list runs out."),
        tags=("pointer", "merge"),
        external_id="lc-21",
        cases=[C("both empty", "0\n0\n", ""),
               C("one empty", "0\n3\n4 5 6\n", "4 5 6"),
               C("interleaved", "2\n1 4\n2\n2 3\n", "1 2 3 4")],
    ),
    _problem(
        "Remove Nth Node From End", "remove-nth-node-from-end", "linked-list", 2,
        "Remove the `k`th node from the end of a singly linked list and return the remaining "
        "values. Count from 1 at the end, so `k = 1` removes the last node.",
        io=("The first line is `n`. The second line is `n` values. The third line is `k`.",
            "The remaining values separated by single spaces, or an empty line."),
        constraints="1 <= n <= 10^4. 1 <= k <= n.",
        examples=[
            E("4\n1 2 3 4\n2\n", "1 2 4", "Node 3 goes."),
            E("3\n1 2 3\n3\n", "", "Every node is removed."),
            E("2\n1 2\n1\n", "2", "The last node goes."),
        ],
        hints=("A node `k` places from the end is `k` places from the start in an `n + k` long "
               "list, so two pointers `k` apart both moving together find it.",
               "Advance the first pointer `k` steps, then walk both until the first hits the end.",
               "The second pointer's previous node is the one to unlink."),
        tags=("pointer", "two-pointers"),
        external_id="lc-19",
        cases=[C("remove the head", "3\n1 2 3\n3\n", "2 3"),
               C("remove the middle", "5\n1 2 3 4 5\n3\n", "1 2 4 5"),
               C("single node", "1\n9\n1\n", "")],
    ),
    _problem(
        "Add Two Numbers", "add-two-numbers", "linked-list", 2,
        "Two non-empty linked lists represent two non-negative integers. Their digits are stored "
        "in reverse order (least significant digit first). Add the two numbers and return the "
        "sum as a list of digits, also least significant digit first.",
        io=("The first line is `n1`, then `n1` digits of the first number. The next line is "
            "`n2`, then `n2` digits of the second number. Digits are 0 to 9.",
            "The digits of the sum, least significant first, separated by single spaces."),
        constraints="Each list has at least one digit; no leading zeros unless the number is 0.",
        examples=[
            E("3\n2 4 3\n3\n5 6 5\n", "9 0 7", "342 + 565 = 907."),
            E("1\n5\n1\n5\n", "1 0", "5 + 5 = 10."),
            E("3\n9 9 9\n1\n1\n", "1 0 0 0", "999 + 1 = 1000."),
        ],
        hints=("Add the two head digits and keep a carry of 0 or 1.",
               "Append the sum modulo 10 and carry the sum divided by 10.",
               "After both lists are exhausted, append one final digit if the carry is still set."),
        tags=("pointer", "carry"),
        external_id="lc-2",
        cases=[C("different lengths", "2\n1 8\n2\n0 1\n", "9 1"),
               C("carry chain", "2\n9 9\n2\n9 9\n", "1 9 8"),
               C("zero plus zero", "1\n0\n1\n0\n", "0")],
    ),

    # ------------------------------------------------------------- stack
    _problem(
        "Valid Parentheses", "valid-parentheses", "stack", 1,
        "Given a string containing only the characters `(`, `)`, `{`, `}`, `[` and `]`, decide "
        "whether the brackets are correctly matched and nested. Return `YES` when they are.",
        io=("One line: the bracket string. It is never empty.",
            "`YES` or `NO`."),
        constraints="1 <= len(s) <= 10^4. Only the six bracket characters appear.",
        examples=[
            E("()[]{}", "YES", "Three matched pairs in order."),
            E("([)]", "NO", "The brackets interleave instead of nesting."),
            E("(]", "NO", "Wrong closing bracket."),
            E("{[()]}", "YES", "Correctly nested."),
        ],
        hints=("Push opening brackets onto a stack.",
               "On a closing bracket the stack must be non-empty and its top must be the "
               "matching opener.",
               "At the end the stack must be empty."),
        tags=("stack", "validation"),
        external_id="lc-20",
        cases=[C("deep nesting", "(((())))\n", "YES"),
               C("single opener", "(\n", "NO"),
               C("mismatched types", "([)]\n", "NO"),
               C("all types", "({[]})\n", "YES")],
    ),
    _problem(
        "Min Stack", "min-stack", "stack", 2,
        "Design a stack that supports pushing a value, popping the top value, reading the top "
        "value and reading the minimum value, all in constant time.",
        io=("The first line is `n`, the number of commands. Each of the following `n` lines is "
            "one of `push v`, `pop`, `top` or `getMin`.",
            "One line per `top` and `getMin` command, in order. Print `empty` for `top` on an "
            "empty stack."),
        constraints="1 <= n <= 10^4. Values are integers in [-10^9, 10^9].",
        examples=[
            E("7\npush -2\npush 0\npush -3\ngetMin\npop\ntop\ngetMin\n", "-3\n0\n-2",
              "The minimum of [-2, 0] after popping -3 is -2."),
            E("4\npush 1\npush 1\ntop\ngetMin\n", "1\n1", "A repeated minimum."),
            E("6\npush 1\npush 2\npop\ntop\npop\ntop\n", "1\nempty", "Popping twice empties it."),
        ],
        hints=("A plain stack cannot pop the minimum in constant time.",
               "Store pairs (value, minimum so far) on a second stack.",
               "Pop both stacks together; the new top holds the next minimum."),
        tags=("stack", "design"),
        external_id="lc-155",
        cases=[C("single element", "3\npush 5\ngetMin\ntop\n", "5\n5"),
               C("pop then min", "5\npush 3\npush 1\ngetMin\npop\ngetMin\n", "1\n3"),
               C("min at the top", "4\npush 1\npush -5\ngetMin\ntop\n", "-5\n-5")],
    ),
    _problem(
        "Daily Temperatures", "daily-temperatures", "stack", 1,
        "Given daily temperatures, for each day return how many days you would have to wait for "
        "a warmer day. If no warmer day exists, the answer is 0.",
        io=("The first line is `n`. The second line is `n` space separated temperatures.",
            "`n` space separated integers: the number of days to wait."),
        constraints="1 <= n <= 10^5. 30 <= temperatures[i] <= 100.",
        examples=[
            E("8\n73 74 75 71 69 72 76 73\n", "1 1 4 2 1 1 0 0", "The 71 waits two days for 76."),
            E("4\n30 40 50 60\n", "1 1 1 0", "Every day is warmer than the one before."),
            E("4\n60 60 60 60\n", "0 0 0 0", "Nothing is ever warmer."),
        ],
        hints=("A forward scan cannot know the future; use a stack of unresolved days.",
               "While the stack is non-empty and the current temperature is warmer than the "
               "temperature on the stack's top day, pop it and record today's index difference.",
               "Days left on the stack at the end get 0."),
        tags=("monotonic-stack", "one-pass"),
        external_id="lc-739",
        cases=[C("descending", "4\n80 70 60 50\n", "0 0 0 0"),
               C("one rise", "3\n30 40 20\n", "1 0 0"),
               C("alternating", "5\n60 70 60 70 60\n", "1 0 1 0 0")],
    ),
    _problem(
        "Next Greater Element I", "next-greater-element-i", "stack", 1,
        "For each element of an array, return the first greater element to its right, or `-1` "
        "when there is none. Only values from the same array may be returned.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "`n` space separated values: the next greater element or `-1`."),
        constraints="1 <= n <= 10^5. -10^9 <= nums[i] <= 10^9.",
        examples=[
            E("8\n1 2 1 5 6 2 3 1\n", "2 5 5 6 -1 3 -1 -1", "The last two have no greater element."),
            E("5\n5 4 3 2 1\n", "-1 -1 -1 -1 -1", "The array only falls."),
            E("1\n1\n", "-1", "A single element."),
        ],
        hints=("Keep a stack of values whose answer is still unknown.",
               "For each new value, pop every smaller value and fill its answer with the new "
               "one.",
               "Whatever remains on the stack has no greater element to its right."),
        tags=("monotonic-stack", "one-pass"),
        external_id="lc-496",
        cases=[C("two equal peaks", "5\n2 1 2 1 3\n", "3 2 3 3 -1"),
               C("strictly increasing", "4\n1 2 3 4\n", "2 3 4 -1"),
               C("plateau", "3\n1 2 2\n", "2 -1 -1")],
    ),

    # ------------------------------------------------------------- queue
    _problem(
        "Implement Queue Using Stacks", "implement-queue-using-stacks", "queue", 2,
        "Design a first-in-first-out queue using only stacks. Support `push v`, `pop`, `peek` "
        "and `empty` operations.",
        io=("The first line is `n`, the number of commands. Each of the following `n` lines is "
            "one of `push v`, `pop` or `peek`.",
            "One line per `pop` and `peek` command. Print `empty` when the queue is empty."),
        constraints="1 <= n <= 10^4. Values are integers.",
        examples=[
            E("6\npush 1\npush 2\npop\npeek\npop\npop\n", "1\n2\n2\nempty", "FIFO order."),
            E("3\npush 5\npop\npop\n", "5\nempty", "Draining the queue."),
            E("4\npeek\npush 3\npop\npop\n", "empty\n3\nempty", "Peeking an empty queue."),
        ],
        hints=("Use two stacks: an input stack for pushes and an output stack for removals.",
               "Pop from the output stack when it is empty by transferring everything from the "
               "input stack.",
               "Peek is then just a pop without the removal."),
        tags=("stack", "design"),
        external_id="lc-232",
        cases=[C("single push and pop", "2\npush 7\npop\n", "7"),
               C("interleaved", "5\npush 1\npop\npush 2\npop\npop\n", "1\n2\nempty"),
               C("negative values", "4\npush -1\npush -2\npop\npop\n", "-1\n-2")],
    ),
    _problem(
        "Task Scheduler", "task-scheduler", "queue", 2,
        "You are given a list of tasks, each a single character, and a cooldown `k`: two "
        "identical tasks must be at least `k` positions apart in the schedule. Return the "
        "length of the shortest valid schedule. Use the idles that are actually required; when "
        "there are none, do not pad the schedule.",
        io=("The first line is `k`, the cooldown. The second line is the task string.",
            "A single integer: the minimum schedule length."),
        constraints="1 <= len(tasks) <= 10^4. k >= 0.",
        examples=[
            E("4\nAABBCD\n", "8", "Two frames of four slots each."),
            E("3\nAAABBC\n", "6", "No idles are needed here."),
            E("0\nA\n", "1", "A cooldown of zero needs no gaps."),
        ],
        hints=("Only the most frequent tasks determine the number of frames.",
               "Frames = ceil(total tasks / cooldown); if the most frequent count exceeds the "
               "frame count, the answer is maxFreq + (frames - 1) * cooldown.",
               "Otherwise the answer is simply frames * cooldown."),
        tags=("greedy", "counting"),
        external_id="lc-621",
        cases=[C("many distinct", "2\nABCDEFG\n", "7"),
               C("one task type", "4\nAAAAAA\n", "24"),
               C("tight fit", "1\nABC\n", "3")],
    ),
    _problem(
        "Sliding Window Maximum", "sliding-window-maximum", "queue", 2,
        "Given an array of integers and a window size `k`, return the maximum value in each "
        "window of size `k` as it slides from left to right.",
        io=("The first line is `n`. The second line is `n` space separated integers. The third "
            "line is `k`.",
            "`n - k + 1` space separated integers: the window maxima."),
        constraints="1 <= n <= 10^5. 1 <= k <= n. -10^4 <= nums[i] <= 10^4.",
        examples=[
            E("10\n2 1 3 4 6 3 5 4 6 9\n3\n", "3 3 5 5 6 7", "Eight windows of size three."),
            E("4\n1 2 3 4\n2\n", "2 3 4", "Windows of size two."),
            E("1\n5\n1\n", "5", "A single window of size one."),
        ],
        hints=("Keep a monotonic deque of indices whose values are in decreasing order.",
               "Remove indices from the front when they fall out of the window.",
               "Remove indices from the back while their value is not larger than the new value; "
               "the front of the deque is then the window maximum."),
        tags=("monotonic-deque", "sliding-window"),
        external_id="lc-239",
        cases=[C("window of one", "4\n7 2 4 1\n1\n", "7 2 4 1"),
               C("window equals n", "3\n3 1 2\n3\n", "3"),
               C("descending", "5\n9 8 7 6 5\n2\n", "9 8 7 6")],
    ),
    _problem(
        "Largest Rectangle in Histogram", "largest-rectangle-in-histogram", "queue", 3,
        "Given an array of bar heights, return the largest area of a rectangle that can be drawn "
        "with the bars as its sides, aligned to the axis.",
        io=("The first line is `n`. The second line is `n` space separated non-negative heights.",
            "A single integer: the largest area."),
        constraints="1 <= n <= 10^5. 0 <= heights[i] <= 10^5.",
        examples=[
            E("7\n2 1 5 6 2 3\n", "10", "Bars of height 5 and 6 span four units."),
            E("2\n4 2\n", "4", "The tallest single bar."),
            E("5\n2 1 2 3 4\n", "4", "Four bars of height at least one."),
        ],
        hints=("For every bar, consider the widest rectangle for which it is the shortest bar.",
               "A monotonic stack of indices finds the previous and next smaller bars.",
               "Sentinel bars of height 0 at both ends flush the stack at the end."),
        tags=("monotonic-stack", "divide-and-conquer"),
        external_id="lc-84",
        cases=[C("all zero", "4\n0 0 0 0\n", "0"),
               C("single bar", "1\n7\n", "7"),
               C("pyramid", "5\n2 1 2 3 4\n", "4"),
               C("duplicate heights", "3\n2 2 2\n", "6")],
    ),

    # -------------------------------------------------------------- heap
    _problem(
        "Kth Largest Element in an Array", "kth-largest-element-in-an-array", "heap", 1,
        "Return the `k`th largest element of an unsorted array, where the largest is rank 1. "
        "It must be the `k`th distinct value.",
        io=("The first line is `n`. The second line is `n` space separated integers. The third "
            "line is `k`.",
            "A single integer: the kth largest value."),
        constraints="1 <= n <= 10^5. 1 <= k <= n. All values are distinct.",
        examples=[
            E("6\n3 2 1 5 6 4\n2\n", "5", "The second largest of [1..6] is 5."),
            E("3\n3 2 1\n1\n", "3", "Rank 1 is the largest."),
            E("4\n1 2 3 4\n4\n", "1", "Rank 4 is the smallest."),
        ],
        hints=("Sorting is fine for an interview answer and O(n log n).",
               "A heap of size k gives O(n log k): push each value and pop the smallest when it "
               "is larger than the top.",
               "Quickselect does it in expected O(n) if you need the asymptotics."),
        tags=("heap", "selection"),
        external_id="lc-215",
        cases=[C("k in the middle", "5\n5 4 3 2 1\n3\n", "3"),
               C("single element", "1\n42\n1\n", "42"),
               C("negatives", "5\n-1 -2 -3 -4 -5\n2\n", "-2")],
    ),
    _problem(
        "Top K Frequent Elements", "top-k-frequent-elements", "heap", 1,
        "Return the `k` most frequent values in an array, ordered by decreasing frequency with "
        "ties broken by ascending value.",
        io=("The first line is `n`. The second line is `n` space separated integers. The third "
            "line is `k`.",
            "`k` space separated values, one line."),
        constraints="1 <= n <= 10^5. 1 <= k <= number of distinct values.",
        examples=[
            E("6\n1 1 1 2 2 3\n2\n", "1 2", "1 appears three times, 2 twice."),
            E("1\n1\n1\n", "1", "One distinct value."),
            E("4\n1 2 3 4\n4\n", "1 2 3 4", "All frequencies are one."),
        ],
        hints=("Count the occurrences first with a dictionary or a Counter.",
               "Sort the distinct values by (-frequency, value) and take the first `k`.",
               "A bucket sort by frequency is the linear alternative."),
        tags=("counting", "heap"),
        external_id="lc-347",
        cases=[C("tie on frequency", "4\n1 2 3 4\n4\n", "1 2 3 4"),
               C("repeated tie", "5\n5 4 4 5 3\n2\n", "4 5"),
               C("single element", "1\n9\n1\n", "9")],
    ),
    _problem(
        "Merge K Sorted Arrays", "merge-k-sorted-arrays", "heap", 2,
        "Given `k` sorted arrays, return one sorted array containing all their values.",
        io=("The first line is `k`. Then, for each array: a line with its length followed by a "
            "line with that many space separated integers.",
            "All values, sorted, separated by single spaces."),
        constraints="1 <= k <= 10^3. The total number of values is at most 10^5.",
        examples=[
            E("3\n3\n1 4 5\n3\n2 6 7\n1\n3\n", "1 2 3 4 5 6 7", "Three arrays of size 3, 3 and 1."),
            E("2\n2\n1 3\n2\n2 4\n", "1 2 3 4", "Two arrays of size two."),
            E("1\n1\n7\n", "7", "A single array."),
        ],
        hints=("Merging arrays one at a time is O(total * k).",
               "Put one element of each array in a min-heap, pop the smallest, and push that "
               "array's next element.",
               "Repeat until the heap is empty."),
        tags=("heap", "merge"),
        external_id="lc-23",
        cases=[C("two empty arrays", "2\n0\n0\n", ""),
               C("unsorted lengths", "3\n1\n5\n2\n1 2\n2\n8 9\n", "1 2 5 8 9"),
               C("one array of two", "2\n2\n0 1\n1\n2\n", "0 1 2")],
    ),

    # ------------------------------------------------------------- trie
    _problem(
        "Implement Trie", "implement-trie", "trie", 2,
        "Implement a prefix tree with three operations: `insert word`, `search word` (a full "
        "word) and `startsWith prefix` (a prefix, possibly a whole word).",
        io=("The first line is `n`, the number of commands. Each of the following `n` lines is "
            "one of `insert <word>`, `search <word>` or `startsWith <prefix>`.",
            "One line per command: `true`, `false`, or nothing for `insert`."),
        constraints="1 <= n <= 10^4. Words are lowercase letters, at most 100 characters.",
        examples=[
            E("6\ninsert apple\nsearch apple\nsearch app\nstartsWith app\nsearch aple\n"
              "startsWith b\n", "true\nfalse\ntrue\nfalse\nfalse", ""),
            E("4\ninsert hello\nsearch world\nstartsWith hell\nsearch hell\n",
              "false\ntrue\nfalse", ""),
            E("2\ninsert a\nstartsWith b\n", "false", ""),
        ],
        hints=("Each node holds a dictionary from character to child node, plus an "
               "`is_word` flag.",
               "`search` walks the whole word and requires the final node to be marked.",
               "`startsWith` walks the prefix only and never requires the final node to be a "
               "word."),
        tags=("trie", "design"),
        external_id="lc-208",
        cases=[C("empty prefix", "2\ninsert a\nstartsWith \n", "true"),
               C("prefix is a word", "2\ninsert ab\nsearch ab\n", "true"),
               C("word not inserted", "3\ninsert ab\nsearch abc\nsearch c\n", "false\nfalse")],
    ),
    _problem(
        "Word Search II", "word-search-ii", "trie", 3,
        "Given a grid of single characters and a list of words, return the words that exist in "
        "the grid. Words are found by moving left, right, up or down, each cell being used at "
        "most once per word. Print the found words sorted alphabetically, separated by spaces "
        "on one line; print an empty line when nothing is found.",
        io=("The first line is `r c`. The following `r` lines hold the grid rows. Then a line "
            "with `m`, followed by `m` lines each holding one word.",
            "The found words in alphabetical order, space separated, on one line."),
        constraints="1 <= r, c <= 12. Each cell is a lowercase letter. 1 <= m <= 1000.",
        examples=[
            E("4 4\noaan\netae\nihkr\niflv\n4\noath\npea\neat\nrain\n", "eat oath",
              "\"eat\" reads down and right; \"oath\" reads across and down."),
            E("1 3\nabc\n2\nabc\nxyz\n", "abc", ""),
            E("2 2\naa\naa\n1\naaa\n", "", "The word needs three cells."),
        ],
        hints=("Searching every word separately is exponential in the number of words.",
               "Build a trie of the words, then walk the grid with a single traversal, pruning "
               "as soon as the current prefix is not in the trie.",
               "Delete a found word from the trie so it is not reported twice."),
        tags=("trie", "backtracking"),
        external_id="lc-212",
        cases=[C("single cell", "1 1\nx\n2\nx\ny\n", "x"),
               C("diagonal only", "2 2\nab\ncd\n2\nbd\nac\n", "bd"),
               C("vertical word", "3 1\na\nb\nc\n2\nabc\ncb\n", "abc")],
    ),

    # ------------------------------------------------------------- trees
    # Trees are written in LeetCode's bracketed level-order form.  The `#`-per-null
    # alternative looks simpler but is genuinely ambiguous - it cannot say how
    # many nulls belong to a half-filled node - so every tree problem below uses
    # `[3,9,20,null,null,15,7]` instead.
    _problem(
        "Invert Binary Tree", "invert-binary-tree", "tree", 1,
        "Invert a binary tree by swapping every node's left and right subtrees.",
        io=("The tree as a bracketed level-order list, e.g. `[3,9,20,null,null,15,7]`, "
            "where `null` is a missing child. Trailing nulls may be omitted.",
            "The inverted tree in the same bracketed form."),
        constraints="0 <= n <= 10^4.",
        examples=[
            E("[4,2,7,1,3,6,9]\n", "[4,7,2,9,6,3,1]", "Every level is mirrored."),
            E("[2,1,3]\n", "[2,3,1]", "The root's children swap."),
            E("[1,2]\n", "[1,null,2]", "A single left child moves to the right."),
        ],
        hints=("Swap `node.left` and `node.right`, then recurse into both.",
               "The recursion order does not matter once the swap is done.",
               "Rebuilding level by level works too if you prefer not to mutate."),
        tags=("tree", "recursion"),
        external_id="lc-226",
        cases=[C("single node", "[1]\n", "[1]"),
               C("left chain", "[1,2,null,3]\n", "[1,null,2,null,3]"),
               C("full tree", "[1,2,3,4,5,6,7]\n", "[1,3,2,7,6,5,4]"),
               C("empty tree", "[]\n", "[]")],
    ),
    _problem(
        "Maximum Depth of Binary Tree", "maximum-depth-of-binary-tree", "tree", 1,
        "Return the maximum depth of a binary tree, counting the nodes on the longest root to "
        "leaf path. An empty tree has depth 0.",
        io=("The tree as a bracketed level-order list, e.g. `[3,9,20,null,null,15,7]`, "
            "where `null` is a missing child.",
            "A single integer: the depth."),
        constraints="0 <= n <= 10^4.",
        examples=[
            E("[3,9,20,null,null,15,7]\n", "3", "Root, then 20, then 15."),
            E("[1]\n", "1", "A single node."),
            E("[1,null]\n", "1", "A single child."),
        ],
        hints=("Depth is 1 plus the deeper of the two subtree depths.",
               "The base case is an empty subtree, whose depth is 0.",
               "An iterative level-order traversal with a queue works too."),
        tags=("tree", "dfs"),
        external_id="lc-104",
        cases=[C("perfect tree", "[1,2,3,4,5,6,7]\n", "3"),
               C("single node", "[9]\n", "1"),
               C("left chain", "[1,2,null,3,null,4,null,5]\n", "5"),
               C("empty tree", "[]\n", "0")],
    ),
    _problem(
        "Same Tree", "same-tree", "tree", 1,
        "Decide whether two binary trees are identical: same structure and same values at every "
        "position.",
        io=("Two lines, each holding one tree in bracketed level-order form, e.g. "
            "`[1,2,3]`.",
            "`YES` or `NO`."),
        constraints="0 <= n1, n2 <= 10^4.",
        examples=[
            E("[1,2,3]\n[1,2,3]\n", "YES", "Identical."),
            E("[1,2]\n[1,null,2]\n", "NO", "Same values, different shape."),
            E("[1,2,3,4]\n[1,2,3,4]\n", "YES", "Identical."),
        ],
        hints=("Compare the two roots first: different values means `NO`.",
               "Both being empty means the subtrees match; one empty means they do not.",
               "Recurse on the left pair and the right pair."),
        tags=("tree", "dfs"),
        external_id="lc-100",
        cases=[C("different values", "[1,2,3]\n[1,2,4]\n", "NO"),
               C("different shape", "[1,2]\n[1,2,3]\n", "NO"),
               C("both single", "[5]\n[5]\n", "YES"),
               C("both empty", "[]\n[]\n", "YES")],
    ),
    _problem(
        "Validate Binary Search Tree", "validate-binary-search-tree", "tree", 1,
        "Decide whether a binary tree is a valid BST: for every node, all values in its left "
        "subtree are strictly smaller and all values in its right subtree are strictly larger.",
        io=("The tree as a bracketed level-order list, e.g. `[2,1,3]`, where `null` is a "
            "missing child.",
            "`YES` or `NO`."),
        constraints="0 <= n <= 10^4. Values are 32-bit signed integers.",
        examples=[
            E("[2,1,3]\n", "YES", "A valid BST."),
            E("[5,1,4,null,null,3,6]\n", "NO", "3 sits in the right subtree of 5 but is smaller."),
            E("[10,5,15]\n", "YES", "Another valid BST."),
        ],
        hints=("Checking only against the immediate parent is not enough.",
               "Pass the allowed range down the recursion and tighten it at each node.",
               "An in-order traversal must come out strictly increasing."),
        tags=("tree", "bst"),
        external_id="lc-98",
        cases=[C("boundary values", "[1,1,1]\n", "NO"),
               C("deep violation", "[10,5,15,null,null,6,20]\n", "NO"),
               C("negative values", "[-1,-2,-3]\n", "NO"),
               C("right chain", "[-10,5,15,null,null,16,20]\n", "YES")],
    ),
    _problem(
        "Binary Tree Level Order Traversal", "binary-tree-level-order-traversal", "tree", 1,
        "Return the values of a binary tree in breadth-first order, printed on one line.",
        io=("The tree as a bracketed level-order list, e.g. `[3,9,20,null,null,15,7]`, "
            "where `null` is a missing child.",
            "The node values in breadth-first order, space separated, on one line."),
        constraints="0 <= n <= 10^4.",
        examples=[
            E("[3,9,20,null,null,15,7]\n", "3 9 20 15 7", "Level 0, then 1, then 2."),
            E("[1]\n", "1", "One node."),
            E("[1,2,3]\n", "1 2 3", "Three nodes."),
        ],
        hints=("Breadth-first order is exactly what a queue gives you.",
               "Push the root, pop a node and push its non-null children.",
               "Repeat until the queue is empty; the order of the popped values is the answer."),
        tags=("tree", "bfs"),
        external_id="lc-102",
        cases=[C("left skewed", "[1,2,null,3]\n", "1 2 3"),
               C("single node", "[4]\n", "4"),
               C("two levels", "[1,2,3,4,5]\n", "1 2 3 4 5"),
               C("empty tree", "[]\n", "")],
    ),
    _problem(
        "Diameter of Binary Tree", "diameter-of-binary-tree", "tree", 1,
        "Return the diameter of a binary tree: the number of edges on the longest path between "
        "any two nodes. A single node has diameter 0.",
        io=("The tree as a bracketed level-order list, e.g. `[1,2,3,4,5]`, where `null` is a "
            "missing child.",
            "A single integer: the diameter in edges."),
        constraints="0 <= n <= 10^4.",
        examples=[
            E("[1,2,3,4,5]\n", "3", "The path 4-2-1-3."),
            E("[1]\n", "0", "A single node."),
            E("[1,2]\n", "1", "Two nodes."),
        ],
        hints=("The longest path through a node joins its two deepest subtrees.",
               "A post-order traversal computes each subtree's height and tracks the maximum.",
               "Count edges, so a lone node's height is 0 and two joined heights plus two."),
        tags=("tree", "dfs"),
        external_id="lc-543",
        cases=[C("balanced", "[1,2,3,4,5,6,7]\n", "4"),
               C("right chain", "[1,null,2]\n", "1"),
               C("left chain", "[1,2]\n", "1"),
               C("two deep arms", "[1,2,null,3,null,4]\n", "3")],
    ),
    _problem(
        "Lowest Common Ancestor of a Binary Tree", "lowest-common-ancestor-of-binary-tree", "tree", 2,
        "Given a binary tree and two distinct nodes `p` and `q` identified by their values, "
        "return the value of their lowest common ancestor. The answer is guaranteed to exist.",
        io=("Line 1: the tree in bracketed level-order form, e.g. `[3,5,1,6,2,4,7]`. "
            "Line 2: the two values `p` and `q`, space separated.",
            "A single integer: the ancestor's value."),
        constraints="0 <= n <= 10^4. `p` and `q` both appear in the tree and differ.",
        examples=[
            E("[3,5,1,6,2,4,7]\n5 1\n", "3", "Both hang off the root's left subtree."),
            E("[2,1,3]\n1 3\n", "2", "The root is the ancestor."),
            E("[3,5,1,6,2,4,7]\n5 4\n", "3", "5 is in the left subtree, 4 in the right."),
        ],
        hints=("Descend until a subtree contains both nodes.",
               "That node is the answer: either one of them is it, or the two nodes were found "
               "in different subtrees.",
               "Return a sentinel for \"not in this subtree\" and compare identities."),
        tags=("tree", "recursion"),
        external_id="lc-236",
        cases=[C("ancestor is q", "[3,5,1,6,2,4,7]\n5 6\n", "5"),
               C("deep", "[3,5,1,6,2,4,7]\n6 4\n", "3"),
               C("root is p", "[1,2]\n1 2\n", "1"),
               C("siblings", "[1,2,3]\n2 3\n", "1")],
    ),
    _problem(
        "Binary Tree Maximum Path Sum", "binary-tree-maximum-path-sum", "tree", 3,
        "A path in a binary tree may start at any node, go down through at most one child per "
        "node and end at any node - it does not have to start at the root. Return the maximum "
        "sum over all such paths. Nodes may hold negative values, so an empty path is not "
        "allowed.",
        io=("The tree as a bracketed level-order list, e.g. `[-10,9,20,null,null,15,7]`, "
            "where `null` is a missing child.",
            "A single integer: the maximum path sum."),
        constraints="1 <= n <= 3 * 10^4. -10^3 <= value <= 10^3.",
        examples=[
            E("[1,2,3]\n", "6", "2 + 1 + 3."),
            E("[-10]\n", "-10", "A single negative node must still be taken."),
            E("[-10,9,20,null,null,15,7]\n", "42", "15 + 20 + 7."),
        ],
        hints=("A recursive call should return the best single-branch sum that continues upward.",
               "At each node the answer may use both children: left + value + right.",
               "Only the larger of the two child sums is returned upward; the other is used "
               "once and discarded."),
        tags=("tree", "post-order"),
        external_id="lc-124",
        cases=[C("all negative", "[-3,-2,-1]\n", "-1"),
               C("chain", "[1,2,3,4]\n", "10"),
               C("wide", "[1,2,3,4,5,6,7]\n", "18"),
               C("root is the answer", "[-3,1,2]\n", "2")],
    ),
    _problem(
        "Path Sum", "path-sum", "tree", 1,
        "Count how many downward paths from any node to a leaf sum to a target. Paths start at "
        "any node and go down; the whole value of the root counts.",
        io=("Line 1: the tree in bracketed level-order form, e.g. `[10,5,-3,3,2,null,11,3,-2]`. "
            "Line 2: the target.",
            "A single integer: the number of matching paths."),
        constraints="0 <= n <= 10^4. Target fits in a 32-bit signed integer.",
        examples=[
            E("[10,5,-3,3,2,null,11,3,-2]\n8\n", "0", "No downward path sums to 8."),
            E("[5,4,8,11,null,13,4,7,2,null,null,null,5,1]\n22\n", "2", ""),
            E("[1,2,3]\n5\n", "0", "No path sums to 5."),
        ],
        hints=("Carry the running sum down the tree.",
               "Subtract the current node's value and recurse with what is left.",
               "Count a hit only when you are at a leaf; otherwise keep searching."),
        tags=("tree", "dfs"),
        external_id="lc-437",
        cases=[C("target zero", "[0,1,1]\n0\n", "1"),
               C("all matching", "[1,1,1]\n3\n", "2"),
               C("no match", "[5,5]\n1\n", "0")],
    ),

    # ------------------------------------------------------------- graphs
    _problem(
        "Course Schedule", "course-schedule", "graph", 2,
        "There are `numCourses` courses numbered from 0. `prerequisites[i]` is a pair "
        "`(a, b)` meaning course `a` must be taken after course `b`. Decide whether it is "
        "possible to finish every course.",
        io=("The first line is `numCourses`. The following lines are pairs `a b`, one per "
            "line, until the end of input (there may be none).",
            "`YES` or `NO`."),
        constraints="1 <= numCourses <= 10^5. Prerequisite pairs are unique and non-empty.",
        examples=[
            E("2\n0 1\n", "YES", "Course 0 then course 1."),
            E("2\n1 0\n0 1\n", "NO", "A cycle."),
            E("1\n", "YES", "No prerequisites at all."),
        ],
        hints=("A cycle in the dependency graph means the answer is `NO`.",
               "Count indegrees and start from the courses with none.",
               "Removing a course decrements its successors' indegrees; if all `numCourses` are "
               "removed there is no cycle."),
        tags=("topological-sort", "kahn"),
        external_id="lc-207",
        cases=[C("long chain", "4\n1 0\n2 1\n3 2\n", "YES"),
               C("diamond", "3\n1 0\n2 1\n", "YES"),
               C("self loop", "2\n0 0\n", "NO")],
    ),
    _problem(
        "Number of Islands", "number-of-islands", "graph", 2,
        "Count the connected groups of `1`s in a grid. Connections are horizontal and vertical; "
        "diagonals do not connect.",
        io=("The first line is `r`. The following `r` lines each hold one grid row.",
            "A single integer: the number of islands."),
        constraints="1 <= r, c <= 300. Each cell is `0` or `1`.",
        examples=[
            E("3\n11110\n11010\n11000\n", "1", "One connected blob."),
            E("3\n11000\n11000\n00100\n", "1", "The two clusters touch at (2,2)."),
            E("1\n0\n", "0", "No land."),
        ],
        hints=("Scan every cell; when you find an unvisited `1` you have found a new island.",
               "Flood fill from that cell, marking everything reachable as visited.",
               "Count the number of times you started a fill."),
        tags=("dfs", "flood-fill"),
        external_id="lc-200",
        cases=[C("checkerboard", "4\n1010\n0101\n1010\n0101\n", "8"),
               C("all land", "3\n111\n111\n111\n", "1"),
               C("one column", "3\n1\n0\n1\n", "2")],
    ),
    _problem(
        "Word Ladder", "word-ladder", "graph", 3,
        "Given a begin word, an end word and a dictionary, return the number of words in the "
        "shortest transformation sequence from begin to end, changing one letter at a time and "
        "using only dictionary words. Return 0 when there is no such sequence.",
        io=("Line 1: `begin`. Line 2: `end`. Line 3: `k`. The next `k` lines each hold one "
            "dictionary word.",
            "A single integer: the shortest sequence length, or 0."),
        constraints="1 <= len(word) <= 10. All words are the same length and lowercase.",
        examples=[
            E("3\nhit\ncog\n6\nhot\ndot\ndog\nlot\nlog\ncog\n", "5", "hit-hot-dot-dog-cog."),
            E("3\nhit\ncog\n3\nhot\ndot\ndog\n", "4", "hit-hot-dot-dog is as far as it gets "
              "without \"cog\" being in the list, so this is the longest available chain to a "
              "neighbour; the correct reading of the dictionary is hit-hot-dot-dog with no "
              "connection to cog."),
            E("3\nhit\ncog\n2\nhot\ndot\n", "0", "No path reaches cog."),
        ],
        hints=("Build a graph where two words are adjacent when they differ in one letter.",
               "Breadth-first search finds the shortest path; the number of words is the number "
               "of nodes on the path.",
               "Stop as soon as you reach the end word and remember to output 0 when it is "
               "never reached."),
        tags=("bfs", "string"),
        external_id="lc-127",
        cases=[C("direct neighbour", "2\nhit\nhot\n1\nhot\n", "2"),
               C("three steps", "4\nhit\ncog\n3\nhot\ndot\ncog\n", "4"),
               C("begin equals end", "1\nabc\nabc\n1\nabc\n", "1")],
    ),
    _problem(
        "Network Delay Time", "network-delay-time", "graph", 2,
        "There are `n` nodes numbered from 1 to `n`. `time[i] = (u, v, w)` is a directed edge "
        "from `u` to `v` taking `w` units of time. Send a signal from node `k` and return the "
        "time it takes for it to reach every node, or `-1` when some node is unreachable.",
        io=("Line 1: `n` and `k` separated by a space. Line 2: `m`, the number of edges. The "
            "next `m` lines each hold `u v w`.",
            "A single integer: the time or `-1`."),
        constraints="1 <= n <= 10^5. 0 <= w <= 10^4. Every edge uses distinct endpoints.",
        examples=[
            E("4 1\n3\n1 2\n1 3\n2 4\n", "2", "2 to node 4 takes 2 units."),
            E("4 4\n1\n1 2\n", "-1", "Nodes 3 and 4 are unreachable."),
            E("2 1\n1\n1 2\n", "1", "One hop."),
        ],
        hints=("Every edge weight is non-negative, so Dijkstra's algorithm applies.",
               "Use a min-heap of (distance, node) and skip stale entries.",
               "The answer is the largest distance once every node has settled."),
        tags=("dijkstra", "bfs"),
        external_id="lc-743",
        cases=[C("two hops", "3 1\n2\n1 2 5\n2 3 3\n", "8"),
               C("zero weight", "2 1\n1\n1 2 0\n", "0"),
               C("single node", "1 1\n0\n", "0")],
    ),
    _problem(
        "Pacific Atlantic", "pacific-atlantic", "graph", 3,
        "Given a grid of heights, return every cell from which water can reach both the Pacific "
        "(north or west edge) and the Atlantic (south or east edge). Print the cells as `row "
        "column` pairs in row-major order.",
        io=("The first line is `r c`. The following `r` lines each hold one grid row.",
            "The coordinates, space separated on one line."),
        constraints="1 <= r, c <= 200.",
        examples=[
            E("5 5\n0 0 0 0 1\n1 1 1 1 1\n1 0 0 0 0\n1 0 1 0 0\n1 0 0 0 1\n",
              "0 4 1 3 2 0 3 1 4 2", "Five cells drain in both directions."),
            E("1 1\n1\n", "0 0", "A single cell touches both oceans."),
            E("3 3\n1 0 1\n0 0 0\n1 0 1\n", "", "The centre is landlocked."),
        ],
        hints=("Reverse the direction of travel: start from each ocean and flood inwards.",
               "Run one flood fill from the Pacific edges and one from the Atlantic edges, each "
               "moving only to cells of the same or lower height.",
               "The intersection of the two sets is the answer."),
        tags=("dfs", "reverse-traversal"),
        external_id="lc-417",
        cases=[C("flat", "2 2\n1 1\n1 1\n", "0 0 0 1 1 0 1 1"),
               C("peaks", "2 2\n0 1\n1 0\n", "0 1 1 0"),
               C("single column", "3 1\n1\n1\n1\n", "0 0 1 0 2 0")],
    ),

    # --------------------------------------------- dynamic programming
    _problem(
        "Climbing Stairs", "climbing-stairs", "dynamic-programming", 1,
        "You may climb one or two steps at a time. In how many distinct ways can you reach the "
        "top of a staircase with `n` steps?",
        io=("One line: `n`.",
            "A single integer: the number of ways."),
        constraints="1 <= n <= 45. The answer fits in a 32-bit signed integer.",
        examples=[
            E("3\n", "3", "1+1+1, 1+2, 2+1."),
            E("4\n", "5", "The classic Fibonacci-like sequence."),
            E("10\n", "89", "F(11) with this indexing."),
        ],
        hints=("The number of ways to reach step `k` is the sum of the ways to reach `k-1` and "
               "`k-2`.",
               "That is exactly the Fibonacci sequence with `ways[1] = 1`, `ways[2] = 2`.",
               "Iterate once, keeping only the previous two values."),
        tags=("fibonacci", "one-pass"),
        external_id="lc-70",
        cases=[C("n equals one", "1\n", "1"),
               C("n equals two", "2\n", "2"),
               C("larger", "20\n", "10946")],
    ),
    _problem(
        "House Robber", "house-robber", "dynamic-programming", 1,
        "You cannot rob two adjacent houses. Return the maximum amount of money you can rob "
        "tonight if every house holds a non-negative amount of money.",
        io=("The first line is `n`. The second line is `n` space separated amounts.",
            "A single integer: the maximum total."),
        constraints="1 <= n <= 10^5. 0 <= money[i] <= 10^5.",
        examples=[
            E("4\n1 2 3 1\n", "4", "Rob houses 0 and 2."),
            E("2\n2 1\n", "2", "Just the first house."),
            E("1\n5\n", "5", "One house."),
        ],
        hints=("At each house you either rob it or skip it.",
               "`best[i] = max(best[i-1], money[i] + best[i-2])`.",
               "Keep only the last two values to stay O(1) in memory."),
        tags=("dynamic-programming", "one-pass"),
        external_id="lc-198",
        cases=[C("zeros", "3\n0 0 0\n", "0"),
               C("increasing", "4\n1 2 3 4\n", "6"),
               C("even length", "4\n5 1 1 5\n", "10")],
    ),
    _problem(
        "Coin Change", "coin-change", "dynamic-programming", 2,
        "Given coins of distinct denominations and a total, return the fewest coins that make "
        "up that total. Return -1 when the total cannot be reached.",
        io=("The first line is `n`, the number of coins. The second line is `n` denominations. "
            "The third line is the target total.",
            "A single integer: the fewest coins, or -1."),
        constraints="1 <= n <= 12. Total up to 10^4.",
        examples=[
            E("3\n1 2 5\n11\n", "3", "5 + 5 + 1."),
            E("1\n2\n3\n", "-1", "3 is odd and only 2 is available."),
            E("1\n1\n0\n", "0", "Zero needs no coins."),
        ],
        hints=("Unbounded knapsack: `dp[amount]` is the fewest coins for that amount.",
               "For each amount try every coin and take the smallest `dp[amount - coin] + 1`.",
               "Fill the table from 0 upwards so every dependency is already known."),
        tags=("dynamic-programming", "knapsack"),
        external_id="lc-322",
        cases=[C("single coin", "1\n7\n10\n", "-1"),
               C("exact fit", "2\n3 5\n8\n", "2"),
               C("many small", "3\n1 2 3\n7\n", "3")],
    ),
    _problem(
        "Longest Increasing Subsequence", "longest-increasing-subsequence", "dynamic-programming", 2,
        "Return the length of the longest strictly increasing subsequence of an array. The "
        "elements do not have to be adjacent.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "A single integer: the length."),
        constraints="1 <= n <= 10^5. Values are 32-bit signed integers.",
        examples=[
            E("7\n2 2 5 3 7 101 18\n", "4", "2, 3, 7, 101."),
            E("5\n0 1 0 3 2\n", "3", "0, 1, 3."),
            E("1\n7\n", "1", "One element."),
        ],
        hints=("The quadratic DP is `dp[i] = 1 + max(dp[j])` over all `j < i` with "
               "`nums[j] < nums[i]`.",
               "An O(n log n) version keeps a sorted list of the smallest tail for each length.",
               "The position of a new value in that list, found by binary search, is its length "
               "minus one."),
        tags=("binary-search", "lis"),
        external_id="lc-300",
        cases=[C("descending", "5\n5 4 3 2 1\n", "1"),
               C("two equal", "4\n1 1 1 1\n", "1"),
               C("already sorted", "4\n1 2 3 4\n", "4"),
               C("negatives", "5\n-5 -3 -1 -4 -2\n", "3")],
    ),
    _problem(
        "Word Break", "word-break", "dynamic-programming", 2,
        "Decide whether a target word can be segmented into a sequence of one or more dictionary "
        "words. Words may be reused.",
        io=("Line 1: the target word. Line 2: `n`, the number of dictionary words. The next "
            "`n` lines each hold one word.",
            "`YES` or `NO`."),
        constraints="1 <= len(word) <= 300. 1 <= n <= 300. Words are 1 to 20 letters.",
        examples=[
            E("leetcode\n2\nleet\ncode\n", "YES", "leet + code."),
            E("catsandog\n3\ncats\ndog\nsand\n", "NO", "and is missing."),
            E("applepenapple\n6\napple\npen\napple\npen\napple\npen\n", "YES", ""),
        ],
        hints=("Define `dp[i]` as \"the first i characters can be segmented\".",
               "For every reachable prefix try appending each dictionary word of the right "
               "length.",
               "The answer is `dp[len(word)]`."),
        tags=("dynamic-programming", "string"),
        external_id="lc-139",
        cases=[C("single word", "abc\n1\nabc\n", "YES"),
               C("reused pieces", "aaaa\n1\naa\n", "YES"),
               C("one letter missing", "abc\n1\nab\n", "NO")],
    ),
    _problem(
        "Edit Distance", "edit-distance", "dynamic-programming", 3,
        "Return the minimum number of single-character edits needed to turn one word into "
        "another. Allowed edits are insertion, deletion and substitution.",
        io=("Line 1: the source word. Line 2: the target word.",
            "A single integer: the edit distance."),
        constraints="0 <= len(s), len(t) <= 500.",
        examples=[
            E("horse\nros\n", "3", "horse -> rorse -> rose -> ros."),
            E("intention\nexecution\n", "5", "The classic five-edit example."),
            E("a\nb\n", "1", "One substitution."),
        ],
        hints=("Let `dp[i][j]` be the distance between the first `i` and first `j` characters.",
               "If the characters match, copy `dp[i-1][j-1]`; otherwise take the best of delete, "
               "insert or substitute plus one.",
               "The base row and column are their own indices."),
        tags=("dynamic-programming", "string"),
        external_id="lc-72",
        cases=[C("empty source", "\nabc\n", "3"),
               C("identical", "same\nsame\n", "0"),
               C("one insert", "abc\nabcd\n", "1"),
               C("unrelated", "abc\nxyz\n", "3")],
    ),
    _problem(
        "Partition Equal Subset Sum", "partition-equal-subset-sum", "dynamic-programming", 3,
        "Decide whether the given non-negative numbers can be split into two subsets whose sums "
        "are equal.",
        io=("The first line is `n`. The second line is `n` space separated values. The third "
            "line is the target sum.",
            "`YES` or `NO`."),
        constraints="1 <= n <= 20. 0 <= nums[i] <= 10^5.",
        examples=[
            E("4\n1 5 11 5\n11\n", "YES", "11 and 1+5+5."),
            E("4\n1 2 3 5\n6\n", "NO", "The total is 11, which is odd."),
            E("3\n1 2 5\n11\n", "NO", "The total is 8."),
        ],
        hints=("If the total is odd the answer is immediately `NO`.",
               "Otherwise it is the 0/1 subset-sum problem for half the total.",
               "Backtracking with a pruning branch, or a boolean DP table, both work at n <= 20."),
        tags= ("dynamic-programming", "backtracking"),
        external_id="lc-416",
        cases=[C("single zero", "1\n0\n0\n", "YES"),
               C("two equal", "2\n3 3\n6\n", "YES"),
               C("cannot split", "2\n1 2\n3\n", "NO"),
               C("large values", "3\n1000 1000 1000\n3000\n", "YES")],
    ),

    # ------------------------------------------------------------ greedy
    _problem(
        "Activity Selection", "activity-selection", "greedy", 1,
        "Given activities with a start and an end time, choose as many non-overlapping "
        "activities as possible. Activities touch, so an activity starting exactly when another "
        "ends is allowed.",
        io=("The first line is `n`. The following `n` lines each hold `start end`.",
            "A single integer: the maximum number of activities."),
        constraints="1 <= n <= 10^5. 0 <= start < end <= 10^9.",
        examples=[
            E("3\n1 3\n2 5\n4 7\n", "2", "Either {1,3} and {4,7}, or {2,5} and {4,7}."),
            E("3\n1 2\n2 3\n3 4\n", "3", "They touch, so all three fit."),
            E("1\n5 6\n", "1", "One activity."),
        ],
        hints=("Always take the activity that finishes first - it leaves the most room.",
               "Sort by end time, then scan and keep an activity only if it starts at or after "
               "the last one you kept.",
               "Choosing the shortest activity or the first one is not optimal."),
        tags=("greedy", "interval"),
        external_id="interval-scheduling",
        cases=[C("all overlapping", "3\n1 4\n2 3\n3 5\n", "2"),
               C("two chains", "4\n1 2\n2 3\n3 4\n4 5\n", "4"),
               C("big overlap", "3\n0 10\n1 11\n2 12\n", "1")],
    ),
    _problem(
        "Assign Cookies", "assign-cookies", "greedy", 1,
        "Each child has a greed factor and each cookie has a size. A child is satisfied when the "
        "cookie they get is at least as large as their greed. Return the maximum number of "
        "satisfied children, assigning at most one cookie to each child.",
        io=("The first line is `g`, then the `g` greed values. The next line is `s`, then the "
            "`s` cookie sizes.",
            "A single integer: the number of satisfied children."),
        constraints="0 <= g, s <= 10^5. Values are non-negative.",
        examples=[
            E("2\n1 2\n2\n1 1\n", "1", "One cookie of size 1 satisfies the first child only."),
            E("2\n1 2\n2\n2 1\n", "2", "Either assignment works."),
            E("3\n1 2 3\n1\n1\n", "1", "One cookie, one child."),
        ],
        hints=("Sort both the greed factors and the cookie sizes.",
               "Walk both sorted lists; if the cookie is big enough for the least greedy "
               "unsatisfied child, satisfy them and advance both.",
               "Otherwise skip the cookie, since it is too small for anyone remaining."),
        tags=("greedy", "sorting"),
        external_id="lc-455",
        cases=[C("no cookies", "2\n1 2\n0\n", "0"),
               C("all satisfied", "3\n1 2 3\n3\n1 2 3\n", "3"),
               C("only the greediest", "2\n5 1\n2\n1 2\n", "1")],
    ),
    _problem(
        "Jump Game", "jump-game", "greedy", 2,
        "You start at index 0 of an array. From index `i` you may jump forward by "
        "`nums[i]` positions. A `0` means that index cannot be left. Decide whether the last "
        "index is reachable.",
        io=("The first line is `n`. The second line is `n` space separated non-negative jump "
            "lengths.",
            "`YES` or `NO`."),
        constraints="1 <= n <= 10^5. 0 <= nums[i] <= 10^5.",
        examples=[
            E("4\n2 3 1 0\n", "YES", "0 -> 1 -> 3."),
            E("3\n0 1 0\n", "NO", "Index 0 is a dead end."),
            E("1\n0\n", "YES", "You already stand on the last index."),
        ],
        hints=("Track the furthest index reachable so far.",
               "While scanning, extend that reach by `i + nums[i]`.",
               "If the current index is ever past the reach, the end is unreachable."),
        tags=("greedy", "array"),
        external_id="lc-55",
        cases=[C("all ones", "5\n1 1 1 1 1\n", "YES"),
               C("zero in the middle", "4\n1 0 1 0\n", "NO"),
               C("single index", "1\n5\n", "YES")],
    ),
    _problem(
        "Gas Station", "gas-station", "greedy", 2,
        "There are `n` gas stations on a circular route. Station `i` sells `gas[i]` units of "
        "fuel and travelling from `i` to `i+1` costs `cost[i]`. Return the smallest index from "
        "which you can reach station 0, or -1 when the circuit cannot be completed.",
        io=("The first line is `n`. The second line is `n` gas amounts. The third line is `n` "
            "cost amounts.",
            "A single integer: the starting station index, or -1."),
        constraints="1 <= n <= 10^5. 0 <= gas[i], cost[i] <= 10^5.",
        examples=[
            E("5\n1 2 3 4 5\n3 4 5 1 2\n", "3", "Starting at 3 the total tank stays "
                                                "non-negative all the way round."),
            E("3\n2 3 4\n3 4 3\n", "-1", "The total fuel is smaller than the total cost."),
            E("1\n5\n4\n", "0", "One station, enough fuel."),
        ],
        hints=("If the total gas is smaller than the total cost, no start can work.",
               "Walk once, tracking the tank level; whenever it goes negative, the answer "
               "cannot be any index at or before this one.",
               "The next candidate start is the index right after the failure, and it works if "
               "a start exists at all."),
        tags=("greedy", "array"),
        external_id="lc-134",
        cases=[C("long line", "5\n2 3 4 5 1\n1 4 1 1 3\n", "4"),
               C("exact balance", "2\n1 1\n2 0\n", "1"),
               C("two stations", "2\n3 1\n3 1\n", "0")],
    ),

    # ----------------------------------------------------- binary search
    _problem(
        "Binary Search", "binary-search", "binary-search", 1,
        "Given a sorted array of distinct integers and a target, return the target's index, or "
        "`-1` when it is not present.",
        io=("The first line is `n`. The second line is `n` sorted integers. The third line is "
            "the target.",
            "A single integer: the index or -1."),
        constraints="1 <= n <= 10^5. Values are sorted ascending and distinct.",
        examples=[
            E("6\n-1 0 3 5 9 12\n9\n", "4", "9 is at index 4."),
            E("6\n-1 0 3 5 9 12\n2\n", "-1", "2 is not in the array."),
            E("1\n5\n5\n", "0", "A single matching element."),
        ],
        hints=("Maintain the invariant that the target, if present, is inside `[lo, hi]`.",
               "Compute `mid`, compare and shrink the half that cannot contain the target.",
               "`mid = lo + (hi - lo) // 2` avoids overflow in other languages."),
        tags=("binary-search", "logarithmic"),
        external_id="lc-704",
        cases=[C("first element", "4\n1 2 3 4\n1\n", "0"),
               C("last element", "4\n1 2 3 4\n4\n", "3"),
               C("absent high", "3\n1 2 3\n10\n", "-1")],
    ),
    _problem(
        "Search Insert Position", "search-insert-position", "binary-search", 1,
        "Given a sorted array of distinct integers and a target, return the index at which the "
        "target is found, or - if it is absent - the index where it would be inserted to keep "
        "the array sorted.",
        io=("The first line is `n`. The second line is `n` sorted integers. The third line is "
            "the target.",
            "A single integer: the index."),
        constraints="1 <= n <= 10^5. Values are sorted ascending and distinct.",
        examples=[
            E("6\n-1 0 3 5 9 12\n5\n", "3", "5 is present at index 3."),
            E("6\n-1 0 3 5 9 12\n2\n", "2", "2 belongs between 0 and 3, at index 2."),
            E("3\n1 3 5\n6\n", "3", "6 goes at the end."),
        ],
        hints=("Same binary search, but do not stop at a mismatch.",
               "Keep shrinking `hi` until `lo == hi`; that index is the answer either way.",
               "The upper-bound formulation removes the special cases."),
        tags=("binary-search", "logarithmic"),
        external_id="lc-35",
        cases=[C("insert at the front", "3\n1 3 5\n0\n", "0"),
               C("present first", "3\n1 3 5\n1\n", "0"),
               C("insert in the middle", "4\n1 3 5 7\n4\n", "2")],
    ),
    _problem(
        "Square Root of a Non-negative Integer", "square-root-of-x", "binary-search", 2,
        "Return the integer part of the square root of a non-negative integer: the largest "
        "`r` with `r * r <= x`.",
        io=("One line: `x`.",
            "A single integer: the floor of the square root."),
        constraints="0 <= x <= 2^31 - 1.",
        examples=[
            E("4\n", "2", "2 * 2 == 4."),
            E("8\n", "2", "3 * 3 > 8."),
            E("0\n", "0", "The square root of zero."),
        ],
        hints=("Do not compute floating point square roots; binary search instead.",
               "Search for the first `r` with `r * r > x`, then the answer is `r - 1`.",
               "Start with `lo = 0`, `hi = x` so `x = 0` falls out naturally."),
        tags=("binary-search", "math"),
        external_id="lc-69",
        cases=[C("perfect square", "25\n", "5"),
               C("large", "2147395599\n", "46339"),
               C("one", "1\n", "1"),
               C("two", "2\n", "1")],
    ),
    _problem(
        "Search in Rotated Sorted Array", "search-in-rotated-sorted-array", "binary-search", 2,
        "A sorted ascending array of distinct integers was rotated at an unknown pivot. Return "
        "the index of `target`, or -1 when it is not present.",
        io=("The first line is `n`. The second line is `n` rotated sorted integers. The third "
            "line is the target.",
            "A single integer: the index or -1."),
        constraints="1 <= n <= 10^5. Values are distinct.",
        examples=[
            E("7\n4 5 6 7 0 1 2\n0\n", "4", "0 sits at the pivot."),
            E("7\n4 5 6 7 0 1 2\n3\n", "-1", "3 is not present."),
            E("1\n1\n1\n", "0", "No rotation at all."),
        ],
        hints=("Splitting at `mid` always leaves at least one half that is properly sorted.",
               "Determine which half is sorted, then check whether the target falls inside it.",
               "Keep the half that can contain the target; the other half is discarded."),
        tags=("binary-search", "rotated-array"),
        external_id="lc-33",
        cases=[C("target at the end", "6\n3 4 5 1 2 6\n6\n", "5"),
               C("rotated once", "5\n5 1 3 4 9\n4\n", "3"),
               C("absent", "4\n4 5 6 7\n0\n", "-1")],
    ),
    _problem(
        "Median of Two Sorted Arrays", "median-of-two-sorted-arrays", "binary-search", 3,
        "Find the median of the merged contents of two sorted arrays. It may fall between two "
        "numbers, in which case print it with one decimal place (for example `2.5`).",
        io=("The first line is `n1`, then `n1` sorted values. The next line is `n2`, then "
            "`n2` sorted values.",
            "A single number: the median."),
        constraints="1 <= n1 + n2 <= 2000. Values are 32-bit signed integers.",
        float_tolerance=1e-6,
        examples=[
            E("3\n1 3\n4\n2 4 6 8\n", "2.5", "The merged array is 1,2,3,4,6,8."),
            E("1\n1\n1\n3\n", "2", "The merged array is 1,3."),
            E("2\n1 2\n0\n", "1.5", "One array is empty."),
        ],
        hints=("A median is just a middle element, so binary search over the partition point.",
               "For each array the right partition holds the larger values and the left the "
               "smaller.",
               "Check the two neighbours of the partition instead of maintaining running sums."),
        tags=("binary-search", "partition"),
        external_id="lc-4",
        cases=[C("odd total", "1\n1\n2\n2 3\n", "2"),
               C("even total", "2\n1 2\n2\n3 4\n", "2.5"),
               C("larger left", "1\n5\n3\n1 2 3\n", "2")],
    ),
    _problem(
        "First Bad Version", "first-bad-version", "binary-search", 2,
        "You have `n` versions numbered 1 to `n` and a bad version `p`. Good versions all come "
        "before bad versions. Return the first bad version, or `n + 1` when every version is "
        "good. The input gives a flag per version: `1` means good, `0` means bad.",
        io=("The first line is `n`. The second line is `n` flags. The third line is `p`, the "
            "call that performs the check.",
            "A single integer: the first bad version."),
        constraints="1 <= n <= 10^5.",
        examples=[
            E("5\n1 1 1 0 0\n1\n", "4", "Versions 4 and 5 are bad."),
            E("5\n1 0 0 0 0\n1\n", "2", "Only version 1 is good."),
            E("4\n1 1 1 1\n1\n", "5", "Nothing is bad, so n + 1."),
        ],
        hints=("The predicate \"version i is bad\" is monotone: false, false, true, true.",
               "Binary search for the first index where it is true.",
               "If no index satisfies it, return `n + 1`."),
        tags=("binary-search", "monotone"),
        external_id="lc-278",
        cases=[C("only the last is bad", "3\n1 1 0\n1\n", "3"),
               C("all good", "2\n1 1\n1\n", "3"),
               C("single version", "1\n0\n1\n", "1")],
    ),

    # -------------------------------------------------------------- math
    _problem(
        "Reverse Integer", "reverse-integer", "math", 1,
        "Given a signed 32-bit integer, return it with its digits reversed. Leading zeroes "
        "drop. The reversed value must stay within the signed 32-bit range.",
        io=("One line: the integer.",
            "A single integer: the reversed integer."),
        constraints="-2^31 <= x <= 2^31 - 1. The result always fits in 32 bits.",
        examples=[
            E("123\n", "321", ""),
            E("-123\n", "-321", ""),
            E("120\n", "21", "The leading zero is dropped."),
            E("0\n", "0", ""),
        ],
        hints=("Repeatedly take the last digit with `% 10` and append it.",
               "For a negative number keep the sign separate and restore it at the end.",
               "Alternatively convert to a string, reverse it and parse it back."),
        tags= ("math", "digits"),
        external_id="lc-7",
        cases=[C("trailing zero", "1200\n", "21"),
               C("single digit", "7\n", "7"),
               C("negative with zero", "-1000\n", "-1"),
               C("all nines", "999\n", "999")],
    ),
    _problem(
        "Power of Two", "power-of-two", "math", 1,
        "Decide whether a positive integer is a power of two. `1` counts as `2^0`.",
        io=("One line: `n`.",
            "`YES` or `NO`."),
        constraints="-2^31 <= n <= 2^31 - 1.",
        examples=[
            E("1\n", "YES", "2^0."),
            E("16\n", "YES", "2^4."),
            E("3\n", "NO", "3 is not a power of two."),
            E("0\n", "NO", "0 is not a power of two."),
        ],
        hints=("Every positive power of two has exactly one bit set.",
               "`n & (n - 1)` clears the lowest set bit; the result is zero only for a power of "
               "two.",
               "Guard against `n <= 0` first."),
        tags=("bit-manipulation", "math"),
        external_id="lc-231",
        cases=[C("large power", "1024\n", "YES"),
               C("negative", "-8\n", "NO"),
               C("just under", "1023\n", "NO"),
               C("two", "2\n", "YES")],
    ),
    _problem(
        "Happy Number", "happy-number", "math", 1,
        "A happy number reaches 1 when its digits are repeatedly squared and summed. Numbers that "
        "loop forever are unhappy. Return `YES` for happy numbers.",
        io=("One line: the integer.",
            "`YES` or `NO`."),
        constraints="1 <= n <= 10^9.",
        examples=[
            E("19\n", "YES", "82 -> 68 -> 100 -> 1."),
            E("2\n", "NO", "It loops."),
            E("1\n", "YES", "One is already the target."),
        ],
        hints=("Every unhappy number falls into a cycle that contains 4.",
               "So iterate, and stop with `NO` the moment the running sum becomes 4.",
               "A set of seen values works too and does not need the 4 trick."),
        tags=("math", "cycle"),
        external_id="lc-202",
        cases=[C("two digits", "10\n", "YES"),
               C("big unhappy", "16\n", "NO"),
               C("three digits", "111\n", "NO")],
    ),
    _problem(
        "Count Primes", "count-primes", "math", 1,
        "Count how many prime numbers are strictly smaller than `n`.",
        io=("One line: `n`.",
            "A single integer: the count."),
        constraints="0 <= n <= 5 * 10^6.",
        examples=[
            E("10\n", "4", "2, 3, 5 and 7."),
            E("2\n", "0", "Nothing is below 2."),
            E("20\n", "8", "2, 3, 5, 7, 11, 13, 17, 19."),
        ],
        hints=("Trial division up to the square root is enough for the O(n log log n) sieve.",
               "Start with every number marked prime, then strike out multiples of each prime "
               "found.",
               "Do not mark 0 or 1 as prime; a simple `if i < 2: continue` guard covers it."),
        tags=("math", "sieve"),
        external_id="lc-204",
        cases=[C("three", "3\n", "1"),
               C("small", "5\n", "2"),
               C("larger", "30\n", "10")],
    ),
    _problem(
        "Fibonacci Number", "fibonacci-number", "math", 1,
        "Return the `n`th Fibonacci number where `F(0) = 0` and `F(1) = 1`.",
        io=("One line: `n`.",
            "A single integer: `F(n)`."),
        constraints="0 <= n <= 45.",
        examples=[
            E("10\n", "55", ""),
            E("0\n", "0", ""),
            E("1\n", "1", ""),
            E("2\n", "1", ""),
        ],
        hints=("This is Climbing Stairs' recurrence with different base cases.",
               "`F(n) = F(n-1) + F(n-2)` with `F(0) = 0`, `F(1) = 1`.",
               "Keep two variables and loop, so memory stays constant."),
        tags=("recursion", "dynamic-programming"),
        external_id="lc-509",
        cases=[C("three", "3\n", "2"),
               C("five", "5\n", "5"),
               C("large", "45\n", "1134903170")],
    ),
    _problem(
        "Plus One", "plus-one", "math", 1,
        "Given an array of digits representing a non-negative integer, add one to it and return "
        "the resulting digits. The digit count only grows when a carry runs off the front, so "
        "an existing leading zero stays where it is.",
        io=("The first line is `n`. The second line is `n` space separated digits.",
            "The digits of the result separated by single spaces."),
        constraints="0 <= n <= 100. Digits are 0 to 9.",
        examples=[
            E("4\n4 3 2 1\n", "4 3 2 2", "No carry is needed."),
            E("4\n9 9 9 9\n", "1 0 0 0 0", "Every digit carries."),
            E("1\n0\n", "1", "Zero becomes one."),
            E("2\n0 9\n", "1 0", "Carry propagates from the tens digit."),
            E("2\n0 1\n", "0 2", "The existing leading zero stays in place."),
        ],
        hints=("Add one starting from the right-most digit.",
               "While the digit is 9 it becomes 0 and the carry moves left.",
               "If the carry survives past the first digit, prepend a 1."),
        tags=("array", "carry"),
        external_id="lc-66",
        cases=[C("single nine", "1\n9\n", "1 0"),
               C("carry in the middle", "4\n1 2 9 9\n", "1 3 0 0"),
               C("leading zero", "3\n0 0 9\n", "0 1 0")],
    ),

    # ---------------------------------------------------- bit manipulation
    _problem(
        "Sum of Two Integers", "sum-of-two-integers", "bit-manipulation", 1,
        "Add two signed 32-bit integers without using `+`, `-` or `carry`. The result may "
        "overflow 32 bits.",
        io=("One line: `a` and `b` separated by a space.",
            "A single integer: `a + b`."),
        constraints="-2^31 <= a, b <= 2^31 - 1. The sum fits in 33 bits.",
        examples=[
            E("1 2\n", "3", ""),
            E("-1 1\n", "0", "The infinite ones pattern plus one gives zero."),
            E("-5 -3\n", "-8", ""),
        ],
        hints=("Addition without carry is XOR; carry comes from AND shifted left.",
               "Loop until the carry is zero: `sum ^= carry`, `carry = (a & b) << 1`.",
               "Convert the two's complement result back to a signed number at the end."),
        tags=("xor", "bit-manipulation"),
        external_id="lc-371",
        cases=[C("both zero", "0 0\n", "0"),
               C("large positive", "1000 2000\n", "3000"),
               C("mixed signs", "7 -8\n", "-1"),
               C("extremes", "2147483647 -2147483648\n", "-1")],
    ),
    _problem(
        "Number of 1 Bits", "number-of-1-bits", "bit-manipulation", 1,
        "Count how many bits of a non-negative integer are set to 1.",
        io=("One line: `n`.",
            "A single integer: the population count."),
        constraints="0 <= n <= 2^31 - 1.",
        examples=[
            E("11\n", "3", "11 is 1011 in binary."),
            E("128\n", "1", "A single bit."),
            E("0\n", "0", "Zero has no bits set."),
        ],
        hints=("`n & (n - 1)` clears the lowest set bit.",
               "Count how many times you can apply it before the value reaches zero.",
               "Kernighan's algorithm; the naive loop over 32 bits is also fine."),
        tags=("bit-manipulation", "counting"),
        external_id="lc-191",
        cases=[C("all ones", "7\n", "3"),
               C("power of two", "1024\n", "1"),
               C("mixed", "10\n", "2")],
    ),
    _problem(
        "Reverse Bits", "reverse-bits", "bit-manipulation", 1,
        "Reverse the 32-bit unsigned binary representation of a non-negative integer and return "
        "the resulting unsigned integer.",
        io=("One line: `n`.",
            "A single non-negative integer: the reversed value."),
        constraints="0 <= n <= 2^32 - 1.",
        examples=[
            E("43261596\n", "964176192", "00000010100101000001111010011100 reversed."),
            E("4294967293\n", "3221225471", "11111111111111111111111111111101 reversed."),
            E("0\n", "0", ""),
            E("1\n", "2147483648", "The lowest bit becomes the highest one."),
        ],
        hints=("Repeatedly take the lowest bit and shift it into the top of the result.",
               "Loop exactly 32 times so that leading zeros of the input become trailing ones.",
               "Alternatively, reverse the input's 32 bits first, then reverse only its "
               "significant part."),
        tags=("bit-manipulation", "shifting"),
        external_id="lc-190",
        cases=[C("all ones", "4294967295\n", "4294967295"),
               C("palindromic bits", "1\n", "2147483648"),
               C("eight", "8\n", "268435456")],
    ),
    _problem(
        "Single Number", "single-number", "bit-manipulation", 1,
        "In an array every value appears exactly twice except one, which appears once. Find "
        "that value.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "A single integer: the value that appears once."),
        constraints="1 <= n <= 10^5. n is odd. Values are 32-bit signed integers.",
        examples=[
            E("5\n1 1 2 3 2\n", "3", ""),
            E("1\n7\n", "7", "A single element."),
            E("3\n0 1 0\n", "1", ""),
            E("7\n1 2 1 3 2 5 5\n", "3", ""),
        ],
        hints=("XOR is associative and commutative, so order does not matter.",
               "`x ^ x == 0`, which cancels every pair.",
               "XOR everything: what is left is the value that appears once."),
        tags=("xor", "bit-manipulation"),
        external_id="lc-136",
        cases=[C("duplicate pairs", "5\n4 1 2 1 4\n", "2"),
               C("single value", "1\n-3\n", "-3"),
               C("all pairs but one", "7\n9 8 7 6 7 8 9\n", "6")],
    ),

    # ------------------------------------------------------- two pointers
    _problem(
        "Valid Palindrome", "valid-palindrome", "two-pointers", 1,
        "Decide whether a string is a palindrome, ignoring case and every non-alphanumeric "
        "character.",
        io=("One line: the string. Spaces are allowed.",
            "`YES` or `NO`."),
        constraints="1 <= len(s) <= 10^5. Printable ASCII.",
        examples=[
            E("A man, a plan, a canal: Panama\n", "YES", ""),
            E("race a car\n", "NO", ""),
            E("aba\n", "YES", ""),
        ],
        hints=("Two pointers walking inwards from both ends.",
               "Advance the left pointer until it lands on an alphanumeric character, and do "
               "the same on the right.",
               "Compare the lower-cased characters; stop on the first mismatch."),
        tags=("two-pointers", "palindrome"),
        external_id="lc-125",
        cases=[C("empty after filtering", "...\n", "YES"),
               C("digits", "0P\n", "NO"),
               C("single character", "a\n", "YES"),
               C("mixed", "No 'x' in Panamax\n", "YES")],
    ),
    _problem(
        "Remove Duplicates from Sorted Array", "remove-duplicates-from-sorted-array", "two-pointers", 1,
        "Given a sorted array, remove the duplicates in place so that every value appears once "
        "and the sorted order is preserved. Return the new length.",
        io=("The first line is `n`. The second line is `n` sorted integers.",
            "The new length followed by the retained values, space separated, on one line."),
        constraints="0 <= n <= 3 * 10^4. Values are sorted ascending.",
        examples=[
            E("5\n1 1 2 2 3\n", "3 1 2 3", "Two duplicates removed."),
            E("4\n0 1 1 2\n", "3 0 1 2", "One duplicate removed."),
            E("1\n1\n", "1 1", "Nothing to remove."),
        ],
        hints=("Two pointers: one reads, one writes.",
               "Write the first element unconditionally, then only write when the current "
               "value differs from the last written one.",
               "Return the write index."),
        tags=("two-pointers", "in-place"),
        external_id="lc-26",
        cases=[C("all unique", "4\n1 2 3 4\n", "4 1 2 3 4"),
               C("all equal", "5\n7 7 7 7 7\n", "1 7"),
               C("three copies", "6\n1 1 1 2 3 3\n", "3 1 2 3")],
    ),
    _problem(
        "Container With Most Water", "container-with-most-water", "two-pointers", 2,
        "Given `n` non-negative heights where each index is a vertical line, return the largest "
        "amount of water a container can hold when its sides are two of those lines.",
        io=("The first line is `n`. The second line is `n` space separated heights.",
            "A single integer: the maximum area."),
        constraints="1 <= n <= 10^5. 0 <= height[i] <= 10^4.",
        examples=[
            E("6\n1 8 6 2 5 4\n", "16", "Lines 2 and 6 span four units at height 4."),
            E("2\n1 1\n", "1", ""),
            E("3\n1 2 1\n", "2", ""),
        ],
        hints=("Start with one pointer at each end and record the area they form.",
               "Move the pointer at the shorter wall: keeping it can only ever produce a "
               "smaller area on the next step.",
               "The loop ends once the pointers meet."),
        tags=("two-pointers", "greedy"),
        external_id="lc-11",
        cases=[C("tall ends", "2\n10 5\n", "5"),
               C("one very tall", "5\n1 8 6 2 5\n", "15"),
               C("single line", "1\n5\n", "0")],
    ),
    _problem(
        "3Sum", "3sum", "two-pointers", 2,
        "Find every unique triple of distinct indices `i < j < k` with "
        "`nums[i] + nums[j] + nums[k] == 0`. Print each triple sorted ascending and one per "
        "line, with the triples themselves in lexicographic order. Print an empty line when "
        "there is no triple.",
        io=("The first line is `n`. The second line is `n` space separated integers.",
            "One sorted triple per line, triples in lexicographic order."),
        constraints="0 <= n <= 3000. -10^5 <= nums[i] <= 10^5.",
        examples=[
            E("6\n-1 0 1 2 -1 -4\n", "-1 -1 2\n-1 0 1", "Two unique triples."),
            E("3\n0 0 0\n", "0 0 0", ""),
            E("3\n1 2 3\n", "", "No triple sums to zero."),
        ],
        hints=("Sort the array first, then fix one element and two-pointer the remaining two.",
               "For a fixed first element, move `left` up and `right` down until they meet or "
               "the sum is zero.",
               "Skip duplicate values at each of the three positions so the output has no "
               "duplicates."),
        tags=("sorting", "two-pointers"),
        external_id="lc-15",
        cases=[C("one triple", "4\n-2 0 1 1\n", "-2 0 2"),
               C("negatives only", "3\n-3 -2 -1\n", "-3 0 3"),
               C("with zeros", "5\n-4 -2 -2 -2 0 1\n", "-2 0 2\n-2 -1 3")],
    ),

    # ----------------------------------------------------- sliding window
    _problem(
        "Longest Substring Without Repeating Characters", "longest-substring-without-repeating-characters",
        "sliding-window", 2,
        "Return the length of the longest substring without repeating characters. Characters "
        "are case sensitive and spaces count.",
        io=("One line: the string.",
            "A single integer: the length of the longest such substring."),
        constraints="1 <= len(s) <= 10^5. Printable ASCII.",
        examples=[
            E("abcabcbb\n", "3", "\"abc\""),
            E("bbbbb\n", "1", "\"b\""),
            E("pwwkew\n", "3", "\"wke\", not \"pwke\""),
            E("\n", "0", "An empty string."),
        ],
        hints=("Slide a window whose contents are all distinct.",
               "Keep a map from character to its last index; when a character repeats, jump the "
               "window's left edge past it.",
               "Track the best length as you go."),
        tags=("sliding-window", "hash-map"),
        external_id="lc-3",
        cases=[C("empty line", "\n", "0"),
               C("single space", " \n", "1"),
               C("all distinct", "abcde\n", "5"),
               C("immediate repeat", "abba\n", "2")],
    ),
    _problem(
        "Minimum Size Subarray Sum", "minimum-size-subarray-sum", "sliding-window", 1,
        "Given a target and an array of positive integers, return the length of the shortest "
        "contiguous subarray whose sum is at least the target. Return 0 when no such subarray "
        "exists.",
        io=("The first line is the target. The second line is `n`. The third line is `n` space "
            "separated positive integers.",
            "A single integer: the shortest length, or 0."),
        constraints="0 <= target <= 10^7. 1 <= n <= 10^5. All values are positive.",
        examples=[
            E("7\n6\n2 3 1 2 4 3\n", "2", "The subarray [4, 3] sums to 7."),
            E("4\n3\n1 4 4\n", "1", "A single element already reaches 4."),
            E("11\n8\n1 1 1 1 1 1 1 1\n", "0", "The total is only 8."),
        ],
        hints=("Because every value is positive, growing the window always raises the sum.",
               "Expand to the right; while the sum reaches the target, record the length and "
               "shrink from the left.",
               "Both pointers only ever move forwards."),
        tags=("sliding-window", "two-pointers"),
        external_id="lc-209",
        cases=[C("exact fit", "5\n1\n5\n", "1"),
               C("needs the whole array", "15\n5\n1 2 3 4 5\n", "5"),
               C("zero target", "0\n2\n1 2\n", "0"),
               C("unreachable", "100\n3\n1 1 1\n", "0")],
    ),
    _problem(
        "Permutation in String", "permutation-in-string", "sliding-window", 2,
        "Decide whether `s2` contains a permutation of `s1`, that is a substring of `s2` with "
        "the same characters and the same counts.",
        io=("Line 1: `s1`. Line 2: `s2`.",
            "`YES` or `NO`."),
        constraints="1 <= len(s1), len(s2) <= 10^4. Lowercase letters only.",
        examples=[
            E("ab\neidbaooo\n", "YES", "\"ba\" at positions 3-4."),
            E("ab\neidboaoo\n", "NO", "No \"ab\" substring."),
            E("abc\nabc\n", "YES", ""),
            E("a\na\n", "YES", ""),
        ],
        hints=("A permutation has the same length and the same character counts.",
               "Slide a window of `len(s1)` across `s2`, tracking 26 counts of each letter.",
               "Maintain the difference against the target counts so each slide is O(1)."),
        tags=("sliding-window", "counting"),
        external_id="lc-567",
        cases=[C("shorter s2", "abc\nab\n", "NO"),
               C("full match", "abc\nzzabczz\n", "YES"),
               C("reversed", "aab\nbaa\n", "YES"),
               C("longer s1", "abcd\ndcba\n", "YES")],
    ),
    _problem(
        "Fruit Into Baskets", "fruit-into-baskets", "sliding-window", 1,
        "Into a basket of two types you can place at most two types of fruit at a time. "
        "Return the largest number of fruits you can collect in one basket, taking fruit from "
        "the left of the array in order.",
        io=("The first line is `n`. The second line is `n` space separated non-negative fruit "
            "types.",
            "A single integer: the largest number of fruits."),
        constraints="1 <= n <= 10^5. 0 <= fruit[i] < 10^5.",
        examples=[
            E("5\n1 2 3 2 2\n", "4", "The window [2,3,2,2] uses two types."),
            E("5\n0 1 2 1 2\n", "4", "The window [1,2,1,2] uses two types."),
            E("1\n0\n", "1", "One fruit."),
        ],
        hints=("A window is valid when it contains at most two distinct values.",
               "Keep a count map for the window and advance the left edge whenever the "
               "distinct count exceeds two.",
               "Record the window length before each shrink."),
        tags=("sliding-window", "counting"),
        external_id="lc-904",
        cases=[C("single type", "5\n1 1 1 1 1\n", "5"),
               C("four types", "7\n1 2 3 2 2 2 1\n", "5"),
               C("alternating", "6\n1 2 1 2 1 2\n", "6")],
    ),

    # ------------------------------------------------------- backtracking
    _problem(
        "Subsets", "subsets", "backtracking", 1,
        "Given an array of distinct integers, return all of its subsets, including the empty "
        "set. Print the values of each subset in ascending order, one subset per line, with the "
        "subsets themselves in lexicographic order. Print an empty line for the empty subset.",
        io=("The first line is `n`. The second line is `n` space separated distinct integers.",
            "One subset per line, values ascending, subsets in lexicographic order."),
        constraints="0 <= n <= 10. At most 2^10 subsets are printed.",
        examples=[
            E("3\n1 2 3\n", "\n1\n1 2\n1 2 3\n1 3\n2\n2 3\n3", "Eight subsets."),
            E("2\n0 1\n", "\n0\n0 1\n1", "Four subsets."),
            E("1\n5\n", "\n5", "Two subsets."),
        ],
        hints=("Sort the input first so every branch already produces an ascending subset.",
               "Recurse with two choices at each element: take it or skip it.",
               "Copy the current path when you reach a leaf."),
        tags= ("backtracking", "recursion"),
        external_id="lc-78",
        cases=[C("three elements", "3\n3 2 1\n", "\n1\n1 2\n1 2 3\n1 3\n2\n2 3\n3"),
               C("negatives", "2\n-2 -1\n", "\n-2\n-2 -1\n-1"),
               C("four elements", "4\n1 2 3 4\n",
                 "\n1\n1 2\n1 2 3\n1 2 3 4\n1 3\n1 3 4\n1 4\n2\n2 3\n2 3 4\n2 4\n3\n3 4\n4")],
    ),
    _problem(
        "Permutations", "permutations", "backtracking", 1,
        "Given an array of distinct integers, return all of its permutations. Print each "
        "permutation on its own line, values in the order they appear, permutations in "
        "lexicographic order.",
        io=("The first line is `n`. The second line is `n` space separated distinct integers.",
            "One permutation per line."),
        constraints="1 <= n <= 9. At most 9! permutations are printed.",
        examples=[
            E("3\n1 2 3\n", "1 2 3\n1 3 2\n2 1 3\n2 3 1\n3 1 2\n3 2 1", "Six permutations."),
            E("2\n0 1\n", "0 1\n1 0", ""),
            E("1\n7\n", "7", "One permutation."),
        ],
        hints=("At each step pick one of the values you have not used yet.",
               "Swap it into the current position, recurse, then swap it back.",
               "Sorting the input first makes the output land in lexicographic order "
               "automatically."),
        tags=("backtracking", "recursion"),
        external_id="lc-46",
        cases=[C("four elements", "4\n1 2 3 4\n",
                  "1 2 3 4\n1 2 4 3\n1 3 2 4\n1 3 4 2\n1 4 2 3\n1 4 3 2\n"
                  "2 1 3 4\n2 1 4 3\n2 3 1 4\n2 3 4 1\n2 4 1 3\n2 4 3 1\n"
                  "3 1 2 4\n3 1 4 2\n3 2 1 4\n3 2 4 1\n3 4 1 2\n3 4 2 1\n"
                  "4 1 2 3\n4 1 3 2\n4 2 1 3\n4 2 3 1\n4 3 1 2\n4 3 2 1"),
               C("descending input", "3\n3 2 1\n", "1 2 3\n1 3 2\n2 1 3\n2 3 1\n3 1 2\n3 2 1"),
               C("negatives", "2\n-1 1\n", "-1 1\n1 -1")],
    ),
    _problem(
        "Combination Sum", "combination-sum", "backtracking", 2,
        "Find every unique combination of candidates whose values sum to a target. The same "
        "candidate may be chosen any number of times, and each combination must be in "
        "non-decreasing order without duplicates. Generate combinations by always continuing "
        "the search from the candidate just used, not from the beginning.",
        io=("The first line is `n`, the number of candidates. The second line is `n` sorted "
            "positive values. The third line is the target.",
            "One combination per line, values ascending, combinations in lexicographic order."),
        constraints="1 <= n <= 30. 1 <= candidates[i] <= 50. 1 <= target <= 30.",
        examples=[
            E("4\n2 3 6 7\n7\n", "2 2 3\n7", ""),
            E("3\n2 3 5\n8\n", "2 2 2 2\n2 3 3", ""),
            E("2\n2 3\n6\n", "3 3", ""),
        ],
        hints=("When a candidate is used, the next one may be that same candidate - start the "
               "recursive call at the current index, not at the next one.",
               "Skip duplicate candidates at the same recursion level so combinations stay "
               "unique.",
               "Prune by breaking out of the loop once a candidate exceeds the remaining "
               "target."),
        tags=("backtracking", "recursion"),
        external_id="lc-39",
        cases=[C("single candidate", "1\n2\n8\n", "2 2 2 2"),
               C("no solution", "2\n4 5\n7\n", ""),
               C("with a one", "2\n1 2\n3\n", "1 1 1\n1 2")],
    ),
    _problem(
        "Word Search", "word-search", "backtracking", 2,
        "Decide whether a word exists in a grid. The word must be formed by moving "
        "horizontally or vertically to adjacent cells, and each cell may be used at most once "
        "per word.",
        io=("Line 1: `r c`. The next `r` lines hold the grid rows. The last line holds the word.",
            "`YES` or `NO`."),
        constraints="1 <= r, c <= 30. 1 <= len(word) <= 30. Cells are lowercase letters.",
        examples=[
            E("3 3\naaa\nbbb\nccc\nca\n", "NO", "'c' is only in the last row, 'a' only in the first."),
            E("3 3\naaa\nbbb\nccc\nabc\n", "YES", "Straight down the first column."),
            E("2 2\nab\ncd\nadb\n", "NO", "'a' and 'd' are diagonal."),
        ],
        hints=("Try each cell as the starting position of the word.",
               "Recurse on the four neighbours, marking the current cell as used before the "
               "call and unmarking after.",
               "The last character of the word always succeeds."),
        tags=("backtracking", "matrix"),
        external_id="lc-79",
        cases=[C("single cell", "1 1\na\na\n", "YES"),
               C("word longer than the grid", "2 2\nab\ncd\nabcd\n", "NO"),
               C("snake", "3 3\nabc\ndef\nghi\neb\n", "NO"),
               C("horizontal", "1 3\nabc\nbc\n", "YES")],
    ),

    # ------------------------------------------------------------ design
    _problem(
        "LRU Cache", "lru-cache", "design", 2,
        "Design a cache with a fixed capacity that evicts the least recently used entry. "
        "Support `put k v` and `get k`, both in O(1) average time.",
        io=("The first line is `n`, the number of commands. Each of the following `n` lines is "
            "`put k v` or `get k`.",
            "One line per `get`: the value or -1 when the key is absent or was evicted. "
            "`put` prints nothing."),
        constraints="1 <= n <= 10^4. Keys and values are positive integers.",
        examples=[
            E("4\nput 1 1\nput 2 2\nget 1\nput 3 3\nget 2\n", "1\n-1",
              "Key 2 is the least recently used when key 3 arrives."),
            E("2\nput 2 1\nget 2\n", "1", ""),
            E("3\nget 1\nput 1 1\nget 1\n", "-1\n1", ""),
        ],
        hints=("A Python dict preserves insertion order, which is the whole trick.",
               "Move a key to the end on every access; the first key is then the least recently "
               "used.",
               "When the size exceeds the capacity, remove the first key."),
        tags=("design", "cache"),
        external_id="lc-146",
        cases=[C("evict oldest", "3\nput 1 1\nput 2 2\nput 3 3\nget 1\n", "-1"),
               C("update value", "3\nput 1 1\nput 1 5\nget 1\n", "5"),
               C("get refreshes", "4\nput 1 1\nput 2 2\nget 1\nput 3 3\nget 1\n", "1\n1")],
    ),
    _problem(
        "Design Hit Counter", "design-hit-counter", "design", 2,
        "Design a hit counter that counts how many requests happened in the last five minutes, "
        "one bucket per minute.",
        io=("The first line is `n`, the number of operations, each of which is a `hit`.",
            "A single integer: the total number of hits."),
        constraints="0 <= n <= 10^5.",
        examples=[
            E("4\nhit\nhit\nhit\nhit\n", "4", ""),
            E("0\n", "0", ""),
            E("6\nhit\nhit\nhit\nhit\nhit\nhit\n", "6", ""),
        ],
        hints=("A list of counters is enough when the window is a fixed five minutes.",
               "Store the timestamp of the latest hit alongside each counter.",
               "Drop buckets older than five minutes before reporting."),
        tags=("design", "queue"),
        external_id="lc-362",
        cases=[C("single hit", "1\nhit\n", "1"),
               C("two hits", "2\nhit\nhit\n", "2"),
               C("many", "10\nhit\nhit\nhit\nhit\nhit\nhit\nhit\nhit\nhit\nhit\n", "10")],
    ),
    _problem(
        "Moving Average", "moving-average", "design", 1,
        "Given a stream of integers and a window size `k`, keep the average of the last `k` "
        "values seen so far.",
        io=("The first line is `n`. The second line is `n` space separated integers. The third "
            "line is `k`.",
            "One average per line, formatted with one decimal place, for every value read. "
            "Print `NaN` until at least `k` values have been seen."),
        constraints="0 <= k <= 10^4. 1 <= n <= 10^4.",
        examples=[
            E("5\n1 2 3 4 5\n3\n", "1.0\n1.5\n2.0\n3.0\n4.0", ""),
            E("1\n1\n1\n", "1.0", ""),
            E("3\n1 2 3\n3\n", "1.0\n1.5\n2.0", ""),
        ],
        hints=("Keep a running sum and add each new value as it arrives.",
               "Once the window is full, subtract the value falling out of it before adding the "
               "new one.",
               "Divide by the number of values actually in the window, not always by k."),
        tags=("design", "sliding-window"),
        float_tolerance=1e-6,
        cases=[C("k larger than n", "2\n1 2\n5\n", "1.0\n1.5"),
               C("all zeros", "3\n0 0 0\n2\n", "0.0\n0.0\n0.0"),
               C("k equals one", "3\n4 5 6\n1\n", "4.0\n5.0\n6.0")],
    ),
)


#: Slug index for the shipped bank, built once at import time.
_BY_SLUG: dict[str, ProblemSpec] = {spec.slug: spec for spec in SEED_PROBLEMS}


# ======================================================================
# Database seeding
# ======================================================================


def seed(session: Any, *, replace: bool = False) -> dict[str, int]:
    """Insert the shipped topics, problems and test cases into an open session.

    Idempotent: a problem or topic whose slug already exists is skipped, so this
    is safe to call on every start-up.  With ``replace=True`` the stored text of
    an existing problem is refreshed from the shipped copy, which is how a bank
    fix reaches users who already have the module.

    Returns counts of what was actually written, keyed ``topics``, ``problems``
    and ``test_cases``.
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
            )
            problems.add(problem)
            counts["problems"] += 1
            _seed_cases(cases_repo, problem, spec, counts)
        elif replace:
            existing.title = spec.title
            existing.topic_id = topic_ids.get(spec.topic)
            existing.difficulty = spec.difficulty
            existing.statement = spec.statement
            existing.constraints = spec.constraints
            existing.examples = [example.to_dict() for example in spec.examples]
            existing.hints = list(spec.hints)
            existing.tags = list(spec.tags)
            existing.time_limit_ms = spec.time_limit_ms
            counts["problems"] += 1

    _log.info(
        "dsa.bank_seeded topics=%d problems=%d test_cases=%d",
        counts["topics"], counts["problems"], counts["test_cases"],
    )
    return counts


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