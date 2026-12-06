"""Reference solutions for every problem in ``modules/dsa/data/problem_bank.json``.

Each solution takes the raw stdin text of one test case and returns the text
it would print.  They follow the Input/Output sections of the problem
statements literally and are written to be obviously correct rather than
fast: brute force wherever the test cases are small enough.

Count lines are checked as they are read (``_counted``), so a case whose
``n`` disagrees with the number of values that follow fails loudly instead
of being silently "fixed" by a tolerant parser.

Run one by hand::

    python -m tests.dsa_reference.solutions two-sum < input.txt
"""

from __future__ import annotations

import sys
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from heapq import heappop, heappush
from itertools import combinations, permutations
from math import isqrt

Solution = Callable[[str], str]
SOLUTIONS: dict[str, Solution] = {}


class BankFormatError(AssertionError):
    """A test case's input does not follow its problem's stated format."""


def solves(slug: str) -> Callable[[Solution], Solution]:
    def register(func: Solution) -> Solution:
        if slug in SOLUTIONS:
            raise ValueError(f"two references for {slug}")
        SOLUTIONS[slug] = func
        return func

    return register


# ------------------------------------------------------------------ parsing
def _lines(inp: str) -> list[str]:
    """Input lines without line endings; one trailing newline is not a line."""
    text = inp.replace("\r\n", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    return text.split("\n")


def _ints(line: str) -> list[int]:
    return [int(tok) for tok in line.split()]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise BankFormatError(message)


def _counted(count_line: str, values_line: str) -> list[int]:
    """The values on ``values_line``, which must number exactly ``count_line``."""
    values = _ints(values_line)
    _check(len(values) == int(count_line), f"count {count_line.strip()} but {len(values)} values")
    return values


def _n_then_values(inp: str) -> list[int]:
    """The common "line 1: n, line 2: n values" layout."""
    lines = _lines(inp) + [""]
    return _counted(lines[0], lines[1])


class _Tokens:
    """Whitespace tokens, for formats where line breaks do not matter."""

    def __init__(self, inp: str) -> None:
        self.items = inp.split()
        self.pos = 0

    def int(self) -> int:
        _check(self.pos < len(self.items), "input ended early")
        self.pos += 1
        return int(self.items[self.pos - 1])

    def ints(self, n: int) -> list[int]:
        _check(self.pos + n <= len(self.items), f"expected {n} values, input ended early")
        return [self.int() for _ in range(n)]

    def done(self) -> None:
        _check(self.pos == len(self.items), f"{len(self.items) - self.pos} unread tokens")


def _out(values) -> str:
    return " ".join(str(v) for v in values)


def _yes(flag: bool) -> str:
    return "YES" if flag else "NO"


# ------------------------------------------------------------------ trees
class Node:
    def __init__(self, val: int) -> None:
        self.val = val
        self.left: Node | None = None
        self.right: Node | None = None


def parse_tree(text: str) -> Node | None:
    """A LeetCode-style bracketed level-order list, ``[1,null,2]``."""
    text = text.strip()
    _check(text.startswith("[") and text.endswith("]"), f"not a bracketed tree: {text!r}")
    inner = text[1:-1].strip()
    if not inner:
        return None
    items = [None if tok.strip() == "null" else int(tok) for tok in inner.split(",")]
    _check(items[0] is not None, "tree root is null")
    root = Node(items[0])
    queue, i = deque([root]), 1
    while queue and i < len(items):
        node = queue.popleft()
        for side in ("left", "right"):
            if i < len(items) and items[i] is not None:
                child = Node(items[i])
                setattr(node, side, child)
                queue.append(child)
            i += 1
    _check(i >= len(items), "tree list has values with no parent")
    return root


def serialize_tree(root: Node | None) -> str:
    out: list[str] = []
    queue = deque([root])
    while queue:
        node = queue.popleft()
        if node is None:
            out.append("null")
            continue
        out.append(str(node.val))
        queue.append(node.left)
        queue.append(node.right)
    while out and out[-1] == "null":
        out.pop()
    return "[" + ",".join(out) + "]"


def _nodes(root: Node | None) -> list[Node]:
    if root is None:
        return []
    return [root, *_nodes(root.left), *_nodes(root.right)]


def _depth(node: Node | None) -> int:
    return 0 if node is None else 1 + max(_depth(node.left), _depth(node.right))


# ================================================================== arrays
@solves("two-sum")
def two_sum(inp: str) -> str:
    lines = _lines(inp)
    target, nums = int(lines[0]), _counted(lines[1], lines[2])
    for i, j in combinations(range(len(nums)), 2):  # lexicographic order
        if nums[i] + nums[j] == target:
            return f"{i} {j}"
    raise BankFormatError("no pair sums to the target")


@solves("best-time-to-buy-and-sell-stock")
def best_time(inp: str) -> str:
    prices = _n_then_values(inp)
    best, low = 0, prices[0]
    for p in prices:
        low = min(low, p)
        best = max(best, p - low)
    return str(best)


@solves("maximum-subarray")
def maximum_subarray(inp: str) -> str:
    nums = _n_then_values(inp)
    best, run = nums[0], 0
    for x in nums:  # best sum of a subarray ending here, or start afresh
        run = max(run + x, x)
        best = max(best, run)
    return str(best)


@solves("contains-duplicate")
def contains_duplicate(inp: str) -> str:
    nums = _n_then_values(inp)
    return _yes(len(set(nums)) < len(nums))


@solves("product-of-array-except-self")
def product_except_self(inp: str) -> str:
    nums = _n_then_values(inp)
    out = []
    for i in range(len(nums)):
        p = 1
        for j, x in enumerate(nums):
            if j != i:
                p *= x
        out.append(p)
    return _out(out)


@solves("merge-intervals")
def merge_intervals(inp: str) -> str:
    lines = _lines(inp)
    n = int(lines[0])
    pairs = [tuple(_ints(line)) for line in lines[1:] if line.strip()]
    _check(len(pairs) == n and all(len(p) == 2 for p in pairs), "bad interval list")
    merged: list[list[int]] = []
    for s, e in sorted(pairs):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return "\n".join(f"{s} {e}" for s, e in merged)


@solves("missing-number")
def missing_number(inp: str) -> str:
    nums = _n_then_values(inp)
    missing = set(range(len(nums) + 1)) - set(nums)
    _check(len(missing) == 1, f"missing values: {sorted(missing)}")
    return str(missing.pop())


@solves("move-zeroes")
def move_zeroes(inp: str) -> str:
    nums = _n_then_values(inp)
    return _out([x for x in nums if x != 0] + [0] * nums.count(0))


@solves("valid-anagram")
def valid_anagram(inp: str) -> str:
    lines = _lines(inp) + [""]
    return _yes(sorted(lines[0]) == sorted(lines[1]))


@solves("longest-common-prefix")
def longest_common_prefix(inp: str) -> str:
    lines = _lines(inp)
    n = int(lines[0])
    words = lines[1 : 1 + n]
    _check(len(words) == n and len(lines) <= n + 1, "word count")
    if not words:
        return ""
    prefix = words[0]
    while not all(w.startswith(prefix) for w in words):
        prefix = prefix[:-1]
    return prefix


@solves("implement-strstr")
def implement_strstr(inp: str) -> str:
    needle, haystack = _lines(inp)[:2]
    return str(haystack.find(needle))


@solves("group-anagrams")
def group_anagrams(inp: str) -> str:
    lines = _lines(inp)
    words = lines[1].split()
    _check(len(words) == int(lines[0]), "word count")
    groups: OrderedDict[str, list[str]] = OrderedDict()
    for w in words:
        groups.setdefault("".join(sorted(w)), []).append(w)
    return "\n".join(" ".join(g) for g in groups.values())


@solves("string-compression")
def string_compression(inp: str) -> str:
    s = _lines(inp)[0]
    parts, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        parts.append(f"{s[i]}{j - i}")
        i = j
    packed = "".join(parts)
    return packed if len(packed) < len(s) else s


@solves("valid-palindrome-ii")
def valid_palindrome_ii(inp: str) -> str:
    s = _lines(inp)[0]

    def pal(t: str) -> bool:
        return t == t[::-1]

    return _yes(pal(s) or any(pal(s[:i] + s[i + 1 :]) for i in range(len(s))))


# ================================================================== linked lists
@solves("reverse-linked-list")
def reverse_linked_list(inp: str) -> str:
    return _out(reversed(_n_then_values(inp)))


@solves("linked-list-cycle")
def linked_list_cycle(inp: str) -> str:
    lines = _lines(inp) + ["", ""]
    values = _counted(lines[0], lines[1])
    k = int(lines[2])
    _check(-1 <= k < max(len(values), 1) or (k == -1), "k out of range")
    return _yes(k != -1)


@solves("merge-two-sorted-lists")
def merge_two_sorted_lists(inp: str) -> str:
    tok = _Tokens(inp)
    a = tok.ints(tok.int())
    b = tok.ints(tok.int())
    tok.done()
    _check(a == sorted(a) and b == sorted(b), "lists are not sorted")
    return _out(sorted(a + b))


@solves("remove-nth-node-from-end")
def remove_nth_node_from_end(inp: str) -> str:
    lines = _lines(inp)
    values = _counted(lines[0], lines[1])
    k = int(lines[2])
    _check(1 <= k <= len(values), "k out of range")
    del values[len(values) - k]
    return _out(values)


@solves("add-two-numbers")
def add_two_numbers(inp: str) -> str:
    tok = _Tokens(inp)
    a = tok.ints(tok.int())
    b = tok.ints(tok.int())
    tok.done()

    def value(digits: list[int]) -> int:
        return int("".join(map(str, reversed(digits))))

    return _out(reversed(str(value(a) + value(b))))


# ================================================================== stacks / queues
@solves("valid-parentheses")
def valid_parentheses(inp: str) -> str:
    s = _lines(inp)[0].strip()
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in s:
        if ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return "NO"
        else:
            stack.append(ch)
    return _yes(not stack)


def _commands(inp: str) -> list[list[str]]:
    lines = _lines(inp)
    cmds = [line.split() for line in lines[1:] if line.strip()]
    _check(len(cmds) == int(lines[0]), f"count {lines[0]} but {len(cmds)} commands")
    return cmds


@solves("min-stack")
def min_stack(inp: str) -> str:
    stack: list[int] = []
    out: list[str] = []
    for cmd in _commands(inp):
        if cmd[0] == "push":
            stack.append(int(cmd[1]))
        elif cmd[0] == "pop":
            if stack:
                stack.pop()
        elif cmd[0] == "top":
            out.append(str(stack[-1]) if stack else "empty")
        elif cmd[0] == "getMin":
            out.append(str(min(stack)) if stack else "empty")
        else:
            raise BankFormatError(f"unknown command {cmd}")
    return "\n".join(out)


@solves("daily-temperatures")
def daily_temperatures(inp: str) -> str:
    t = _n_then_values(inp)
    out = []
    for i, x in enumerate(t):
        wait = next((j - i for j in range(i + 1, len(t)) if t[j] > x), 0)
        out.append(wait)
    return _out(out)


@solves("next-greater-element-i")
def next_greater_element(inp: str) -> str:
    nums = _n_then_values(inp)
    out = []
    for i, x in enumerate(nums):
        out.append(next((y for y in nums[i + 1 :] if y > x), -1))
    return _out(out)


@solves("implement-queue-using-stacks")
def queue_using_stacks(inp: str) -> str:
    queue: deque[str] = deque()
    out: list[str] = []
    for cmd in _commands(inp):
        if cmd[0] == "push":
            queue.append(cmd[1])
        elif cmd[0] == "pop":
            out.append(queue.popleft() if queue else "empty")
        elif cmd[0] == "peek":
            out.append(queue[0] if queue else "empty")
        else:
            raise BankFormatError(f"unknown command {cmd}")
    return "\n".join(out)


@solves("task-scheduler")
def task_scheduler(inp: str) -> str:
    lines = _lines(inp)
    k, tasks = int(lines[0]), lines[1].strip()
    # Simulate: each slot runs the available task with the most copies left,
    # or idles.  Identical tasks end up at least k + 1 slots apart, i.e. with
    # k other slots between them.
    left = Counter(tasks)
    ready_at: dict[str, int] = defaultdict(int)
    t = 0
    while any(left.values()):
        ready = [c for c in left if left[c] and ready_at[c] <= t]
        if ready:
            c = max(ready, key=lambda c: (left[c], -ord(c)))
            left[c] -= 1
            ready_at[c] = t + k + 1
        t += 1
    return str(t)


@solves("sliding-window-maximum")
def sliding_window_maximum(inp: str) -> str:
    lines = _lines(inp)
    nums, k = _counted(lines[0], lines[1]), int(lines[2])
    _check(1 <= k <= len(nums), "k out of range")
    return _out(max(nums[i : i + k]) for i in range(len(nums) - k + 1))


@solves("largest-rectangle-in-histogram")
def largest_rectangle(inp: str) -> str:
    h = _n_then_values(inp)
    return str(max(min(h[i : j + 1]) * (j - i + 1) for i in range(len(h)) for j in range(i, len(h))))


# ================================================================== heaps
@solves("kth-largest-element-in-an-array")
def kth_largest(inp: str) -> str:
    lines = _lines(inp)
    nums, k = _counted(lines[0], lines[1]), int(lines[2])
    return str(sorted(nums, reverse=True)[k - 1])


@solves("top-k-frequent-elements")
def top_k_frequent(inp: str) -> str:
    lines = _lines(inp)
    nums, k = _counted(lines[0], lines[1]), int(lines[2])
    counts = Counter(nums)
    ranked = sorted(counts, key=lambda v: (-counts[v], v))
    _check(k <= len(ranked), "k exceeds the distinct values")
    return _out(ranked[:k])


@solves("merge-k-sorted-arrays")
def merge_k_sorted_arrays(inp: str) -> str:
    lines = _lines(inp)
    k = int(lines[0])
    _check(len(lines) == 1 + 2 * k, f"{k} arrays need {1 + 2 * k} lines, got {len(lines)}")
    values: list[int] = []
    for i in range(k):
        arr = _counted(lines[1 + 2 * i], lines[2 + 2 * i])
        _check(arr == sorted(arr), "array not sorted")
        values += arr
    return _out(sorted(values))


# ================================================================== tries
@solves("implement-trie")
def implement_trie(inp: str) -> str:
    words: set[str] = set()
    out: list[str] = []
    for cmd in _commands(inp):
        op, arg = cmd[0], cmd[1]
        if op == "insert":
            words.add(arg)
        elif op == "search":
            out.append("true" if arg in words else "false")
        elif op == "startsWith":
            out.append("true" if any(w.startswith(arg) for w in words) else "false")
        else:
            raise BankFormatError(f"unknown command {cmd}")
    return "\n".join(out)


def _grid_has_word(grid: list[str], word: str) -> bool:
    rows, cols = len(grid), len(grid[0])

    def dfs(r: int, c: int, i: int, used: frozenset) -> bool:
        if grid[r][c] != word[i]:
            return False
        if i == len(word) - 1:
            return True
        used = used | {(r, c)}
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            inside = 0 <= nr < rows and 0 <= nc < cols
            if inside and (nr, nc) not in used and dfs(nr, nc, i + 1, used):
                return True
        return False

    return any(dfs(r, c, 0, frozenset()) for r in range(rows) for c in range(cols))


def _grid(lines: list[str], r: int, c: int, start: int) -> list[str]:
    grid = [line.strip() for line in lines[start : start + r]]
    _check(len(grid) == r and all(len(row) == c for row in grid), "grid is not r x c")
    return grid


@solves("word-search-ii")
def word_search_ii(inp: str) -> str:
    lines = _lines(inp)
    r, c = _ints(lines[0])
    grid = _grid(lines, r, c, 1)
    m = int(lines[1 + r])
    words = [w.strip() for w in lines[2 + r :] if w.strip()]
    _check(len(words) == m, f"count {m} but {len(words)} words")
    return " ".join(sorted({w for w in words if _grid_has_word(grid, w)}))


# ================================================================== trees
@solves("invert-binary-tree")
def invert_binary_tree(inp: str) -> str:
    root = parse_tree(_lines(inp)[0])
    for node in _nodes(root):
        node.left, node.right = node.right, node.left
    return serialize_tree(root)


@solves("maximum-depth-of-binary-tree")
def maximum_depth(inp: str) -> str:
    return str(_depth(parse_tree(_lines(inp)[0])))


@solves("same-tree")
def same_tree(inp: str) -> str:
    lines = _lines(inp)
    return _yes(serialize_tree(parse_tree(lines[0])) == serialize_tree(parse_tree(lines[1])))


@solves("validate-binary-search-tree")
def validate_bst(inp: str) -> str:
    def inorder(node: Node | None) -> list[int]:
        return [] if node is None else [*inorder(node.left), node.val, *inorder(node.right)]

    values = inorder(parse_tree(_lines(inp)[0]))
    return _yes(all(a < b for a, b in zip(values, values[1:], strict=False)))


@solves("binary-tree-level-order-traversal")
def level_order(inp: str) -> str:
    root = parse_tree(_lines(inp)[0])
    out, queue = [], deque([root] if root else [])
    while queue:
        node = queue.popleft()
        out.append(node.val)
        queue.extend(child for child in (node.left, node.right) if child)
    return _out(out)


@solves("diameter-of-binary-tree")
def diameter(inp: str) -> str:
    nodes = _nodes(parse_tree(_lines(inp)[0]))
    return str(max((_depth(n.left) + _depth(n.right) for n in nodes), default=0))


@solves("lowest-common-ancestor-of-binary-tree")
def lowest_common_ancestor(inp: str) -> str:
    lines = _lines(inp)
    root = parse_tree(lines[0])
    p, q = _ints(lines[1])

    def path(node: Node | None, target: int) -> list[int] | None:
        if node is None:
            return None
        if node.val == target:
            return [node.val]
        for child in (node.left, node.right):
            sub = path(child, target)
            if sub is not None:
                return [node.val, *sub]
        return None

    a, b = path(root, p), path(root, q)
    _check(a is not None and b is not None, "p or q is not in the tree")
    common = [x for x, y in zip(a, b, strict=False) if x == y]
    return str(common[-1])


@solves("binary-tree-maximum-path-sum")
def max_path_sum(inp: str) -> str:
    nodes = _nodes(parse_tree(_lines(inp)[0]))
    _check(bool(nodes), "empty tree")

    def down(node: Node | None) -> int:
        """Best sum of a path that starts at ``node`` and only goes down (0 if none)."""
        if node is None:
            return 0
        return max(0, node.val + max(down(node.left), down(node.right)))

    # Every path has one highest node; it may continue into both children.
    return str(max(n.val + down(n.left) + down(n.right) for n in nodes))


@solves("path-sum")
def path_sum(inp: str) -> str:
    lines = _lines(inp)
    root, target = parse_tree(lines[0]), int(lines[1])

    def root_to_leaf_sums(node: Node | None, above: int) -> list[int]:
        if node is None:
            return []
        total = above + node.val
        if node.left is None and node.right is None:
            return [total]
        return root_to_leaf_sums(node.left, total) + root_to_leaf_sums(node.right, total)

    return str(root_to_leaf_sums(root, 0).count(target))


# ================================================================== graphs
@solves("course-schedule")
def course_schedule(inp: str) -> str:
    lines = _lines(inp)
    n = int(lines[0])
    edges = [tuple(_ints(line)) for line in lines[1:] if line.strip()]
    _check(all(len(e) == 2 and min(e) >= 0 and max(e) < n for e in edges), "bad pair")
    indegree = [0] * n
    after = defaultdict(list)
    for a, b in edges:
        after[b].append(a)
        indegree[a] += 1
    queue = deque(i for i in range(n) if indegree[i] == 0)
    taken = 0
    while queue:
        course = queue.popleft()
        taken += 1
        for nxt in after[course]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return _yes(taken == n)


@solves("number-of-islands")
def number_of_islands(inp: str) -> str:
    lines = _lines(inp)
    r = int(lines[0])
    grid = [line.strip() for line in lines[1 : 1 + r]]
    _check(len(grid) == r and len(lines) == r + 1, "row count")
    _check(len({len(row) for row in grid}) == 1, "ragged grid")
    seen: set[tuple[int, int]] = set()
    islands = 0
    for i in range(r):
        for j in range(len(grid[0])):
            if grid[i][j] != "1" or (i, j) in seen:
                continue
            islands += 1
            stack = [(i, j)]
            seen.add((i, j))
            while stack:
                a, b = stack.pop()
                for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    inside = 0 <= x < r and 0 <= y < len(grid[0])
                    if inside and grid[x][y] == "1" and (x, y) not in seen:
                        seen.add((x, y))
                        stack.append((x, y))
    return str(islands)


@solves("word-ladder")
def word_ladder(inp: str) -> str:
    lines = [line.strip() for line in _lines(inp)]
    begin, end, k = lines[0], lines[1], int(lines[2])
    words = [w for w in lines[3:] if w]
    _check(len(words) == k, f"count {k} but {len(words)} words")
    dictionary = set(words)
    dist = {begin: 1}
    queue = deque([begin])
    while queue:
        word = queue.popleft()
        if word == end:
            return str(dist[word])
        for nxt in dictionary:
            if nxt not in dist and sum(a != b for a, b in zip(word, nxt, strict=True)) == 1:
                dist[nxt] = dist[word] + 1
                queue.append(nxt)
    return "0"


@solves("network-delay-time")
def network_delay(inp: str) -> str:
    lines = _lines(inp)
    n, k = _ints(lines[0])
    m = int(lines[1])
    edges = [tuple(_ints(line)) for line in lines[2:] if line.strip()]
    _check(len(edges) == m and all(len(e) == 3 for e in edges), "edge list")
    graph = defaultdict(list)
    for u, v, w in edges:
        graph[u].append((v, w))
    dist: dict[int, int] = {}
    heap = [(0, k)]
    while heap:
        d, u = heappop(heap)
        if u in dist:
            continue
        dist[u] = d
        for v, w in graph[u]:
            if v not in dist:
                heappush(heap, (d + w, v))
    return str(max(dist.values())) if len(dist) == n else "-1"


@solves("pacific-atlantic")
def pacific_atlantic(inp: str) -> str:
    lines = _lines(inp)
    r, c = _ints(lines[0])
    grid = [_ints(line) for line in lines[1 : 1 + r]]
    _check(len(grid) == r and all(len(row) == c for row in grid), "grid is not r x c")
    out: list[int] = []
    for i in range(r):
        for j in range(c):
            # Water flows to a neighbour whose height is not greater.
            seen = {(i, j)}
            stack = [(i, j)]
            pacific = atlantic = False
            while stack:
                a, b = stack.pop()
                pacific |= a == 0 or b == 0
                atlantic |= a == r - 1 or b == c - 1
                for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    inside = 0 <= x < r and 0 <= y < c
                    if inside and (x, y) not in seen and grid[x][y] <= grid[a][b]:
                        seen.add((x, y))
                        stack.append((x, y))
            if pacific and atlantic:
                out += [i, j]
    return _out(out)


# ================================================================== dynamic programming
@solves("climbing-stairs")
def climbing_stairs(inp: str) -> str:
    n = int(_lines(inp)[0])
    a, b = 1, 1  # ways to reach steps 0 and 1
    for _ in range(n - 1):
        a, b = b, a + b
    return str(b)


@solves("house-robber")
def house_robber(inp: str) -> str:
    money = _n_then_values(inp)
    take, skip = 0, 0
    for x in money:
        take, skip = skip + x, max(take, skip)
    return str(max(take, skip))


@solves("coin-change")
def coin_change(inp: str) -> str:
    lines = _lines(inp)
    coins, total = _counted(lines[0], lines[1]), int(lines[2])
    inf = float("inf")
    best = [0] + [inf] * total
    for t in range(1, total + 1):
        best[t] = min((best[t - c] + 1 for c in coins if c <= t), default=inf)
    return str(best[total]) if best[total] != inf else "-1"


@solves("longest-increasing-subsequence")
def longest_increasing_subsequence(inp: str) -> str:
    nums = _n_then_values(inp)
    best = [1] * len(nums)
    for i in range(len(nums)):
        for j in range(i):
            if nums[j] < nums[i]:
                best[i] = max(best[i], best[j] + 1)
    return str(max(best))


@solves("word-break")
def word_break(inp: str) -> str:
    lines = [line.strip() for line in _lines(inp)]
    target, n = lines[0], int(lines[1])
    words = [w for w in lines[2:] if w]
    _check(len(words) == n, f"count {n} but {len(words)} words")
    ok = [True] + [False] * len(target)
    for i in range(1, len(target) + 1):
        ok[i] = any(ok[i - len(w)] and target[i - len(w) : i] == w for w in words if len(w) <= i)
    return _yes(ok[-1])


@solves("edit-distance")
def edit_distance(inp: str) -> str:
    lines = _lines(inp) + ["", ""]
    s, t = lines[0], lines[1]
    prev = list(range(len(t) + 1))
    for i, a in enumerate(s, 1):
        cur = [i]
        for j, b in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return str(prev[-1])


@solves("partition-equal-subset-sum")
def partition_equal_subset_sum(inp: str) -> str:
    lines = _lines(inp)
    nums = _counted(lines[0], lines[1])
    total = sum(nums)
    if total % 2:
        return "NO"
    sums = {0}
    for x in nums:
        sums |= {s + x for s in sums}
    return _yes(total // 2 in sums)


# ================================================================== greedy
@solves("activity-selection")
def activity_selection(inp: str) -> str:
    lines = _lines(inp)
    n = int(lines[0])
    acts = [tuple(_ints(line)) for line in lines[1:] if line.strip()]
    _check(len(acts) == n, f"count {n} but {len(acts)} activities")
    count, end = 0, None
    for s, e in sorted(acts, key=lambda a: a[1]):  # earliest finish first is optimal
        if end is None or s >= end:
            count, end = count + 1, e
    return str(count)


@solves("assign-cookies")
def assign_cookies(inp: str) -> str:
    tok = _Tokens(inp)
    greed = sorted(tok.ints(tok.int()))
    sizes = sorted(tok.ints(tok.int()))
    tok.done()
    child = 0
    for size in sizes:  # smallest cookie that satisfies the least greedy child
        if child < len(greed) and size >= greed[child]:
            child += 1
    return str(child)


@solves("jump-game")
def jump_game(inp: str) -> str:
    nums = _n_then_values(inp)
    reach = 0
    for i, x in enumerate(nums):
        if i > reach:
            return "NO"
        reach = max(reach, i + x)
    return "YES"


@solves("gas-station")
def gas_station(inp: str) -> str:
    lines = _lines(inp)
    gas = _counted(lines[0], lines[1])
    cost = _counted(lines[0], lines[2])
    n = len(gas)
    for start in range(n):
        tank = 0
        for step in range(n):
            i = (start + step) % n
            tank += gas[i] - cost[i]
            if tank < 0:
                break
        else:
            return str(start)
    return "-1"


# ================================================================== searching
@solves("binary-search")
def binary_search(inp: str) -> str:
    lines = _lines(inp)
    nums, target = _counted(lines[0], lines[1]), int(lines[2])
    return str(nums.index(target)) if target in nums else "-1"


@solves("search-insert-position")
def search_insert_position(inp: str) -> str:
    lines = _lines(inp)
    nums, target = _counted(lines[0], lines[1]), int(lines[2])
    return str(sum(1 for x in nums if x < target))


@solves("square-root-of-x")
def square_root(inp: str) -> str:
    return str(isqrt(int(_lines(inp)[0])))


@solves("search-in-rotated-sorted-array")
def search_rotated(inp: str) -> str:
    lines = _lines(inp)
    nums, target = _counted(lines[0], lines[1]), int(lines[2])
    return str(nums.index(target)) if target in nums else "-1"


@solves("median-of-two-sorted-arrays")
def median(inp: str) -> str:
    tok = _Tokens(inp)
    a = tok.ints(tok.int())
    b = tok.ints(tok.int())
    tok.done()
    merged = sorted(a + b)
    k = len(merged)
    x = merged[k // 2] if k % 2 else (merged[k // 2 - 1] + merged[k // 2]) / 2
    return str(int(x)) if x == int(x) else f"{x:.1f}"


@solves("first-bad-version")
def first_bad_version(inp: str) -> str:
    lines = _lines(inp)
    flags = _counted(lines[0], lines[1])
    _check(len(lines) == 2, "unexpected extra lines")
    _check(flags == sorted(flags, reverse=True), "a good version follows a bad one")
    return str(flags.index(0) + 1 if 0 in flags else len(flags) + 1)


# ================================================================== math / bits
@solves("reverse-integer")
def reverse_integer(inp: str) -> str:
    x = int(_lines(inp)[0])
    sign = -1 if x < 0 else 1
    return str(sign * int(str(abs(x))[::-1]))


@solves("power-of-two")
def power_of_two(inp: str) -> str:
    n = int(_lines(inp)[0])
    return _yes(n > 0 and n & (n - 1) == 0)


@solves("happy-number")
def happy_number(inp: str) -> str:
    n, seen = int(_lines(inp)[0]), set()
    while n != 1 and n not in seen:
        seen.add(n)
        n = sum(int(d) ** 2 for d in str(n))
    return _yes(n == 1)


@solves("count-primes")
def count_primes(inp: str) -> str:
    n = int(_lines(inp)[0])
    if n < 3:
        return "0"
    sieve = bytearray([1]) * n
    sieve[0] = sieve[1] = 0
    for i in range(2, isqrt(n) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(range(i * i, n, i)))
    return str(sum(sieve))


@solves("fibonacci-number")
def fibonacci(inp: str) -> str:
    a, b = 0, 1
    for _ in range(int(_lines(inp)[0])):
        a, b = b, a + b
    return str(a)


@solves("plus-one")
def plus_one(inp: str) -> str:
    lines = _lines(inp) + [""]
    digits = _counted(lines[0], lines[1])
    i = len(digits) - 1
    while i >= 0 and digits[i] == 9:
        digits[i] = 0
        i -= 1
    if i < 0:
        digits.insert(0, 1)
    else:
        digits[i] += 1
    return _out(digits)


@solves("sum-of-two-integers")
def sum_of_two_integers(inp: str) -> str:
    a, b = _ints(_lines(inp)[0])
    return str(a + b)


@solves("number-of-1-bits")
def number_of_1_bits(inp: str) -> str:
    return str(bin(int(_lines(inp)[0])).count("1"))


@solves("reverse-bits")
def reverse_bits(inp: str) -> str:
    return str(int(format(int(_lines(inp)[0]), "032b")[::-1], 2))


@solves("single-number")
def single_number(inp: str) -> str:
    counts = Counter(_n_then_values(inp))
    once = [v for v, c in counts.items() if c == 1]
    _check(len(once) == 1 and all(c in (1, 2) for c in counts.values()), "not one single value")
    return str(once[0])


# ================================================================== two pointers / windows
@solves("valid-palindrome")
def valid_palindrome(inp: str) -> str:
    kept = [ch.lower() for ch in _lines(inp)[0] if ch.isalnum()]
    return _yes(kept == kept[::-1])


@solves("remove-duplicates-from-sorted-array")
def remove_duplicates(inp: str) -> str:
    nums = _n_then_values(inp)
    _check(nums == sorted(nums), "not sorted")
    kept = sorted(set(nums))
    return _out([len(kept), *kept])


@solves("container-with-most-water")
def container_with_most_water(inp: str) -> str:
    h = _n_then_values(inp)
    return str(max((min(h[i], h[j]) * (j - i) for i, j in combinations(range(len(h)), 2)), default=0))


@solves("3sum")
def three_sum(inp: str) -> str:
    nums = _n_then_values(inp)
    triples = sorted({tuple(sorted(c)) for c in combinations(nums, 3) if sum(c) == 0})
    return "\n".join(_out(t) for t in triples)


@solves("longest-substring-without-repeating-characters")
def longest_substring(inp: str) -> str:
    s = _lines(inp)[0]
    best = 0
    for i in range(len(s)):
        seen: set[str] = set()
        for ch in s[i:]:
            if ch in seen:
                break
            seen.add(ch)
        best = max(best, len(seen))
    return str(best)


@solves("minimum-size-subarray-sum")
def minimum_size_subarray_sum(inp: str) -> str:
    lines = _lines(inp)
    target, nums = int(lines[0]), _counted(lines[1], lines[2])
    best = 0
    for i in range(len(nums)):
        total = 0
        for j in range(i, len(nums)):
            total += nums[j]
            if total >= target:
                if not best or j - i + 1 < best:
                    best = j - i + 1
                break
    return str(best)


@solves("permutation-in-string")
def permutation_in_string(inp: str) -> str:
    s1, s2 = _lines(inp)[:2]
    want = sorted(s1)
    return _yes(any(sorted(s2[i : i + len(s1)]) == want for i in range(len(s2) - len(s1) + 1)))


@solves("fruit-into-baskets")
def fruit_into_baskets(inp: str) -> str:
    fruit = _n_then_values(inp)
    best = 0
    for i in range(len(fruit)):
        kinds: set[int] = set()
        for j in range(i, len(fruit)):
            kinds.add(fruit[j])
            if len(kinds) > 2:
                break
            best = max(best, j - i + 1)
    return str(best)


# ================================================================== backtracking
@solves("subsets")
def subsets(inp: str) -> str:
    lines = _lines(inp) + [""]
    nums = sorted(_counted(lines[0], lines[1]))
    every = sorted(list(c) for r in range(len(nums) + 1) for c in combinations(nums, r))
    return "\n".join(_out(s) for s in every)


@solves("permutations")
def all_permutations(inp: str) -> str:
    nums = sorted(_n_then_values(inp))
    return "\n".join(_out(p) for p in permutations(nums))


@solves("combination-sum")
def combination_sum(inp: str) -> str:
    lines = _lines(inp)
    candidates, target = sorted(set(_counted(lines[0], lines[1]))), int(lines[2])
    found: list[list[int]] = []

    def search(start: int, left: int, chosen: list[int]) -> None:
        if left == 0:
            found.append(list(chosen))
            return
        for i in range(start, len(candidates)):
            if candidates[i] <= left:
                search(i, left - candidates[i], [*chosen, candidates[i]])

    search(0, target, [])
    return "\n".join(_out(c) for c in sorted(found))


@solves("word-search")
def word_search(inp: str) -> str:
    lines = _lines(inp)
    r, c = _ints(lines[0])
    grid = _grid(lines, r, c, 1)
    _check(len(lines) == r + 2, "expected exactly one word line after the grid")
    return _yes(_grid_has_word(grid, lines[1 + r].strip()))


# ================================================================== design
@solves("lru-cache")
def lru_cache(inp: str, capacity: int = 2) -> str:
    cache: OrderedDict[str, str] = OrderedDict()
    out: list[str] = []
    for cmd in _commands(inp):
        if cmd[0] == "put":
            cache[cmd[1]] = cmd[2]
            cache.move_to_end(cmd[1])
            if len(cache) > capacity:
                cache.popitem(last=False)
        elif cmd[0] == "get":
            if cmd[1] in cache:
                cache.move_to_end(cmd[1])
                out.append(cache[cmd[1]])
            else:
                out.append("-1")
        else:
            raise BankFormatError(f"unknown command {cmd}")
    return "\n".join(out)


@solves("design-hit-counter")
def design_hit_counter(inp: str) -> str:
    cmds = _commands(inp)
    _check(all(cmd == ["hit"] for cmd in cmds), "only hit commands are described")
    return str(len(cmds))


@solves("moving-average")
def moving_average(inp: str) -> str:
    lines = _lines(inp)
    nums, k = _counted(lines[0], lines[1]), int(lines[2])
    _check(k >= 1, "window size must be positive")
    out = []
    for i in range(len(nums)):
        window = nums[max(0, i + 1 - k) : i + 1]
        out.append(f"{sum(window) / len(window):.1f}")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in SOLUTIONS:
        print("usage: python -m tests.dsa_reference.solutions <slug> < input", file=sys.stderr)
        return 2
    print(SOLUTIONS[argv[1]](sys.stdin.read()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
