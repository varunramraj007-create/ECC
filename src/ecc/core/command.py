"""Command registry backing the command palette (``Ctrl+Shift+P``).

Any module registers commands without touching the shell::

    palette.register(Command(
        id="git.commit",
        title="Git: Commit staged changes",
        category="Git",
        shortcut="Ctrl+G, C",
        handler=self._commit,
        enabled=lambda: self.has_staged(),
    ))

The palette matches on a fuzzy subsequence score over ``"category: title"`` so
typing ``gcmt`` finds *Git: Commit staged changes*.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ecc.core.logging_setup import get_logger


@dataclass
class Command:
    id: str
    title: str
    handler: Callable[..., Any]
    category: str = "General"
    shortcut: str = ""
    description: str = ""
    icon: str = ""
    enabled: Callable[[], bool] | None = None
    keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def display(self) -> str:
        return f"{self.category}: {self.title}" if self.category else self.title

    def is_enabled(self) -> bool:
        try:
            return True if self.enabled is None else bool(self.enabled())
        except Exception:  # noqa: BLE001 - a broken predicate must not hide the palette
            get_logger(__name__).exception("command.enabled_failed id=%s", self.id)
            return False

    def search_haystack(self) -> str:
        parts = [self.title, self.category, self.description, *self.keywords]
        return " ".join(p for p in parts if p).lower()


def fuzzy_score(query: str, text: str) -> float:
    """Score ``query`` against ``text``.

    Returns 0.0 for no match.  Higher is better: consecutive matches, matches at
    word boundaries and prefix matches all score higher.
    """
    if not query:
        return 1.0
    q = query.lower()
    t = text.lower()
    if q in t:
        bonus = 0.5 if t.startswith(q) else 0.0
        return 1.0 + bonus + len(q) / max(len(t), 1)

    score = 0.0
    ti = 0
    streak = 0
    for ch in q:
        idx = t.find(ch, ti)
        if idx < 0:
            return 0.0
        if idx == ti and ti > 0 and t[ti - 1] in " :._/":
            streak += 2
        elif idx == ti:
            streak += 1
        else:
            streak = 0
        score += 1.0 + streak
        ti = idx + 1
    return score / max(len(t), 1) * 10


@dataclass
class CommandMatch:
    command: Command
    score: float
    label: str

    def __lt__(self, other: CommandMatch) -> bool:  # sorting helper
        return self.score > other.score


class CommandRegistry:
    """Holds every registered command and provides ranked search."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._commands: dict[str, Command] = {}

    def register(self, command: Command, *, replace: bool = True) -> Command:
        with self._lock:
            if command.id in self._commands and not replace:
                raise ValueError(f"Command {command.id!r} already registered")
            self._commands[command.id] = command
        return command

    def register_all(self, commands: list[Command]) -> None:
        for command in commands:
            self.register(command)

    def unregister(self, command_id: str) -> bool:
        with self._lock:
            return self._commands.pop(command_id, None) is not None

    def get(self, command_id: str) -> Command | None:
        with self._lock:
            return self._commands.get(command_id)

    def all(self) -> list[Command]:
        with self._lock:
            return list(self._commands.values())

    def categories(self) -> list[str]:
        return sorted({c.category for c in self.all()})

    def search(self, query: str = "", limit: int = 40) -> list[CommandMatch]:
        """Rank commands against *query*; empty query returns all by label."""
        commands = self.all()
        if not query.strip():
            return [
                CommandMatch(c, 1.0, c.display)
                for c in sorted(commands, key=lambda c: (c.category, c.title))
            ][:limit]
        matches: list[CommandMatch] = []
        for command in commands:
            haystack = command.search_haystack()
            score = fuzzy_score(query, haystack)
            if score <= 0:
                score = fuzzy_score(query, command.title.lower()) * 0.6
            if score > 0:
                matches.append(CommandMatch(command, score, command.display))
        matches.sort(key=lambda m: (-m.score, m.label))
        return matches[:limit]

    def invoke(self, command_id: str, *args: Any, **kwargs: Any) -> Any:
        command = self.get(command_id)
        if command is None:
            raise KeyError(f"Unknown command: {command_id}")
        if not command.is_enabled():
            get_logger(__name__).debug("command.disabled id=%s", command_id)
            return None
        return command.handler(*args, **kwargs)


class ShortcutRegistry:
    """Maps Qt shortcut strings to command ids."""

    def __init__(self, registry: CommandRegistry) -> None:
        self._registry = registry
        self._by_shortcut: dict[str, str] = {}

    def sync(self) -> None:
        self._by_shortcut = {
            c.shortcut: c.id for c in self._registry.all() if c.shortcut
        }

    def lookup(self, sequence: str) -> str | None:
        return self._by_shortcut.get(sequence)

    def all(self) -> dict[str, str]:
        return dict(self._by_shortcut)


#: Process wide palette registry, populated by the shell.
commands = CommandRegistry()