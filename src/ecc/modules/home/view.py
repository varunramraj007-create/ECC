"""Home widgets: a card dashboard with a rearrangeable layout."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions

_log = get_logger(__name__)


def _when(timestamp: float | None) -> str:
    if not timestamp:
        return ""
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M")


class DashboardCard(QGroupBox):
    """One titled card with a text body and an optional action row."""

    def __init__(self, title: str, key: str, parent: Any = None) -> None:
        super().__init__(title, parent)
        self.key = key
        self.body = QLabel("…")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.actions = QHBoxLayout()
        layout = QVBoxLayout(self)
        layout.addWidget(self.body)
        layout.addLayout(self.actions)

    def set_lines(self, lines: list[str]) -> None:
        self.body.setText("\n".join(lines) if lines else "Nothing here yet.")


class HomeWidget(QWidget):
    """The module's main view: rearrangeable dashboard cards."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.cards: dict[str, DashboardCard] = {}
        self._order: list[str] = []

        self.cards_layout = QVBoxLayout()
        self.cards_layout.addStretch(1)
        inner = QWidget()
        inner.setLayout(self.cards_layout)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)

        top = QHBoxLayout()
        top.addWidget(QLabel("Dashboard"))
        top.addStretch(1)
        self.up_button = QPushButton("Move up")
        self.down_button = QPushButton("Move down")
        self.refresh_button = QPushButton("Refresh")
        self.up_button.clicked.connect(lambda: self._move(-1))
        self.down_button.clicked.connect(lambda: self._move(1))
        self.refresh_button.clicked.connect(self.refresh)
        top.addWidget(self.up_button)
        top.addWidget(self.down_button)
        top.addWidget(self.refresh_button)

        self.selector = QListWidget()
        self.selector.setMaximumHeight(90)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(top)
        layout.addWidget(QLabel("Card order (select to move):"))
        layout.addWidget(self.selector)
        layout.addWidget(scroll, 1)

        self._subs = [
            events.subscribe(Topic.PROJECT_CHANGED, lambda _e: self.refresh()),
            events.subscribe(Topic.TASK_CHANGED, lambda _e: self.refresh()),
            events.subscribe(Topic.DSA_SOLVED, lambda _e: self.refresh()),
        ]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("home") if self.container else None

    def refresh(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            order = service.layout()
            data = service.summary()
        except ECCError as exc:
            _log.debug("home.refresh_failed error=%s", exc)
            return
        self._order = order
        self.selector.clear()
        for key in order:
            self.selector.addItem(key)
        for key in order:
            card = self.cards.get(key)
            if card is None:
                card = DashboardCard(_TITLES.get(key, key), key)
                self.cards[key] = card
                self.cards_layout.insertWidget(len(self.cards) - 1, card)
            self._fill(card, key, data)

    def _fill(self, card: DashboardCard, key: str, data: dict[str, Any]) -> None:
        if key == "project":
            project = data.get("project")
            card.set_lines(
                [f"{project.name}\n{project.root_path}"] if project
                else ["No project open."]
            )
        elif key == "tasks":
            tasks = data.get("tasks", {})
            lines = [f"Open: {len(tasks.get('open', ()))}, Overdue: {len(tasks.get('overdue', ()))}"]
            lines += [f"• {t['title']}" for t in tasks.get("open", ())[:5]]
            card.set_lines(lines)
        elif key == "git":
            git = data.get("git", {})
            card.set_lines(
                [f"{git.get('branch', '?')}  +{git.get('staged', 0)} ~{git.get('unstaged', 0)} "
                 f"?{git.get('untracked', 0)}"] if git.get("open") else ["No repository open."]
            )
        elif key == "dsa":
            stats = data.get("dsa", {}).get("stats", {})
            streak = data.get("dsa", {}).get("streak", {})
            card.set_lines(
                [f"Solved {stats.get('solved', 0)}/{stats.get('total', 0)}  "
                 f"Streak {streak.get('current', 0)}d"]
            )
        elif key == "study":
            study = data.get("study", {})
            card.set_lines([f"{study.get('weekly_hours', 0.0):.1f}h this week"])
        elif key == "devices":
            devices = data.get("devices", [])
            card.set_lines([f"• {d.get('name', d.get('port', '?'))}" for d in devices] or ["No devices."])
        elif key == "system":
            system = data.get("system", {})
            card.set_lines(
                [f"CPU {system.get('cpu_percent', 0):.0f}%  "
                 f"RAM {system.get('ram_percent', 0):.0f}%  "
                 f"Disk {system.get('disk_percent', 0):.0f}%"] if system else ["No metrics yet."]
            )
        elif key == "activity":
            card.set_lines(
                [f"• [{a['kind']}] {a['summary'][:80]}" for a in data.get("activity", [])[:8]]
            )
        elif key == "files":
            card.set_lines(
                [f"• {f['name']}  ({_when(f.get('last_opened_at'))})"
                 for f in data.get("recent_files", [])[:8]]
            )
        elif key == "ai":
            convs = data.get("ai", {}).get("conversations", [])
            card.set_lines([f"• {c.get('title', '?')}" for c in convs] or ["No conversations."])
        else:
            card.set_lines([])

    def _move(self, direction: int) -> None:
        row = self.selector.currentRow()
        if row < 0:
            return
        target = row + direction
        if target < 0 or target >= len(self._order):
            return
        order = list(self._order)
        order[row], order[target] = order[target], order[row]
        service = self._service
        if service is not None:
            try:
                order = service.save_layout(order)
            except ECCError as exc:
                _log.debug("home.move_failed error=%s", exc)
        self._order = order
        self.selector.clear()
        for key in order:
            self.selector.addItem(key)
        self.selector.setCurrentRow(target)
        for index, key in enumerate(order):
            card = self.cards.get(key)
            if card is not None:
                self.cards_layout.removeWidget(card)
                self.cards_layout.insertWidget(index, card)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


_TITLES = {
    "project": "Current project",
    "tasks": "Open tasks",
    "git": "Git",
    "dsa": "DSA streak",
    "study": "Learning",
    "devices": "Devices",
    "system": "System",
    "activity": "Recent activity",
    "files": "Recent files",
    "ai": "AI conversations",
}

__all__ = ["DashboardCard", "HomeWidget"]
