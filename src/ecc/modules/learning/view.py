"""Learning widgets: subjects, timer, goals, achievements and progress.

Everything reads through :class:`LearningService`; nothing here touches the
database directly.
"""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions, glyph_icon

_log = get_logger(__name__)

TIER_COLORS = {"bronze": "#cd7f32", "silver": "#c0c0c0", "gold": "#ffd700", "platinum": "#7fc0ff"}


class SubjectBoard(QWidget):
    """Subject cards with topic checklists and mastery bars."""

    changed = Signal()

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.subjects = QListWidget()
        self.subjects.currentItemChanged.connect(lambda *_: self._show_topics())
        self.topics = QListWidget()
        self.topics.itemDoubleClicked.connect(lambda _i: self.toggle_topic())
        self.add_subject_button = QPushButton("Add subject")
        self.add_subject_button.clicked.connect(self._add_subject)
        self.add_topic_button = QPushButton("Add topic")
        self.add_topic_button.clicked.connect(self._add_topic)
        self.toggle_button = QPushButton("Toggle mastered")
        self.toggle_button.clicked.connect(self.toggle_topic)

        buttons = QHBoxLayout()
        buttons.addWidget(self.add_subject_button)
        buttons.addWidget(self.add_topic_button)
        buttons.addWidget(self.toggle_button)

        split = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Subjects"))
        left_layout.addWidget(self.subjects, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Topics (double-click to toggle)"))
        right_layout.addWidget(self.topics, 1)
        split.addWidget(left)
        split.addWidget(right)

        layout = QVBoxLayout(self)
        layout.addWidget(split, 1)
        layout.addLayout(buttons)
        self._subs = [events.subscribe(Topic.LEARNING_PROGRESS, lambda _e: self.refresh())]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("learning") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.subjects.clear()
        if service is None:
            return
        try:
            subjects = service.subjects()
        except ECCError as exc:
            _log.debug("learning.subjects_failed error=%s", exc)
            return
        for subject in subjects:
            item = QListWidgetItem(
                f"{subject['code']}  {subject['name']}  ({subject['progress']:.0%})"
            )
            item.setData(Qt.ItemDataRole.UserRole, subject["id"])
            self.subjects.addItem(item)
        self._show_topics()

    def _selected_subject(self) -> int | None:
        item = self.subjects.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _show_topics(self) -> None:
        service, subject_id = self._service, self._selected_subject()
        self.topics.clear()
        if service is None or subject_id is None:
            return
        try:
            topics = service.topics(subject_id)
        except ECCError as exc:
            _log.debug("learning.topics_failed error=%s", exc)
            return
        for topic in topics:
            mark = "✓" if topic["mastered"] else "○"
            item = QListWidgetItem(f"{mark} {topic['name']}")
            item.setData(Qt.ItemDataRole.UserRole, topic["id"])
            if topic["mastered"]:
                item.setForeground(QColor("#7ec97e"))
            self.topics.addItem(item)

    def _add_subject(self) -> None:
        service = self._service
        if service is None:
            return
        dialog = _SubjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            service.add_subject(dialog.code(), dialog.name())
        except ECCError as exc:
            QMessageBox.warning(self, "Add subject", str(exc))
            return
        self.refresh()
        self.changed.emit()

    def _add_topic(self) -> None:
        service, subject_id = self._service, self._selected_subject()
        if service is None or subject_id is None:
            return
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "Add topic", "Topic name:")
        if ok and name.strip():
            try:
                service.add_topic(subject_id, name.strip())
            except ECCError as exc:
                QMessageBox.warning(self, "Add topic", str(exc))
                return
            self._show_topics()
            self.changed.emit()

    def toggle_topic(self) -> None:
        service = self._service
        item = self.topics.currentItem()
        if service is None or item is None:
            return
        try:
            service.toggle_mastered(item.data(Qt.ItemDataRole.UserRole))
        except ECCError as exc:
            QMessageBox.warning(self, "Toggle topic", str(exc))
            return
        self.refresh()
        self.changed.emit()

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class _SubjectDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add subject")
        self._code = QLineEdit()
        self._name = QLineEdit()
        form = QFormLayout(self)
        form.addRow("Code:", self._code)
        form.addRow("Name:", self._name)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addWidget(buttons)

    def code(self) -> str:
        return self._code.text().strip()

    def name(self) -> str:
        return self._name.text().strip() or self.code()


class StudyTimer(QWidget):
    """Focus timer bound to a subject, with manual entry fallback."""

    sessionRecorded = Signal(dict)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self._started: float | None = None
        self._subject_id: int | None = None
        self._ticking = QTimer(self)
        self._ticking.setInterval(1000)
        self._ticking.timeout.connect(self._tick)

        self.subject = QComboBox()
        self.activity = QComboBox()
        self.activity.addItems(["reading", "coding", "practice", "review", "lecture", "lab"])
        self.clock = QLabel("00:00:00")
        self.clock.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock.setStyleSheet("font-size: 32px; font-weight: bold;")
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self._toggle)
        self.manual_button = QPushButton("Log time manually")
        self.manual_button.clicked.connect(self._log_manual)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Subject:", self.subject)
        form.addRow("Activity:", self.activity)
        layout.addLayout(form)
        layout.addWidget(self.clock)
        row = QHBoxLayout()
        row.addWidget(self.start_button)
        row.addWidget(self.manual_button)
        layout.addLayout(row)
        layout.addStretch(1)
        self.refresh_subjects()

    @property
    def _service(self) -> Any:
        return self.container.get("learning") if self.container else None

    def refresh_subjects(self) -> None:
        service = self._service
        self.subject.clear()
        self.subject.addItem("(no subject)", None)
        if service is None:
            return
        try:
            for subject in service.subjects():
                self.subject.addItem(f"{subject['code']}  {subject['name']}", subject["id"])
        except ECCError as exc:
            _log.debug("learning.timer_subjects_failed error=%s", exc)

    def _toggle(self) -> None:
        if self._started is None:
            self._subject_id = self.subject.currentData()
            self._started = time.time()
            self._ticking.start()
            self.start_button.setText("Stop & log")
        else:
            elapsed = time.time() - self._started
            self._ticking.stop()
            self._started = None
            self.start_button.setText("Start")
            self.clock.setText("00:00:00")
            self._record(elapsed)

    def _tick(self) -> None:
        if self._started is None:
            return
        elapsed = int(time.time() - self._started)
        hours, rest = divmod(elapsed, 3600)
        minutes, seconds = divmod(rest, 60)
        self.clock.setText(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    def _log_manual(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        minutes, ok = QInputDialog.getDouble(self, "Log time", "Minutes studied:", 25, 1, 600, 1)
        if ok:
            self._subject_id = self.subject.currentData()
            self._record(minutes * 60)

    def _record(self, seconds: float) -> None:
        service = self._service
        if service is None or seconds < 1:
            return
        try:
            payload = service.record_study(
                self._subject_id, seconds, activity=self.activity.currentText()
            )
        except ECCError as exc:
            QMessageBox.warning(self, "Log study time", str(exc))
            return
        self.sessionRecorded.emit(payload)


class GoalsPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.goals = QListWidget()
        self.add_button = QPushButton("Add goal")
        self.add_button.clicked.connect(self._add)
        self.done_button = QPushButton("Mark done")
        self.done_button.clicked.connect(lambda: self._set_status("done"))

        buttons = QHBoxLayout()
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.done_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.goals, 1)
        layout.addLayout(buttons)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("learning") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.goals.clear()
        if service is None:
            return
        try:
            goals = service.all_goals()
        except ECCError as exc:
            _log.debug("learning.goals_failed error=%s", exc)
            return
        for goal in goals:
            item = QListWidgetItem(
                f"[{'✓' if goal['status'] == 'done' else goal['status']}] "
                f"{goal['title']}  ({goal['progress']:.0%})"
            )
            item.setData(Qt.ItemDataRole.UserRole, goal["id"])
            self.goals.addItem(item)

    def _add(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        service = self._service
        if service is None:
            return
        title, ok = QInputDialog.getText(self, "Add goal", "Goal:")
        if ok and title.strip():
            try:
                service.add_goal(title.strip())
            except ECCError as exc:
                QMessageBox.warning(self, "Add goal", str(exc))
                return
            self.refresh()

    def _set_status(self, status: str) -> None:
        service = self._service
        item = self.goals.currentItem()
        if service is None or item is None:
            return
        try:
            service.set_goal_status(item.data(Qt.ItemDataRole.UserRole), status)
        except ECCError as exc:
            QMessageBox.warning(self, "Update goal", str(exc))
            return
        self.refresh()


class AchievementsPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.badges = QListWidget()
        self.badges.setViewMode(QListWidget.ViewMode.IconMode)
        self.badges.setIconSize(QSize(48, 48))
        self.badges.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.points = QLabel()
        layout = QVBoxLayout(self)
        layout.addWidget(self.points)
        layout.addWidget(self.badges, 1)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("learning") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.badges.clear()
        if service is None:
            return
        try:
            rows = service.achievements()
            points = service.total_points()
        except ECCError as exc:
            _log.debug("learning.achievements_failed error=%s", exc)
            return
        self.points.setText(f"{points} points")
        for row in rows:
            mark = "★" if row["unlocked"] else "☆"
            item = QListWidgetItem(f"{mark} {row['title']}\n{row['points']} pts")
            item.setToolTip(f"{row['title']}\n{row['description']}\nTier: {row['tier']}")
            item.setIcon(glyph_icon(
                "★" if row["unlocked"] else "☆",
                color=TIER_COLORS.get(row["tier"], "#c8d0dc") if row["unlocked"] else "#5c6370",
                size=48,
            ))
            self.badges.addItem(item)


class ProgressChart(QWidget):
    """Bars of hours studied per day, painted with QPainter (no extra deps)."""

    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._data: list[tuple[str, float]] = []
        self.setMinimumHeight(160)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("learning") if self.container else None

    def refresh(self, days: int = 30) -> None:
        service = self._service
        if service is not None:
            try:
                self._data = service.study_totals(days)
            except ECCError as exc:
                _log.debug("learning.chart_failed error=%s", exc)
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e222b"))
        if not self._data:
            painter.setPen(QColor("#8b93a5"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No study time logged yet.")
            painter.end()
            return
        peak = max((seconds for _, seconds in self._data), default=1.0)
        bar_w = max(self.width() // max(len(self._data), 1) - 4, 2)
        x = 4
        for day, seconds in self._data:
            height = int((seconds / peak) * (self.height() - 40)) if peak else 0
            painter.fillRect(x, self.height() - 20 - height, bar_w, height, QColor("#4c8dff"))
            painter.setPen(QColor("#8b93a5"))
            painter.drawText(x, self.height() - 6, day[5:])
            x += bar_w + 4
        painter.end()


class LearningWidget(QWidget):
    """The module's main view."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        tabs = QTabWidget()
        self.board = SubjectBoard(container, events)
        self.timer = StudyTimer(container, events)
        self.goals = GoalsPanel(container)
        self.achievements = AchievementsPanel(container)
        self.chart = ProgressChart(container)
        self.timer.sessionRecorded.connect(lambda _p: self._on_session())
        self.board.changed.connect(self._on_session)

        tabs.addTab(self.board, "Subjects")
        tabs.addTab(self.timer, "Timer")
        tabs.addTab(self.goals, "Goals")
        tabs.addTab(self.achievements, "Achievements")

        progress_tab = QWidget()
        progress_layout = QVBoxLayout(progress_tab)
        progress_layout.addWidget(QLabel("Hours studied per day (last 30 days)"))
        progress_layout.addWidget(self.chart)
        progress_layout.addStretch(1)
        tabs.addTab(progress_tab, "Progress")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(tabs)

    def _on_session(self) -> None:
        self.chart.refresh()
        self.achievements.refresh()
        self.goals.refresh()

    def dispose(self) -> None:
        self.board.dispose()


__all__ = [
    "AchievementsPanel",
    "GoalsPanel",
    "LearningWidget",
    "ProgressChart",
    "StudyTimer",
    "SubjectBoard",
]
