"""Tasks widgets: kanban board with move actions and a task editor."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from PySide6.QtCore import Qt, Signal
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
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions
from ecc.modules.tasks.service import STATUSES

_log = get_logger(__name__)

STATUS_TITLES = {"todo": "To do", "doing": "Doing", "blocked": "Blocked", "done": "Done"}


class TaskColumn(QListWidget):
    """One board column; double-click opens the task, buttons move it."""

    taskActivated = Signal(int)

    def __init__(self, status: str, parent: Any = None) -> None:
        super().__init__(parent)
        self.status = status
        self.itemDoubleClicked.connect(
            lambda item: self.taskActivated.emit(item.data(Qt.ItemDataRole.UserRole))
        )

    def set_tasks(self, tasks: list[dict[str, Any]]) -> None:
        self.clear()
        for task in tasks:
            due = ""
            if task.get("due_at"):
                due = datetime.fromtimestamp(task["due_at"]).strftime("  (due %Y-%m-%d)")
                if task["due_at"] < time.time() and task["status"] != "done":
                    due += " OVERDUE"
            item = QListWidgetItem(f"P{task.get('priority', 3)}  {task['title']}{due}")
            item.setData(Qt.ItemDataRole.UserRole, task["id"])
            item.setToolTip(task.get("notes", ""))
            self.addItem(item)


class TaskBoard(QWidget):
    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.columns: dict[str, TaskColumn] = {}
        self._subs = [events.subscribe(Topic.TASK_CHANGED, lambda _e: self.refresh())]

        split = QSplitter(Qt.Orientation.Horizontal)
        for status in ("todo", "doing", "blocked", "done"):
            wrap = QWidget()
            layout = QVBoxLayout(wrap)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(QLabel(STATUS_TITLES[status]))
            column = TaskColumn(status)
            column.taskActivated.connect(self.taskActivated.emit)
            layout.addWidget(column, 1)
            self.columns[status] = column
            split.addWidget(wrap)

        move_row = QHBoxLayout()
        self.move_to = QComboBox()
        self.move_to.addItems([STATUS_TITLES[s] for s in ("todo", "doing", "blocked", "done")])
        self.move_button = QPushButton("Move selected here")
        self.move_button.clicked.connect(self._move_selected)
        move_row.addWidget(QLabel("Move to:"))
        move_row.addWidget(self.move_to)
        move_row.addWidget(self.move_button)
        move_row.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split, 1)
        layout.addLayout(move_row)
        self.refresh()

    taskActivated = Signal(int)

    @property
    def _service(self) -> Any:
        return self.container.get("tasks") if self.container else None

    def refresh(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            board = service.board()
        except ECCError as exc:
            _log.debug("tasks.refresh_failed error=%s", exc)
            return
        for status, column in self.columns.items():
            column.set_tasks(board.get(status, []))

    def _selected(self) -> tuple[str, int | None]:
        for status, column in self.columns.items():
            item = column.currentItem()
            if item is not None:
                return status, item.data(Qt.ItemDataRole.UserRole)
        return "", None

    def _move_selected(self) -> None:
        service = self._service
        _, task_id = self._selected()
        if service is None or not task_id:
            return
        target = ("todo", "doing", "blocked", "done")[self.move_to.currentIndex()]
        try:
            service.move(task_id, target)
        except ECCError as exc:
            _log.warning("tasks.move_failed error=%s", exc)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class _TaskDialog(QDialog):
    def __init__(self, task: dict[str, Any] | None = None, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit task" if task else "New task")
        self._title = QLineEdit(task["title"] if task else "")
        self._notes = QTextEdit(task["notes"] if task else "")
        self._priority = QSpinBox()
        self._priority.setRange(1, 5)
        self._priority.setValue(task.get("priority", 3) if task else 3)
        self._status = QComboBox()
        self._status.addItems(list(STATUSES))
        if task:
            self._status.setCurrentText(task["status"])
        form = QFormLayout(self)
        form.addRow("Title:", self._title)
        form.addRow("Notes:", self._notes)
        form.addRow("Priority (1=high):", self._priority)
        form.addRow("Status:", self._status)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addWidget(buttons)

    def values(self) -> dict[str, Any]:
        return {
            "title": self._title.text().strip(),
            "notes": self._notes.toPlainText(),
            "priority": self._priority.value(),
            "status": self._status.currentText(),
        }


class TasksWidget(QWidget):
    """The module's main view: board + new/edit/delete/complete actions."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.board = TaskBoard(container, events)
        self.board.taskActivated.connect(self._edit)

        self.new_button = QPushButton("New task")
        self.new_button.clicked.connect(lambda: self._edit(None))
        self.edit_button = QPushButton("Edit selected")
        self.edit_button.clicked.connect(lambda: self._edit_current())
        self.complete_button = QPushButton("Complete selected")
        self.complete_button.clicked.connect(self._complete_current)
        self.delete_button = QPushButton("Delete selected")
        self.delete_button.clicked.connect(self._delete_current)

        buttons = QHBoxLayout()
        buttons.addWidget(self.new_button)
        buttons.addWidget(self.edit_button)
        buttons.addWidget(self.complete_button)
        buttons.addWidget(self.delete_button)
        buttons.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.board, 1)
        layout.addLayout(buttons)

    @property
    def _service(self) -> Any:
        return self.container.get("tasks") if self.container else None

    def _edit_current(self) -> None:
        _, task_id = self.board._selected()
        if task_id:
            self._edit(task_id)

    def _edit(self, task_id: int | None) -> None:
        service = self._service
        if service is None:
            return
        task = None
        if task_id is not None:
            try:
                task = service.get(task_id)
            except ECCError as exc:
                QMessageBox.warning(self, "Edit task", str(exc))
                return
        dialog = _TaskDialog(task, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        if not values["title"]:
            return
        try:
            if task is None:
                service.create(**values)
            else:
                service.update(task["id"], **values)
        except ECCError as exc:
            QMessageBox.warning(self, "Save task", str(exc))

    def _complete_current(self) -> None:
        service = self._service
        _, task_id = self.board._selected()
        if service is None or not task_id:
            return
        try:
            service.complete(task_id)
        except ECCError as exc:
            QMessageBox.warning(self, "Complete task", str(exc))

    def _delete_current(self) -> None:
        service = self._service
        _, task_id = self.board._selected()
        if service is None or not task_id:
            return
        answer = QMessageBox.question(
            self, "Delete task", "Delete this task?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                service.delete(task_id)
            except ECCError as exc:
                QMessageBox.warning(self, "Delete task", str(exc))

    def dispose(self) -> None:
        self.board.dispose()


__all__ = ["TaskBoard", "TaskColumn", "TasksWidget"]
