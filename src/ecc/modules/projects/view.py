"""Projects widgets: registry list, details, statistics and lifecycle actions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, drop_subscriptions

_log = get_logger(__name__)


class ProjectList(QListWidget):
    """All projects; single click selects, double click opens."""

    projectSelected = Signal(int)
    projectOpened = Signal(int)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.itemClicked.connect(self._emit_selected)
        self.itemDoubleClicked.connect(self._emit_opened)
        self._subs = [
            events.subscribe(Topic.PROJECT_CHANGED, lambda _e: self.refresh()),
            events.subscribe(Topic.PROJECT_CLOSED, lambda _e: self.refresh()),
            events.subscribe(Topic.PROJECT_OPENED, lambda _e: self.refresh()),
        ]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("projects") if self.container else None

    def refresh(self, *, search: str = "") -> None:
        service = self._service
        self.clear()
        if service is None:
            return
        try:
            projects = service.list(search=search)
        except ECCError as exc:
            _log.debug("projects.refresh_failed error=%s", exc)
            return
        for project in projects:
            marker = "● " if project["is_active"] else "○ "
            item = QListWidgetItem(f"{marker}{project['name']}\n  {project['root_path']}")
            item.setData(Qt.ItemDataRole.UserRole, project["id"])
            self.addItem(item)

    def selected_id(self) -> int | None:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _emit_selected(self, item: QListWidgetItem) -> None:
        project_id = item.data(Qt.ItemDataRole.UserRole)
        if project_id:
            self.projectSelected.emit(project_id)

    def _emit_opened(self, item: QListWidgetItem) -> None:
        project_id = item.data(Qt.ItemDataRole.UserRole)
        if project_id:
            self.projectOpened.emit(project_id)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class ProjectDetails(QTextEdit):
    """Statistics and recent activity for the selected project."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlaceholderText("Select a project to see details.")

    def show_project(self, service: Any, project_id: int) -> None:
        try:
            info = service.get(project_id)
            stats = service.stats(project_id)
        except ECCError as exc:
            self.setPlainText(f"Could not load project: {exc}")
            return
        if info is None:
            self.setPlainText("Project not found.")
            return
        languages = ", ".join(
            f"{lang} ({count})" for lang, count in sorted(stats["languages"].items())
        ) or "—"
        activity = "\n".join(
            f"• [{entry['kind']}] {entry['summary']}" for entry in stats["recent_activity"]
        ) or "No activity yet."
        self.setPlainText(
            f"{info['name']}\n{info['root_path']}\n\n"
            f"Language: {info['language']}   Kind: {info['kind']}\n"
            f"{info['description'] or 'No description.'}\n\n"
            f"Files: {stats['files']}   Lines: {stats['lines']:,}   "
            f"Size: {stats['bytes'] / 1024:.0f} KiB\n"
            f"Languages: {languages}\n\nRecent activity:\n{activity}"
        )


class _NewProjectDialog(QDialog):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New project")
        self._name = QLineEdit()
        self._root = QLineEdit()
        self._description = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        root_row = QHBoxLayout()
        root_row.addWidget(self._root, 1)
        root_row.addWidget(browse)
        form = QFormLayout(self)
        form.addRow("Name:", self._name)
        form.addRow("Folder:", root_row)
        form.addRow("Description:", self._description)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addWidget(buttons)

    def _browse(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Project folder")
        if directory:
            self._root.setText(directory)
            if not self._name.text().strip():
                self._name.setText(Path(directory).name)

    def values(self) -> tuple[str, str, str]:
        return self._name.text().strip(), self._root.text().strip(), self._description.text().strip()


class ProjectsWidget(QWidget):
    """The module's main view: list | details, with lifecycle actions."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.list = ProjectList(container, events)
        self.details = ProjectDetails()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search projects…")
        self.search.textChanged.connect(lambda text: self.list.refresh(search=text))

        self.new_button = QPushButton("New…")
        self.new_button.clicked.connect(self._create)
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self._open_selected)
        self.sync_button = QPushButton("Re-index files")
        self.sync_button.clicked.connect(self._sync_selected)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete_selected)

        buttons = QHBoxLayout()
        buttons.addWidget(self.new_button)
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.sync_button)
        buttons.addWidget(self.delete_button)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.search)
        left_layout.addWidget(self.list, 1)
        left_layout.addLayout(buttons)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.details)
        split.setSizes([320, 480])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(split)

        self.list.projectSelected.connect(self._show)
        self.list.projectOpened.connect(self._open)

    @property
    def _service(self) -> Any:
        return self.container.get("projects") if self.container else None

    def _show(self, project_id: int) -> None:
        service = self._service
        if service is not None:
            self.details.show_project(service, project_id)

    def _create(self) -> None:
        service = self._service
        if service is None:
            return
        dialog = _NewProjectDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, root, description = dialog.values()
        if not name or not root:
            return
        worker = Worker(service.create, name, root, description=description)
        worker.signals.error.connect(
            lambda msg: QMessageBox.warning(self, "New project", msg)
        )
        worker.start()

    def _open_selected(self) -> None:
        project_id = self.list.selected_id()
        if project_id:
            self._open(project_id)

    def _open(self, project_id: int) -> None:
        service = self._service
        if service is None:
            return
        try:
            service.open(project_id)
        except ECCError as exc:
            QMessageBox.warning(self, "Open project", str(exc))

    def _sync_selected(self) -> None:
        service = self._service
        project_id = self.list.selected_id()
        if service is None or not project_id:
            return
        Worker(service.sync_files, project_id).start()

    def _delete_selected(self) -> None:
        service = self._service
        project_id = self.list.selected_id()
        if service is None or not project_id:
            return
        answer = QMessageBox.question(
            self, "Delete project",
            "Remove this project from ECC? (Files on disk are kept.)",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            service.delete(project_id)
        except ECCError as exc:
            QMessageBox.warning(self, "Delete project", str(exc))

    def dispose(self) -> None:
        self.list.dispose()


__all__ = ["ProjectDetails", "ProjectList", "ProjectsWidget"]
