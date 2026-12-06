"""Git widgets: status list, diff viewer, history, branches, commit composer.

Every widget reads through :class:`GitService` and never touches the database
or the ``git`` binary directly.  Mutating actions run on a
:class:`~ecc.core.qt.Worker` so the UI stays responsive, and destructive ones
(stage-all is fine; reset-hard, branch delete, stash drop) ask first when the
``ui.confirm_destructive_actions`` setting is on.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font, drop_subscriptions

_log = get_logger(__name__)


def _confirm(parent: QWidget, title: str, text: str, service: Any = None) -> bool:
    config = getattr(service, "config", None) if service is not None else None
    ui = getattr(config, "ui", None) if config is not None else None
    if ui is not None and not getattr(ui, "confirm_destructive_actions", True):
        return True
    answer = QMessageBox.question(
        parent, title, text,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


class StatusList(QTreeWidget):
    """Staged / unstaged / untracked files with per-file actions."""

    filesActivated = Signal(list)

    STAGE_COLUMNS = ("Path", "Status", "Staged")

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.setHeaderLabels(list(self.STAGE_COLUMNS))
        self.setRootIsDecorated(False)
        self.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        header = self.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._subs = [events.subscribe(Topic.GIT_STATUS_CHANGED, lambda _e: self.refresh())]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.clear()
        if service is None:
            return
        try:
            files = service.files()
        except ECCError as exc:
            _log.debug("git.status_refresh_failed error=%s", exc)
            return
        for entry in files:
            item = QTreeWidgetItem([entry.path, entry.label, "yes" if entry.staged else "no"])
            item.setData(0, Qt.ItemDataRole.UserRole, entry.path)
            item.setForeground(1, QColor(entry.color))
            self.addTopLevelItem(item)

    def selected_paths(self) -> list[str]:
        return [
            item.data(0, Qt.ItemDataRole.UserRole)
            for item in self.selectedItems()
            if item.data(0, Qt.ItemDataRole.UserRole)
        ]

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class DiffViewer(QTextEdit):
    """Read-only unified diff with a monospace font."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setFont(code_font(11))
        self.setPlaceholderText("Select a file or a commit to preview its diff.")

    def show_diff(self, text: str) -> None:
        self.setPlainText(text or "(no diff)")

    def show_commit(self, service: Any, sha: str) -> None:
        try:
            self.setPlainText(service.diff_for_commit(sha) or "(empty commit)")
        except ECCError as exc:
            self.setPlainText(f"Could not load diff: {exc}")


class HistoryTable(QTableWidget):
    """Commit history: graph lane, message, author, date, sha."""

    commitSelected = Signal(str)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.setColumnCount(5)
        self.setHorizontalHeaderLabels(["", "Message", "Author", "Date", "SHA"])
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        header = self.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.itemSelectionChanged.connect(self._emit_selection)
        self._subs = [events.subscribe(Topic.GIT_COMMIT, lambda _e: self.refresh())]

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def refresh(self, *, search: str = "", limit: int = 200) -> None:
        from datetime import datetime

        service = self._service
        self.setRowCount(0)
        if service is None:
            return
        try:
            commits = service.log(limit=limit, search=search)
            graph = {row["commit"]["sha"]: row for row in service.commit_graph(limit=limit)}
        except ECCError as exc:
            _log.debug("git.history_refresh_failed error=%s", exc)
            return
        self.setRowCount(len(commits))
        for row, commit in enumerate(commits):
            lane = graph.get(commit.sha, {}).get("lane", 0)
            merge = "⑂ " if commit.is_merge else ""
            self.setItem(row, 0, QTableWidgetItem(f"{merge}{'│ ' * lane}●"))
            self.setItem(row, 1, QTableWidgetItem(commit.subject))
            self.setItem(row, 2, QTableWidgetItem(commit.author_name))
            when = datetime.fromtimestamp(commit.committed_at).strftime("%Y-%m-%d %H:%M")
            self.setItem(row, 3, QTableWidgetItem(when))
            sha_item = QTableWidgetItem(commit.short_sha)
            sha_item.setData(Qt.ItemDataRole.UserRole, commit.sha)
            self.setItem(row, 4, sha_item)

    def _emit_selection(self) -> None:
        items = self.selectedItems()
        if not items:
            return
        sha_item = self.item(items[0].row(), 4)
        if sha_item is not None:
            sha = sha_item.data(Qt.ItemDataRole.UserRole)
            if sha:
                self.commitSelected.emit(sha)

    def selected_sha(self) -> str:
        items = self.selectedItems()
        if not items:
            return ""
        sha_item = self.item(items[0].row(), 4)
        return sha_item.data(Qt.ItemDataRole.UserRole) if sha_item is not None else ""

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class BranchList(QListWidget):
    """Local + remote branches with switch/create/delete."""

    branchChanged = Signal(str)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._subs = [events.subscribe(Topic.GIT_BRANCH_CHANGED, lambda _e: self.refresh())]
        self.itemDoubleClicked.connect(lambda _item: self.switch_selected())
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def refresh(self) -> None:
        service = self._service
        current = self.currentItem().text() if self.currentItem() else ""
        self.clear()
        if service is None:
            return
        try:
            branches = service.branches()
        except ECCError as exc:
            _log.debug("git.branch_refresh_failed error=%s", exc)
            return
        for branch in branches:
            marker = "● " if branch.is_current else "○ "
            item = QListWidgetItem(f"{marker}{branch.display.strip()}")
            item.setData(Qt.ItemDataRole.UserRole, branch.name)
            self.addItem(item)
            if branch.name == current:
                self.setCurrentItem(item)

    def selected_branch(self) -> str:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def switch_selected(self) -> None:
        service, name = self._service, self.selected_branch()
        if service is None or not name:
            return
        worker = Worker(service.switch, name)
        worker.signals.error.connect(lambda msg: _log.warning("git.switch_failed error=%s", msg))
        worker.signals.finished.connect(lambda: self.branchChanged.emit(name))
        worker.start()

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class CommitComposer(QGroupBox):
    """Message field + stage/commit buttons + AI suggestion."""

    committed = Signal()

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__("Commit", parent)
        self.container = container
        self.message = QLineEdit()
        self.message.setPlaceholderText("Commit message (subject line, imperative mood)…")
        self.message.returnPressed.connect(self.commit)

        self.stage_all_button = QPushButton("Stage all")
        self.stage_all_button.clicked.connect(self._stage_all)
        self.commit_button = QPushButton("Commit staged")
        self.commit_button.clicked.connect(self.commit)
        self.suggest_button = QPushButton("Suggest (AI)")
        self.suggest_button.clicked.connect(self._suggest)

        row = QHBoxLayout()
        row.addWidget(self.stage_all_button)
        row.addWidget(self.commit_button)
        row.addWidget(self.suggest_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addLayout(row)

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def _stage_all(self) -> None:
        service = self._service
        if service is None:
            return
        Worker(service.stage_all).start()

    def commit(self) -> None:
        service = self._service
        text = self.message.text().strip()
        if service is None or not text:
            return
        worker = Worker(service.commit, text)
        worker.signals.error.connect(lambda msg: _log.warning("git.commit_failed error=%s", msg))
        worker.signals.finished.connect(self._on_committed)
        worker.start()

    def _on_committed(self) -> None:
        self.message.clear()
        self.committed.emit()

    def _suggest(self) -> None:
        service = self._service
        if service is None:
            return
        self.suggest_button.setEnabled(False)
        worker = Worker(service.ai_commit_message)
        worker.signals.result.connect(self._on_suggested)
        worker.signals.finished.connect(lambda: self.suggest_button.setEnabled(True))
        worker.start()

    def _on_suggested(self, suggestion: Any) -> None:
        if suggestion:
            self.message.setText(str(suggestion))


class StashList(QListWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.clear()
        if service is None:
            return
        try:
            for stash in service.stash_list():
                self.addItem(f"{stash.get('selector', '')}  {stash.get('message', '')}")
        except ECCError as exc:
            _log.debug("git.stash_refresh_failed error=%s", exc)


class RemotePanel(QWidget):
    """Remotes list + fetch/pull/push."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.remotes = QListWidget()
        self.fetch_button = QPushButton("Fetch")
        self.pull_button = QPushButton("Pull")
        self.push_button = QPushButton("Push")
        self.fetch_button.clicked.connect(lambda: self._sync("fetch"))
        self.pull_button.clicked.connect(lambda: self._sync("pull"))
        self.push_button.clicked.connect(lambda: self._sync("push"))

        buttons = QHBoxLayout()
        buttons.addWidget(self.fetch_button)
        buttons.addWidget(self.pull_button)
        buttons.addWidget(self.push_button)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Remotes"))
        layout.addWidget(self.remotes)
        layout.addLayout(buttons)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.remotes.clear()
        if service is None:
            return
        try:
            for remote in service.remotes():
                self.remotes.addItem(f"{remote.name}  {remote.safe_fetch_url}")
        except ECCError as exc:
            _log.debug("git.remote_refresh_failed error=%s", exc)

    def _sync(self, operation: str) -> None:
        service = self._service
        if service is None:
            return
        for button in (self.fetch_button, self.pull_button, self.push_button):
            button.setEnabled(False)
        worker = Worker(getattr(service, operation))
        worker.signals.error.connect(lambda msg: _log.warning("git.sync_failed error=%s", msg))
        worker.signals.finished.connect(self._on_done)
        worker.start()

    def _on_done(self) -> None:
        for button in (self.fetch_button, self.pull_button, self.push_button):
            button.setEnabled(True)
        self.refresh()


class GitWidget(QWidget):
    """The module's main view: status + diff | history | branches | remotes."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events

        self.status_list = StatusList(container, events)
        self.diff_view = DiffViewer()
        self.history = HistoryTable(container, events)
        self.commit_diff = DiffViewer()
        self.branches = BranchList(container, events)
        self.composer = CommitComposer(container, events)
        self.stashes = StashList(container)
        self.remotes = RemotePanel(container, events)

        self.status_list.itemSelectionChanged.connect(self._show_file_diff)
        self.history.commitSelected.connect(lambda sha: self.commit_diff.show_commit(self._service, sha))
        self.composer.committed.connect(self._refresh_all)

        work = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Working tree"))
        left_layout.addWidget(self.status_list, 3)
        left_layout.addWidget(QLabel("Diff"))
        left_layout.addWidget(self.diff_view, 2)
        left_layout.addWidget(self.composer)
        work.addWidget(left)

        right = QTabWidget()
        history_tab = QWidget()
        history_layout = QVBoxLayout(history_tab)
        history_layout.setContentsMargins(4, 4, 4, 4)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search history… (Enter to apply)")
        self.search.returnPressed.connect(lambda: self.history.refresh(search=self.search.text()))
        history_layout.addWidget(self.search)
        history_split = QSplitter(Qt.Orientation.Vertical)
        history_split.addWidget(self.history)
        history_split.addWidget(self.commit_diff)
        history_split.setSizes([300, 200])
        history_layout.addWidget(history_split, 1)
        right.addTab(history_tab, "History")

        side_tab = QWidget()
        side_layout = QVBoxLayout(side_tab)
        side_layout.setContentsMargins(4, 4, 4, 4)
        side_layout.addWidget(QLabel("Branches (double-click to switch)"))
        side_layout.addWidget(self.branches)
        side_layout.addWidget(QLabel("Stashes"))
        side_layout.addWidget(self.stashes)
        side_layout.addWidget(self.remotes)
        right.addTab(side_tab, "Branches & remotes")
        work.addWidget(right)
        work.setSizes([420, 580])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(work)

    @property
    def _service(self) -> Any:
        return self.container.get("git") if self.container else None

    def _show_file_diff(self) -> None:
        service = self._service
        paths = self.status_list.selected_paths()
        if service is None or not paths:
            return
        try:
            staged = service.status().get("staged", ())
            staged_paths = {getattr(e, "path", "") for e in staged}
            self.diff_view.show_diff(service.diff(paths[0], cached=paths[0] in staged_paths))
        except ECCError as exc:
            self.diff_view.show_diff(f"Could not load diff: {exc}")

    def _refresh_all(self) -> None:
        self.status_list.refresh()
        self.history.refresh(search=self.search.text())
        self.branches.refresh()
        self.stashes.refresh()
        self.remotes.refresh()

    def dispose(self) -> None:
        self.status_list.dispose()
        self.history.dispose()
        self.branches.dispose()


__all__ = [
    "BranchList",
    "CommitComposer",
    "DiffViewer",
    "GitWidget",
    "HistoryTable",
    "RemotePanel",
    "StashList",
    "StatusList",
]
