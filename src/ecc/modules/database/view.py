"""Database widgets: table browser, SQL runner, health and backups."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font

_log = get_logger(__name__)


class TableBrowser(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.tables = QListWidget()
        self.tables.currentItemChanged.connect(lambda *_: self._show_rows())
        self.columns = QLabel()
        self.columns.setWordWrap(True)
        self.rows = QTableWidget()
        self.rows.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.page_label = QLabel()
        self.prev_button = QPushButton("◀ Prev")
        self.next_button = QPushButton("Next ▶")
        self.prev_button.clicked.connect(lambda: self._page(-1))
        self.next_button.clicked.connect(lambda: self._page(1))
        self._offset = 0
        self._limit = 100

        pager = QHBoxLayout()
        pager.addWidget(self.prev_button)
        pager.addWidget(self.page_label)
        pager.addWidget(self.next_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Tables"))
        layout.addWidget(self.tables, 1)
        layout.addWidget(self.columns)
        layout.addWidget(QLabel("Rows"))
        layout.addWidget(self.rows, 2)
        layout.addLayout(pager)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("database") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.tables.clear()
        if service is None:
            return
        try:
            tables = service.tables()
        except ECCError as exc:
            _log.debug("database.tables_failed error=%s", exc)
            return
        for table in tables:
            item = QListWidgetItem(f"{table['name']}  ({table['rows']} rows)")
            item.setData(Qt.ItemDataRole.UserRole, table["name"])
            self.tables.addItem(item)

    def _current_table(self) -> str:
        item = self.tables.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def _show_rows(self) -> None:
        service, table = self._service, self._current_table()
        if service is None or not table:
            return
        try:
            columns = service.columns(table)
            page = service.rows(table, limit=self._limit, offset=self._offset)
        except ECCError as exc:
            _log.debug("database.rows_failed error=%s", exc)
            return
        self.columns.setText("Columns: " + ", ".join(c["name"] for c in columns))
        rows = page["rows"]
        self.rows.setColumnCount(len(columns))
        self.rows.setHorizontalHeaderLabels([c["name"] for c in columns])
        self.rows.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                self.rows.setItem(r, c, QTableWidgetItem(str(row.get(column["name"], ""))[:300]))
        self.rows.resizeColumnsToContents()
        total = page["total"]
        self.page_label.setText(
            f"{self._offset + 1}-{min(self._offset + len(rows), total)} of {total}"
        )

    def _page(self, direction: int) -> None:
        self._offset = max(self._offset + direction * self._limit, 0)
        self._show_rows()


class QueryRunner(QWidget):
    """Read-only SQL console."""

    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.sql = QTextEdit()
        self.sql.setFont(code_font(12))
        self.sql.setPlaceholderText("SELECT * FROM project LIMIT 10;  (read-only)")
        self.sql.setMaximumHeight(110)
        self.run_button = QPushButton("Run (Ctrl+Enter)")
        self.run_button.clicked.connect(self._run)
        self.results = QTableWidget()
        self.results.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.status = QLabel("Only SELECT/WITH/EXPLAIN/PRAGMA queries are allowed.")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.sql)
        layout.addWidget(self.run_button)
        layout.addWidget(self.results, 1)
        layout.addWidget(self.status)

    @property
    def _service(self) -> Any:
        return self.container.get("database") if self.container else None

    def _run(self) -> None:
        service = self._service
        if service is None:
            return
        worker = Worker(service.query, self.sql.toPlainText())
        worker.signals.result.connect(self._show)
        worker.signals.error.connect(lambda msg: self.status.setText(msg))
        worker.start()

    def _show(self, outcome: dict[str, Any]) -> None:
        columns = outcome.get("columns", [])
        rows = outcome.get("rows", [])
        self.results.setColumnCount(len(columns))
        self.results.setHorizontalHeaderLabels(columns)
        self.results.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, column in enumerate(columns):
                self.results.setItem(r, c, QTableWidgetItem(str(row.get(column, ""))[:300]))
        self.results.resizeColumnsToContents()
        note = " (truncated)" if outcome.get("truncated") else ""
        self.status.setText(f"{len(rows)} row(s) in {outcome.get('duration_ms', 0):.0f} ms{note}")


class HealthPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.report = QLabel("Not checked yet.")
        self.report.setWordWrap(True)
        self.report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.check_button = QPushButton("Run integrity check")
        self.check_button.clicked.connect(self._check)
        self.vacuum_button = QPushButton("Vacuum")
        self.vacuum_button.clicked.connect(self._vacuum)
        row = QHBoxLayout()
        row.addWidget(self.check_button)
        row.addWidget(self.vacuum_button)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.report, 1)
        layout.addStretch(1)

    @property
    def _service(self) -> Any:
        return self.container.get("database") if self.container else None

    def _check(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            result = service.integrity_check()
            stats = service.stats()
        except ECCError as exc:
            self.report.setText(f"Check failed: {exc}")
            return
        lines = [
            f"Database: {stats.get('database', '')}",
            f"Size: {stats.get('size_bytes', 0) / 1024:.0f} KiB, "
            f"{len(stats.get('tables', ()))} tables, "
            f"{stats.get('indexes', 0)} indexes, {stats.get('foreign_keys', 0)} foreign keys",
            f"Schema revision: {service.revision() or '(unversioned)'}",
            "Integrity: OK" if result["ok"] else "Integrity: PROBLEMS FOUND",
            *result["problems"],
            *result["foreign_key_violations"],
        ]
        self.report.setText("\n".join(lines))

    def _vacuum(self) -> None:
        service = self._service
        if service is None:
            return
        Worker(service.vacuum).start()


class BackupPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.backups = QComboBox()
        self.backup_button = QPushButton("Back up now")
        self.backup_button.clicked.connect(self._backup)
        self.restore_button = QPushButton("Restore selected")
        self.restore_button.clicked.connect(self._restore)
        self.prune_button = QPushButton("Prune old auto-backups")
        self.prune_button.clicked.connect(self._prune)
        row = QHBoxLayout()
        row.addWidget(self.backups, 1)
        row.addWidget(self.backup_button)
        row.addWidget(self.restore_button)
        row.addWidget(self.prune_button)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("database") if self.container else None

    def refresh(self) -> None:
        service = self._service
        self.backups.clear()
        if service is None:
            return
        try:
            backups = service.backups()
        except ECCError as exc:
            _log.debug("database.backups_failed error=%s", exc)
            return
        for backup in backups:
            label = f"{backup['path']}  ({backup['size_bytes'] // 1024} KiB)"
            self.backups.addItem(label, backup["path"])

    def _backup(self) -> None:
        service = self._service
        if service is None:
            return
        worker = Worker(service.backup)
        worker.signals.result.connect(
            lambda info: (self.status.setText(f"Backed up to {info['path']}"), self.refresh())
        )
        worker.signals.error.connect(lambda msg: self.status.setText(msg))
        worker.start()

    def _restore(self) -> None:

        service = self._service
        path = self.backups.currentData()
        if service is None or not path:
            return
        answer = QMessageBox.question(
            self, "Restore database",
            f"Replace the live database with\n{path}?\n\nA safety copy is kept automatically.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            result = service.restore(path)
        except ECCError as exc:
            QMessageBox.warning(self, "Restore", str(exc))
            return
        self.status.setText(f"Restored. Safety copy: {result['safety_copy']}")
        self.refresh()

    def _prune(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            removed = service.prune()
        except ECCError as exc:
            self.status.setText(str(exc))
            return
        self.status.setText(f"Removed {len(removed)} old backup(s).")
        self.refresh()


class DatabaseWidget(QWidget):
    """The module's main view."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        tabs = QTabWidget()
        self.browser = TableBrowser(container)
        self.query = QueryRunner(container)
        self.health = HealthPanel(container)
        self.backups = BackupPanel(container)
        tabs.addTab(self.browser, "Tables")
        tabs.addTab(self.query, "Query")
        tabs.addTab(self.health, "Health")
        tabs.addTab(self.backups, "Backups")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(tabs)


__all__ = ["BackupPanel", "DatabaseWidget", "HealthPanel", "QueryRunner", "TableBrowser"]
