"""Workspace-wide search and replace panel."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ecc.core.qt import Worker, elide, icon
from ecc.modules.ide.service import IDEService, SearchHit

from ._common import _error


class SearchPanel(QWidget):
    """Multi-file find & replace.

    The query widgets are deliberately dumb: every decision (which files, which
    matches, how many) belongs to :meth:`IDEService.search_in_files` and
    :meth:`IDEService.replace_all`, which are bounded and headless.

    Searching and replacing run through :class:`ecc.core.qt.Worker` so a search
    across a large tree never freezes the shell; the busy bar and the elapsed
    label are the only feedback the user needs.
    """

    openRequested = Signal(str, int)  # (path, line)
    replacedAll = Signal(object)  # ReplaceSummary
    #: (path, new_text) after a single-file replace touched a live buffer.
    bufferChanged = Signal(str, str)
    statusMessage = Signal(str)

    ROLE_HIT = Qt.ItemDataRole.UserRole

    #: Hard ceiling handed to the service; the panel shows "N of M".
    MAX_RESULTS = 1000

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._roots: list[str] = []
        self._worker: Worker | None = None
        self._busy = False
        self._hits: list[SearchHit] = []
        self.current_file = ""

        # -- query row
        self.query = QLineEdit()
        self.query.setPlaceholderText("Find…")
        self.query.setClearButtonEnabled(True)
        self.query.returnPressed.connect(lambda: self.find())

        self.case_box = QCheckBox("Match case")
        self.word_box = QCheckBox("Whole word")
        self.regex_box = QCheckBox("Regex")
        self.regex_box.setToolTip("Treat the query as a regular expression")

        self.glob = QLineEdit()
        self.glob.setPlaceholderText("Include, e.g. *.py")
        self.glob.setClearButtonEnabled(True)
        self.glob.setToolTip("Restrict the search to matching file names")

        self.mode_button = QToolButton()
        self.mode_button.setText("Replace")
        self.mode_button.setCheckable(True)
        self.mode_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.mode_button.setIcon(icon("edit-find-replace"))
        self.mode_button.toggled.connect(self.set_replace_mode)

        self.find_button = QPushButton(icon("edit-find"), " Find All")
        self.find_button.clicked.connect(lambda: self.find())

        self.replace_field = QLineEdit()
        self.replace_field.setPlaceholderText("Replace with…")
        self.replace_field.returnPressed.connect(lambda: self.replace_all())
        self.replace_field.setVisible(False)

        self.replace_button = QPushButton(icon("edit-undo"), " Replace All")
        self.replace_button.clicked.connect(lambda: self.replace_all())
        self.replace_button.setVisible(False)

        self.file_button = QPushButton(icon("document-save"), " Replace in File")
        self.file_button.clicked.connect(lambda: self.replace_in_file())
        self.file_button.setVisible(False)
        self.file_button.setToolTip("Replace only inside the active editor")

        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setTextVisible(False)
        self.busy.setFixedWidth(120)
        self.busy.setVisible(False)

        self.summary = QLabel("No search yet")
        self.summary.setObjectName("searchSummary")

        self.results = QTreeWidget()
        self.results.setColumnCount(2)
        self.results.setHeaderLabels(["File", "Match"])
        self.results.setUniformRowHeights(True)
        self.results.setRootIsDecorated(True)
        self.results.setAlternatingRowColors(False)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results.itemActivated.connect(self._on_result_activated)
        self.results.itemClicked.connect(self._on_result_activated)

        query_row = QHBoxLayout()
        query_row.setContentsMargins(0, 0, 0, 0)
        query_row.setSpacing(4)
        query_row.addWidget(self.query, 1)
        query_row.addWidget(self.case_box)
        query_row.addWidget(self.word_box)
        query_row.addWidget(self.regex_box)
        query_row.addWidget(self.glob)
        query_row.addWidget(self.mode_button)
        query_row.addWidget(self.find_button)

        replace_row = QHBoxLayout()
        replace_row.setContentsMargins(0, 0, 0, 0)
        replace_row.setSpacing(4)
        replace_row.addWidget(self.replace_field, 1)
        replace_row.addWidget(self.replace_button)
        replace_row.addWidget(self.file_button)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(6)
        footer.addWidget(self.summary, 1)
        footer.addWidget(self.busy)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addLayout(query_row)
        layout.addLayout(replace_row)
        layout.addWidget(self.results, 1)
        layout.addLayout(footer)

    # ------------------------------------------------------------------ service
    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    def set_roots(self, roots: str | Path | list[str] | None) -> None:
        """Point the search at *roots* (defaults to the project root)."""
        if roots is None:
            root = self._service.project_root if self._service else None
            self._roots = [str(root)] if root else []
        elif isinstance(roots, (str, Path)):
            self._roots = [str(roots)]
        else:
            self._roots = [str(item) for item in roots]

    @property
    def roots(self) -> list[str]:
        return list(self._roots)

    @property
    def hits(self) -> list[SearchHit]:
        """The most recent result set."""
        return list(self._hits)

    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_replace_mode(self, enabled: bool) -> None:
        """Show/hide the replace widgets; ``Find`` also works in replace mode."""
        self.replace_field.setVisible(bool(enabled))
        self.replace_button.setVisible(bool(enabled))
        self.file_button.setVisible(bool(enabled))
        self.mode_button.setChecked(bool(enabled))
        if enabled:
            self.replace_field.setFocus()
        else:
            self.query.setFocus()

    def focus_query(self, prefill: str = "") -> None:
        """Raise the panel and put the caret in the query field."""
        if prefill:
            self.query.setText(prefill)
        self.show()
        self.query.setFocus()
        self.query.selectAll()

    # ------------------------------------------------------------------ searching
    def _options(self) -> dict[str, Any]:
        include = self.glob.text().strip()
        return {
            "regex": self.regex_box.isChecked(),
            "case_sensitive": self.case_box.isChecked(),
            "whole_word": self.word_box.isChecked(),
            "include_glob": include or None,
            "max_results": self.MAX_RESULTS,
        }

    def _search_roots(self) -> list[str]:
        """Directories to search, or ``[]`` when there is nowhere safe to look.

        Deliberately **never** falls back to ``Path.cwd()``: a project-wide
        *replace* writes to disk, and "the process happened to be started in
        the user's home directory" is not consent to rewrite it.  With no roots
        the panel refuses instead.
        """
        if self._roots:
            return [root for root in self._roots if root]
        if self._service is not None and self._service.project_root:
            return [str(self._service.project_root)]
        return []

    def _search_task(
        self, roots: list[str], query: str, options: dict[str, Any]
    ) -> tuple[list[SearchHit], float]:
        """Runs on a worker thread: time the service call, return the hits."""
        started = time.perf_counter()
        assert self._service is not None  # guarded by find()
        hits = self._service.search_in_files(roots, query, **options)
        return hits, time.perf_counter() - started

    def find(self) -> None:
        """Run the search off the GUI thread and render the result tree."""
        if self._service is None:
            self.statusMessage.emit("No IDE service available")
            return
        query = self.query.text()
        if not query.strip():
            self.summary.setText("Type something to search for")
            self.statusMessage.emit("Type something to search for")
            return
        if self._busy:
            self.summary.setText("A search is already running…")
            return
        roots = self._search_roots()
        if not roots:
            self.summary.setText("Open a project (or a file) to search in")
            self.statusMessage.emit("No project open - nothing to search")
            return
        self._set_busy(True, "Searching…")
        worker = Worker(self._search_task, roots, query, self._options())
        worker.signals.result.connect(self._on_search_result)
        worker.signals.error.connect(self._on_search_error)
        worker.signals.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        worker.start()

    @Slot(object)
    def _on_search_result(self, payload: object) -> None:
        hits, elapsed = payload if isinstance(payload, tuple) else ([], 0.0)
        self._hits = list(hits)
        self._render_hits(self._hits)
        files = len({hit.path for hit in self._hits})
        suffix = " (limit reached)" if len(self._hits) >= self.MAX_RESULTS else ""
        self.summary.setText(
            f"{len(self._hits)} match(es) in {files} file(s)  -  {elapsed:.2f}s{suffix}"
        )
        self.statusMessage.emit(self.summary.text())

    @Slot(str)
    def _on_search_error(self, message: str) -> None:
        _error(message)
        self.summary.setText(message)
        self.statusMessage.emit(message)

    def _render_hits(self, hits: list[SearchHit]) -> None:
        self.results.clear()
        if not hits:
            return
        grouped: dict[str, list[SearchHit]] = {}
        for hit in hits:
            grouped.setdefault(hit.path, []).append(hit)
        self.results.setColumnWidth(0, 240)
        for path in sorted(grouped):
            rows = grouped[path]
            parent = QTreeWidgetItem([f"{Path(path).name} ({len(rows)})"])
            parent.setIcon(0, icon("text-plain", "#8b93a5"))
            parent.setToolTip(0, path)
            self.results.addTopLevelItem(parent)
            for hit in rows:
                child = QTreeWidgetItem([str(hit.line), hit.preview or hit.text])
                child.setData(0, self.ROLE_HIT, hit)
                child.setIcon(1, icon("edit-find", "#e5c07b"))
                child.setToolTip(1, elide(f"{path}:{hit.line}:{hit.column}", 400))
                parent.addChild(child)
            parent.setExpanded(True)

    # ------------------------------------------------------------------ replacing
    def replace_all(self) -> None:
        """Replace across every root through :meth:`IDEService.replace_all`."""
        if self._service is None:
            return
        find_text = self.query.text()
        if not find_text.strip():
            self.statusMessage.emit("Type something to replace first")
            return
        roots = self._search_roots()
        if not roots:
            self.summary.setText("Open a project (or a file) to replace in")
            self.statusMessage.emit("No project open - refusing to replace")
            return
        replace_text = self.replace_field.text()
        confirm = QMessageBox.question(
            self,
            "Replace all",
            f"Replace “{find_text}” with “{replace_text}” in "
            f"{len(roots)} location(s)?\n\nFiles are written to disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        self._set_busy(True, "Replacing…")
        worker = Worker(
            self._replace_task,
            roots,
            find_text,
            replace_text,
            self._options(),
        )
        worker.signals.result.connect(self._on_replace_result)
        worker.signals.error.connect(self._on_search_error)
        worker.signals.finished.connect(lambda: self._set_busy(False))
        self._worker = worker
        worker.start()

    def _replace_task(
        self,
        roots: list[str],
        find_text: str,
        replace_text: str,
        options: dict[str, Any],
    ) -> Any:
        """Runs on a worker thread; returns a ``ReplaceSummary``."""
        assert self._service is not None
        return self._service.replace_all(
            roots,
            find_text,
            replace_text,
            regex=options.get("regex", False),
            case_sensitive=options.get("case_sensitive", False),
            whole_word=options.get("whole_word", False),
            include_glob=options.get("include_glob"),
            max_files=self.MAX_RESULTS,
            save=True,
        )

    @Slot(object)
    def _on_replace_result(self, summary: Any) -> None:
        """Render a :class:`ReplaceSummary` - counts plus the changed files."""
        replacements = int(getattr(summary, "replacements", 0) or 0)
        files = list(getattr(summary, "files", []) or [])
        scanned = int(getattr(summary, "scanned", 0) or 0)
        skipped = int(getattr(summary, "skipped", 0) or 0)
        truncated = bool(getattr(summary, "truncated", False))
        text = f"Replaced {replacements} occurrence(s) in {len(files)} file(s) of {scanned}"
        if skipped:
            text += f" (skipped {skipped} too large/unreadable)"
        if truncated:
            text += " - stopped early"
        self.summary.setText(text)
        self.statusMessage.emit(text)

        self.results.clear()
        for item in files:
            path = str(getattr(item, "path", ""))
            count = int(getattr(item, "replacements", 0) or 0)
            error = str(getattr(item, "error", "") or "")
            node = QTreeWidgetItem([f"{Path(path).name} ({count})", error or "replaced"])
            node.setIcon(0, icon("emblem-ok-symbolic" if not error else "dialog-error", "#7ec97e"))
            node.setToolTip(0, path)
            self.results.addTopLevelItem(node)
        self.replacedAll.emit(summary)

    def replace_in_file(self, path: str = "") -> bool:
        """Replace inside one file via :meth:`IDEService.replace_in_file`.

        *path* defaults to :attr:`current_file`, which the owning widget keeps
        pointed at the active tab.  The buffer is **not** saved - the editor
        keeps the result as an unsaved change so the user can inspect it.
        """
        target = path or self.current_file
        if self._service is None or not target:
            self.statusMessage.emit("No file selected to replace in")
            return False
        find_text = self.query.text()
        if not find_text.strip():
            self.statusMessage.emit("Type something to replace first")
            return False
        result = self._service.replace_in_file(
            target,
            find_text,
            self.replace_field.text(),
            regex=self.regex_box.isChecked(),
            case_sensitive=self.case_box.isChecked(),
            whole_word=self.word_box.isChecked(),
            save=False,
        )
        count = int(getattr(result, "replacements", 0) or 0)
        error = str(getattr(result, "error", "") or "")
        text = f"Replaced {count} occurrence(s) in {Path(target).name}"
        if error:
            text = error
        self.summary.setText(text)
        self.statusMessage.emit(text)
        if count and not error:
            self.bufferChanged.emit(target, str(getattr(result, "text", "") or ""))
        return not error and count > 0

    # ------------------------------------------------------------------- helpers
    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._busy = bool(busy)
        self.busy.setVisible(self._busy)
        self.find_button.setEnabled(not self._busy)
        self.replace_button.setEnabled(not self._busy)
        self.file_button.setEnabled(not self._busy)
        if self._busy:
            self.summary.setText(message)
        else:
            # Hold the Worker object until the next run: a QRunnable is
            # auto-deleted by the pool, and its signals must outlive ``run()``.
            self._worker = None

    def _on_result_activated(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        if item is None:
            return
        hit = item.data(0, self.ROLE_HIT)
        if hit is None:
            return
        self.openRequested.emit(hit.path, int(hit.line or 1))

    def dispose(self) -> None:
        """Drop the worker reference; a running search just stops updating."""
        self._worker = None
        self._busy = False
        self._hits = []
