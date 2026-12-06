"""DSA widgets: browser, statement, code pane, verdict and stats.

Everything reads through :class:`DSAService`.  Submissions run on a
:class:`~ecc.core.qt.Worker` because judging spawns subprocesses and can take
several seconds.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font, drop_subscriptions

_log = get_logger(__name__)

DIFFICULTY_STARS = {1: "★☆☆☆☆", 2: "★★☆☆☆", 3: "★★★☆☆", 4: "★★★★☆", 5: "★★★★★"}
STATUS_BADGE = {"solved": "✓", "attempted": "…", "unsolved": "○"}


class ProblemBrowser(QListWidget):
    """Filterable problem list."""

    problemSelected = Signal(str)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._topic = ""
        self._difficulty: int | None = None
        self._status = ""
        self._search = ""
        self.itemClicked.connect(self._emit)
        self._subs = [
            events.subscribe(Topic.DSA_SUBMISSION, lambda _e: self.refresh()),
            events.subscribe(Topic.DSA_SOLVED, lambda _e: self.refresh()),
        ]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("dsa") if self.container else None

    def set_filters(self, *, topic: str = "", difficulty: int | None = None,
                    status: str = "", search: str = "") -> None:
        self._topic, self._difficulty, self._status, self._search = topic, difficulty, status, search
        self.refresh()

    def refresh(self) -> None:
        service = self._service
        self.clear()
        if service is None:
            return
        try:
            problems = service.listing(
                topic=self._topic, difficulty=self._difficulty,
                status=self._status, search=self._search,
            )
        except ECCError as exc:
            _log.debug("dsa.browser_refresh_failed error=%s", exc)
            return
        for problem in problems:
            badge = STATUS_BADGE.get(problem["status"], "○")
            stars = DIFFICULTY_STARS.get(problem["difficulty"], "")
            item = QListWidgetItem(f"{badge} {problem['title']}  {stars}")
            item.setData(Qt.ItemDataRole.UserRole, problem["slug"])
            self.addItem(item)

    def selected_slug(self) -> str:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""

    def _emit(self, item: QListWidgetItem) -> None:
        slug = item.data(Qt.ItemDataRole.UserRole)
        if slug:
            self.problemSelected.emit(slug)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class ProblemEditor(QTextBrowser):
    """Statement, constraints, examples and progressive hints."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setOpenExternalLinks(False)
        self._problem: dict[str, Any] | None = None
        self._hints_shown = 0

    def show_problem(self, problem: dict[str, Any] | None) -> None:
        self._problem = problem
        self._hints_shown = 0
        if not problem:
            self.setHtml("<i>Select a problem to see its statement.</i>")
            return
        examples = "".join(
            f"<p><b>Example {i}:</b><br>Input: <code>{e.get('input', '')}</code><br>"
            f"Output: <code>{e.get('output', '')}</code>"
            + (f"<br>{e.get('explanation', '')}" if e.get("explanation") else "")
            + "</p>"
            for i, e in enumerate(problem.get("examples", ()), 1)
        )
        tags = " ".join(f"<code>{t}</code>" for t in problem.get("tags", ()))
        self.setHtml(
            f"<h3>{problem['title']}</h3>"
            f"<p>{DIFFICULTY_STARS.get(problem['difficulty'], '')} "
            f"{problem.get('topic_name', problem.get('topic', ''))}</p>"
            f"<p>{problem.get('statement', '')}</p>"
            f"<p><b>Constraints:</b><br>{problem.get('constraints', '')}</p>"
            f"{examples}"
            f"<p>{tags}</p>"
            f"<p><i>{len(problem.get('hints', ()))} hint(s) available - use Reveal hint.</i></p>"
        )

    def reveal_hint(self) -> str:
        if not self._problem:
            return ""
        hints = list(self._problem.get("hints", ()))
        if self._hints_shown >= len(hints):
            return ""
        hint = hints[self._hints_shown]
        self._hints_shown += 1
        self.append(f"<p><b>Hint {self._hints_shown}:</b> {hint}</p>")
        return hint

    @property
    def current(self) -> dict[str, Any] | None:
        return self._problem


class CodePane(QWidget):
    """Editor + language selector + Run/Submit."""

    submitted = Signal(str, str, str)  # slug, code, language

    LANGUAGES = ("python", "c", "cpp", "javascript")

    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._slug = ""
        self.editor = QPlainTextEdit()
        self.editor.setFont(code_font(12))
        self.editor.setPlaceholderText("Write your solution here…")
        try:
            from ecc.modules.ide.highlighter import CodeHighlighter

            self._highlighter = CodeHighlighter(self.editor.document(), "python")
        except Exception:  # noqa: BLE001 - highlighting is optional
            self._highlighter = None

        self.language = QComboBox()
        self.language.addItems(list(self.LANGUAGES))
        self.language.currentTextChanged.connect(self._on_language)
        self.run_button = QPushButton("Run samples")
        self.run_button.clicked.connect(lambda: self._emit(submit=False))
        self.submit_button = QPushButton("Submit")
        self.submit_button.clicked.connect(lambda: self._emit(submit=True))
        self.reference_button = QPushButton("Reference")
        self.reference_button.clicked.connect(self._show_reference)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.addWidget(QLabel("Language:"))
        bar.addWidget(self.language)
        bar.addStretch(1)
        bar.addWidget(self.reference_button)
        bar.addWidget(self.run_button)
        bar.addWidget(self.submit_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.editor, 1)

    @property
    def _service(self) -> Any:
        return self.container.get("dsa") if self.container else None

    def load_problem(self, slug: str) -> None:
        self._slug = slug
        service = self._service
        if service is None:
            return
        try:
            saved = service.load_solution(slug, self.language.currentText())
        except ECCError as exc:
            _log.debug("dsa.load_solution_failed error=%s", exc)
            saved = ""
        self.editor.setPlainText(saved)

    def _on_language(self, language: str) -> None:
        set_language = getattr(self._highlighter, "set_language", None)
        if callable(set_language):
            try:
                set_language(language)
            except Exception as exc:  # noqa: BLE001 - highlighting is optional
                _log.debug("dsa.highlight_failed error=%s", exc)
        if self._slug:
            self.load_problem(self._slug)

    def _emit(self, *, submit: bool) -> None:
        if self._slug:
            self.submitted.emit(self._slug, self.editor.toPlainText(), self.language.currentText())
            if not submit:
                self.submitted.emit(f"dry:{self._slug}", self.editor.toPlainText(), self.language.currentText())

    def _show_reference(self) -> None:
        service = self._service
        if service is None or not self._slug:
            return
        try:
            reference = service.reference(self._slug)
        except ECCError as exc:
            _log.debug("dsa.reference_failed error=%s", exc)
            reference = ""
        if reference:
            self.editor.setPlainText(reference)

    def set_running(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.submit_button.setEnabled(not running)


class VerdictPanel(QWidget):
    """Per-case table + summary bar + stderr."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.summary = QLabel("No submission yet.")
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Case", "Expected", "Actual", "Time", "Result"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.stderr = QPlainTextEdit()
        self.stderr.setReadOnly(True)
        self.stderr.setFont(code_font(10))
        self.stderr.setMaximumBlockCount(2000)
        self.stderr.setPlaceholderText("Errors appear here.")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.summary)
        layout.addWidget(self.table, 2)
        layout.addWidget(self.stderr, 1)

    def show_result(self, result: Any) -> None:
        passed = sum(1 for c in result.cases if c.passed)
        self.summary.setText(f"{result.verdict}: {passed}/{result.total} passed in {result.runtime_ms:.0f} ms")
        self.table.setRowCount(len(result.cases))
        for row, case in enumerate(result.cases):
            self.table.setItem(row, 0, QTableWidgetItem(case.name))
            self.table.setItem(row, 1, QTableWidgetItem(str(case.expected)[:200]))
            self.table.setItem(row, 2, QTableWidgetItem(str(case.actual)[:200]))
            self.table.setItem(row, 3, QTableWidgetItem(f"{case.runtime_ms:.0f} ms"))
            mark = QTableWidgetItem("✓" if case.passed else "✗")
            mark.setForeground(QColor("#7ec97e" if case.passed else "#f2777a"))
            self.table.setItem(row, 4, mark)
        self.table.resizeColumnsToContents()
        self.stderr.setPlainText(result.stderr or result.error or "")

    def show_error(self, message: str) -> None:
        self.summary.setText(f"Error: {message}")


class StatsPanel(QWidget):
    """Solve counts, difficulty bars and streak."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.mastery = QListWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(QLabel("Topic mastery"))
        layout.addWidget(self.mastery, 1)
        self._subs = [
            events.subscribe(Topic.DSA_SUBMISSION, lambda _e: self.refresh()),
            events.subscribe(Topic.STREAK_UPDATED, lambda _e: self.refresh()),
        ]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("dsa") if self.container else None

    def refresh(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            stats = service.stats()
            streak = service.streak()
            mastery = service.topic_mastery()
        except ECCError as exc:
            _log.debug("dsa.stats_refresh_failed error=%s", exc)
            return
        rate = stats.get("solve_rate", 0.0) * 100
        self.summary.setText(
            f"Solved {stats.get('solved', 0)}/{stats.get('total', 0)} ({rate:.0f}%)\n"
            f"Streak: {streak.get('current', 0)} days (best {streak.get('longest', 0)})"
        )
        self.mastery.clear()
        for slug, (solved, total) in sorted(mastery.items()):
            bar = "█" * (solved * 10 // max(total, 1)) + "░" * (10 - solved * 10 // max(total, 1))
            self.mastery.addItem(f"{slug}: {bar} {solved}/{total}")

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class DSAWidget(QWidget):
    """The module's main view: browser | statement+code+verdict, with stats."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events

        self.browser = ProblemBrowser(container, events)
        self.statement = ProblemEditor()
        self.code = CodePane(container)
        self.verdict = VerdictPanel()
        self.stats = StatsPanel(container, events)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search problems…")
        self.search.textChanged.connect(lambda text: self.browser.set_filters(search=text))
        self.topic_filter = QComboBox()
        self.topic_filter.addItem("All topics", "")
        self.topic_filter.currentIndexChanged.connect(self._apply_filters)
        self.hint_button = QPushButton("Reveal hint")
        self.hint_button.clicked.connect(lambda: self.statement.reveal_hint())
        self.random_button = QPushButton("Random unsolved")
        self.random_button.clicked.connect(self._open_random)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        filter_row = QHBoxLayout()
        filter_row.addWidget(self.topic_filter)
        filter_row.addWidget(self.random_button)
        left_layout.addWidget(self.search)
        left_layout.addLayout(filter_row)
        left_layout.addWidget(self.browser, 1)

        middle = QTabWidget()
        middle.addTab(self.statement, "Statement")
        middle.addTab(self.stats, "Progress")
        statement_bar = QHBoxLayout()
        statement_bar.addWidget(self.hint_button)
        statement_bar.addStretch(1)

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.code)
        right.addWidget(self.verdict)
        right.setSizes([380, 220])

        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        mid_wrap = QWidget()
        mid_layout = QVBoxLayout(mid_wrap)
        mid_layout.setContentsMargins(0, 0, 0, 0)
        mid_layout.addLayout(statement_bar)
        mid_layout.addWidget(middle, 1)
        main.addWidget(mid_wrap)
        main.addWidget(right)
        main.setSizes([240, 360, 420])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(main)

        self.browser.problemSelected.connect(self._open_problem)
        self.code.submitted.connect(self._on_submitted)
        self._load_topics()

    @property
    def _service(self) -> Any:
        return self.container.get("dsa") if self.container else None

    def _load_topics(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            for topic in service.topics():
                self.topic_filter.addItem(topic["name"], topic["slug"])
        except ECCError as exc:
            _log.debug("dsa.topics_failed error=%s", exc)

    def _apply_filters(self) -> None:
        self.browser.set_filters(topic=self.topic_filter.currentData() or "")

    def _open_problem(self, slug: str) -> None:
        service = self._service
        if service is None:
            return
        try:
            problem = service.require_problem(slug)
        except ECCError as exc:
            _log.debug("dsa.open_failed error=%s", exc)
            return
        self.statement.show_problem(problem)
        self.code.load_problem(slug)

    def _open_random(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            problem = service.random_problem()
        except ECCError as exc:
            _log.debug("dsa.random_failed error=%s", exc)
            problem = None
        if problem:
            self._open_problem(problem["slug"])

    def _on_submitted(self, slug: str, code: str, language: str) -> None:
        # "dry:<slug>" prefix = run samples only, without persisting.
        dry = slug.startswith("dry:")
        service = self._service
        if service is None:
            return
        self.code.set_running(True)
        target = slug[4:] if dry else slug
        fn = service.dry_run if dry else service.submit
        worker = Worker(fn, target, code, language)
        worker.signals.result.connect(self.verdict.show_result)
        worker.signals.error.connect(self.verdict.show_error)
        worker.signals.finished.connect(lambda: self.code.set_running(False))
        worker.start()

    def dispose(self) -> None:
        self.browser.dispose()
        self.stats.dispose()


__all__ = [
    "CodePane",
    "DSAWidget",
    "ProblemBrowser",
    "ProblemEditor",
    "StatsPanel",
    "VerdictPanel",
]
