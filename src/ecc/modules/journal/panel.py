"""The Journal panel: read the open folder's ``JOURNAL.md`` and add notes.

It sits beside the IDE editor.  Entries are shown newest first and can be
filtered by kind; the note box at the bottom adds a note, stamped with the time
and the git branch and commit.  The file itself stays the source of truth -
"Open file" opens it in the editor for free-form writing.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions, icon

from .service import JournalEntry, JournalError, JournalService

_log = get_logger(__name__)

MUTED = "#8b93a5"
OK_COLOR = "#7ec97e"
ERROR_COLOR = "#f2777a"

#: (kind, label) for the filter; "other" is text the user wrote with own headings.
FILTERS: tuple[tuple[str, str], ...] = (
    ("", "All entries"),
    ("note", "Notes"),
    ("build", "Builds"),
    ("upload", "Uploads"),
    ("ai-edit", "AI edits"),
    ("other", "Your writing"),
)

EMPTY_TEXT = (
    "**No entries yet.**\n\n"
    "ECC adds your firmware builds and uploads and the AI edits you apply here, "
    "and you can write notes below. They are saved in `{name}` at the top of this "
    "folder, so they go into git with your code."
)


class _Relay(QObject):
    """Carries bus events (some from worker threads) onto the GUI thread."""

    changed = Signal()


class JournalPanel(QFrame):
    """Entries of the open folder's journal, newest first, plus a note box."""

    open_requested = Signal(str)
    close_requested = Signal()

    def __init__(
        self,
        service: JournalService,
        events: EventBus,
        *,
        project_root: Callable[[], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("journalPanel")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.service = service
        self.events = events
        self._project_root = project_root or service.root
        self._clock = clock or datetime.now
        self._entries: list[JournalEntry] = []
        self._stale = True

        title = QLabel("<b>Journal</b>")
        title.setObjectName("journalTitle")
        self.filter_combo = QComboBox()
        self.filter_combo.setObjectName("journalFilter")
        for kind, label in FILTERS:
            self.filter_combo.addItem(label, kind)
        self.filter_combo.currentIndexChanged.connect(lambda _i: self.render())
        self.open_button = QToolButton()
        self.open_button.setObjectName("journalOpen")
        self.open_button.setText("Open file")
        self.open_button.setIcon(icon("document-open"))
        self.open_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.open_button.setToolTip("Open JOURNAL.md in the editor to write in it directly")
        self.open_button.clicked.connect(self.open_file)
        self.close_button = QToolButton()
        self.close_button.setObjectName("journalClose")
        self.close_button.setText("✕")
        self.close_button.setToolTip("Hide the journal")
        self.close_button.clicked.connect(self.close_requested.emit)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.filter_combo)
        header.addWidget(self.open_button)
        header.addWidget(self.close_button)

        self.where = QLabel("")
        self.where.setObjectName("journalWhere")
        self.where.setStyleSheet(f"color: {MUTED};")
        self.where.setWordWrap(True)

        self.view = QTextBrowser()
        self.view.setObjectName("journalView")
        self.view.setOpenLinks(False)

        self.note = QPlainTextEdit()
        self.note.setObjectName("journalNote")
        self.note.setPlaceholderText(
            "Write a note: what you changed, tested or found…  (Ctrl+Enter adds it)"
        )
        self.note.setMaximumHeight(96)
        self.note.installEventFilter(self)
        self.note.textChanged.connect(self._update_add)
        self.add_button = QPushButton(icon("list-add"), "Add note")
        self.add_button.setObjectName("journalAdd")
        self.add_button.setEnabled(False)
        self.add_button.clicked.connect(self.add_note)
        self.status = QLabel("")
        self.status.setObjectName("journalStatus")
        self.status.setWordWrap(True)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.add_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addWidget(self.where)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.note)
        layout.addLayout(footer)

        self._relay = _Relay(self)
        self._relay.changed.connect(self._on_changed)
        self._subscriptions = [
            events.subscribe(Topic.JOURNAL_CHANGED, lambda _e: self._relay.changed.emit()),
            events.subscribe(Topic.PROJECT_OPENED, lambda _e: self._relay.changed.emit()),
            events.subscribe(Topic.PROJECT_CLOSED, lambda _e: self._relay.changed.emit()),
        ]
        self.refresh()

    # ----------------------------------------------------------------- state
    def root(self) -> Path | None:
        try:
            root = self._project_root()
        except Exception as exc:  # noqa: BLE001 - no folder is a normal state
            _log.debug("journal.root_failed error=%s", exc)
            return None
        return Path(root) if root else None

    @property
    def entries(self) -> list[JournalEntry]:
        return list(self._entries)

    @property
    def kind_filter(self) -> str:
        return str(self.filter_combo.currentData() or "")

    def set_filter(self, kind: str) -> None:
        index = self.filter_combo.findData(kind)
        if index >= 0:
            self.filter_combo.setCurrentIndex(index)

    def visible_entries(self) -> list[JournalEntry]:
        """Entries that pass the filter, newest first."""
        kind = self.kind_filter
        if kind == "other":
            chosen = [e for e in self._entries if not e.kind]
        elif kind:
            chosen = [e for e in self._entries if e.kind == kind]
        else:
            chosen = list(self._entries)
        return list(reversed(chosen))

    # --------------------------------------------------------------- refresh
    def refresh(self) -> None:
        """Read the file again and redraw."""
        self._stale = False
        root = self.root()
        journal = self.service.journal(root) if root is not None else None
        self._entries = []
        if journal is None:
            self.where.setText("Open a folder to keep its journal.")
        else:
            self.where.setText(f"{journal.path.name} in {root.name or root}")  # type: ignore[union-attr]
            try:
                self._entries = journal.entries()
            except JournalError as exc:
                self.set_status(str(exc), "error")
        self.open_button.setEnabled(journal is not None)
        self.note.setEnabled(journal is not None)
        self._update_add()
        self.render()

    def render(self) -> None:
        """Draw the filtered entries as markdown, grouped by day."""
        root = self.root()
        if root is None:
            self.view.setMarkdown("")
            return
        shown = self.visible_entries()
        if not shown:
            if self._entries:
                self.view.setMarkdown("*Nothing of this kind yet.*")
            else:
                self.view.setMarkdown(EMPTY_TEXT.format(name=self.service.file_name))
            return
        parts: list[str] = []
        day = None
        for entry in shown:
            if entry.day != day:
                day = entry.day
                parts.append(f"### {self._day_label(day)}")
            when = f"{entry.time} · " if entry.time else ""
            parts.append(f"**{when}{entry.title}**")
            if entry.body.strip():
                parts.append(entry.body.strip())
            parts.append("")
        self.view.setMarkdown("\n\n".join(parts))

    def _day_label(self, day: str) -> str:
        if not day:
            return "Undated"
        try:
            when = date.fromisoformat(day)
        except ValueError:
            return day
        today = self._clock().date()
        if when == today:
            return f"Today · {day}"
        if when == today - timedelta(days=1):
            return f"Yesterday · {day}"
        return f"{when:%A} · {day}"

    @Slot()
    def _on_changed(self) -> None:
        if self.isVisible():
            self.refresh()
        else:
            self._stale = True

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._stale:
            self.refresh()

    # ----------------------------------------------------------------- notes
    def add_note(self) -> bool:
        """Add what is in the note box to the journal."""
        text = self.note.toPlainText().strip()
        if not text:
            return False
        try:
            entry = self.service.add_note(text, root=self.root())
        except JournalError as exc:
            self.set_status(str(exc), "error")
            return False
        self.note.clear()
        self.set_status(f"Added at {entry.time}", "ok")
        self.refresh()
        return True

    def focus_note(self) -> None:
        self.note.setFocus()

    def open_file(self) -> bool:
        """Open the journal in the editor, creating it with its heading if needed."""
        root = self.root()
        journal = self.service.journal(root) if root is not None else None
        if journal is None:
            return False
        if not journal.exists:
            try:
                journal.create()
            except JournalError as exc:
                self.set_status(str(exc), "error")
                return False
        self.open_requested.emit(str(journal.path))
        return True

    def _update_add(self) -> None:
        self.add_button.setEnabled(self.note.isEnabled() and bool(self.note.toPlainText().strip()))

    def set_status(self, text: str, level: str = "info") -> None:
        color = {"ok": OK_COLOR, "error": ERROR_COLOR}.get(level, MUTED)
        self.status.setStyleSheet(f"color: {color};")
        self.status.setText(text)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        """Ctrl+Enter in the note box adds the note (and must not run the file)."""
        if watched is self.note and event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            key = getattr(event, "key", lambda: None)()
            modifiers = getattr(event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier)()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (
                modifiers & Qt.KeyboardModifier.ControlModifier
            ):
                event.accept()
                if event.type() == QEvent.Type.KeyPress:
                    self.add_note()
                return True
        return super().eventFilter(watched, event)

    def dispose(self) -> None:
        drop_subscriptions(self._subscriptions)


__all__ = ["FILTERS", "JournalPanel"]
