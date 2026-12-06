"""Notes widgets: list with search, markdown editor and preview."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Debouncer, drop_subscriptions

_log = get_logger(__name__)


def render_markdown(text: str) -> str:
    """Render markdown to HTML; plain <pre> fallback when no renderer exists."""
    try:
        from markdown_it import MarkdownIt

        return MarkdownIt("gfm-like").render(text)
    except Exception:  # noqa: BLE001 - rendering must never break the editor
        import html

        return f"<pre>{html.escape(text)}</pre>"


class NoteList(QListWidget):
    """Notes with live search."""

    noteSelected = Signal(int)

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._search = ""
        self.itemClicked.connect(self._emit)
        self._subs = [events.subscribe(Topic.NOTE_CHANGED, lambda _e: self.refresh())]
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("notes") if self.container else None

    def set_search(self, text: str) -> None:
        self._search = text
        self.refresh()

    def refresh(self) -> None:
        service = self._service
        self.clear()
        if service is None:
            return
        try:
            notes = service.list(search=self._search)
        except ECCError as exc:
            _log.debug("notes.refresh_failed error=%s", exc)
            return
        for note in notes:
            pin = "📌 " if note["pinned"] else ""
            item = QListWidgetItem(f"{pin}{note['title']}\n  {note['word_count']} words")
            item.setData(Qt.ItemDataRole.UserRole, note["id"])
            self.addItem(item)

    def selected_id(self) -> int | None:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _emit(self, item: QListWidgetItem) -> None:
        note_id = item.data(Qt.ItemDataRole.UserRole)
        if note_id:
            self.noteSelected.emit(note_id)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


class NoteEditor(QWidget):
    """Title + markdown source + rendered preview with debounced auto-save."""

    saved = Signal(int)

    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._note_id: int | None = None
        self._loading = False

        self.title = QLineEdit()
        self.title.setPlaceholderText("Note title…")
        self.body = QTextEdit()
        self.body.setPlaceholderText("Write markdown here…")
        self.preview = QTextBrowser()
        self.preview.setOpenExternalLinks(False)

        tabs = QTabWidget()
        tabs.addTab(self.body, "Edit")
        tabs.addTab(self.preview, "Preview")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.title)
        layout.addWidget(tabs, 1)

        self._debouncer = Debouncer(800, self._autosave, self)
        self.title.textChanged.connect(lambda _t: self._debouncer.trigger())
        self.body.textChanged.connect(self._on_text)

    @property
    def _service(self) -> Any:
        return self.container.get("notes") if self.container else None

    def open_note(self, note_id: int) -> None:
        service = self._service
        if service is None:
            return
        try:
            note = service.get(note_id)
        except ECCError as exc:
            _log.debug("notes.open_failed error=%s", exc)
            return
        if note is None:
            return
        self._loading = True
        try:
            self._note_id = note["id"]
            self.title.setText(note["title"])
            self.body.setPlainText(note["body"])
            self.preview.setHtml(render_markdown(note["body"]))
        finally:
            self._loading = False

    def _on_text(self) -> None:
        if not self._loading:
            self.preview.setHtml(render_markdown(self.body.toPlainText()))
            self._debouncer.trigger()

    def _autosave(self) -> None:
        service = self._service
        if service is None or self._note_id is None or self._loading:
            return
        try:
            service.update(
                self._note_id, title=self.title.text() or "Untitled",
                body=self.body.toPlainText(),
            )
        except ECCError as exc:
            _log.debug("notes.autosave_failed error=%s", exc)
            return
        self.saved.emit(self._note_id)

    def save_now(self) -> None:
        self._debouncer.flush()

    @property
    def note_id(self) -> int | None:
        return self._note_id


class NotesWidget(QWidget):
    """The module's main view: search + list | editor."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.list = NoteList(container, events)
        self.editor = NoteEditor(container)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search notes…")
        self.search.textChanged.connect(self.list.set_search)

        self.new_button = QPushButton("New note")
        self.new_button.clicked.connect(self._create)
        self.pin_button = QPushButton("Pin/Unpin")
        self.pin_button.clicked.connect(self._toggle_pin)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete)

        buttons = QHBoxLayout()
        buttons.addWidget(self.new_button)
        buttons.addWidget(self.pin_button)
        buttons.addWidget(self.delete_button)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.search)
        left_layout.addWidget(self.list, 1)
        left_layout.addLayout(buttons)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.editor)
        split.setSizes([260, 540])

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("Notes (auto-saved)"))
        layout.addWidget(split, 1)
        self.list.noteSelected.connect(self.editor.open_note)

    @property
    def _service(self) -> Any:
        return self.container.get("notes") if self.container else None

    def _create(self) -> None:
        service = self._service
        if service is None:
            return
        try:
            note = service.create("Untitled")
        except ECCError as exc:
            QMessageBox.warning(self, "New note", str(exc))
            return
        self.list.refresh()
        self.editor.open_note(note["id"])

    def _toggle_pin(self) -> None:
        service = self._service
        note_id = self.list.selected_id()
        if service is None or not note_id:
            return
        try:
            service.toggle_pin(note_id)
        except ECCError as exc:
            QMessageBox.warning(self, "Pin note", str(exc))

    def _delete(self) -> None:
        service = self._service
        note_id = self.list.selected_id()
        if service is None or not note_id:
            return
        answer = QMessageBox.question(
            self, "Delete note", "Delete this note?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                service.delete(note_id)
            except ECCError as exc:
                QMessageBox.warning(self, "Delete note", str(exc))

    def dispose(self) -> None:
        self.editor.save_now()
        self.list.dispose()


__all__ = ["NoteEditor", "NoteList", "NotesWidget", "render_markdown"]
