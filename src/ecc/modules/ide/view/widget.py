""":class:`EditorWidget` - the IDE module's main widget, assembling every panel."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.command import Command, CommandRegistry
from ecc.core.errors import ECCError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, icon, make_action
from ecc.modules.ai.assistant import EditorSnapshot
from ecc.modules.ai.dock import AssistantDock
from ecc.modules.ai.service import AIService
from ecc.modules.embedded.firmware_panel import FirmwarePanel
from ecc.modules.ide.service import IDEService
from ecc.modules.journal.panel import JournalPanel

from ._common import PARAGRAPH_SEPARATOR, WATCH_INTERVAL_MS, _error
from .editor import CodeEditor
from .panels import EditorTabs, ExplorerPanel, SymbolOutline
from .search import SearchPanel
from .status import EditorStatusBar, _DiffDialog

_log = get_logger(__name__)


class EditorWidget(QWidget):
    """The IDE module view - what ``create_view`` returns.

    Layout::

        toolbar (New File … Run, breadcrumb)
        ┌───────────────┬───────────────────────────────┐
        │ ExplorerPanel │ EditorTabs (tab bar)          │
        │ SymbolOutline │ QStackedWidget of CodeEditor  │
        │ (collapsible) │ SearchPanel (toggleable)      │
        │               │ EditorStatusBar               │
        └───────────────┴───────────────────────────────┘

    Design notes worth keeping in mind before editing:

    * **One :class:`CodeEditor` per open document**, keyed by path, each in its
      own slot of the stacked widget.  Swapping a tab swaps the stack index -
      the editors are never re-created, so folds, undo stacks and the caret
      survive a tab switch.
    * **Buffers live in the service, not the widget.**  Typing is pushed into
      :meth:`IDEService.set_text` on a debounce (a snapshot per keystroke would
      blow the bounded undo stack), and the buffer is always flushed before a
      save, a tab switch or a close.
    * **Tab / Shift+Tab / Ctrl+/ / Ctrl+D** are handled inside
      :meth:`CodeEditor.keyPressEvent` (indent, toggle comment, duplicate
      line).  :meth:`_editor_event_filter` adds only the keys ``CodeEditor``
      does not cover - plain ``Alt+Up/Down`` and ``Alt+Shift+Tab``.
    * **Search never blocks.**  :class:`SearchPanel` runs the service call on a
      :class:`ecc.core.qt.Worker` and only touches widgets from its signals.
    """

    #: How long typing is collected before the buffer reaches the service.
    SYNC_DEBOUNCE_MS = 400

    statusMessage = Signal(str)
    fileOpened = Signal(str)

    def __init__(
        self,
        container: Any,
        events: EventBus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.service: IDEService = (
            container.require("ide") if container is not None else IDEService(None, events)
        )
        self._subscriptions: list[Any] = []
        self._editors: dict[str, CodeEditor] = {}
        self._diagnostics: dict[str, list[Any]] = {}
        self._active = ""
        self._opening = False
        self._disposed = False

        # ------------------------------------------------------------- toolbar
        self.toolbar = QToolBar(self)
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toolbar.addAction(self._action("New File", self.new_file, "document-new"))
        self.toolbar.addAction(self._action("New Folder", self.new_folder, "folder-new"))
        self.toolbar.addSeparator()
        self.toolbar.addAction(self._action("Save", self.save_current, "document-save", "Ctrl+S"))
        self.toolbar.addAction(
            self._action("Save All", self.save_all, "document-save-all", "Ctrl+Shift+S")
        )
        self.toolbar.addAction(self._action("Close", self.close_current, "window-close", "Ctrl+W"))
        self.toolbar.addSeparator()
        self.toolbar.addAction(self._action("Find", self.find_in_file, "edit-find", "Ctrl+F"))
        self.toolbar.addAction(
            self._action("Find in Files", self.find_in_files, "edit-find", "Ctrl+Shift+F")
        )
        self.toolbar.addAction(self._action("Go to Line", self.go_to_line, "go-down", "Ctrl+G"))
        self.toolbar.addAction(self._action("Format", self.format_current, "preferences-desktop"))
        self.toolbar.addAction(self._action("Run", self.run_current, "media-play", "Ctrl+Return"))
        self.toolbar.addAction(self._action(
            "Build", self.build_firmware, "run-build", "Ctrl+Alt+B",
            "Compile the firmware for the board (PlatformIO or Arduino sketch)",
        ))
        self.toolbar.addAction(self._action(
            "Upload", self.upload_firmware, "go-up", "Ctrl+Alt+U",
            "Compile and upload the firmware to the board",
        ))

        self.sidebar_toggle = QAction("Explorer", self)
        self.sidebar_toggle.setCheckable(True)
        self.sidebar_toggle.setChecked(True)
        self.sidebar_toggle.setIcon(icon("view-list", "#8b93a5"))
        self.sidebar_toggle.toggled.connect(self._on_sidebar_toggled)
        self.toolbar.addAction(self.sidebar_toggle)

        self.assistant: Any = None  # the AI panel, built the first time it is opened
        self.assistant_toggle = QAction("Assistant", self)
        self.assistant_toggle.setCheckable(True)
        self.assistant_toggle.setIcon(icon("help-about", "#8b93a5"))
        self.assistant_toggle.setShortcut("Ctrl+Shift+J")
        self.assistant_toggle.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.assistant_toggle.setToolTip(
            "Ask the AI about this file: explain, find bugs, review HDL (Ctrl+Shift+J)"
        )
        self.assistant_toggle.toggled.connect(self.toggle_assistant)
        self.addAction(self.assistant_toggle)
        self.toolbar.addAction(self.assistant_toggle)

        self.journal: Any = None  # the Journal panel, built the first time it is opened
        self.journal_toggle = QAction("Journal", self)
        self.journal_toggle.setCheckable(True)
        self.journal_toggle.setIcon(icon("format-justify-left", "#8b93a5"))
        self.journal_toggle.setShortcut("Ctrl+Shift+L")
        self.journal_toggle.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.journal_toggle.setToolTip(
            "The folder's journal: builds, uploads, applied AI edits and your notes (Ctrl+Shift+L)"
        )
        self.journal_toggle.toggled.connect(self.toggle_journal)
        self.addAction(self.journal_toggle)
        self.toolbar.addAction(self.journal_toggle)

        self.recent_button = QToolButton(self)
        self.recent_button.setText("Recent")
        self.recent_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.recent_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.recent_button.setIcon(icon("document-open-recent"))
        self.recent_menu = QMenu(self.recent_button)
        self.recent_button.setMenu(self.recent_menu)
        self.recent_menu.aboutToShow.connect(self.refresh_recent)
        self.toolbar.addWidget(self.recent_button)

        self.breadcrumb = QLabel("")
        self.breadcrumb.setObjectName("ideBreadcrumb")
        self.breadcrumb.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        # ------------------------------------------------------------- sidebar
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter files…")
        self.filter_edit.setClearButtonEnabled(True)

        self.explorer = ExplorerPanel(self.service, self)
        self.outline = SymbolOutline(self.service, self)

        self.filter_edit.textChanged.connect(self.explorer.set_filter)
        self.explorer.openRequested.connect(self.open_path)
        self.explorer.statusMessage.connect(self.statusMessage)
        self.outline.navigateRequested.connect(self.goto_path_line)

        sidebar = QWidget(self)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(2)
        sidebar_layout.addWidget(self.filter_edit)
        sidebar_layout.addWidget(self.explorer, 1)
        sidebar_layout.addWidget(self.outline, 1)
        self._sidebar = sidebar

        # --------------------------------------------------------------- right
        self.tabs = EditorTabs(self)
        self.stack = QStackedWidget(self)

        self.search = SearchPanel(self.service, self)
        self.search.setVisible(False)
        self.search.openRequested.connect(self._open_hit)
        self.search.statusMessage.connect(self.statusMessage)
        self.search.replacedAll.connect(self._on_replaced_all)
        self.search.bufferChanged.connect(self._on_buffer_changed)

        self.status_bar = EditorStatusBar(self.service, events, self)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        right_layout.addWidget(self.tabs)
        # The Firmware panel (built on first use) sits under the code, resizable.
        self.firmware: Any = None
        self.editor_split = QSplitter(Qt.Orientation.Vertical, self)
        self.editor_split.addWidget(self.stack)
        self.editor_split.setChildrenCollapsible(False)
        right_layout.addWidget(self.editor_split, 1)
        right_layout.addWidget(self.search)
        right_layout.addWidget(self.status_bar)
        self._right = right

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(sidebar)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.setSizes([280, 900])

        # -------------------------------------------------------------- banner
        self.banner = QFrame(self)
        self.banner.setObjectName("ideConflictBanner")
        self.banner.setVisible(False)
        self.banner_label = QLabel("", self.banner)
        self.banner_reload = QPushButton("Reload", self.banner)
        self.banner_keep = QPushButton("Keep mine", self.banner)
        self.banner_compare = QPushButton("Compare", self.banner)
        self.banner_dismiss = QPushButton("Dismiss", self.banner)
        self.banner_reload.clicked.connect(lambda: self._resolve_conflict("disk"))
        self.banner_keep.clicked.connect(lambda: self._resolve_conflict("buffer"))
        self.banner_compare.clicked.connect(self._compare_conflict)
        self.banner_dismiss.clicked.connect(lambda: self.banner.setVisible(False))
        banner_layout = QHBoxLayout(self.banner)
        banner_layout.setContentsMargins(8, 2, 8, 2)
        banner_layout.setSpacing(6)
        banner_layout.addWidget(self.banner_label, 1)
        for button in (self.banner_reload, self.banner_keep, self.banner_compare):
            banner_layout.addWidget(button)
        banner_layout.addWidget(self.banner_dismiss)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.banner)
        layout.addWidget(self.splitter, 1)

        # ----------------------------------------------------------- wiring
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs.closeRequested.connect(self._on_tab_close_requested)
        self.tabs.contextActionRequested.connect(self._on_tab_context_action)

        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setInterval(self.SYNC_DEBOUNCE_MS)
        self._sync_timer.timeout.connect(self._flush_buffer)

        # The assistant's "Sees: ..." line follows the caret, but reading the
        # whole buffer on every selection change would be wasteful.
        self._assistant_timer = QTimer(self)
        self._assistant_timer.setSingleShot(True)
        self._assistant_timer.setInterval(200)
        self._assistant_timer.timeout.connect(self._refresh_assistant)
        self._firmware_timer = QTimer(self)
        self._firmware_timer.setSingleShot(True)
        self._firmware_timer.setInterval(200)
        self._firmware_timer.timeout.connect(self._refresh_firmware)

        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(WATCH_INTERVAL_MS)
        self._watch_timer.timeout.connect(self._poll_watches)
        self._watch_timer.start()

        self._install_shortcuts()
        self._connect_bus(events)
        self._register_commands()
        self.explorer.refresh()
        self.refresh_recent()
        self.search.set_roots(None)

    # ============================================================== small parts

    def _action(
        self,
        text: str,
        handler: Any,
        icon_name: str = "",
        shortcut: str = "",
        tip: str = "",
    ) -> QAction:
        action = make_action(
            text,
            handler,
            shortcut=shortcut,
            icon_name=icon_name,
            parent=self,
            tip=tip or text,
        )
        # WidgetWithChildren keeps the shortcut working while the caret is in
        # the editor, without stealing it from a sibling module's view.
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.addAction(action)
        return action

    def _install_shortcuts(self) -> None:
        """Editor-scoped keys that :class:`CodeEditor` does not handle itself."""
        for name, shortcut, delta in (
            ("Move line up", "Alt+Up", -1),
            ("Move line down", "Alt+Down", 1),
        ):
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.triggered.connect(lambda _checked=False, d=delta: self._move_lines(d))
            self.addAction(action)

    def _connect_bus(self, events: EventBus) -> None:
        # Handles are kept so dispose() can drop *only* this widget's listeners.
        self._subscriptions = [
            events.subscribe(Topic.FILE_OPENED, self._on_file_opened),
            events.subscribe(Topic.FILE_CLOSED, self._on_file_closed),
            events.subscribe(Topic.FILE_CHANGED_ON_DISK, self._on_disk_change),
            events.subscribe(Topic.CODE_RUN_FINISHED, self._on_run_finished),
            events.subscribe(Topic.PROJECT_CHANGED, self._on_project_changed),
            # Agent mode needs an open folder; closing it must switch the panel back.
            events.subscribe(Topic.PROJECT_CLOSED, lambda _event: self._assistant_changed()),
        ]

    def _register_commands(self) -> None:
        """Offer the main editor actions in the command palette."""
        registry = self.container.get("commands") if self.container is not None else None
        if not isinstance(registry, CommandRegistry):
            return
        entries = (
            ("ide.file.new", "File: New", self.new_file, "Ctrl+N"),
            ("ide.file.save", "File: Save", self.save_current, "Ctrl+S"),
            ("ide.file.save_all", "File: Save all", self.save_all, "Ctrl+Shift+S"),
            ("ide.file.close", "File: Close", self.close_current, "Ctrl+W"),
            ("ide.search.files", "Search: in files", self.find_in_files, "Ctrl+Shift+F"),
            ("ide.editor.format", "Editor: Format", self.format_current, ""),
            ("ide.editor.run", "Editor: Run", self.run_current, "Ctrl+Return"),
            ("ide.firmware.build", "Firmware: Build", self.build_firmware, "Ctrl+Alt+B"),
            ("ide.firmware.upload", "Firmware: Upload to board", self.upload_firmware, "Ctrl+Alt+U"),
            ("ide.firmware.show", "Firmware: Show panel", self.show_firmware, ""),
            ("ide.journal.show", "Journal: Show", lambda: self.toggle_journal(True), "Ctrl+Shift+L"),
            ("ide.journal.note", "Journal: Add a note", self.add_journal_note, ""),
            ("ide.journal.open", "Journal: Open JOURNAL.md", self.open_journal_file, ""),
        )
        for command_id, title, handler, shortcut in entries:
            registry.register(
                Command(
                    id=command_id,
                    title=title,
                    handler=handler,
                    category="IDE",
                    shortcut=shortcut,
                    icon="✎",
                )
            )

    # ============================================================== documents

    @property
    def current_editor(self) -> CodeEditor | None:
        """The editor of the active tab, or ``None``."""
        return self._editors.get(self._active)

    @property
    def current_path(self) -> str:
        return self._active

    @property
    def open_paths(self) -> list[str]:
        return [path for path in self.tabs.paths if path]

    def editor_for(self, path: str) -> CodeEditor | None:
        return self._editors.get(str(path))

    def open_path(self, path: str, *, line: int = 0) -> bool:
        """Open *path* in a tab (via the service) and focus it."""
        if not path:
            return False
        key = str(Path(path).expanduser())
        if self._opening:  # guard against our own FILE_OPENED re-entry
            return key in self._editors
        existing = self._editors.get(key)
        if existing is not None:
            self.activate_path(key)
            if line:
                existing.go_to_line(line)
            return True

        self._opening = True
        try:
            document = self.service.read(key)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        finally:
            self._opening = False

        editor = CodeEditor(
            self.stack,
            config=config_or_none(self.service),
            service=self.service,
            path=document.key,
        )
        editor.set_text_silently(document.text)
        editor.installEventFilter(self)
        editor.cursorMoved.connect(
            lambda line_no, column, key=document.key: self._on_cursor_moved(key, line_no, column)
        )
        # ``cursorPositionChanged`` does not fire when only the *selection*
        # grows around a stationary caret, so the status bar needs this too.
        editor.selectionChanged.connect(
            lambda key=document.key: self._on_selection_changed(key)
        )
        editor.dirtyChanged.connect(
            lambda dirty, key=document.key: self._on_dirty_changed(key, dirty)
        )
        editor.textChanged.connect(lambda key=document.key: self._on_text_changed(key))
        editor.statusMessage.connect(self.statusMessage)
        editor.runRequested.connect(self.run_current)
        editor.problemsChanged.connect(
            lambda _count, key=document.key: self._refresh_status_problems(key)
        )
        self._editors[document.key] = editor
        self.stack.addWidget(editor)

        index = self.tabs.add_document(document.key, document.name, document.key)
        self.tabs.set_modified(index, document.dirty)
        self.service.watch(document.key)
        self.activate_path(document.key)
        if line:
            editor.go_to_line(line)
        self._refresh_diagnostics(document.key)
        self.statusMessage.emit(f"Opened {document.name}")
        self.fileOpened.emit(document.key)
        return True

    def activate_path(self, path: str) -> bool:
        """Bring the tab for *path* to the front without reloading it."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        self._flush_buffer()
        self._active = key
        index = self.tabs.index_of(key)
        if index >= 0 and index != self.tabs.currentIndex():
            self.tabs.setCurrentIndex(index)
        self.stack.setCurrentWidget(editor)
        document = self.service.peek(key)
        self.status_bar.set_document(key, document.language, document.dirty)
        self.status_bar.set_indent(editor.indent_text, editor.tab_width)
        self.status_bar.set_problems(self._diagnostics.get(key, []))
        self.status_bar.update_cursor(
            editor.cursor_line(), editor.cursor_column(), editor.selected_characters()
        )
        self.outline.show_path(key)
        self._set_breadcrumb(key)
        self.explorer.set_current_path(key)
        self.search.current_file = key
        self._assistant_changed()
        return True

    def goto_path_line(self, path: str, line: int) -> bool:
        """Outline navigation: open *path* (if needed) and jump to *line*."""
        if not self.open_path(path):
            return False
        editor = self.current_editor
        if editor is None:
            return False
        editor.go_to_line(line)
        editor.setFocus()
        return True

    def close_path(self, path: str, *, force: bool = False) -> bool:
        """Close a tab.  A dirty buffer asks first unless *force*."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        if editor.is_dirty and not force:
            choice = self._confirm_discard(key)
            if choice is None:
                return False
            if choice == "save" and not self.save_path(key):
                return False
        self._flush_buffer(path=key)
        index = self.tabs.index_of(key)
        if index >= 0:
            self.tabs.remove_document(index)
        self.stack.removeWidget(editor)
        editor.removeEventFilter(self)
        editor.setParent(None)
        editor.deleteLater()
        self._editors.pop(key, None)
        self._diagnostics.pop(key, None)
        self.service.close(key, force=True)
        if self._active == key:
            self._active = ""
            remaining = self.open_paths
            if remaining:
                self.activate_path(remaining[-1])
            else:
                self.outline.clear_outline()
                self.status_bar.set_document("", "")
                self._set_breadcrumb("")
                self._assistant_changed()
        self.statusMessage.emit(f"Closed {Path(key).name}")
        return True

    def close_current(self) -> bool:
        if not self._active:
            return False
        return self.close_path(self._active)

    def save_path(self, path: str) -> bool:
        """Write one buffer through :meth:`IDEService.save`."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return False
        text = editor.toPlainText()
        try:
            document = self.service.save(key, text)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            if exc.context.get("conflict"):
                self._show_conflict_banner(key, "modified")
            return False
        # Re-lex only when the path actually changed: ``rehighlight()`` emits
        # ``textChanged``, which would immediately re-dirty a buffer we just
        # cleaned.  The order here matters - clear the flag *after* re-lexing.
        if editor.file_path != document.key:
            editor.set_file_path(document.key)
        editor.set_dirty(False)
        index = self.tabs.index_of(key)
        if index >= 0:
            self.tabs.set_modified(index, False)
        if self._active == key:
            self.status_bar.set_modified(False)
        self.outline.show_path(key, refresh=True)
        self._refresh_diagnostics(key, refresh=True)
        self.statusMessage.emit(f"Saved {document.name}")
        return True

    def save_current(self) -> bool:
        if not self._active:
            return False
        return self.save_path(self._active)

    def save_all(self) -> int:
        """Save every dirty tab; returns how many were written."""
        saved = 0
        for path in self.open_paths:
            editor = self._editors.get(path)
            if editor is None or not editor.is_dirty:
                continue
            if self.save_path(path):
                saved += 1
        if not saved:
            self.statusMessage.emit("Nothing to save")
        return saved

    # ============================================================ file commands

    def new_file(self) -> str:
        """Create a file next to the active one (or in the project root)."""
        directory = str(self.service.project_root or "")
        if self._active:
            directory = str(Path(self._active).parent)
        path = self.explorer.new_file(directory)
        if path:
            self.open_path(path)
        return path

    def new_folder(self) -> str:
        directory = str(self.service.project_root or "")
        if self._active:
            directory = str(Path(self._active).parent)
        return self.explorer.new_folder(directory)

    def refresh_recent(self) -> None:
        """Rebuild the recent-files list from the service."""
        self.recent_menu.clear()
        try:
            rows = self.service.recent_files(15)
        except ECCError as exc:
            _log.debug("ide.recent_failed error=%s", exc)
            rows = []
        if not rows:
            action = self.recent_menu.addAction("No recent files")
            action.setEnabled(False)
            return
        for row in rows:
            path = str(row.get("path", ""))
            if not path:
                continue
            exists = bool(row.get("exists", True))
            label = str(row.get("name") or Path(path).name)
            action = self.recent_menu.addAction(label if exists else f"{label} (missing)")
            action.setToolTip(path)
            action.setEnabled(exists)
            action.triggered.connect(lambda _checked=False, p=path: self.open_path(p))

    def refresh_explorer(self) -> None:
        self.explorer.refresh()

    # =========================================================== edit commands

    def find_in_file(self) -> None:
        """``Ctrl+F`` - scope the search panel to the active file."""
        self.search.set_roots(self._active or None)
        selection = self.current_editor.textCursor().selectedText() if self.current_editor else ""
        prefill = "" if PARAGRAPH_SEPARATOR in selection else selection
        self.search.focus_query(prefill)

    def find_in_files(self) -> None:
        """``Ctrl+Shift+F`` - search the whole project."""
        self.search.set_roots(None)
        self.search.focus_query()

    def toggle_search(self, visible: bool | None = None) -> None:
        show = not self.search.isVisible() if visible is None else bool(visible)
        self.search.setVisible(show)
        if show:
            self.search.query.setFocus()

    def go_to_line(self) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.go_to_line_prompt()

    def format_current(self) -> bool:
        """Format through :meth:`IDEService.format_code`."""
        editor = self.current_editor
        if editor is None or not self._active:
            return False
        try:
            result = self.service.format_code(self._active, editor.toPlainText())
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        if getattr(result, "changed", False):
            swap_editor_text(editor, result.text, dirty=True)
            self.service.set_text(self._active, result.text, dirty=True)
            self._on_dirty_changed(self._active, True)
        tool = getattr(result, "tool", "none")
        reason = str(getattr(result, "reason", "") or "")
        self.statusMessage.emit(
            f"Formatted with {tool}" if not reason else f"{tool}: {reason}"
        )
        self.outline.show_path(self._active, refresh=True)
        return bool(getattr(result, "changed", False))

    def run_current(self) -> None:
        """Run the active file through the execution service, off-thread.

        The execution module owns running; the IDE only asks for it through the
        container so the two never import each other.  When no execution
        service is registered the request goes out on the bus instead.
        """
        editor = self.current_editor
        path = self._active
        if editor is None or not path:
            self.statusMessage.emit("Open a file before running")
            return
        self._flush_buffer()
        execution = self.container.get("execution") if self.container is not None else None
        if execution is None:
            self.events.publish(Topic.COMMAND_REQUESTED, command="ide.run", path=path)
            return
        worker = Worker(self._run_job, execution, path)
        worker.signals.error.connect(self._on_run_error)
        worker.signals.finished.connect(lambda: self._refresh_diagnostics(path))
        worker.start()

    @staticmethod
    def _run_job(execution: Any, path: str) -> Any:
        """Runs on a worker thread - ``run_file`` blocks on a subprocess."""
        return execution.run_file(path)

    # ================================================================ keyboard

    def eventFilter(self, obj: QObject, event: Any) -> bool:  # noqa: N802 - Qt API
        """Add the line-movement keys ``CodeEditor`` does not implement.

        ``CodeEditor`` maps ``Ctrl+Alt+Up/Down``; the muscle memory key in every
        other editor is plain ``Alt+Up/Down``, so it is handled here instead of
        duplicating that code.  Everything else falls through untouched.
        """
        if obj not in self._editors.values():
            return False
        if event.type() != QEvent.Type.KeyPress:
            return False
        key = event.key()
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if not alt or ctrl:
            return False
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            obj.move_lines(-1 if key == Qt.Key.Key_Up else 1)
            return True
        if key in (Qt.Key.Key_Backtab, Qt.Key.Key_Tab):
            obj.unindent_block()
            return True
        return False

    def _move_lines(self, delta: int) -> None:
        editor = self.current_editor
        if editor is not None:
            editor.move_lines(delta)

    # ================================================================= signals

    def _on_text_changed(self, path: str) -> None:
        """Keystroke: repaint the tab dot now, push text to the service soon."""
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, True)
        if path == self._active:
            self.status_bar.set_modified(True)
        self._sync_timer.start()

    def _on_dirty_changed(self, path: str, dirty: bool) -> None:
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, dirty)
        if path == self._active:
            self.status_bar.set_modified(dirty)
        try:
            self.service.mark_dirty(path, dirty)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.mark_dirty_failed path=%s error=%s", path, exc)

    def _on_cursor_moved(self, path: str, line: int, column: int) -> None:
        if path != self._active:
            return
        editor = self.current_editor
        selected = editor.selected_characters() if editor is not None else 0
        self.status_bar.update_cursor(
            line, column, selected, modified=bool(editor and editor.is_dirty)
        )
        try:
            self.service.set_cursor(path, line, column)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.set_cursor_failed path=%s error=%s", path, exc)
        self._assistant_changed()

    def _on_selection_changed(self, path: str) -> None:
        """Refresh only the selection-size field of the status bar."""
        if path != self._active:
            return
        editor = self.current_editor
        if editor is None:
            return
        self._assistant_changed()
        self.status_bar.update_cursor(
            editor.cursor_line(),
            editor.cursor_column(),
            editor.selected_characters(),
            modified=editor.is_dirty,
        )

    def _on_tab_changed(self, index: int) -> None:
        path = self.tabs.path_at(index)
        if path and path != self._active:
            self.activate_path(path)

    def _on_tab_close_requested(self, index: int) -> None:
        path = self.tabs.path_at(index)
        if path:
            self.close_path(path)

    def _on_tab_context_action(self, action: str, index: int) -> None:
        if action == "copy":
            path = self.tabs.path_at(index)
            if path:
                self.service.clipboard_copy(path)
            return
        targets: list[str]
        if action == "all":
            targets = self.open_paths
        elif action == "others":
            keep = self.tabs.path_at(index)
            targets = [path for path in self.open_paths if path != keep]
        elif action == "right":
            targets = self.tabs.paths[index + 1 :]
        else:
            return
        for path in list(targets):
            if not self.close_path(path):
                break

    def _on_sidebar_toggled(self, visible: bool) -> None:
        self._sidebar.setVisible(bool(visible))
        if visible:
            self.splitter.setSizes([280, max(self.width() - 280, 200)])

    # ============================================================== assistant

    def editor_snapshot(self) -> EditorSnapshot:
        """What the editor shows now, for the AI panel."""
        editor = self.current_editor
        if editor is None:
            return EditorSnapshot()
        cursor = editor.textCursor()
        selected = cursor.selectedText().replace(PARAGRAPH_SEPARATOR, "\n")
        first = last = 0
        if selected.strip():
            document = editor.document()
            start, end = sorted((cursor.selectionStart(), cursor.selectionEnd()))
            first = document.findBlock(start).blockNumber() + 1
            last = document.findBlock(max(start, end - 1)).blockNumber() + 1
        return EditorSnapshot(
            path=editor.file_path,
            text=editor.toPlainText(),
            language=editor.language,
            cursor_line=editor.cursor_line(),
            selection_text=selected,
            selection_start=first,
            selection_end=last,
        )

    def toggle_assistant(self, visible: bool | None = None) -> None:
        """Show or hide the AI panel, building it the first time."""
        show = (not self.assistant_toggle.isChecked()) if visible is None else bool(visible)
        if show and self.assistant is None and not self._build_assistant():
            show = False
        if self.assistant_toggle.isChecked() != show:
            self.assistant_toggle.blockSignals(True)
            self.assistant_toggle.setChecked(show)
            self.assistant_toggle.blockSignals(False)
        if self.assistant is None:
            return
        self.assistant.setVisible(show)
        if show:
            self._size_side_panels()
            self.assistant.refresh_banner()
            self.assistant.refresh_context()
            self.assistant.composer.input.setFocus()

    def _build_assistant(self) -> bool:
        """Create the panel; ``False`` when this window has no AI service."""
        ai = self.container.get("ai") if self.container is not None else None
        if not isinstance(ai, AIService):
            self.statusMessage.emit("The AI assistant is not available in this window.")
            return False
        workspace = self.container.get("workspace")

        def project_id() -> int | None:
            project = getattr(workspace, "project", None)
            return getattr(project, "id", None)

        def project_root() -> str | None:
            root = getattr(workspace, "project_root", None)
            return str(root) if root else None

        self.assistant = AssistantDock(
            ai, self.events, self.editor_snapshot, project_id=project_id,
            project_root=project_root, has_unsaved=self.has_unsaved_edits,
            firmware=self.firmware_runner, parent=self,
        )
        self.assistant.connect_requested.connect(self._connect_router)
        self.assistant.files_changed.connect(self._on_agent_wrote)
        self.assistant.open_requested.connect(self.open_path)
        self.splitter.addWidget(self.assistant)
        self.splitter.setStretchFactor(2, 0)
        return True

    def _size_side_panels(self) -> None:
        """Give the explorer, the editor and each open side panel a sensible width."""
        sizes = [0] * self.splitter.count()
        total = max(self.splitter.width(), 900)
        used = 0
        for widget, width in ((self._sidebar, 280), (self.assistant, 380), (self.journal, 340)):
            index = self.splitter.indexOf(widget) if widget is not None else -1
            if index >= 0 and not widget.isHidden():
                sizes[index] = width
                used += width
        sizes[self.splitter.indexOf(self._right)] = max(total - used, 320)
        self.splitter.setSizes(sizes)

    # ================================================================ journal

    def toggle_journal(self, visible: bool | None = None) -> None:
        """Show or hide the Journal panel, building it the first time."""
        show = (not self.journal_toggle.isChecked()) if visible is None else bool(visible)
        if show and self.journal is None and not self._build_journal():
            show = False
        if self.journal_toggle.isChecked() != show:
            self.journal_toggle.blockSignals(True)
            self.journal_toggle.setChecked(show)
            self.journal_toggle.blockSignals(False)
        if self.journal is None:
            return
        self.journal.setVisible(show)
        if show:
            self._size_side_panels()

    def _build_journal(self) -> bool:
        """Create the panel; ``False`` when this window has no journal service."""
        service = self.container.get("journal") if self.container is not None else None
        if service is None or not hasattr(service, "add_note"):
            self.statusMessage.emit("The project journal is not available in this window.")
            return False
        self.journal = JournalPanel(
            service, self.events, project_root=self._project_root, parent=self,
        )
        self.journal.open_requested.connect(self.open_path)
        self.journal.close_requested.connect(lambda: self.toggle_journal(False))
        self.splitter.addWidget(self.journal)
        self.splitter.setStretchFactor(self.splitter.indexOf(self.journal), 0)
        # Built hidden: "Open JOURNAL.md" needs the panel but not on screen.
        self.journal.setVisible(False)
        return True

    def add_journal_note(self) -> None:
        """Show the journal with the caret in its note box."""
        self.toggle_journal(True)
        if self.journal is not None:
            self.journal.focus_note()

    def open_journal_file(self) -> bool:
        """Open JOURNAL.md in the editor (created with its heading if missing)."""
        if self.journal is None and not self._build_journal():
            return False
        return self.journal.open_file()

    def has_unsaved_edits(self, path: str) -> bool:
        """True when *path* is open in a tab with unsaved changes."""
        target = _same_file_key(path)
        return any(
            editor.is_dirty for key, editor in self._editors.items() if _same_file_key(key) == target
        )

    def _on_agent_wrote(self, _paths: list[str]) -> None:
        """The agent applied or undid a change: reload open tabs and the file list now."""
        self._poll_watches()
        self.explorer.refresh()

    def _connect_router(self) -> None:
        """Open Tools > AI router, then re-check the banner."""
        registry = self.container.get("commands") if self.container is not None else None
        command = registry.get("shell.ai_router") if isinstance(registry, CommandRegistry) else None
        if command is not None:
            command.handler()
        if self.assistant is not None:
            self.assistant.refresh_banner()

    def _assistant_changed(self) -> None:
        if self.assistant is not None and self.assistant.isVisible():
            self._assistant_timer.start()
        if self.firmware is not None and self.firmware.isVisible():
            self._firmware_timer.start()

    def _refresh_assistant(self) -> None:
        if self.assistant is not None and not self._disposed:
            self.assistant.refresh_context()

    # =============================================================== firmware

    def _project_root(self) -> str | None:
        workspace = self.container.get("workspace") if self.container is not None else None
        root = getattr(workspace, "project_root", None)
        return str(root) if root else None

    def _build_firmware(self) -> bool:
        """Create the Firmware panel; ``False`` when this window has no embedded service."""
        if self.firmware is not None:
            return True
        embedded = self.container.get("embedded") if self.container is not None else None
        if embedded is None or not hasattr(embedded, "run_firmware"):
            self.statusMessage.emit("Building firmware is not available in this window.")
            return False
        self.firmware = FirmwarePanel(
            embedded, self.events, project_root=self._project_root,
            active_file=lambda: self._active, before_run=self.save_all, parent=self,
        )
        self.firmware.open_requested.connect(self.goto_path_line)
        self.firmware.close_requested.connect(lambda: self.firmware.setVisible(False))
        self.firmware.finished.connect(self._on_firmware_finished)
        # A build the agent starts shows the panel too, so its output is in view.
        self.firmware.started.connect(lambda _task: self.show_firmware())
        self.editor_split.addWidget(self.firmware)
        self.editor_split.setStretchFactor(0, 3)
        self.editor_split.setStretchFactor(1, 1)
        # Built hidden: the agent may only need its description.
        self.firmware.setVisible(False)
        return True

    def show_firmware(self) -> bool:
        """Show the Firmware panel under the editor."""
        if not self._build_firmware():
            return False
        self.firmware.setVisible(True)
        # Adding the panel lets the splitter split the space as it likes (the
        # output pane can take most of it), so the height is set explicitly
        # unless the user has already dragged it to something reasonable.
        total = max(self.editor_split.height(), 400)
        wanted = min(260, int(total * 0.4))
        current = self.editor_split.sizes()[-1]
        if current < 80 or current > total * 0.6:
            self.editor_split.setSizes([total - wanted, wanted])
        self.firmware.refresh()
        return True

    def build_firmware(self) -> str:
        """Build the open folder's firmware; returns why it did not start, or ``""``."""
        if not self.show_firmware():
            return "not available"
        reason = self.firmware.build()
        if reason:
            self.firmware.set_status(reason, "error")
            self.statusMessage.emit(reason)
        return reason

    def upload_firmware(self) -> str:
        """Build and upload to the board; returns why it did not start, or ``""``."""
        if not self.show_firmware():
            return "not available"
        reason = self.firmware.upload()
        if reason:
            self.firmware.set_status(reason, "error")
            self.statusMessage.emit(reason)
        return reason

    def firmware_runner(self) -> Any:
        """The panel the AI agent asks to build or upload; ``None`` without firmware."""
        if not self._build_firmware():
            return None
        return self.firmware if self.firmware.refresh() is not None else None

    def _refresh_firmware(self) -> None:
        if self.firmware is not None and not self._disposed:
            self.firmware.refresh()

    def _on_firmware_finished(self, result: Any) -> None:
        self.statusMessage.emit(str(getattr(result, "summary", "")))

    def _open_hit(self, path: str, line: int) -> None:
        """A search result was clicked: open the file and select the line."""
        if not self.open_path(path):
            return
        editor = self.current_editor
        if editor is None:
            return
        editor.go_to_line(line)
        block = editor.document().findBlockByNumber(max(int(line) - 1, 0))
        if block.isValid():
            cursor = QTextCursor(block)
            cursor.select(QTextCursor.SelectionType.LineUnderCursor)
            editor.setTextCursor(cursor)
        editor.setFocus()

    def _on_replaced_all(self, summary: Any) -> None:
        """A project-wide replace rewrote files - refresh what we have open."""
        for item in getattr(summary, "files", []) or []:
            path = str(getattr(item, "path", ""))
            editor = self._editors.get(path)
            if editor is None:
                continue
            text = str(getattr(item, "text", "") or "")
            saved = bool(getattr(item, "saved", False))
            if text:
                swap_editor_text(editor, text, dirty=not saved)
                self.service.set_text(path, text, dirty=not saved)
            if saved and self.service.has_conflict(path):
                # The replace wrote this file through the service, but the
                # service's disk watch still holds the pre-replace checksum.
                # Re-baseline it, otherwise the next poll reports *our own*
                # write as an external change and shows a bogus banner.
                try:
                    self.service.resolve_conflict(path, keep="disk")
                except ECCError as exc:  # pragma: no cover - buffer is open
                    _log.debug("ide.rebaseline_failed path=%s error=%s", path, exc)

    def _on_buffer_changed(self, path: str, text: str) -> None:
        """A single-file replace rewrote an open buffer - repaint it."""
        editor = self._editors.get(path)
        if editor is None or not text:
            return
        swap_editor_text(editor, text, dirty=True)
        self.service.set_text(path, text, dirty=True)
        self._on_dirty_changed(path, True)

    def _on_disk_change(self, event: Any) -> None:
        """``poll_watches`` noticed the file moving under us.

        A *clean* buffer has already been reloaded from disk by the service, so
        the editor only needs repainting.  A *dirty* buffer is left alone and
        the user gets the Reload / Keep mine / Compare banner instead - their
        typing always wins.
        """
        path = str(event.get("path", ""))
        editor = self._editors.get(path)
        if editor is None:
            return
        if event.get("conflict"):
            self._show_conflict_banner(path, str(event.get("kind", "modified")))
            return
        document = self.service.peek(path)
        if document.text != editor.toPlainText():
            swap_editor_text(editor, document.text, dirty=False)
            editor.set_dirty(False)
            index = self.tabs.index_of(path)
            if index >= 0:
                self.tabs.set_modified(index, False)
            self.outline.show_path(path)
            if path == self._active:
                self.status_bar.set_modified(False)
                self.statusMessage.emit(f"{Path(path).name} reloaded from disk")

    def _on_file_opened(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if path and path not in self._editors and not self._disposed:
            self.open_path(path)

    def _on_file_closed(self, event: Any) -> None:
        path = str(event.get("path", ""))
        if path and path in self._editors:
            self.close_path(path, force=True)

    def _on_run_error(self, message: str) -> None:
        """A run worker failed (no toolchain, sandbox refusal, crash)."""
        _error(f"run failed: {message}")
        self.statusMessage.emit(f"Run failed: {message}")
        self.status_bar.set_run_result(f"run failed: {message}", "#f2777a")

    def _on_run_finished(self, event: Any) -> None:
        """Refresh diagnostics after a run - a syntax error is the point."""
        path = self._active
        status = str(event.get("status", "ok"))
        if status != "ok":
            self.statusMessage.emit(f"Run finished: {event.get('message') or status}")
        if path:
            self._refresh_diagnostics(path)

    def _on_project_changed(self, _event: Any = None) -> None:
        self.explorer.refresh()
        self.search.set_roots(None)
        self.refresh_recent()
        if not self._active:
            self.status_bar.set_document("", "")
        self._assistant_changed()

    # ================================================================ services

    def _flush_buffer(self, path: str = "") -> None:
        """Push the editor text of *path* (default: the active one) to the service."""
        self._sync_timer.stop()
        key = path or self._active
        editor = self._editors.get(key)
        if editor is None:
            return
        try:
            self.service.set_text(key, editor.toPlainText(), dirty=editor.is_dirty)
        except ECCError as exc:  # pragma: no cover - buffer always exists here
            _log.debug("ide.sync_failed path=%s error=%s", key, exc)

    def _refresh_diagnostics(
        self, path: str, *, refresh: bool = False
    ) -> None:
        """Syntax-check a buffer on a worker and paint the squiggles."""
        key = str(path)
        editor = self._editors.get(key)
        if editor is None:
            return
        if refresh:
            self.outline.show_path(key, refresh=True)
        worker = Worker(self._check_job, self.service, key, editor.toPlainText())
        worker.signals.result.connect(lambda items, k=key: self._apply_diagnostics(k, items))
        worker.signals.error.connect(lambda message: _error(f"check failed: {message}"))
        worker.start()

    @staticmethod
    def _check_job(service: IDEService, path: str, text: str) -> list[Any]:
        """Runs on a worker thread - ``py_compile`` spawns a subprocess."""
        return service.check_file(path, text)

    def _apply_diagnostics(self, path: str, diagnostics: Any) -> None:
        items = list(diagnostics or [])
        self._diagnostics[path] = items
        editor = self._editors.get(path)
        if editor is not None:
            editor.set_diagnostics(items)
        self._refresh_status_problems(path)

    def _refresh_status_problems(self, path: str) -> None:
        if path == self._active:
            self.status_bar.set_problems(self._diagnostics.get(path, []))

    def _poll_watches(self) -> None:
        """Ask the service whether any open file changed under us."""
        if self._disposed:
            return
        try:
            self.service.poll_watches()
        except ECCError as exc:  # pragma: no cover - defensive
            _log.debug("ide.poll_failed error=%s", exc)

    # =============================================================== conflicts

    def _show_conflict_banner(self, path: str, kind: str = "modified") -> None:
        """Offer Reload / Keep mine / Compare for an externally changed file."""
        editor = self._editors.get(str(path))
        self.banner_label.setText(
            f"{Path(str(path)).name} changed on disk ({kind})."
            " Reload to take the file, or keep your buffer."
        )
        self.banner_reload.setEnabled(editor is not None)
        self.banner_compare.setEnabled(editor is not None)
        self.banner.setProperty("conflictPath", str(path))
        self.banner.setVisible(True)

    def _resolve_conflict(self, keep: str) -> None:
        """``keep="disk"`` reloads, ``keep="buffer"`` keeps the unsaved work."""
        path = str(self.banner.property("conflictPath") or "")
        self.banner.setVisible(False)
        if not path:
            return
        try:
            document = self.service.resolve_conflict(path, keep=keep)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return
        editor = self._editors.get(path)
        if editor is not None:
            swap_editor_text(editor, document.text, dirty=document.dirty)
            editor.set_dirty(document.dirty)
        index = self.tabs.index_of(path)
        if index >= 0:
            self.tabs.set_modified(index, document.dirty)
        if path == self._active:
            self.status_bar.set_modified(document.dirty)
        self.statusMessage.emit(
            f"Reloaded {document.name} from disk"
            if keep == "disk"
            else f"Kept your buffer for {document.name}"
        )

    def _compare_conflict(self) -> None:
        """Show a unified diff of the buffer against the file on disk."""
        path = str(self.banner.property("conflictPath") or "")
        editor = self._editors.get(path)
        if not path or editor is None:
            self.statusMessage.emit("Nothing to compare")
            return
        preview = self.service.preview_path(path, max_lines=20000, max_bytes=4 * 1024 * 1024)
        _DiffDialog(path, editor.toPlainText(), preview.text, self).exec()

    # ================================================================= helpers

    def _confirm_discard(self, path: str) -> str | None:
        """Ask about unsaved work.  ``"save"`` / ``"discard"`` / ``None``."""
        choice = QMessageBox.question(
            self,
            "Unsaved changes",
            f"{Path(path).name} has unsaved changes.\n\nSave before closing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Save:
            return "save"
        if choice == QMessageBox.StandardButton.Discard:
            return "discard"
        return None

    def _set_breadcrumb(self, path: str) -> None:
        """Show the active file relative to the project root."""
        root = self.service.project_root
        if not path:
            self.breadcrumb.setText("")
            self.breadcrumb.setToolTip("")
            return
        target = Path(path)
        text = str(target)
        if root is not None:
            try:
                text = str(target.relative_to(root))
            except ValueError:
                text = str(target)
        self.breadcrumb.setText(text)
        self.breadcrumb.setToolTip(str(target))

    # ================================================================= cleanup

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        """Prompt for every dirty tab before the window goes away."""
        for path in self.open_paths:
            editor = self._editors.get(path)
            if editor is None or not editor.is_dirty:
                continue
            choice = self._confirm_discard(path)
            if choice is None:
                event.ignore()
                return
            if choice == "save":
                self.save_path(path)
        event.accept()

    def dispose(self) -> None:
        """Release timers, workers and *this widget's* bus subscriptions."""
        if self._disposed:
            return
        self._disposed = True
        self._sync_timer.stop()
        self._watch_timer.stop()
        self._assistant_timer.stop()
        self._firmware_timer.stop()
        if self.assistant is not None:
            self.assistant.dispose()
        if self.firmware is not None:
            self.firmware.dispose()
        if self.journal is not None:
            self.journal.dispose()
        self._flush_buffer()
        for subscription in self._subscriptions:
            try:
                subscription.unsubscribe()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                _log.debug("ide.view_unsubscribe_failed error=%s", exc)
        self._subscriptions = []
        self.status_bar.dispose()
        self.search.dispose()


def _same_file_key(path: str) -> str:
    """A path normalised for comparison (case and separators, as Windows does)."""
    return os.path.normcase(os.path.abspath(str(path)))


def config_or_none(service: IDEService | None) -> Any:
    """The live ``editor`` config section for *service*, or ``None``."""
    if service is None:
        return None
    return getattr(service, "editor_config", None)


def swap_editor_text(editor: CodeEditor, text: str, *, dirty: bool = True) -> None:
    """Replace a whole buffer without tripping the editor's repaint path.

    ``QPlainTextEdit.setPlainText`` emits ``blockCountChanged`` *while* the old
    document is still being torn down.  :meth:`CodeEditor._on_block_count_changed`
    answers that by rebuilding the extra selections, and
    :meth:`CodeEditor._build_selections` then constructs a ``QTextCursor`` from
    a half-built ``QTextBlock`` - which hard-crashes the process on PySide6 6.x
    (verified against 6.11 on Python 3.14).

    Blocking the editor's signals for the duration of the swap sidesteps it, and
    re-applying the diagnostics afterwards rebuilds the selections once the
    document is whole again.  :meth:`CodeEditor.set_text_silently` blocks signals
    for the same reason; this extends that protection to reload / format /
    replace.  Typing never goes through here, so the per-keystroke path is
    untouched.
    """
    previous = editor.blockSignals(True)
    try:
        editor.replace_all_text(text, dirty=dirty)
    finally:
        editor.blockSignals(previous)
    editor.set_diagnostics(getattr(editor, "_diagnostics", []) or [])
    # Blocking signals also suppressed the ``textChanged`` -> ``set_dirty(True)``
    # chain, and ``replace_all_text`` only clears the flag explicitly, so set it
    # here or a programmatic edit would look saved.
    editor.set_dirty(bool(dirty))
