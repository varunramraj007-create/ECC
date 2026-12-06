"""Side panels around the editor: tabs, file explorer and symbol outline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QInputDialog,
    QMenu,
    QMessageBox,
    QTabBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.logging_setup import get_logger
from ecc.core.qt import elide, icon
from ecc.modules.ide.service import IDEService

from ._common import MODIFIED_DOT, _dot_icon, _error

_log = get_logger(__name__)


class EditorTabs(QTabBar):
    """Closable document tabs.

    Qt removes the tab itself as soon as its built-in close button is clicked,
    before the application can ask "save your unsaved changes?".  So the close
    button is installed per tab through :meth:`QTabBar.setTabButton` and this
    class stays in charge of when a tab really goes away.

    * dirty state is a coloured dot in place of the tab icon;
    * middle-click closes;
    * the right-click menu offers close / close others / close to the right.
    """

    closeRequested = Signal(int)
    reorderRequested = Signal(int, int)
    contextActionRequested = Signal(str, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTabsClosable(False)
        self.setMovable(True)
        self.setElideMode(Qt.TextElideMode.ElideMiddle)
        self.setUsesScrollButtons(True)
        self.setExpanding(False)
        self._modified: dict[int, bool] = {}
        self._paths: dict[int, str] = {}
        self.tabMoved.connect(self._on_tab_moved)

    # -------------------------------------------------------------------- adding
    def add_document(self, path: str, label: str = "", tooltip: str = "") -> int:
        """Add (or focus) a tab for *path*.  Returns its index."""
        existing = self.index_of(path)
        if existing >= 0:
            self.setCurrentIndex(existing)
            return existing
        index = self.addTab(label or Path(path).name)
        self._paths[index] = str(path)
        self._modified[index] = False
        self.setTabToolTip(index, tooltip or str(path))
        self.setTabIcon(index, icon("text-plain", "#8b93a5"))
        self._install_close_button(index)
        self.setCurrentIndex(index)
        return index

    def _install_close_button(self, index: int) -> None:
        button = QToolButton(self)
        button.setText("✕")
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.ArrowCursor)
        button.setFixedSize(18, 18)
        button.setToolTip("Close (Ctrl+W)")
        button.clicked.connect(lambda _checked=False, i=index: self.closeRequested.emit(i))
        self.setTabButton(index, QTabBar.ButtonPosition.RightSide, button)

    # ------------------------------------------------------------------- queries
    def index_of(self, path: str) -> int:
        for index, value in self._paths.items():
            if value == str(path):
                return index
        return -1

    def path_at(self, index: int) -> str:
        return self._paths.get(index, "")

    @property
    def paths(self) -> list[str]:
        return [self._paths.get(index, "") for index in range(self.count())]

    def index_for_widget(self, widget: QWidget) -> int:
        for index in range(self.count()):
            if self.tabButton(index, QTabBar.ButtonPosition.RightSide) is widget:
                return index
        return -1

    # ------------------------------------------------------------------- mutation
    def set_modified(self, index: int, modified: bool) -> None:
        if not 0 <= index < self.count():
            return
        self._modified[index] = modified
        self.setTabIcon(
            index, _dot_icon(MODIFIED_DOT) if modified else icon("text-plain", "#8b93a5")
        )

    def is_modified(self, index: int) -> bool:
        return self._modified.get(index, False)

    def reindex(self) -> None:
        """Rebuild the index-keyed maps after a tab move or removal."""
        paths = [self._paths.get(index, "") for index in range(self.count())]
        modified = [self._modified.get(index, False) for index in range(self.count())]
        self._paths = dict(enumerate(paths))
        self._modified = dict(enumerate(modified))

    def remove_document(self, index: int) -> None:
        if 0 <= index < self.count():
            self.removeTab(index)
            self.reindex()

    def rename_document(self, index: int, label: str, path: str = "") -> None:
        if not 0 <= index < self.count():
            return
        self.setTabText(index, label)
        if path:
            self._paths[index] = path
            self.setTabToolTip(index, path)

    def clear_documents(self) -> None:
        self.clear()
        self._paths.clear()
        self._modified.clear()

    # --------------------------------------------------------------------- events
    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.MiddleButton:
            index = self.tabAt(event.position().toPoint())
            if index >= 0:
                self.closeRequested.emit(index)
                event.accept()
                return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        index = self.tabAt(event.pos())
        menu = QMenu(self)
        if index >= 0:
            self.setCurrentIndex(index)
            menu.addAction("Close", lambda: self.closeRequested.emit(index))
            menu.addAction(
                "Close others", lambda: self.contextActionRequested.emit("others", index)
            )
            menu.addAction(
                "Close to the right", lambda: self.contextActionRequested.emit("right", index)
            )
            menu.addSeparator()
            menu.addAction("Copy path", lambda: self.contextActionRequested.emit("copy", index))
        menu.addAction("Close all", lambda: self.contextActionRequested.emit("all", index))
        menu.exec(event.globalPos())

    def _on_tab_moved(self, from_index: int, to_index: int) -> None:
        self.reindex()
        self.reorderRequested.emit(from_index, to_index)


class ExplorerPanel(QTreeWidget):
    """Folder tree for the active project, driven by ``FileRepository.tree()``.

    The class is a plain :class:`QTreeWidget`; the filter *box* lives in the
    parent :class:`EditorWidget` so it can sit above the splitter, and this
    widget only implements the matching (:meth:`set_filter`).

    Every mutation goes through :class:`IDEService` - the panel never touches
    the database.
    """

    openRequested = Signal(str)
    statusMessage = Signal(str)

    ROLE_PATH = Qt.ItemDataRole.UserRole
    ROLE_IS_DIR = Qt.ItemDataRole.UserRole + 1

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._root_path = ""
        self._filter = ""
        self.setHeaderHidden(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self.itemDoubleClicked.connect(self._on_double_click)
        self.setUniformRowHeights(True)

    # --------------------------------------------------------------------- model
    def refresh(self) -> None:
        """Rebuild the tree from the file index."""
        self.clear()
        if self._service is None:
            return
        self._root_path = str(self._service.project_root or "")
        tree = self._service.tree()
        root = QTreeWidgetItem([self._root_path or "No project open"])
        root.setData(0, self.ROLE_PATH, self._root_path)
        root.setData(0, self.ROLE_IS_DIR, True)
        self.addTopLevelItem(root)
        root.setExpanded(bool(self._root_path))
        self._populate(tree, root)
        self.apply_filter(self._filter)

    def _populate(self, node: dict[str, Any], parent: QTreeWidgetItem) -> None:
        children = node.get("children", {}) if isinstance(node, dict) else {}
        for name in sorted(children):
            child = children[name]
            path = str(child.get("path") or "")
            is_dir = not path
            if is_dir:
                path = str(Path(self._root_path) / name) if self._root_path else ""
            item = QTreeWidgetItem([name])
            item.setData(0, self.ROLE_PATH, path)
            item.setData(0, self.ROLE_IS_DIR, is_dir)
            item.setIcon(0, icon("folder" if is_dir else "text-plain", "#8b93a5"))
            item.setToolTip(0, path or name)
            parent.addChild(item)
            if is_dir:
                item.setExpanded(True)
                self._populate(child, item)

    def set_filter(self, text: str) -> None:
        """Show only items whose path contains *text* (case-insensitive)."""
        self._filter = text or ""
        self.apply_filter(self._filter)

    def apply_filter(self, text: str) -> None:
        """Recursively hide items that neither match nor contain a match."""
        needle = (text or "").strip().lower()
        roots = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        for item in roots:
            self._apply_filter_item(item, needle, force=True)

    def _apply_filter_item(self, item: QTreeWidgetItem, needle: str, force: bool = False) -> bool:
        name = item.text(0).lower()
        path = str(item.data(0, self.ROLE_PATH) or "").lower()
        own = not needle or needle in name or needle in path
        child_visible = False
        for index in range(item.childCount()):
            child_visible |= self._apply_filter_item(item.child(index), needle)
        visible = own or child_visible
        if item.parent() is None:
            visible = visible or (not needle and bool(item.data(0, self.ROLE_PATH)))
        item.setHidden(not visible)
        if needle and visible and own:
            item.setExpanded(True)
        return visible

    # ------------------------------------------------------------------ queries
    def selected_path(self) -> str:
        items = self.selectedItems()
        return str(items[0].data(0, self.ROLE_PATH) or "") if items else ""

    def set_current_path(self, path: str) -> None:
        """Select and reveal *path* if it is in the tree."""
        for item in self._walk():
            if str(item.data(0, self.ROLE_PATH) or "") == str(path):
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return

    def _walk(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if not item.isHidden():
                out.append(item)
            stack.extend(item.child(i) for i in range(item.childCount()))
        return out

    # -------------------------------------------------------------------- events
    def _on_double_click(self, item: QTreeWidgetItem, _column: int) -> None:
        if item is None or item.data(0, self.ROLE_IS_DIR):
            return
        path = str(item.data(0, self.ROLE_PATH) or "")
        if path:
            self.openRequested.emit(path)

    def _on_context_menu(self, position: Any) -> None:
        item = self.itemAt(position)
        menu = QMenu(self)
        if item is None:
            menu.addAction("New file…", lambda: self.new_file(self._root_path))
            menu.addAction("New folder…", lambda: self.new_folder(self._root_path))
            menu.addSeparator()
            menu.addAction("Refresh", self.refresh)
            menu.exec(self.viewport().mapToGlobal(position))
            return
        path = str(item.data(0, self.ROLE_PATH) or "")
        is_dir = bool(item.data(0, self.ROLE_IS_DIR))
        target_dir = path if is_dir else str(Path(path).parent)
        menu.addAction("Open", lambda: self.openRequested.emit(path) if not is_dir else None)
        menu.addSeparator()
        menu.addAction("New file…", lambda: self.new_file(target_dir))
        menu.addAction("New folder…", lambda: self.new_folder(target_dir))
        if path:
            menu.addSeparator()
            menu.addAction("Rename…", lambda: self.rename_path(path))
            menu.addAction("Delete…", lambda: self.delete_path(path, is_dir))
            menu.addAction("Copy path", lambda: self._service and self._service.clipboard_copy(path))
            menu.addAction(
                "Reveal in file manager", lambda: self._service and self._service.reveal_in_file_manager(path)
            )
        menu.exec(self.viewport().mapToGlobal(position))

    # ----------------------------------------------------------------- mutations
    def new_file(self, directory: str) -> str:
        """Prompt for a name and create the file through the service."""
        name, ok = QInputDialog.getText(self, "New file", "File name:", text="untitled.py")
        if not ok or not name.strip() or self._service is None:
            return ""
        path = Path(directory or self._root_path) / name.strip()
        try:
            self._service.new_file(path)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return ""
        self.refresh()
        self.set_current_path(str(path))
        self.openRequested.emit(str(path))
        return str(path)

    def new_folder(self, directory: str) -> str:
        name, ok = QInputDialog.getText(self, "New folder", "Folder name:", text="new_folder")
        if not ok or not name.strip() or self._service is None:
            return ""
        path = Path(directory or self._root_path) / name.strip()
        try:
            self._service.mkdir(path)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return ""
        self.refresh()
        return str(path)

    def rename_path(self, path: str) -> str:
        source = Path(path)
        name, ok = QInputDialog.getText(self, "Rename", "New name:", text=source.name)
        if not ok or not name.strip():
            return str(source)
        target = source.with_name(name.strip())
        if self._service is None:
            return str(source)
        try:
            self._service.rename(source, target, overwrite=True)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return str(source)
        self.refresh()
        return str(target)

    def delete_path(self, path: str, is_dir: bool = False) -> bool:
        target = Path(path)
        confirm = QMessageBox.question(
            self,
            "Delete",
            f"Delete {target.name}?\n\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes or self._service is None:
            return False
        try:
            self._service.delete(target, recursive=True)
        except ECCError as exc:
            _error(exc.message)
            self.statusMessage.emit(exc.message)
            return False
        self.refresh()
        self.statusMessage.emit(f"Deleted {target.name}")
        return True


#: Outline glyph + colour per symbol kind.  Falls back to a neutral dot so an
#: unknown kind is still readable instead of blank.
SYMBOL_STYLES: dict[str, tuple[str, str]] = {
    "class": ("C", "#e5c07b"),
    "struct": ("S", "#e5c07b"),
    "interface": ("I", "#e5c07b"),
    "trait": ("I", "#e5c07b"),
    "enum": ("E", "#e5c07b"),
    "impl": ("I", "#c678dd"),
    "module": ("M", "#c678dd"),
    "function": ("ƒ", "#61afef"),
    "method": ("m", "#56b6c2"),
    "constructor": ("ƒ", "#56b6c2"),
    "property": ("p", "#d19a66"),
    "field": ("f", "#d19a66"),
    "variable": ("v", "#d19a66"),
    "constant": ("C", "#d19a66"),
    "type": ("T", "#e5c07b"),
    "macro": ("#", "#c678dd"),
}


SYMBOL_FALLBACK = ("•", "#8b93a5")


class SymbolOutline(QTreeWidget):
    """Outline of the active file, from :meth:`IDEService.go_to_symbol`.

    Rows are grouped by *top level* symbol: a module-level ``def``/``class``
    becomes a root item and everything it encloses (methods, nested functions,
    constants) is nested underneath it, using the dotted ``qualified_name`` the
    extractor already produces.

    A click emits :attr:`navigateRequested`; the owning widget decides how to
    move the caret so this stays a pure presentation class.
    """

    navigateRequested = Signal(str, int)  # (path, line)

    ROLE_LINE = Qt.ItemDataRole.UserRole
    ROLE_KIND = Qt.ItemDataRole.UserRole + 1
    ROLE_QUALIFIED = Qt.ItemDataRole.UserRole + 2

    def __init__(
        self,
        service: IDEService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._path = ""
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setIndentation(12)
        self.itemActivated.connect(self._on_activated)
        self.itemClicked.connect(self._on_activated)
        self.setToolTip("Symbols in the active file - click one to jump to it")

    # ------------------------------------------------------------------ service
    def set_service(self, service: IDEService | None) -> None:
        self._service = service

    @property
    def path(self) -> str:
        """Path the tree currently describes."""
        return self._path

    @property
    def symbol_count(self) -> int:
        return sum(1 + item.childCount() for item in self._walk())

    def _walk(self) -> list[QTreeWidgetItem]:
        out: list[QTreeWidgetItem] = []
        stack = [self.topLevelItem(i) for i in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            out.append(item)
            stack.extend(item.child(i) for i in range(item.childCount()))
        return out

    # ------------------------------------------------------------------ display
    def show_path(self, path: str, *, refresh: bool = False) -> int:
        """Rebuild for *path*.  Returns the number of top-level symbols.

        ``refresh=True`` forces a re-extraction instead of trusting the cached
        index - used after a save, when the cache may be behind the buffer.
        """
        self._path = str(path or "")
        self.clear()
        if not self._path or self._service is None:
            return 0
        try:
            rows = self._service.go_to_symbol(self._path, refresh=refresh) or []
        except ECCError as exc:
            _log.debug("outline.symbols_failed path=%s error=%s", self._path, exc)
            _error(exc.message)
            rows = []
        except ValueError as exc:  # pragma: no cover - defensive
            _log.debug("outline.symbols_invalid path=%s error=%s", self._path, exc)
            rows = []
        self._populate(rows)
        return self.topLevelItemCount()

    def _populate(self, rows: list[dict[str, Any]]) -> None:
        """Group *rows* into a two-level tree keyed by qualified name."""
        tops: dict[str, QTreeWidgetItem] = {}
        for row in sorted(rows, key=lambda item: int(item.get("line") or 0)):
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            qualified = str(row.get("qualified_name") or name)
            line = int(row.get("line") or 1)
            item = self._make_item(row, name, line, qualified)
            parent_key, _, leaf = qualified.rpartition(".")
            parent = tops.get(parent_key) if parent_key else None
            if parent is None:
                # Top-level (or an orphan whose parent was not extracted).
                self.addTopLevelItem(item)
                tops[qualified] = item
                if parent_key:
                    # Remember it under its own key so a later child attaches.
                    tops[qualified] = item
            else:
                parent.addChild(item)
                if leaf and leaf not in tops:
                    tops[qualified] = item

    def _make_item(
        self, row: dict[str, Any], name: str, line: int, qualified: str
    ) -> QTreeWidgetItem:
        kind = str(row.get("kind") or "")
        glyph, colour = SYMBOL_STYLES.get(kind, SYMBOL_FALLBACK)
        item = QTreeWidgetItem([name])
        item.setIcon(0, icon(glyph, colour))
        item.setData(0, self.ROLE_LINE, line)
        item.setData(0, self.ROLE_KIND, kind)
        item.setData(0, self.ROLE_QUALIFIED, qualified)
        detail = str(row.get("signature") or "")
        tip = f"{qualified}  -  line {line}"
        if detail:
            tip += f"\n{detail}"
        item.setToolTip(0, elide(tip, 400))
        return item

    def clear_outline(self) -> None:
        self._path = ""
        self.clear()

    # ------------------------------------------------------------------- events
    def _on_activated(self, item: QTreeWidgetItem, _column: int = 0) -> None:
        if item is None:
            return
        line = item.data(0, self.ROLE_LINE)
        path = str(item.data(0, self.ROLE_QUALIFIED) and self._path or "")
        if not path:
            path = self._path
        try:
            self.navigateRequested.emit(path, int(line or 1))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            _log.debug("outline.bad_line value=%r", line)

    def highlight_line(self, line: int) -> None:
        """Select and reveal the item starting at *line*, when there is one."""
        for item in self._walk():
            if int(item.data(0, self.ROLE_LINE) or 0) == int(line):
                self.setCurrentItem(item)
                self.scrollToItem(item)
                return
