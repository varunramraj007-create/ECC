"""Application shell: sidebar + module stack (bottom panel lives in MainWindow).

Module views are built **on first use**, not at start-up.  Constructing all
fifteen costs ~14.5 s and the user only ever looks at one at a time, so the
shell asks a ``view_provider`` callback for a widget the first time a module is
selected, caches it, and shows a "Loading…" placeholder while it builds.

Built views are cached for the session, so switching sidebar entries never
rebuilds a widget.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSplitter,
    QStackedWidget,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import glyph_icon

_log = get_logger(__name__)


class Sidebar(QListWidget):
    """Module list; emits the module id when the selection changes."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setMaximumWidth(220)
        self.setMinimumWidth(150)
        self.setSpacing(2)

    def set_entries(self, entries: list[tuple[str, str, str]]) -> None:
        """Populate from ``(module_id, title, icon_glyph)`` triples."""
        self.clear()
        for module_id, title, glyph in entries:
            item = QListWidgetItem(glyph_icon(glyph, size=18), f"  {title}")
            item.setData(Qt.ItemDataRole.UserRole, module_id)
            self.addItem(item)

    def select(self, module_id: str) -> None:
        for row in range(self.count()):
            item = self.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == module_id:
                self.setCurrentRow(row)
                return

    def current_module(self) -> str:
        item = self.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else ""


class ShellWidget(QWidget):
    """Sidebar + module stack; builds each view the first time it is selected."""

    def __init__(
        self,
        container: Any,
        events: EventBus,
        view_provider: Callable[[str], QWidget | None],
        parent: Any = None,
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self._provider = view_provider
        #: Told about modules whose view could not be built, so the window can
        #: drop them from its menus and command palette too.
        self._on_failure = on_failure
        self._views: dict[str, QWidget] = {}
        self._unbuildable: set[str] = set()
        self._warm_queue: list[str] = []
        self._order: list[str] = []

        self.sidebar = Sidebar()
        self.stack = QStackedWidget()
        self.placeholder = QLabel("Select a module on the left.")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack.addWidget(self.placeholder)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.sidebar)
        split.addWidget(self.stack)
        split.setSizes([180, 900])
        split.setStretchFactor(1, 1)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(split)
        self._split = split

        self.sidebar.currentItemChanged.connect(self._on_selected)

    # ------------------------------------------------------------------ views
    @property
    def views(self) -> dict[str, QWidget]:
        """Views built so far - not every module, since they are lazy."""
        return self._views

    @property
    def built_count(self) -> int:
        return len(self._views)

    def set_modules(self, order: list[str], titles: dict[str, str], glyphs: dict[str, str]) -> None:
        self._order = order
        self.sidebar.set_entries([(mid, titles[mid], glyphs.get(mid, "•")) for mid in order])

    def _build(self, module_id: str) -> QWidget | None:
        """Return the cached view, building it on first use.

        A provider that raises must not propagate: this is reached from a
        sidebar click or a timer callback, so an uncaught exception would take
        down the event loop rather than just one module.
        """
        cached = self._views.get(module_id)
        if cached is not None:
            return cached
        if module_id in self._unbuildable:
            return None
        started = time.perf_counter()
        try:
            widget = self._provider(module_id)
        except Exception as exc:  # noqa: BLE001 - one broken view must not kill the app
            _log.exception("shell.view_raised id=%s", module_id, exc_info=exc)
            widget = None
        elapsed = (time.perf_counter() - started) * 1000
        if widget is None:
            self._unbuildable.add(module_id)
            if self._on_failure is not None:
                self._on_failure(module_id)
            return None
        self.stack.addWidget(widget)
        self._views[module_id] = widget
        _log.debug("shell.view_built id=%s ms=%.0f", module_id, elapsed)
        return widget

    def show_module(self, module_id: str) -> bool:
        """Select a module, building its view if this is the first visit."""
        # Selecting the row would re-enter _on_selected with nothing built yet,
        # so drive the sidebar directly with signals blocked.
        self.sidebar.blockSignals(True)
        try:
            self.sidebar.select(module_id)
        finally:
            self.sidebar.blockSignals(False)

        widget = self._views.get(module_id)
        if widget is None:
            if module_id in self._unbuildable:
                self._show_unavailable(module_id)
                return False
            # Paint the placeholder *before* the blocking build so the user
            # sees feedback rather than a frozen window.
            self.placeholder.setText(f"Loading {module_id}…")
            self.stack.setCurrentWidget(self.placeholder)
            QApplication.processEvents()
            started = time.perf_counter()
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                widget = self._build(module_id)
            finally:
                QApplication.restoreOverrideCursor()
            if widget is None:
                self._show_unavailable(module_id)
                return False
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.events.publish(
                Topic.STATUS_MESSAGE,
                message=f"{module_id} loaded in {elapsed_ms:.0f} ms",
            )

        self.stack.setCurrentWidget(widget)
        self.events.publish(Topic.NAV_REQUESTED, module=module_id)
        return True

    def _show_unavailable(self, module_id: str) -> None:
        """Explain a module that cannot be shown, instead of leaving
        "Loading ..." on screen forever."""
        self.placeholder.setText(
            f"{module_id} is unavailable.\n\n"
            "The error was written to the log; open the Logs tab in the panel below."
        )
        self.stack.setCurrentWidget(self.placeholder)
        self.events.publish(
            Topic.STATUS_MESSAGE, message=f"{module_id} could not be opened (see Logs)"
        )

    def current_module(self) -> str:
        return self.sidebar.current_module()

    def _on_selected(self, current: Any, _previous: Any) -> None:
        if current is None:
            return
        self.show_module(current.data(Qt.ItemDataRole.UserRole))

    # ------------------------------------------------------------- warming
    def warm(self, module_ids: list[str]) -> None:
        """Queue modules to pre-build one per event-loop turn.

        Called after the window is shown so navigation stays instant without
        paying 14 s before the user sees anything.
        """
        self._warm_queue = [
            m for m in module_ids if m not in self._views and m not in self._unbuildable
        ]

    def warm_next(self) -> bool:
        """Build one queued view.  Returns True while work remains."""
        if not self._warm_queue:
            return False
        self._build(self._warm_queue[0])
        self._warm_queue = self._warm_queue[1:]
        return bool(self._warm_queue)


__all__ = ["ShellWidget", "Sidebar"]