"""Main window: menus, status bar, layout persistence and module commands.

:class:`MainWindow` composes :class:`~ecc.ui.shell.ShellWidget` (sidebar +
module stack) with :class:`~ecc.ui.bottom.BottomPanel`, a status bar and the
menu bar.  It also registers the global command-palette entries (module
navigation, panel toggles, backup, project creation) and persists its layout
through ``SettingsRepository``.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
)

from ecc.core.command import Command, commands
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions, make_action
from ecc.modules import MODULES, SIDEBAR
from ecc.ui.bottom import BottomPanel
from ecc.ui.palette import CommandPalette
from ecc.ui.router_dialog import CONNECTED, SKIPPED, RouterDialog
from ecc.ui.shell import ShellWidget

_log = get_logger(__name__)

LAYOUT_KEY = "shell.layout"


class MainWindow(QMainWindow):
    """The ECC application window."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self.setWindowTitle("Engineering Command Center")
        self.setMinimumSize(1100, 700)

        self._failed: list[str] = []
        self._restore: dict[str, Any] = {}
        #: Set when the user chose "Skip for now": do not ask again this session.
        self._router_skipped = False
        self._load_modules()

        self.shell = ShellWidget(
            container, events, self._create_view, self, on_failure=self._view_failed
        )
        self.shell.set_modules(
            [m.id for m in SIDEBAR],
            {m.id: m.title for m in SIDEBAR},
            {m.id: m.icon for m in SIDEBAR},
        )
        self.bottom = BottomPanel(container, events, self)
        self.bottom.setVisible(True)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.shell)
        split.addWidget(self.bottom)
        split.setSizes([640, 220])
        split.setStretchFactor(0, 1)
        self._split = split
        self.setCentralWidget(split)

        self._build_statusbar()
        self._build_menus()
        self._register_commands()
        self._connect_shortcuts()
        self._subs = [
            events.subscribe(Topic.STATUS_MESSAGE, self._on_status_message),
            events.subscribe(Topic.NOTIFY, self._on_notify),
            events.subscribe(Topic.ERROR_RAISED, self._on_error),
            events.subscribe(Topic.GIT_STATUS_CHANGED, lambda _e: self._refresh_git()),
            events.subscribe(Topic.METRICS_SAMPLED, self._on_metrics),
        ]
        self._restore_layout()
        self.shell.show_module(self._first_module())
        self._refresh_git()
        events.publish(Topic.APP_STARTED)
        self._start_warming()

    # ------------------------------------------------------------- lazy views
    def _first_module(self) -> str:
        """The module to open: the one restored from layout, else Home."""
        for candidate in (self._restore.get("module"), "home"):
            if candidate and not self._is_failed(candidate):
                return candidate
        return next((m.id for m in SIDEBAR if not self._is_failed(m.id)), "home")

    def _start_warming(self) -> None:
        """Pre-build the remaining views one per event-loop turn.

        The window is already on screen, so the user can work immediately;
        by the time they reach for a second module it is usually ready.
        """
        self._warm_timer = QTimer(self)
        self._warm_timer.setInterval(120)
        self._warm_timer.timeout.connect(self._warm_step)

    def _warm_step(self) -> None:
        try:
            more = self.shell.warm_next()
        except Exception as exc:  # noqa: BLE001 - warming must never break the app
            _log.debug("shell.warm_failed error=%s", exc)
            more = False
        if not more:
            self._warm_timer.stop()
            _log.debug("shell.warm_complete built=%d", self.shell.built_count)

    def warm_views(self, *, immediate: bool = False) -> None:
        """Queue unbuilt views.  Called once the window is shown."""
        self.shell.warm(self.module_ids)
        if immediate:
            self._warm_step()
        else:
            self._warm_timer.start()

    def _is_failed(self, module_id: str) -> bool:
        return module_id in self._failed

    @property
    def module_ids(self) -> list[str]:
        """Sidebar modules that loaded successfully, in order."""
        return [m.id for m in SIDEBAR if not self._is_failed(m.id)]

    @property
    def service_ids(self) -> list[str]:
        """Every registered module id, including service-only ones."""
        return [m.id for m in MODULES if not self._is_failed(m.id)]

    @property
    def views(self) -> dict[str, Any]:
        """Views built so far - the shell builds them on first use."""
        return self.shell.views

    def built_views(self) -> dict[str, Any]:
        return dict(self.shell.views)

    def _view_failed(self, module_id: str) -> None:
        """Record a module whose view could not be built.

        Views are built lazily, so a failure surfaces long after the menus and
        command palette were populated.  Recording it here keeps
        :meth:`module_ids` - which both of those read from - honest.
        """
        if module_id not in self._failed:
            self._failed.append(module_id)
            _log.warning("shell.view_unavailable id=%s", module_id)

    def _create_view(self, module_id: str) -> Any:
        """Build one module's view.  Called lazily by the shell."""
        registry = getattr(self, "_registry", None)
        loaded = registry.get(module_id) if registry is not None else None
        if loaded is None or not loaded.ok or loaded.view_factory is None:
            return None
        try:
            return loaded.view_factory(self.container, self.events, self)
        except Exception as exc:  # noqa: BLE001 - one broken view must not kill the app
            _log.exception("shell.view_failed id=%s", module_id, exc_info=exc)
            self._failed.append(module_id)
            return None

    # ------------------------------------------------------------------ views
    def _load_modules(self) -> None:
        """Import every module and register its service; no views are built."""
        from ecc.modules.registry import ModuleRegistry

        # Loading is idempotent (see ModuleRegistry.load): services already
        # registered are reused, so building a second registry - in tests,
        # embedding, or here - never duplicates or orphans state.
        registry = ModuleRegistry(self.container, self.events)
        registry.load_all()
        self._registry = registry
        for loaded in registry.modules:
            if not loaded.ok:
                self._failed.append(loaded.spec.id)
        if self._failed:
            _log.warning("shell.modules_failed ids=%s", self._failed)

    # --------------------------------------------------------------- statusbar
    def _build_statusbar(self) -> None:
        bar = QStatusBar()
        self.setStatusBar(bar)
        try:
            from ecc.modules.workspace.view import WorkspaceStatusBar

            self.workspace_status = WorkspaceStatusBar(self.container, self.events, self)
            bar.addWidget(self.workspace_status, 1)
        except Exception as exc:  # noqa: BLE001
            _log.debug("shell.workspace_status_failed error=%s", exc)
            self.workspace_status = None
        self.git_label = QLabel("")
        self.metrics_label = QLabel("")
        self.message_label = QLabel("Ready")
        bar.addPermanentWidget(self.git_label)
        bar.addPermanentWidget(self.metrics_label)
        bar.addPermanentWidget(self.message_label)

    def _on_status_message(self, event: Any) -> None:
        self.message_label.setText(str(event.get("message", ""))[:160])

    def _on_notify(self, event: Any) -> None:
        title = event.get("title", "") or event.get("message", "")
        self.message_label.setText(str(title)[:160])

    def _on_error(self, event: Any) -> None:
        source = event.get("source", "")
        message = event.get("message", "")
        self.message_label.setText(f"Error [{source}]: {message}"[:200])
        self.bottom.show_tab("Problems")

    def _refresh_git(self) -> None:
        try:
            git = self.container.get("git")
            if git is None or git.active is None:
                self.git_label.setText("")
                return
            active = git.active
            dirty = "" if active.clean else " ●"
            self.git_label.setText(f"⑂ {active.branch}{dirty}")
        except Exception as exc:  # noqa: BLE001
            _log.debug("shell.git_label_failed error=%s", exc)

    def _on_metrics(self, event: Any) -> None:
        cpu = event.get("cpu_percent", 0.0)
        ram = event.get("ram_percent", 0.0)
        self.metrics_label.setText(f"CPU {cpu:.0f}%  RAM {ram:.0f}%")

    # ------------------------------------------------------------------ menus
    def _build_menus(self) -> None:
        bar = self.menuBar()

        file_menu = bar.addMenu("&File")
        file_menu.addAction(make_action(
            "Open Folder…", self._open_folder, parent=self, shortcut="Ctrl+O",
        ))
        self.recent_menu = file_menu.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        file_menu.addAction(make_action(
            "Close Folder", self._close_folder, parent=self, shortcut="Ctrl+Shift+W",
        ))
        file_menu.addSeparator()
        file_menu.addAction(make_action(
            "New project…", self._new_project, parent=self, shortcut="Ctrl+Shift+N",
        ))
        file_menu.addAction(make_action(
            "Command palette…", self.open_palette, parent=self, shortcut="Ctrl+Shift+P",
        ))
        file_menu.addSeparator()
        file_menu.addAction(make_action("Quit", self.close, parent=self, shortcut="Ctrl+Q"))

        view_menu = bar.addMenu("&View")
        view_menu.addAction(make_action(
            "Toggle bottom panel", self.toggle_bottom, parent=self, shortcut="Ctrl+B",
        ))
        view_menu.addSeparator()
        for module in SIDEBAR:
            if not self._is_failed(module.id):
                view_menu.addAction(make_action(
                    f"Go to {module.title}", lambda mid=module.id: self.shell.show_module(mid),
                    parent=self,
                ))

        tools_menu = bar.addMenu("&Tools")
        tools_menu.addAction(make_action("AI router…", self._configure_router, parent=self))
        tools_menu.addSeparator()
        tools_menu.addAction(make_action("Back up database now", self._backup_now, parent=self))
        tools_menu.addAction(make_action("Database integrity check", self._integrity_check, parent=self))
        tools_menu.addAction(make_action("Re-scan external tools", self._rescan_tools, parent=self))

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(make_action("About ECC", self._about, parent=self))

    def _connect_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Shift+P"), self, activated=self.open_palette)
        QShortcut(QKeySequence("Ctrl+B"), self, activated=self.toggle_bottom)

    # ---------------------------------------------------------------- commands
    def _register_commands(self) -> None:
        entries = [
            Command(
                id="shell.palette", title="Open command palette", category="Shell",
                shortcut="Ctrl+Shift+P", handler=self.open_palette,
            ),
            Command(
                id="shell.toggle_bottom", title="Toggle bottom panel", category="Shell",
                shortcut="Ctrl+B", handler=self.toggle_bottom,
            ),
            Command(
                id="shell.open_folder", title="Open Folder…", category="Projects",
                shortcut="Ctrl+O", handler=self._open_folder,
            ),
            Command(
                id="shell.close_folder", title="Close Folder", category="Projects",
                handler=self._close_folder,
            ),
            Command(
                id="shell.ai_router", title="AI router…", category="AI",
                handler=self._configure_router,
            ),
            Command(
                id="shell.new_project", title="New project…", category="Projects",
                shortcut="Ctrl+Shift+N", handler=self._new_project,
            ),
            Command(
                id="shell.backup", title="Back up database now", category="Database",
                handler=self._backup_now,
            ),
            Command(
                id="shell.integrity", title="Database integrity check", category="Database",
                handler=self._integrity_check,
            ),
        ]
        for module in SIDEBAR:
            if not self._is_failed(module.id):
                entries.append(Command(
                    id=f"nav.{module.id}", title=f"Go to {module.title}",
                    category="Navigate", handler=lambda mid=module.id: self.shell.show_module(mid),
                ))
        commands.register_all(entries)

    # ---------------------------------------------------------------- actions
    def open_palette(self) -> None:
        CommandPalette.open(self)

    def toggle_bottom(self) -> None:
        self.bottom.setVisible(not self.bottom.isVisible())

    def _open_folder(self) -> None:
        """File > Open Folder: use any folder on disk as the working project."""
        directory = QFileDialog.getExistingDirectory(self, "Open Folder")
        if directory:
            self._enter_folder(directory)

    def _enter_folder(self, directory: str) -> None:
        workspace = self.container.get("workspace") if self.container else None
        if workspace is None or not self._ensure_router():
            return
        try:
            project, created = workspace.open_folder(directory)
        except Exception as exc:  # noqa: BLE001 - shown to the user, not swallowed
            _log.warning("shell.open_folder_failed path=%s error=%s", directory, exc)
            QMessageBox.warning(self, "Open Folder", str(exc))
            return
        verb = "Opened" if not created else "Added and opened"
        self.statusBar().showMessage(f"{verb} {project.name}", 5000)
        self.shell.show_module("ide")

    def _ensure_router(self) -> bool:
        """The gate in front of every folder: the AI router must be set up first.

        True when the folder may open: the router is configured, the setting
        does not require it, the user skipped it this session, or the dialog
        just connected it.  False when they cancelled.
        """
        ai = self.container.get("ai") if self.container else None
        if ai is None or self._router_skipped:
            return True
        settings = ai.router_settings()
        if settings["configured"] or not settings["required"]:
            return True
        return self._show_router_dialog(allow_skip=True)

    def _show_router_dialog(self, *, allow_skip: bool) -> bool:
        ai = self.container.get("ai") if self.container else None
        if ai is None:
            return True
        dialog = RouterDialog(ai, self, allow_skip=allow_skip)
        dialog.exec()
        if dialog.outcome == SKIPPED:
            self._router_skipped = True
            self.statusBar().showMessage("AI router skipped - the assistant stays offline", 6000)
            return True
        if dialog.outcome == CONNECTED:
            self.statusBar().showMessage("AI router connected", 5000)
            return True
        return False

    def _configure_router(self) -> None:
        """Tools > AI router: change the address or key at any time."""
        self._show_router_dialog(allow_skip=False)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        workspace = self.container.get("workspace") if self.container else None
        folders = workspace.recent_folders() if workspace is not None else []
        if not folders:
            self.recent_menu.addAction("(no recent folders)").setEnabled(False)
            return
        for item in folders:
            action = self.recent_menu.addAction(item["name"])
            action.setToolTip(item["path"])
            action.setStatusTip(item["path"])
            action.triggered.connect(lambda _checked=False, p=item["path"]: self._enter_folder(p))

    def _close_folder(self) -> None:
        workspace = self.container.get("workspace") if self.container else None
        if workspace is not None and workspace.project is not None:
            workspace.close_project()
            self.statusBar().showMessage("Folder closed", 3000)

    def _new_project(self) -> None:
        projects = self.container.get("projects") if self.container else None
        if projects is None:
            return
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "New project", "Project name:")
        if not ok or not name.strip():
            return
        directory = QFileDialog.getExistingDirectory(self, "Project folder")
        if not directory:
            return
        try:
            projects.create(name.strip(), directory)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "New project", str(exc))
            return
        self.shell.show_module("projects")

    def _backup_now(self) -> None:
        database = self.container.get("database") if self.container else None
        if database is None:
            return
        try:
            info = database.backup()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Backup", str(exc))
            return
        self.events.publish(Topic.STATUS_MESSAGE, message=f"Backed up to {info['path']}")
        if not self._is_failed("database"):
            self.shell.show_module("database")

    def _integrity_check(self) -> None:
        database = self.container.get("database") if self.container else None
        if database is None:
            return
        try:
            result = database.integrity_check()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Integrity check", str(exc))
            return
        if result["ok"]:
            QMessageBox.information(self, "Integrity check", "Database integrity: OK")
        else:
            QMessageBox.warning(
                self, "Integrity check",
                "Problems found:\n" + "\n".join(result["problems"] + result["foreign_key_violations"]),
            )

    def _rescan_tools(self) -> None:
        settings = self.container.get("settings") if self.container else None
        if settings is None:
            return
        try:
            snapshot = settings.detect_tools()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Tools", str(exc))
            return
        found = sum(1 for info in snapshot.values() if info.get("path"))
        self.events.publish(
            Topic.STATUS_MESSAGE, message=f"Tool scan complete: {found}/{len(snapshot)} available",
        )

    def _about(self) -> None:
        from ecc import __version__

        QMessageBox.about(
            self, "About ECC",
            f"<b>Engineering Command Center {__version__}</b><br><br>"
            "A personal engineering operating environment: IDE, terminal, git, "
            "AI assistant, embedded lab, computer vision, DSA practice, learning "
            "tracker, tasks, notes, database and system monitor - in one window.",
        )

    # ----------------------------------------------------------------- layout
    def _settings_repo(self) -> Any:
        try:
            database = self.container.get("database") if self.container else None
            db = database.database if hasattr(database, "database") else database
            if db is None:
                return None
            from ecc.data.repositories.activity import SettingsRepository

            with db.session() as session:
                return SettingsRepository(session).get_value(LAYOUT_KEY, None)
        except Exception as exc:  # noqa: BLE001
            _log.debug("shell.layout_read_failed error=%s", exc)
            return None

    def _save_settings(self, payload: dict[str, Any]) -> None:
        try:
            database = self.container.get("database") if self.container else None
            db = database.database if hasattr(database, "database") else database
            if db is None:
                return
            from ecc.data.repositories.activity import SettingsRepository

            with db.session() as session:
                SettingsRepository(session).set_value(
                    LAYOUT_KEY, payload, category="ui", description="Main window layout",
                )
        except Exception as exc:  # noqa: BLE001
            _log.debug("shell.layout_save_failed error=%s", exc)

    def _restore_layout(self) -> None:
        saved = self._settings_repo()
        if not isinstance(saved, dict):
            return
        self._restore = saved
        try:
            geometry = saved.get("geometry", "")
            if geometry:
                self.restoreGeometry(bytes.fromhex(geometry))
            if "bottom_visible" in saved:
                self.bottom.setVisible(bool(saved["bottom_visible"]))
            sizes = saved.get("splitter", [])
            if len(sizes) == 2:
                self._split.setSizes([int(s) for s in sizes])
        except (ValueError, TypeError) as exc:
            _log.debug("shell.layout_restore_failed error=%s", exc)

    def save_layout(self) -> None:
        self._save_settings(
            {
                "geometry": bytes(self.saveGeometry().toHex()).decode("ascii"),
                "module": self.shell.current_module(),
                "bottom_visible": self.bottom.isVisible(),
                "splitter": list(self._split.sizes()),
            }
        )

    # ------------------------------------------------------------------ close
    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        try:
            self.save_layout()
        finally:
            self.events.publish(Topic.APP_SHUTDOWN)
            if self.container is not None:
                self.container.stop_all()
        super().closeEvent(event)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)
        self.bottom.dispose()
        # The shell owns the view cache now, so teardown must ask it - reading a
        # window-local dict here would silently dispose nothing and leak every
        # view's bus subscriptions and worker threads.
        for view in self.shell.views.values():
            dispose = getattr(view, "dispose", None)
            if callable(dispose):
                try:
                    dispose()
                except Exception as exc:  # noqa: BLE001 - teardown is best effort
                    _log.debug("shell.dispose_view_failed error=%s", exc)


__all__ = ["LAYOUT_KEY", "MainWindow"]
