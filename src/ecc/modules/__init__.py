"""Feature modules.

Every module follows the same shape::

    my_module/
        __init__.py     # public API, register(service)
        service.py      # headless logic - no Qt widgets allowed
        view.py         # PySide6 widgets - may import Qt freely
        models.py       # module-local dataclasses (not SQLAlchemy)
        constants.py    # ids, labels, icons

The shell discovers modules through the registry below so adding a module is a
one-line change.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModuleSpec:
    """Declarative description of a feature module."""

    id: str
    title: str
    icon: str
    service_factory: str
    view_factory: str
    category: str = "workspace"
    order: int = 50
    description: str = ""
    requires_db: bool = True
    #: False for a module that provides a service but has no sidebar entry.
    #: ``workspace`` is one: the Home dashboard, the status bar and the IDE all
    #: consume its service, but the user reaches those features elsewhere.
    in_sidebar: bool = True

    @property
    def import_path(self) -> str:
        return f"ecc.modules.{self.id}"


#: The canonical module list.  Order controls sidebar order.
MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec("home", "Home", "⌂", "register", "create_view", order=0,
               description="Personal dashboard"),
    ModuleSpec("projects", "Projects", "▣", "register", "create_view", order=1,
               description="Project and workspace management"),
    ModuleSpec("ide", "IDE", "✎", "register", "create_view", order=2,
               description="Code editor, explorer and runner"),
    ModuleSpec("terminal", "Terminal", "▶", "register", "create_view", order=3,
               description="Shell sessions with history"),
    ModuleSpec("git", "Git", "⑂", "register", "create_view", order=4,
               description="Repository client"),
    ModuleSpec("ai", "AI Assistant", "✦", "register", "create_view", order=5,
               description="Context aware engineering assistant"),
    ModuleSpec("embedded", "Embedded", "⛭", "register", "create_view", order=6,
               description="Serial monitor and device dashboard"),
    ModuleSpec("vision", "Computer Vision", "◉", "register", "create_view", order=7,
               description="Capture pipelines and OCR"),
    ModuleSpec("dsa", "DSA", "⧉", "register", "create_view", order=8,
               description="Problem practice and judge"),
    ModuleSpec("learning", "Learning", "✚", "register", "create_view", order=9,
               description="Subjects, study time and goals"),
    ModuleSpec("tasks", "Tasks", "☑", "register", "create_view", order=10,
               description="Task board"),
    ModuleSpec("notes", "Notes", "✎", "register", "create_view", order=11,
               description="Markdown notes"),
    ModuleSpec("database", "Database", "⛁", "register", "create_view", order=12,
               description="Schema browser, backup and integrity"),
    ModuleSpec("monitor", "System Monitor", "◔", "register", "create_view", order=13,
               description="CPU, RAM, disk, network and processes"),
    ModuleSpec("settings", "Settings", "⚙", "register", "create_view", order=14,
               category="system", description="Configuration"),
    # Service-only: the open project, its file tree and recent files.  Home,
    # the IDE and the status bar all read it, so it must be registered, but it
    # has no sidebar entry of its own.
    ModuleSpec("workspace", "Workspace", "", "register", "create_view", order=99,
               description="Open project, file tree and recent files",
               in_sidebar=False),
    # Service-only: writes builds, uploads and AI edits into the open folder's
    # JOURNAL.md.  The user reads it in the IDE's Journal panel.
    ModuleSpec("journal", "Journal", "", "register", "create_view", order=100,
               description="Project journal kept in the folder's JOURNAL.md",
               requires_db=False, in_sidebar=False),
)

#: Modules that get a sidebar row, in order.  Everything in :data:`MODULES` is
#: loaded and registered; this is only the subset the user can click.
SIDEBAR: tuple[ModuleSpec, ...] = tuple(m for m in MODULES if m.in_sidebar)


def get_module(id: str) -> ModuleSpec | None:
    return next((m for m in MODULES if m.id == id), None)


def ids() -> tuple[str, ...]:
    return tuple(m.id for m in MODULES)


__all__ = ["MODULES", "SIDEBAR", "ModuleSpec", "get_module", "ids"]