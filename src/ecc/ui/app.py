"""Application bootstrap: logging, services, theme, main window.

:func:`build_app` wires everything without starting the Qt event loop, so
tests can build the whole application headlessly.  :func:`main` adds argument
parsing and runs the loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ecc.core.config import config_store
from ecc.core.events import EventBus
from ecc.core.logging_setup import attach_event_sink, get_logger, setup_logging
from ecc.core.paths import get_paths
from ecc.core.security import CredentialService
from ecc.core.services import ServiceContainer

_log = get_logger(__name__)


def build_services(events: EventBus | None = None) -> tuple[ServiceContainer, EventBus]:
    """Create the container and register the core (non-module) services.

    Module services are registered afterwards by
    :class:`~ecc.modules.registry.ModuleRegistry` inside :class:`MainWindow`.
    """
    from ecc.data.db import Database
    from ecc.data.migrations import ensure_schema

    events = events or EventBus()
    container = ServiceContainer(events)

    database = Database(get_paths().database_file)
    database.configure_journal()
    # ensure_schema decides whether to create, stamp or upgrade; calling
    # create_all here first would defeat its fast path and break upgrades.
    ensure_schema(database)
    container.register(database, "database", replace=True)
    container.register(CredentialService(), "credentials", replace=True)
    return container, events


def build_app(argv: list[str] | None = None) -> tuple[Any, Any, ServiceContainer, EventBus]:
    """Create the QApplication, the container and the main window."""
    from PySide6.QtWidgets import QApplication

    from ecc.ui.theme import stylesheet
    from ecc.ui.window import MainWindow

    args = parse_args(argv)
    get_paths().ensure()
    setup_logging(level=args.log_level)
    events = EventBus()
    attach_event_sink(events)
    container, events = build_services(events)
    container.start_all()  # starts core services; module services start below

    app = QApplication.instance() or QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    config = config_store.load()
    app.setApplicationName("Engineering Command Center")
    app.setOrganizationName("ECC")
    app.setStyleSheet(stylesheet(config.ui.theme, accent=config.ui.accent))

    # MainWindow loads every module (registering their services) and builds
    # their views; only then is everything started.
    window = MainWindow(container, events)
    container.start_all()

    import os

    initial = os.environ.pop("ECC_OPEN_PROJECT", "")
    if initial:
        _open_initial_project(container, initial)

    window.show()
    # Pre-build the remaining module views after the window is on screen, so
    # start-up is fast but later navigation is instant.
    window.warm_views()
    _log.info("app.started")
    return app, window, container, events


def _open_initial_project(container: ServiceContainer, root: str) -> None:
    """Open the ``--project`` folder passed on the command line."""
    from ecc.data.repositories import ProjectRepository

    projects = container.get("projects")
    try:
        if projects is not None:
            existing: Any = None
            database = container.get("database")
            db = database.database if hasattr(database, "database") else database
            if db is not None:
                with db.session() as session:
                    existing = ProjectRepository(session).by_path(root)
            if existing is not None:
                projects.open(existing.id)
            else:
                projects.create(Path(root).name, root)
        else:
            workspace = container.get("workspace")
            if workspace is not None:
                workspace.create_project(Path(root).name, root)
    except Exception as exc:  # noqa: BLE001 - a bad --project must not kill boot
        _log.warning("app.open_project_failed path=%s error=%s", root, exc)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ecc", description="Engineering Command Center")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--profile", default=None, help="Configuration profile (ECC_PROFILE)")
    parser.add_argument("--project", default=None, help="Open this project folder on start")
    args = parser.parse_args(argv)
    if args.profile:
        import os

        os.environ["ECC_PROFILE"] = args.profile
    return args


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``ecc`` console script."""
    args = parse_args(argv)
    if args.project:
        import os

        os.environ["ECC_OPEN_PROJECT"] = str(Path(args.project).expanduser().resolve())
    app, window, _container, _events = build_app(argv if argv is None else [])
    return int(app.exec())


__all__ = ["build_app", "build_services", "main", "parse_args"]
