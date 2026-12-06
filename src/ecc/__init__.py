"""Engineering Command Center (ECC).

A modular desktop application that acts as a personal engineering operating
environment: IDE, terminal, Git client, AI assistant, embedded lab, CV lab,
DSA platform, LMS, task tracker, notes, local database and system monitor.

The package is organised as a small internal monorepo:

``ecc.core``
    Cross cutting infrastructure: configuration, logging, the event bus, the
    service registry and Qt helpers.  Nothing here may import from
    ``ecc.modules`` or ``ecc.ui``.
``ecc.data``
    SQLAlchemy models, session management, migrations and repositories.
``ecc.modules``
    Feature subsystems.  Each module owns a *service* (headless, testable) and
    a *view* (PySide6 widgets).  Services never import Qt widgets.
``ecc.ui``
    The application shell: sidebar, workspace, bottom panel, command palette.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]