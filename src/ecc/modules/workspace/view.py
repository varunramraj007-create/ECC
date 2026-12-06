"""Workspace widgets: a status bar showing the active project and file.

Kept deliberately small - the workspace module owns session *state*, and the
only thing it needs to render is that state.  Everything richer (file trees,
tabs) lives in the IDE module and reads from :class:`WorkspaceService`.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import drop_subscriptions

_log = get_logger(__name__)


class WorkspaceStatusBar(QWidget):
    """One-line summary: ``project name — focused file``.

    Updates itself from the event bus so the shell can drop it into the main
    status bar without wiring anything.
    """

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.events = events
        self._subs: list[Any] = []

        self.project_label = QLabel("No project")
        self.project_label.setObjectName("workspaceProject")
        self.file_label = QLabel("")
        self.file_label.setObjectName("workspaceFile")
        self.file_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 6, 0)
        layout.setSpacing(8)
        layout.addWidget(self.project_label)
        layout.addWidget(self.file_label)
        layout.addStretch(1)

        for topic in (
            Topic.PROJECT_OPENED,
            Topic.PROJECT_CLOSED,
            Topic.PROJECT_CHANGED,
            Topic.FILE_OPENED,
            Topic.FILE_CLOSED,
            Topic.FILE_SAVED,
        ):
            self._subs.append(events.subscribe(topic, self._refresh))
        self._refresh(None)

    # ------------------------------------------------------------- internals
    def _service(self) -> Any:
        return self.container.get("workspace") if self.container else None

    def _refresh(self, _event: Any) -> None:
        service = self._service()
        if service is None:
            return
        try:
            project = service.project
            if project is None:
                self.project_label.setText("No project")
            else:
                root = getattr(project, "root_path", "")
                self.project_label.setText(f"{project.name}  ({root})" if root else project.name)
            focused = service.focused_file
            if focused is None:
                self.file_label.setText("")
            else:
                dirty = " ●" if focused.is_dirty else ""
                self.file_label.setText(f"{focused.path.name}{dirty}")
        except Exception as exc:  # noqa: BLE001 - status text must never crash the shell
            _log.debug("workspace.status_refresh_failed error=%s", exc)

    def refresh(self) -> None:
        """Re-read the service state immediately (used by tests)."""
        self._refresh(None)

    def dispose(self) -> None:
        drop_subscriptions(self._subs)


__all__ = ["WorkspaceStatusBar"]
