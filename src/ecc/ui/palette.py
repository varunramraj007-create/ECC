"""Command palette: fuzzy search over every registered command (Ctrl+Shift+P).

The palette reads from the process-wide :data:`~ecc.core.command.commands`
registry, so any module can add entries without touching the shell.  The shell
adds one ``Go to <module>`` command per module plus global commands (toggle
panels, backup, new project…) at start-up.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from ecc.core.command import commands
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)


class CommandPalette(QDialog):
    """Filter-as-you-type dialog; Enter invokes the top enabled command."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command palette")
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setMinimumHeight(380)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Type a command…")
        self.input.textChanged.connect(self._refilter)
        self.input.returnPressed.connect(self._invoke_current)

        self.results = QListWidget()
        self.results.itemActivated.connect(lambda _item: self._invoke_current())
        self.results.itemDoubleClicked.connect(lambda _item: self._invoke_current())

        hint = QLabel("↑↓ to move, Enter to run, Esc to close")
        hint.setStyleSheet("color: #8b93a5;")

        layout = QVBoxLayout(self)
        layout.addWidget(self.input)
        layout.addWidget(self.results, 1)
        layout.addWidget(hint)
        self._refilter("")

    def _refilter(self, query: str) -> None:
        self.results.clear()
        for match in commands.search(query):
            command = match.command
            label = match.label
            if command.shortcut:
                label += f"   [{command.shortcut}]"
            if not command.is_enabled():
                label += " (unavailable)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, command.id)
            if not command.is_enabled():
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.results.addItem(item)
        if self.results.count():
            self.results.setCurrentRow(0)

    def _invoke_current(self) -> None:
        item = self.results.currentItem()
        if item is None:
            return
        command_id = item.data(Qt.ItemDataRole.UserRole)
        command = commands.get(command_id)
        if command is None or not command.is_enabled():
            return
        self.accept()
        try:
            commands.invoke(command_id)
        except Exception as exc:  # noqa: BLE001 - a failing command must not kill the shell
            _log.exception("palette.invoke_failed id=%s", command_id, exc_info=exc)

    @classmethod
    def open(cls, parent: Any = None) -> None:
        dialog = cls(parent)
        dialog.exec()


__all__ = ["CommandPalette"]
