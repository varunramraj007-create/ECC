"""Colours, editor constants and small Qt helpers shared by the IDE widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPixmap,
)

from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)


#: Milliseconds between external-change polls.
WATCH_INTERVAL_MS = 2000


#: Character -> closing character for the auto-close pairs.
OPEN_PAIRS = {"(": ")", "[": "]", "{": "}", '"': '"', "'": "'", "`": "`"}


#: Trailing characters that earn an extra indent level on Return.
INDENT_TRIGGERS = (":", "{", "[", "(")


#: Paragraph separator Qt puts in ``QTextCursor.selectedText``.
PARAGRAPH_SEPARATOR = " "


GUTTER_BG = "#21252b"


GUTTER_FG = "#5c6370"


CURRENT_LINE_BG = "#2c313a"


BRACKET_FG = "#e5c07b"


MODIFIED_DOT = "#e5c07b"


def _qcolor(value: str, fallback: str = "#abb2bf") -> QColor:
    colour = QColor(value)
    return colour if colour.isValid() else QColor(fallback)


def _dot_icon(colour: str, size: int = 8) -> QIcon:
    """A small filled circle - the classic "this tab is dirty" marker."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_qcolor(colour))
    painter.drawEllipse(0, 0, size - 1, size - 1)
    painter.end()
    return QIcon(pixmap)


def _error(banner: str) -> None:
    """Surface a service failure without letting the exception reach Qt."""
    _log.error("ide.ui_error message=%s", banner)
