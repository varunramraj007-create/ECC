"""Embedded module: serial ports, a monitor, and a live device dashboard.

Three pieces, following the shape every ECC module has:

* :mod:`.serial` - port discovery, a thread-safe :class:`SerialSession`, line
  framing, numeric parsing and a :data:`BOARDS` knowledge base.  No Qt, no
  database.
* :mod:`.service` - :class:`~ecc.modules.embedded.service.EmbeddedService`, the
  headless backend: connect/disconnect, per-port reader threads, log
  persistence, numeric channels and plot sampling.  **No Qt widgets.**
* :mod:`.view` - :class:`~ecc.modules.embedded.view.EmbeddedWidget` and friends.

``pyserial`` is an optional import: without it the service still starts, still
scans (finding nothing) and explains exactly what to install, instead of
refusing to import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ecc.core.events import EventBus

from .serial import (
    BOARD_ALIASES,
    BOARDS,
    BOARDS_BY_KEY,
    BOARDS_BY_NAME,
    BOARDS_BY_USB,
    BOARDS_BY_USB_ANY,
    COMMON_BAUDS,
    HAVE_PYSERIAL,
    MAX_LINE_BYTES,
    BoardInfo,
    LineFramer,
    NumericParser,
    PortInfo,
    SerialSession,
    SerialStats,
    board_list,
    bridge_for,
    default_baud_for,
    detect_level,
    get_board,
    identify_board,
    identify_port,
    list_serial_ports,
    resolve_port,
)
from .service import ChannelSample, EmbeddedService

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .view import (
        ChannelPlot,
        ChannelTable,
        DeviceCard,
        DeviceDashboard,
        DeviceListWidget,
        EmbeddedWidget,
        LogView,
        SerialMonitor,
    )

MODULE_ID = "embedded"
MODULE_TITLE = "Embedded"


def register(container: Any, events: EventBus) -> EmbeddedService:
    """Create the service and register it under ``"embedded"``."""
    service = EmbeddedService(container, events)
    container.register(service, MODULE_ID, replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> EmbeddedWidget:
    """Create the module's main widget (:class:`~.view.EmbeddedWidget`)."""
    from .view import EmbeddedWidget

    return EmbeddedWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the widget classes lazily (PEP 562).

    ``view`` imports PySide6, so importing ``ecc.modules.embedded`` - and using
    the service headlessly - must not require a Qt display.
    """
    widgets = {
        "ChannelPlot",
        "ChannelTable",
        "DeviceCard",
        "DeviceDashboard",
        "DeviceListWidget",
        "EmbeddedWidget",
        "LogView",
        "SerialMonitor",
    }
    if name in widgets:
        from . import view

        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BOARD_ALIASES",
    "BOARDS",
    "BOARDS_BY_KEY",
    "BOARDS_BY_NAME",
    "BOARDS_BY_USB",
    "BOARDS_BY_USB_ANY",
    "COMMON_BAUDS",
    "HAVE_PYSERIAL",
    "MAX_LINE_BYTES",
    "MODULE_ID",
    "MODULE_TITLE",
    "BoardInfo",
    "ChannelPlot",
    "ChannelSample",
    "ChannelTable",
    "DeviceCard",
    "DeviceDashboard",
    "DeviceListWidget",
    "EmbeddedService",
    "EmbeddedWidget",
    "LineFramer",
    "LogView",
    "NumericParser",
    "PortInfo",
    "SerialMonitor",
    "SerialSession",
    "SerialStats",
    "board_list",
    "bridge_for",
    "create_view",
    "default_baud_for",
    "detect_level",
    "get_board",
    "identify_board",
    "identify_port",
    "list_serial_ports",
    "register",
    "resolve_port",
]