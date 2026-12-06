"""Qt helpers shared by every view.

Kept free of application logic on purpose - this is glue code: signals that must
be emitted on the GUI thread, debouncers, icon resolution and a safe
"invoke on main thread" helper.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, TypeVar

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QAction, QColor, QFont, QFontDatabase, QIcon, QPainter, QPixmap

T = TypeVar("T")

_is_gui_thread_cache: int | None = None


def is_gui_thread() -> bool:
    """True when called from Qt's main thread."""
    global _is_gui_thread_cache
    from PySide6.QtCore import QThread

    current = QThread.currentThread()
    app = _app_instance()
    if app is None:
        return True
    return current is app.thread()


def _app_instance() -> Any:
    from PySide6.QtWidgets import QApplication

    return QApplication.instance()


class _CallEvent(QEvent):
    """Custom event carrying a callable to run on the GUI thread."""

    def __init__(self, fn: Callable[[], None]) -> None:
        super().__init__(QEvent.Type.User + 1)
        self.fn = fn


class _CallEventHandler(QObject):
    """Lives in the GUI thread; executes posted callables in arrival order."""

    def event(self, event: QEvent) -> bool:
        if isinstance(event, _CallEvent):
            try:
                event.fn()
            except Exception:  # noqa: BLE001 - a bad callback must not kill the loop
                from ecc.core.logging_setup import get_logger  # noqa: PLC0415 - avoid import cycles

                get_logger(__name__).exception("qt.posted_callback_failed fn=%r", event.fn)
            return True
        return super().event(event)


_gui_dispatcher: _CallEventHandler | None = None


def _dispatcher() -> _CallEventHandler | None:
    """Return the process-wide dispatcher, created on first GUI thread use."""
    global _gui_dispatcher
    if _gui_dispatcher is None and is_gui_thread():
        _gui_dispatcher = _CallEventHandler()
    return _gui_dispatcher


def run_on_gui_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Schedule ``fn(*args, **kwargs)`` on the GUI thread, fire and forget."""
    if is_gui_thread():
        fn(*args, **kwargs)
        return
    target = _dispatcher()
    if target is None:  # no Qt app yet - run inline
        fn(*args, **kwargs)
        return
    from PySide6.QtCore import QCoreApplication

    QCoreApplication.postEvent(target, _CallEvent(lambda: fn(*args, **kwargs)))


def gui_thread(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator: marshal the call onto the GUI thread if needed.

    Returns the function's result when called from the GUI thread.  From a
    worker thread it is fire-and-forget (use :func:`run_on_gui_thread`
    explicitly for the same behaviour).
    """

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if is_gui_thread():
            return fn(*args, **kwargs)
        run_on_gui_thread(fn, *args, **kwargs)
        return None

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


class Signaller(QObject):
    """A generic ``Signal(object)`` used to hop from worker threads to Qt."""

    fired = Signal(object)

    def emit(self, payload: Any = None) -> None:  # noqa: D102
        self.fired.emit(payload)


class Debouncer(QObject):
    """Call ``fn`` only after *delay* ms of quiet."""

    def __init__(self, delay_ms: int, fn: Callable[..., Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay_ms)
        self._timer.timeout.connect(lambda: fn())
        self._fn = fn

    def trigger(self) -> None:
        self._timer.start()

    def flush(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self._fn()

    def cancel(self) -> None:
        self._timer.stop()

    def set_delay(self, delay_ms: int) -> None:
        self._timer.setInterval(delay_ms)


class Throttle(QObject):
    """At most one call per *interval* ms (leading edge)."""

    def __init__(self, interval_ms: int, fn: Callable[..., Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._interval = interval_ms
        self._last = 0.0
        self._pending: QTimer | None = None

    def __call__(self, *args: Any) -> None:
        import time

        now = time.monotonic()
        if (now - self._last) * 1000 >= self._interval:
            self._last = now
            self._fn(*args)
        elif self._pending is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(int(self._interval - (now - self._last) * 1000))

            def fire() -> None:
                self._last = time.monotonic()
                timer.stop()
                timer.deleteLater()
                self._pending = None
                self._fn(*args)

            timer.timeout.connect(fire)
            timer.start()
            self._pending = timer


def _safe_emit(signal: Any, *args: Any) -> None:
    """Emit a Qt signal, ignoring teardown races.

    Workers routinely outlive the widgets that started them during shutdown;
    a ``RuntimeError: Signal source has been deleted`` must not print a
    traceback for what is a normal race.
    """
    import contextlib

    with contextlib.suppress(RuntimeError, ReferenceError):
        signal.emit(*args)


class WorkerSignals(QObject):
    finished = Signal()
    error = Signal(str)
    result = Signal(object)
    progress = Signal(int, int)


class Worker(QRunnable):
    """Run a callable off the GUI thread, delivering results as signals.

    If *fn* declares a ``progress`` keyword parameter, ECC injects a
    ``progress(done, total)`` callback so long operations can report status::

        def build_index(self, files, progress):
            for i, f in enumerate(files, 1):
                self._index(f)
                progress(i, len(files))
    """

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:  # noqa: D102 - QRunnable entry point
        import inspect

        try:
            kwargs = dict(self.kwargs)
            if "progress" in inspect.signature(self.fn).parameters:
                kwargs["progress"] = self.signals.progress.emit
            result = self.fn(*self.args, **kwargs)
            _safe_emit(self.signals.result, result)
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI as a signal
            _safe_emit(self.signals.error, f"{type(exc).__name__}: {exc}")
        finally:
            _safe_emit(self.signals.finished)

    def start(self) -> Worker:
        """Submit to the global thread pool and return ``self``."""
        QThreadPool.globalInstance().start(self)
        return self


# --------------------------------------------------------------------- fonts

def monospace_families() -> list[str]:
    preferred = [
        "Cascadia Code", "Cascadia Mono", "JetBrains Mono", "Fira Code",
        "Source Code Pro", "Consolas", "Menlo", "DejaVu Sans Mono",
        "Ubuntu Mono", "Courier New",
    ]
    available = set(QFontDatabase.families())
    return [f for f in preferred if f in available] or ["monospace"]


def code_font(size: int = 13, family: str = "") -> QFont:
    font = QFont(family or (monospace_families() or ["monospace"])[0])
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(max(6, size))
    font.setFixedPitch(True)
    return font


def ui_font(size: int = 10, family: str = "Segoe UI") -> QFont:
    font = QFont(family)
    font.setPointSize(max(6, size))
    return font


# --------------------------------------------------------------------- icons

def icon(name: str, color: str = "", size: int = 16) -> QIcon:
    """Resolve a themed icon, falling back to a drawn placeholder glyph.

    PySide6 6.11 removed ``QIcon.theme()`` in favour of ``QIcon.ThemeIcon``;
    both spellings are handled so the app runs on 6.6 through 6.11+.
    """
    candidate = _theme_icon(name)
    if not candidate.isNull():
        if color:
            tinted = candidate.pixmap(size, size)
            painter = QPainter(tinted)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fill(tinted.rect(), QColor(color))
            painter.end()
            return QIcon(tinted)
        return candidate
    return glyph_icon(name, color=color, size=size)


def _theme_icon(name: str) -> QIcon:
    """Look *name* up in the platform icon theme, or return a null QIcon."""
    theme_cls = getattr(QIcon, "ThemeIcon", None)
    if theme_cls is not None and getattr(QIcon, "fromTheme", None) is not None:
        for enum_name in ("Any", "File", "Folder", "Document", "Application"):
            enum_value = getattr(theme_cls, enum_name, None)
            if enum_value is not None:
                candidate = QIcon.fromTheme(name, enum_value)
                if not candidate.isNull():
                    return candidate
    legacy = getattr(QIcon, "theme", None)  # PySide6 < 6.11
    if callable(legacy):
        candidate = legacy().icon(name)
        if not candidate.isNull():
            return candidate
    return QIcon()


def glyph_icon(glyph: str, *, color: str = "#c8d0dc", size: int = 16) -> QIcon:
    """Draw a text glyph into a pixmap; gives every module a consistent look."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QColor(color))
    font = QFont()
    font.setPixelSize(int(size * 0.8))
    painter.setFont(font)
    painter.drawText(QRect(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, glyph)
    painter.end()
    return QIcon(pixmap)


def color_icon(color: str, size: int = 12) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(color))
    return QIcon(pixmap)


def make_action(
    text: str,
    handler: Callable[[], Any],
    *,
    shortcut: str = "",
    icon_name: str = "",
    parent: QObject | None = None,
    checkable: bool = False,
    checked: bool = False,
    tip: str = "",
) -> QAction:
    action = QAction(text, parent)
    action.triggered.connect(lambda checked=False: handler())  # type: ignore[misc]
    if shortcut:
        action.setShortcut(shortcut)
    if icon_name:
        action.setIcon(icon(icon_name))
    action.setCheckable(checkable)
    action.setChecked(checked)
    if tip:
        action.setToolTip(tip)
        action.setStatusTip(tip)
    return action


def separator(parent: QObject | None = None) -> QAction:
    action = QAction("", parent)
    action.setSeparator(True)
    return action


def dock_area(name: str) -> Qt.DockWidgetArea:
    return {
        "left": Qt.DockWidgetArea.LeftDockWidgetArea,
        "right": Qt.DockWidgetArea.RightDockWidgetArea,
        "top": Qt.DockWidgetArea.TopDockWidgetArea,
        "bottom": Qt.DockWidgetArea.BottomDockWidgetArea,
    }.get(name.lower(), Qt.DockWidgetArea.BottomDockWidgetArea)


def drop_subscriptions(subs: list[Any]) -> None:
    """Unsubscribe every subscription, best effort, then clear the list.

    Teardown must never raise - a widget being destroyed while the bus is busy
    is normal.  Centralised here so views don't repeat the pattern (and so
    lint rules about ``try/except/pass`` stay satisfied in one place).
    """
    from ecc.core.logging_setup import get_logger  # noqa: PLC0415 - avoid import cycles

    for sub in subs:
        try:
            sub.unsubscribe()
        except Exception as exc:  # noqa: BLE001 - teardown is best effort
            get_logger(__name__).debug("drop_subscriptions.failed error=%s", exc)
    subs.clear()


def ensure_visible(widget: QObject) -> None:
    """Bring a widget to the front / show it if hidden."""
    show = getattr(widget, "show", None)
    if callable(show):
        show()
    raise_ = getattr(widget, "raise_", None)
    if callable(raise_):
        raise_()


def app_name() -> str:
    return "Engineering Command Center"


def platform_shell_default() -> str:
    if sys.platform.startswith("win"):
        return "powershell"
    return "bash"


def elide(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def cursor_position_to_offset(line: int, column: int, line_lengths: list[int]) -> int:
    return sum(line_lengths[: max(line - 1, 0)]) + max(column - 1, 0)


def offset_to_cursor_position(offset: int, line_lengths: list[int]) -> QPoint:
    remaining = max(offset, 0)
    for index, length in enumerate(line_lengths, start=1):
        if remaining <= length:
            return QPoint(remaining, index)
        remaining -= length + 1
    return QPoint(remaining, max(len(line_lengths), 1))