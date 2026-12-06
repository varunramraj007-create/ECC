"""Logging configuration for ECC.

* One rotating file log per profile in ``<ECC_HOME>/logs``.
* Optional live mirroring into the shell's "Logs" bottom panel through the
  event bus (so the UI never imports ``logging`` directly).
* ``logging_everything`` returns a context manager that captures every record
  and re-emits it as an ``ECC_LOG`` event for the log viewer.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
from pathlib import Path
from typing import Any

from ecc.core.paths import get_paths

_configured = False
_lock = threading.Lock()
_sink: LogEventSink | None = None

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)-38s %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class LogEventSink(logging.Handler):
    """Forward formatted log records to subscribers as events."""

    def __init__(self, bus: Any, level: int = logging.INFO, max_queue: int = 1000) -> None:
        super().__init__(level=level)
        self._bus = bus
        self._max_queue = max_queue
        self.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
            exc_text = None
            if record.exc_info:
                # formatException lives on Formatter, not Handler.
                if self.formatter is not None:
                    exc_text = self.formatter.formatException(record.exc_info)
                else:
                    import traceback

                    exc_text = "".join(traceback.format_exception(*record.exc_info))
            self._bus.publish(
                "log.record",
                level=record.levelname,
                levelno=record.levelno,
                logger=record.name,
                message=record.message if record.exc_info else message,
                traceback=exc_text,
                time=record.created,
                thread=record.threadName,
            )
        except Exception:  # pragma: no cover - never let logging break the app
            self.handleError(record)


def setup_logging(
    *,
    level: int | str = logging.INFO,
    log_file: Path | None = None,
    console: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
    force: bool = False,
) -> logging.Logger:
    """Configure the root ``ecc`` logger.  Safe to call more than once."""
    global _configured
    with _lock:
        root = logging.getLogger("ecc")
        if _configured and not force:
            return root
        for handler in list(root.handlers):
            root.removeHandler(handler)
            handler.close()

        root.setLevel(level)
        root.propagate = False
        formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

        path = log_file or get_paths().logs_dir / "ecc.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
        except OSError:  # pragma: no cover - read-only volume
            pass

        if console:
            stream = logging.StreamHandler(sys.stderr)
            stream.setFormatter(formatter)
            root.addHandler(stream)

        _configured = True
        return root


def attach_event_sink(bus: Any, level: int = logging.INFO) -> LogEventSink:
    """Mirror log records into *bus* so the UI log panel can render them."""
    global _sink
    with _lock:
        if _sink is not None:
            _sink.close()
            logging.getLogger("ecc").removeHandler(_sink)
        _sink = LogEventSink(bus, level=level)
        logging.getLogger("ecc").addHandler(_sink)
        return _sink


def detach_event_sink() -> None:
    global _sink
    with _lock:
        if _sink is not None:
            logging.getLogger("ecc").removeHandler(_sink)
            _sink.close()
            _sink = None


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger (``ecc.<name>``)."""
    if name == "ecc" or name.startswith("ecc."):
        return logging.getLogger(name)
    return logging.getLogger(f"ecc.{name}")


def set_level(level: int | str) -> None:
    logging.getLogger("ecc").setLevel(level)


def current_level() -> str:
    return logging.getLevelName(logging.getLogger("ecc").level)


def redact(text: str, secrets: list[str] | None = None) -> str:
    """Strip obvious credentials from text before it is logged or stored."""
    import re

    patterns = [
        (re.compile(r"(gh[pousr]_[A-Za-z0-9]{16,})"), "***"),
        (re.compile(r"(sk-[A-Za-z0-9\-_]{16,})"), "***"),
        (re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"), "***"),
        (re.compile(r"://([^:/\s]+):([^@/\s]+)@"), r"://\1:***@"),
        (re.compile(r"(?i)(password|passwd|secret|api[_-]?key|token)\s*[=:]\s*(\S+)"), r"\1=***"),
        (re.compile(r"(?i)(Authorization:\s*(?:Bearer|Basic)\s+)(\S+)"), r"\1***"),
    ]
    for secret in secrets or ():
        if secret and len(secret) > 6:
            text = text.replace(secret, "***")
    for pattern, replacement in patterns:
        text = pattern.sub(replacement, text)
    return text