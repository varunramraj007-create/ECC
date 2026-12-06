"""Serial port discovery, line framing and numeric parsing.

No Qt here - everything in this file is usable from a script, a worker thread or
a test.

Four independent pieces:

* :class:`PortInfo` / :func:`list_serial_ports` - enumerate the machine's serial
  ports.  ``pyserial`` does the real work; on Windows a short sweep of the
  standard ``COM`` names is added because ``list_ports`` misses a device whose
  driver only registers a friendly name.
* :class:`SerialSession` - a thread-safe wrapper around ``serial.Serial`` with a
  non-blocking ``read_lines`` pump and a listener hook.
* :class:`LineFramer` - turn a byte stream into whole lines (partial reads,
  ``\\r\\n`` and lone ``\\r``, with a bounded buffer so a babbling device cannot
  grow the process).
* :class:`NumericParser` - pull named channels out of the text a microcontroller
  prints (``temp=23.4``, ``ADC(0): 512``, ``[humidity] 45.2 %``, JSON lines).
* :data:`BOARDS` - a small offline knowledge base of dev boards (VID/PID and
  upload/serial notes) so a connected port can be named without hardware access.

``pyserial`` is an optional import: if it is missing, :func:`list_serial_ports`
returns ``[]`` and :meth:`SerialSession.open` raises a :class:`DeviceError`
saying exactly that, rather than an ``ImportError`` at module import time.
"""

from __future__ import annotations

import errno
import json
import os
import platform
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ecc.core.errors import DeviceError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

try:  # pragma: no cover - depends on the install
    import serial as pyserial
    from serial.tools import list_ports as pyserial_list_ports
except Exception as exc:  # noqa: BLE001 - any import problem means "no pyserial"
    pyserial = None  # type: ignore[assignment]
    pyserial_list_ports = None  # type: ignore[assignment]
    _log.debug("embedded.pyserial_unavailable error=%s", exc)

#: True when ``pyserial`` could be imported.
HAVE_PYSERIAL = pyserial is not None

#: Bytes a device may send without a newline before the framer gives up.
MAX_LINE_BYTES = 4096

#: Baud rates offered by the monitor UI and the ``set_baud`` shortcut list.
COMMON_BAUDS: tuple[int, ...] = (
    300, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 74880,
    115200, 230400, 250000, 460800, 500000, 921600, 1000000,
)

#: Windows port names probed in addition to what ``list_ports`` reports.
WINDOWS_PROBE_PORTS: tuple[str, ...] = tuple(f"COM{i}" for i in range(1, 21))

_PYSERIAL_HINT = (
    "pyserial is required for serial access - install it with "
    "`pip install pyserial`"
)


# ======================================================================== ports


@dataclass(frozen=True)
class PortInfo:
    """One serial port as the OS describes it."""

    port: str
    description: str = ""
    vid: str = ""
    pid: str = ""
    serial: str = ""
    manufacturer: str = ""

    @property
    def label(self) -> str:
        """A combo-box label: ``"COM3 - USB Serial (10C4:EA60)"``."""
        parts = [self.port]
        if self.description:
            parts.append(self.description)
        if self.vid and self.pid:
            parts.append(f"({self.vid}:{self.pid})")
        return " - ".join(parts)

    @property
    def usb_id(self) -> str:
        """``"10C4:EA60"`` or ``""`` when the port is not a USB device."""
        return f"{self.vid}:{self.pid}" if self.vid and self.pid else ""

    @property
    def is_bluetooth(self) -> bool:
        return "bluetooth" in (self.description or "").lower()

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "description": self.description,
            "vid": self.vid,
            "pid": self.pid,
            "serial": self.serial,
            "manufacturer": self.manufacturer,
        }


def _fmt_usb(value: Any) -> str:
    """Format a pyserial VID/PID as the canonical uppercase 4-digit hex."""
    if value in (None, ""):
        return ""
    try:
        return f"{int(value):04X}"
    except (TypeError, ValueError):
        text = str(value).strip().lower()
        if text.startswith("0x"):
            try:
                return f"{int(text, 16):04X}"
            except ValueError:
                return text.upper()
        return text.upper()


def list_serial_ports(*, include_bluetooth: bool = False) -> list[PortInfo]:
    """Every serial port this machine currently exposes.

    Never raises: a missing ``pyserial`` or an unreadable registry yields an
    empty list, because port discovery runs on a background thread during a
    periodic re-scan and must not be able to break the app.
    """
    if pyserial_list_ports is None:
        _log.debug("embedded.port_scan_skipped reason=pyserial_missing")
        return []

    found: dict[str, PortInfo] = {}
    #: Every port pyserial reported, *including* ones filtered out below.
    enumerated: set[str] = set()
    try:
        raw_ports = list(pyserial_list_ports.comports())
    except Exception as exc:  # noqa: BLE001 - an unreadable registry is not fatal
        _log.warning("embedded.port_scan_failed error=%s", exc)
        return []

    for entry in raw_ports:
        info = PortInfo(
            port=str(entry.device),
            description=str(getattr(entry, "description", "") or ""),
            vid=_fmt_usb(getattr(entry, "vid", None)),
            pid=_fmt_usb(getattr(entry, "pid", None)),
            serial=str(getattr(entry, "serial_number", "") or ""),
            manufacturer=str(getattr(entry, "manufacturer", "") or ""),
        )
        enumerated.add(info.port)
        if info.is_bluetooth and not include_bluetooth:
            continue
        found[info.port] = info

    # Only probe names pyserial did not report at all.  Probing a port it
    # *did* report - e.g. a Bluetooth link filtered out above - both undoes
    # the filter and can stall for ~10 s while Windows tries to connect.
    for name in _extra_platform_ports(skip=enumerated):
        if name in found:
            continue
        found[name] = PortInfo(port=name, description="Probed port")

    return sorted(found.values(), key=lambda info: _port_sort_key(info.port))


def _extra_platform_ports(skip: Iterable[str] = ()) -> Iterable[str]:
    """Ports to probe that ``list_ports`` may have missed.

    On Windows a driver that registers only a friendly name never appears in the
    pyserial enumeration, so ``\\.\\COMn`` is stat-ed directly.  Nothing is
    opened here - a probe must not claim the port from another application.
    """
    if platform.system() != "Windows":
        return ()
    found: list[str] = []
    skipped = set(skip)
    for name in WINDOWS_PROBE_PORTS:
        if name in skipped:
            continue
        try:
            if os.path.exists(f"\\\\.\\{name}"):
                found.append(name)
        except OSError:  # pragma: no cover - defensive
            continue
    return found


def _port_sort_key(port: str) -> tuple[int, int, str]:
    """Sort ``COM10`` after ``COM9`` rather than before it."""
    match = re.match(r"^([^0-9]*)(\d+)(.*)$", port)
    if not match:
        return (1, 0, port)
    return (0, int(match.group(2)), port)


def resolve_port(port: str | None, *, fallback: str = "") -> str:
    """Normalise a port name, falling back to the configured default.

    Accepts ``"com3"``, ``"\\\\.\\COM3"`` and ``"/dev/ttyUSB0"``.
    """
    text = (port or "").strip()
    if not text:
        text = (fallback or "").strip()
    if text.startswith("\\\\.\\"):
        text = text[4:]
    return text


def _normalize(text: str) -> str:
    """Lower-case and flatten separators so ``"ESP32-S3"`` matches ``"esp32 s3"``."""
    return re.sub(r"[\s_\-]+", " ", str(text).strip().lower()).strip()


# ====================================================================== framing


class LineFramer:
    """Reassemble a byte stream into complete lines.

    Handles the three things that break a naive ``split(b"\\n")``:

    * **partial reads** - bytes are buffered until a newline arrives;
    * **line endings** - ``\\r\\n``, a bare ``\\n`` and a bare ``\\r`` all end a
      line, and the terminator is stripped;
    * **a device that never sends a newline** - the buffer is capped at
      :data:`MAX_LINE_BYTES`; overflow is emitted as a garbage line and the
      buffer is dropped, so a wedged board cannot exhaust memory.
    """

    def __init__(self, *, encoding: str = "utf-8", max_line: int = MAX_LINE_BYTES,
                 errors: str = "replace") -> None:
        self.encoding = encoding
        self.max_line = max(int(max_line), 64)
        self.errors = errors
        self._buffer = bytearray()
        self.dropped_bytes = 0
        self.dropped_lines = 0
        self._saw_cr = False

    # ------------------------------------------------------------------ feed
    def feed(self, data: bytes | str) -> list[str]:
        """Add bytes to the buffer and return every line that completed."""
        if not data:
            return []
        if isinstance(data, str):
            data = data.encode(self.encoding, self.errors)

        out: list[str] = []
        for byte in data:
            char = bytes((byte,))
            if self._saw_cr:
                self._saw_cr = False
                if byte == 0x0A:  # the LF of a CRLF pair - already ended
                    continue
            if byte == 0x0A:
                out.append(self._take())
            elif byte == 0x0D:
                self._saw_cr = True
                out.append(self._take())
            else:
                self._buffer.extend(char)
                if len(self._buffer) > self.max_line:
                    out.append(self._take(garbage=True))
        return out

    def flush(self) -> list[str]:
        """Return whatever is buffered as a final (unterminated) line."""
        self._saw_cr = False
        return [self._take()] if self._buffer else []

    def reset(self) -> None:
        """Drop the buffer - used when a session reopens or a device resets."""
        self._buffer.clear()
        self._saw_cr = False
        self.dropped_bytes = 0
        self.dropped_lines = 0

    @property
    def pending(self) -> int:
        return len(self._buffer)

    # ------------------------------------------------------------- internals
    def _take(self, *, garbage: bool = False) -> str:
        raw = bytes(self._buffer)
        self._buffer.clear()
        if garbage:
            self.dropped_bytes += len(raw)
            self.dropped_lines += 1
            return raw.decode(self.encoding, "replace").rstrip()
        return raw.decode(self.encoding, self.errors).rstrip("\r\n\x00")


# ==================================================================== parsing


_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class NumericParser:
    """Extract named numeric channels from a serial text line.

    Recognised shapes, all of which appear in real firmware output::

        temp=23.4 humidity=45.2          key = value
        ADC(0): 512 ADC(1): 509            indexed channel
        [humidity] 45.2 %                  bracketed channel with unit
        pressure: 1013.2 hPa               colon separated
        {"temp": 23.4, "adc": 512}         one JSON object per line

    ``parse`` returns ``{name: value}``; names are lower-cased, spaces and
    dashes become underscores, and an indexed channel becomes ``adc_0``.  JSON
    values are flattened with ``_`` separators (``{"dht": {"t": 23.4}}`` gives
    ``dht_t``), and booleans are ignored because ``True`` is not a measurement.
    """

    lower_names: bool = True
    skip_names: tuple[str, ...] = ()

    _KEY_EQUALS = re.compile(
        rf"(?P<name>[A-Za-z_][\w.\-]{{0,48}})\s*=\s*(?P<value>{_NUMBER})"
    )
    _KEY_BRACKET = re.compile(
        rf"\[\s*(?P<name>[A-Za-z_][\w.\-]{{0,48}})\s*\]\s*[:=]?\s*(?P<value>{_NUMBER})"
    )
    _KEY_CALL = re.compile(
        rf"(?P<name>[A-Za-z_][\w.\-]{{0,48}})\s*\(\s*(?P<index>-?\d+)\s*\)\s*[:=]?\s*"
        rf"(?P<value>{_NUMBER})"
    )
    _KEY_COLON = re.compile(
        rf"(?P<name>[A-Za-z_][\w.\-]{{0,48}})\s*:\s*(?P<value>{_NUMBER})"
    )
    _KEY_WHITESPACE = re.compile(
        rf"(?P<name>[A-Za-z_][\w.\-]{{0,48}})\s{{1,4}}(?P<value>{_NUMBER})\s*%?"
    )

    def parse(self, text: str) -> dict[str, float]:
        """Return the numeric channels found in *text* (``{}`` if none)."""
        if not text:
            return {}
        line = text.strip()
        if not line:
            return {}
        values: dict[str, float] = {}
        if line[0] in "{[":
            values.update(self._from_json(line))
        # Patterns are tried in order of specificity; an indexed channel such as
        # ``ADC(0): 512`` must be matched before the bare colon form, or it
        # would be read as the channel ``adc``.
        for pattern in (self._KEY_CALL, self._KEY_BRACKET, self._KEY_EQUALS,
                        self._KEY_COLON, self._KEY_WHITESPACE):
            for match in pattern.finditer(line):
                name = match.group("name")
                if pattern is self._KEY_CALL:
                    name = f"{name}_{match.group('index')}"
                self._add(values, name, match.group("value"))
        return values

    __call__ = parse

    # ------------------------------------------------------------- internals
    def _from_json(self, line: str) -> dict[str, float]:
        try:
            payload = json.loads(line)
        except (ValueError, TypeError):
            return {}
        out: dict[str, float] = {}
        self._flatten(out, "", payload)
        return out

    def _flatten(self, out: dict[str, float], prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for key, item in node.items():
                self._flatten(out, f"{prefix}_{key}" if prefix else str(key), item)
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                self._flatten(out, f"{prefix}_{index}" if prefix else str(index), item)
        elif isinstance(node, bool):
            return  # a flag, not a measurement
        elif isinstance(node, (int, float)):
            self._add(out, prefix, repr(node))

    def _add(self, values: dict[str, float], name: str, raw: Any) -> None:
        key = self.normalize_name(name)
        if not key or key in self.skip_names:
            return
        try:
            values[key] = float(raw)
        except (TypeError, ValueError):
            return

    def normalize_name(self, name: str) -> str:
        """``"Air Temp"`` -> ``"air_temp"``; unusable names become ``""``."""
        text = re.sub(r"[\s\-./]+", "_", str(name).strip())
        text = re.sub(r"[^\w]", "", text, flags=re.ASCII)
        text = re.sub(r"_+", "_", text).strip("_")
        if not text or not re.match(r"^[A-Za-z_]", text):
            return ""
        return text.lower() if self.lower_names else text


def detect_level(text: str) -> str:
    """Classify one log line: ``"info"``, ``"warn"`` or ``"error"``.

    The patterns are the ones firmware actually emits - ESP-IDF's ``E/`` and
    ``W/`` prefixes, Arduino's ``[error]``, and the bare keywords that survive
    in a reset dump (``panic``, ``abort``, ``Guru Meditation``, ``Brownout``,
    ``HardFault``, ``watchdog``).
    """
    if not text:
        return "info"
    lowered = text.lower()
    error_markers = (
        "e/", "panic", "abort", "hardfault", "brownout", "watchdog",
        "guru meditation", "exception", "stack overflow", "error", "failed",
        "fatal", "[err]",
    )
    warn_markers = ("w/", "warning", "[warn]", "warn:", "deprecated", "retry")
    if any(marker in lowered for marker in error_markers):
        return "error"
    if any(marker in lowered for marker in warn_markers):
        return "warn"
    return "info"


# ====================================================================== session


@dataclass
class SerialStats:
    """Counters for one session, for the dashboard."""

    opened_at: float = 0.0
    bytes_in: int = 0
    bytes_out: int = 0
    lines_in: int = 0
    lines_out: int = 0
    errors: int = 0
    warnings: int = 0
    last_rx_at: float = 0.0
    last_tx_at: float = 0.0

    @property
    def uptime(self) -> float:
        return max(0.0, time.time() - self.opened_at) if self.opened_at else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "uptime": self.uptime,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "lines_in": self.lines_in,
            "lines_out": self.lines_out,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class SerialSession:
    """A thread-safe wrapper around one open ``serial.Serial``.

    Every public method takes the instance lock, so the reader thread pumping
    ``read_lines`` and the GUI thread calling :meth:`write` cannot interleave
    inside pyserial.

    ``timeout`` is the port timeout in seconds.  Reads never actually block:
    :meth:`read_lines` only drains what ``in_waiting`` already reports, so the
    reader loop controls its own pacing.
    """

    def __init__(
        self,
        port: str,
        baud: int = 115200,
        *,
        timeout: float = 0.1,
        write_timeout: float = 1.0,
        encoding: str = "utf-8",
        errors: str = "replace",
        framer: LineFramer | None = None,
    ) -> None:
        self.port = port
        self.baud = int(baud)
        self.timeout = float(timeout)
        self.write_timeout = float(write_timeout)
        self.encoding = encoding
        self.errors = errors
        self.framer = framer or LineFramer(encoding=encoding, errors=errors)
        self.stats = SerialStats()
        self._lock = threading.RLock()
        self._handle: Any = None
        self._listeners: list[Callable[[str], None]] = []

    # ------------------------------------------------------------------ open
    def open(self, port: str | None = None, baud: int | None = None, *,
             timeout: float | None = None) -> SerialSession:
        """Open (or reopen) the port.

        Raises :class:`DeviceError` with a message that says what to *do* -
        another program is holding the port, the account lacks permission, the
        board is not plugged in, or ``pyserial`` is not installed.
        """
        if pyserial is None:
            raise DeviceError(_PYSERIAL_HINT, port=self.port, reason="pyserial_missing")

        target = resolve_port(port or self.port)
        if not target:
            raise DeviceError("No serial port given", reason="no_port")
        rate = int(baud if baud is not None else self.baud)
        wait = float(timeout if timeout is not None else self.timeout)

        with self._lock:
            self.close()
            self.port = target
            self.baud = rate
            self.timeout = wait
            self.framer.reset()
            try:
                handle = pyserial.Serial(
                    port=target,
                    baudrate=rate,
                    timeout=wait,
                    write_timeout=self.write_timeout,
                )
            except Exception as exc:  # noqa: BLE001 - pyserial raises many types
                raise self._translate(exc, target, rate) from exc
            self._handle = handle
            self.stats.opened_at = time.time()
        _log.info("embedded.port_opened port=%s baud=%s", target, rate)
        return self

    def close(self) -> None:
        """Close the port.  Safe to call on an unopened session."""
        with self._lock:
            handle, self._handle = self._handle, None
            if handle is None:
                return
            try:
                handle.close()
            except Exception as exc:  # noqa: BLE001 - closing must never raise
                _log.debug("embedded.port_close_failed port=%s error=%s", self.port, exc)
        _log.info("embedded.port_closed port=%s", self.port)

    # ------------------------------------------------------------ properties
    @property
    def is_open(self) -> bool:
        handle = self._handle
        if handle is None:
            return False
        try:
            return bool(handle.is_open)
        except Exception:  # noqa: BLE001 - a torn-down handle is not open
            return False

    @property
    def baudrate(self) -> int:
        return self.baud

    @property
    def name(self) -> str:
        return self.port

    # ----------------------------------------------------------------- write
    def write(self, data: bytes | str, *, newline: bool = False,
              encoding: str | None = None) -> int:
        """Write bytes or text; returns the number of bytes written.

        ``newline=True`` appends ``\\n``, which is what nearly every firmware
        command parser expects (Arduino ``Serial.readStringUntil('\\n')``).
        """
        payload = self._encode(data, newline=newline, encoding=encoding)
        with self._lock:
            handle = self._require()
            try:
                written = handle.write(payload)
                handle.flush()
            except Exception as exc:  # noqa: BLE001
                raise self._translate(exc, self.port, self.baud) from exc
        self.stats.bytes_out += int(written or 0)
        self.stats.lines_out += payload.count(b"\n")
        self.stats.last_tx_at = time.time()
        return int(written or 0)

    def write_line(self, text: str) -> int:
        """Shorthand for ``write(text, newline=True)``."""
        return self.write(text, newline=True)

    def writelines(self, lines: Iterable[str]) -> int:
        """Write several newline-terminated lines in one call."""
        return self.write("".join(f"{line}\n" for line in lines))

    # ------------------------------------------------------------------ read
    def read_bytes(self, max_bytes: int = 4096) -> bytes:
        """Drain up to *max_bytes* of already-arrived bytes (never blocks)."""
        with self._lock:
            handle = self._handle
            if handle is None:
                return b""
            try:
                waiting = int(handle.in_waiting or 0)
            except Exception:  # noqa: BLE001 - handle closed underneath us
                return b""
            size = min(int(max_bytes), waiting)
            if size <= 0:
                return b""
            try:
                return bytes(handle.read(size) or b"")
            except Exception as exc:  # noqa: BLE001
                _log.debug("embedded.read_failed port=%s error=%s", self.port, exc)
                return b""

    def read_lines(self, limit: int | None = None, *, max_bytes: int = 8192) -> list[str]:
        """Non-blocking pump: drain the port and return whole lines.

        Also notifies every registered listener.  *limit* caps how many lines
        one call returns; the remaining bytes stay in the framer for next time.
        """
        data = self.read_bytes(max_bytes)
        if not data:
            return []
        self.stats.bytes_in += len(data)
        self.stats.last_rx_at = time.time()
        lines = self.framer.feed(data)
        if limit is not None and len(lines) > limit:
            # Push the surplus back so no line is lost between pumps.
            for extra in reversed(lines[limit:]):
                self.framer._buffer[:0] = extra.encode(self.encoding, self.errors)
            lines = lines[:limit]
        self.stats.lines_in += len(lines)
        for line in lines:
            self._notify(line)
        return lines

    def read_all_lines(self) -> list[str]:
        """Drain, flush the framer, and return the final unterminated line too."""
        lines = self.read_lines()
        lines.extend(self.framer.flush())
        return lines

    # ------------------------------------------------------------- controls
    def set_baud(self, baud: int) -> int:
        """Change the line rate in place; the port stays open."""
        rate = int(baud)
        if rate <= 0:
            raise DeviceError(f"Invalid baud rate: {baud!r}", port=self.port)
        with self._lock:
            handle = self._require()
            try:
                handle.baudrate = rate
            except Exception as exc:  # noqa: BLE001
                raise self._translate(exc, self.port, rate) from exc
            self.baud = rate
        _log.info("embedded.baud_changed port=%s baud=%s", self.port, rate)
        return rate

    def flush(self, *, input_buffer: bool = True, output_buffer: bool = True) -> None:
        """Drop buffered bytes in either direction."""
        with self._lock:
            handle = self._handle
            if handle is None:
                return
            try:
                handle.flush()
                if input_buffer:
                    handle.reset_input_buffer()
                if output_buffer:
                    handle.reset_output_buffer()
            except Exception as exc:  # noqa: BLE001 - a closed handle is fine
                _log.debug("embedded.flush_failed port=%s error=%s", self.port, exc)

    def reset(self) -> None:
        """Pulse DTR/RTS to reset an Arduino/ESP board, then resynchronise.

        Most dev boards (Arduino, ESP32, Pico) tie reset to the DTR/RTS lines of
        the USB-serial bridge, so a brief toggle reboots the target - the
        behaviour users expect from a "reset" button in a serial monitor.
        """
        with self._lock:
            handle = self._require()
            try:
                handle.dtr = False
                handle.rts = False
                time.sleep(0.08)
                handle.dtr = True
                handle.rts = True
                time.sleep(0.12)
                handle.reset_input_buffer()
            except Exception as exc:  # noqa: BLE001
                raise self._translate(exc, self.port, self.baud) from exc
            self.framer.reset()
        _log.info("embedded.port_reset port=%s", self.port)

    def reset_input(self) -> None:
        """Discard buffered input and the framer buffer."""
        with self._lock:
            handle = self._handle
            if handle is not None:
                try:
                    handle.reset_input_buffer()
                except Exception as exc:  # noqa: BLE001
                    _log.debug("embedded.reset_input_failed port=%s error=%s", self.port, exc)
        self.framer.reset()

    # ------------------------------------------------------------- listeners
    def add_listener(self, callback: Callable[[str], None]) -> Callable[[str], None]:
        """Register a per-line callback; returns it so it can be removed."""
        with self._lock:
            self._listeners.append(callback)
        return callback

    def remove_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def _notify(self, line: str) -> None:
        for callback in list(self._listeners):
            try:
                callback(line)
            except Exception as exc:  # noqa: BLE001 - one listener must not stop the pump
                _log.warning("embedded.line_listener_failed port=%s error=%s", self.port, exc)

    # ------------------------------------------------------------- internals
    def _require(self) -> Any:
        if self._handle is None or not self.is_open:
            raise DeviceError(
                f"Serial port {self.port} is not open", port=self.port, reason="not_open"
            )
        return self._handle

    def _encode(self, data: bytes | str, *, newline: bool, encoding: str | None) -> bytes:
        if isinstance(data, (bytes, bytearray)):
            payload = bytes(data)
        else:
            payload = str(data).encode(encoding or self.encoding, self.errors)
        if newline and not payload.endswith(b"\n"):
            payload += b"\n"
        if not payload:
            raise DeviceError("Refusing to send an empty payload", port=self.port)
        return payload

    def _translate(self, exc: Exception, port: str, baud: int) -> DeviceError:
        """Turn a pyserial/OS exception into advice a human can act on."""
        if isinstance(exc, DeviceError):
            return exc
        code = getattr(exc, "errno", None)
        text = str(exc)
        lowered = text.lower()
        busy = code == errno.EBUSY or "resource busy" in lowered or "device or resource" in lowered
        denied = isinstance(exc, PermissionError) or code == errno.EACCES or (
            "access is denied" in lowered or "permission denied" in lowered
        )
        missing = isinstance(exc, FileNotFoundError) or code == errno.ENOENT or (
            "no such file or directory" in lowered or "could not find" in lowered
        )
        if busy:
            message = (
                f"{port} is already in use by another program. "
                "Close the other serial monitor (Arduino IDE, PuTTY, another ECC tab) "
                "and try again."
            )
            reason = "port_busy"
        elif denied:
            message = (
                f"Permission denied opening {port}. On Linux add your user to the "
                "'dialout' group; on Windows close any other program holding the port."
            )
            reason = "permission_denied"
        elif missing:
            message = (
                f"{port} does not exist. Check the cable and that the board is powered, "
                "then press Refresh."
            )
            reason = "no_such_port"
        else:
            message = f"Cannot open {port} at {baud} baud: {text}"
            reason = "open_failed"
        _log.warning("embedded.port_open_failed port=%s reason=%s error=%s", port, reason, exc)
        return DeviceError(message, port=port, baud=baud, reason=reason, original=text)

    def __enter__(self) -> SerialSession:
        if not self.is_open:
            self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<SerialSession {self.port} @{self.baud} open={self.is_open}>"


# ======================================================================= boards


@dataclass(frozen=True)
class BoardInfo:
    """What the knowledge base knows about one board/USB-serial combination.

    One board usually appears **more than once**: an Arduino Uno ships as an
    official FTDI/ATmega16U2 board and as a CH340 clone, and ``list_ports``
    reports the bridge chip, not the MCU.  Each variant is therefore its own
    entry keyed by a unique :attr:`key`, while :attr:`name` groups them for
    display.
    """

    key: str
    name: str
    vid: str = ""
    pid: str = ""
    description: str = ""
    upload_tool: str = ""
    default_baud: int = 115200
    serial_notes: str = ""
    upload_notes: str = ""
    aliases: tuple[str, ...] = ()
    #: True when this USB ID identifies the *board* rather than the USB-serial
    #: bridge chip bolted onto it.  A CH340 appears on Uno clones, Nanos and
    #: ESP32 boards alike, so matching it would name the wrong board more often
    #: than the right one; :func:`identify_board` skips these and lets the port
    #: description decide instead.
    generic_bridge: bool = False

    @property
    def usb_id(self) -> str:
        return f"{self.vid}:{self.pid}" if self.vid and self.pid else ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "vid": self.vid,
            "pid": self.pid,
            "description": self.description,
            "upload_tool": self.upload_tool,
            "default_baud": self.default_baud,
            "serial_notes": self.serial_notes,
            "upload_notes": self.upload_notes,
        }


def _board(key: str, name: str, vid: str, pid: str, description: str,
           *, tool: str = "arduino-cli", baud: int = 115200, serial: str = "",
           upload: str = "", aliases: tuple[str, ...] = (),
           generic_bridge: bool = False) -> BoardInfo:
    return BoardInfo(key, name, vid, pid, description, tool, baud, serial, upload,
                     aliases, generic_bridge)


#: Every known board variant.  A tuple, not a dict: several entries legitimately
#: share a :attr:`BoardInfo.name`, and keying by name would silently drop them.
BOARDS: tuple[BoardInfo, ...] = (
    _board("esp32", "ESP32", "10C4", "EA60", "Espressif ESP32 (CP2102 bridge)",
           baud=115200, serial="CP2102 USB-UART; 115200 8N1 is the default for the Arduino core.",
           upload="Hold BOOT, tap EN, release BOOT while the port disappears, then upload.",
           aliases=("esp32-devkit", "esp32 devkit", "nodemcu-32s", "esp32-wroom")),
    _board("esp32-ch340", "ESP32", "1A86", "7523", "Espressif ESP32 (CH340 board)",
           baud=115200,
           serial="115200 8N1; the CH340 is shared with many clones, so the port "
                  "description is the better hint here.", generic_bridge=True),
    _board("esp32-s3", "ESP32-S3", "303A", "1001", "Espressif ESP32-S3 (native USB CDC)",
           baud=115200, serial="Native USB port; two CDC ports appear, use the one labelled 'USB JTAG/serial'.",
           upload="Enter the bootloader with BOOT+EN, then run esptool.py.",
           aliases=("esp32s3", "esp32-s3-devkit")),
    _board("esp32-c3", "ESP32-C3", "303A", "1001", "Espressif ESP32-C3 (native USB CDC)",
           baud=115200, serial="Single native USB CDC port at 115200.",
           upload="RST twice then upload over USB CDC."),
    _board("esp8266", "ESP8266", "10C4", "EA60", "ESP8266 (CP2102/CH340 clone bridge)",
           baud=115200, serial="Generic 115200 8N1; many sketches print at 74880 in the boot loader.",
           upload="Board must be in bootloader mode: hold FLASH, tap RST, release FLASH.",
           aliases=("nodemcu", "d1 mini", "esp-01")),
    _board("uno", "Arduino Uno", "2341", "0043", "Arduino Uno R3 (official)",
           baud=9600, serial="The R3 bootloader speaks 9600 until the sketch sets 115200.",
           upload="arduino-cli compile && arduino-cli upload -p <port>",
           aliases=("uno", "uno r3", "arduino uno r3")),
    _board("uno-clone", "Arduino Uno", "1A86", "7523", "Arduino Uno R3 (CH340 clone)",
           baud=9600, serial="CH340 clone board; no auto-reset circuit, press RESET manually to enter the bootloader.",
           upload="Hold RESET, click upload, release when the board blinks.",
           aliases=("uno clone", "uno ch340", "sanguino"), generic_bridge=True),
    _board("nano", "Arduino Nano", "1A86", "7523", "Arduino Nano (CH340)",
           baud=57600, serial="Old bootloaders use 57600; the newer 328p bootloader uses 115200.",
           upload="Hold RESET while uploading.", aliases=("nano", "nano ch340"),
           generic_bridge=True),
    _board("nano-ch9102", "Arduino Nano", "1A86", "55D4", "Arduino Nano (CH9102)",
           baud=57600, serial="CH9102 bridge; 57600 for the classic bootloader.",
           generic_bridge=True),
    _board("mega", "Arduino Mega 2560", "2341", "0042", "Arduino Mega 2560 (official)",
           baud=115200, serial="115200 8N1 with the standard bootloader.",
           aliases=("mega", "mega2560")),
    _board("leonardo", "Arduino Leonardo", "2341", "8036", "Arduino Leonardo / Micro",
           baud=57600, serial="USB CDC; the port disappears while uploading.",
           aliases=("leonardo", "micro", "pro micro")),
    _board("blue-pill", "STM32 Blue Pill", "10C4", "EA60", "STM32F103 'Blue Pill' (CP2102)",
           baud=115200, serial="115200 8N1; the onboard LED is on PC13.",
           upload="Flash over SWD/ST-Link, not over serial.",
           aliases=("bluepill", "blue pill", "stm32f103")),
    _board("nucleo", "STM32 Nucleo", "0483", "374B", "ST-LINK/V2-1 virtual COM port",
           baud=115200, serial="The ST-LINK VCP; reset with the onboard button.",
           aliases=("nucleo", "nucleo64", "nucleo32")),
    _board("pico", "Raspberry Pi Pico", "2E8A", "0003", "Raspberry Pi Pico (RP2040)",
           baud=115200, serial="115200 8N1; hold BOOTSEL to enter the UF2 bootloader.",
           upload="Drag-and-drop a .uf2 onto the RPI-RP2 drive, or use picotool over USB.",
           aliases=("pico", "rp2040", "pico-sdk")),
    _board("pico-w", "Raspberry Pi Pico W", "2E8A", "000A", "Raspberry Pi Pico W (RP2040, wireless)",
           baud=115200, serial="115200 8N1.", aliases=("pico w", "pico-w")),
    _board("teensy41", "Teensy 4.1", "16C0", "0483", "Teensy 4.1 (NXP RT1062)",
           baud=115200, serial="115200 8N1, no auto-reset - press the button to upload.",
           upload="tycmd / Teensyduino.", aliases=("teensy", "teensy41", "teensy 4")),
    _board("feather", "Adafruit Feather", "10C4", "EA60", "Adafruit Feather (CP2102 / CH340)",
           baud=115200, serial="115200 8N1; the bootloader is a UF2 mass-storage drive.",
           upload="Copy the .uf2 file onto the board.",
           aliases=("feather", "feather m0", "feather nrf52")),
    _board("metro", "Adafruit Metro", "239A", "8036", "Adafruit Metro (SAMD21)",
           baud=115200, serial="USB CDC, port disappears during upload.",
           aliases=("metro", "metro m4")),
    _board("ch340", "CH340 adapter", "1A86", "7523", "CH340 USB-UART bridge",
           baud=115200, serial="A bare USB-serial adapter; the target board decides the protocol.",
           aliases=("ch340", "ch341", "usb-ttl", "usb serial"), generic_bridge=True),
    _board("cp210x", "CP210x adapter", "10C4", "EA60", "Silicon Labs CP210x USB-UART bridge",
           baud=115200, serial="A bare USB-serial adapter.",
           aliases=("cp2102", "cp2104", "silabs"), generic_bridge=True),
    _board("ftdi", "FTDI adapter", "0403", "6001", "FTDI FT232R USB-UART bridge",
           baud=115200, serial="A bare USB-serial adapter.", aliases=("ftdi", "ft232"),
           generic_bridge=True),
    _board("pi-uart", "Raspberry Pi UART", "0403", "6001", "Raspberry Pi 40-pin header UART via FTDI",
           baud=115200, serial="115200 8N1 on /dev/ttyAMA0 or the USB header.",
           aliases=("pi uart", "rpi uart"), generic_bridge=True),
)

#: Every USB ID known, including the shared bridge chips.
BOARDS_BY_USB_ANY: dict[str, BoardInfo] = {
    info.usb_id: info for info in BOARDS if info.usb_id
}

#: USB IDs that belong to two or more *different* boards.  A CH340 is a bridge
#: chip rather than an identity, and ``303A:1001`` covers both the S3 and the
#: C3 - neither identifies a board, so :func:`identify_board` refuses them and
#: lets the port description (which does name the chip) decide.
_AMBIGUOUS_USB: frozenset[str] = frozenset(
    usb_id
    for usb_id in BOARDS_BY_USB_ANY
    if len({info.name for info in BOARDS if info.usb_id == usb_id}) > 1
)

#: ``vid:pid`` -> variant, restricted to IDs that actually identify a board.
BOARDS_BY_USB: dict[str, BoardInfo] = {
    info.usb_id: info
    for info in BOARDS
    if info.usb_id and not info.generic_bridge and info.usb_id not in _AMBIGUOUS_USB
}

#: Lower-case board key -> variant.
BOARDS_BY_KEY: dict[str, BoardInfo] = {info.key: info for info in BOARDS}

#: Normalised display name -> the first variant listed for that board.
BOARDS_BY_NAME: dict[str, BoardInfo] = {}
for _info in BOARDS:
    BOARDS_BY_NAME.setdefault(re.sub(r"[\s_\-]+", " ", _info.name.lower()).strip(), _info)

#: Alias -> canonical board key, so a lookup by nickname also works.
BOARD_ALIASES: dict[str, str] = {}
for _info in BOARDS:
    BOARD_ALIASES.setdefault(_info.key, _info.key)
    for _alias in _info.aliases:
        BOARD_ALIASES.setdefault(re.sub(r"[\s_-]+", "_", _alias.lower()), _info.key)


def get_board(name: str) -> BoardInfo | None:
    """Look a board up by key, name or alias (case and separator insensitive).

    ``get_board("nodemcu")`` and ``get_board("NodeMCU-32S")`` both resolve.
    """
    raw = str(name or "").strip().lower()
    if not raw:
        return None
    if raw in BOARDS_BY_KEY:
        return BOARDS_BY_KEY[raw]
    normalized = _normalize(raw)
    if normalized in BOARDS_BY_NAME:
        return BOARDS_BY_NAME[normalized]
    alias_key = BOARD_ALIASES.get(re.sub(r"[\s_-]+", "_", raw))
    return BOARDS_BY_KEY.get(alias_key) if alias_key else None


def identify_board(vid: str = "", pid: str = "") -> BoardInfo | None:
    """Match a USB VID/PID against :data:`BOARDS`.

    Returns ``None`` for the shared bridge chips (CH340, CP210x, FTDI): they sit
    on too many boards to name one, and guessing would mislabel a Pico as an
    ESP32.  Callers fall back to :func:`identify_port`, which reads the port's
    description, where the firmware driver usually spells out the board.
    """
    if not vid or not pid:
        return None
    return BOARDS_BY_USB.get(f"{str(vid).upper()}:{str(pid).upper()}")


def identify_port(info: PortInfo) -> BoardInfo | None:
    """Best-effort board for a discovered port.

    A *distinctive* USB ID wins outright.  Otherwise the port description is
    matched, because the shared bridge-chip IDs (``1A86:7523`` and friends) sit
    on half a dozen board families and guessing from them would mislabel a Pico
    as an ESP32.  Descriptions are matched longest-key-first so ``ESP32-S3``
    does not get swallowed by a bare ``esp32`` hit.
    """
    board = identify_board(info.vid, info.pid)
    if board is not None:
        return board
    haystack = _normalize(f"{info.description} {info.manufacturer}")
    if not haystack:
        return None
    for info_entry in sorted(BOARDS, key=lambda entry: -len(entry.key)):
        if info_entry.generic_bridge:
            continue
        for needle in _normalize(info_entry.name), _normalize(info_entry.key):
            if needle and needle in haystack:
                return info_entry
    return None


def default_baud_for(info: PortInfo) -> int:
    """A sensible baud for a port: 9600 for Arduinos, 115200 elsewhere."""
    board = identify_port(info)
    return board.default_baud if board else 115200


def bridge_for(info: PortInfo) -> BoardInfo | None:
    """The USB-serial adapter on a port, when it is only a bare bridge.

    Useful for the "you are plugged into a USB-TTL adapter, not a board" hint:
    the port works, but nothing says what is on the other end of the wires.
    """
    if not info.vid or not info.pid:
        return None
    board = BOARDS_BY_USB_ANY.get(f"{info.vid.upper()}:{info.pid.upper()}")
    return board if board is not None and board.generic_bridge else None


def board_list() -> list[BoardInfo]:
    """Every known board variant, ordered by display name."""
    return sorted(BOARDS, key=lambda info: (info.name, info.key))


def iter_boards() -> Iterator[BoardInfo]:
    yield from board_list()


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
    "BoardInfo",
    "LineFramer",
    "NumericParser",
    "PortInfo",
    "SerialSession",
    "SerialStats",
    "board_list",
    "bridge_for",
    "default_baud_for",
    "detect_level",
    "get_board",
    "identify_board",
    "identify_port",
    "iter_boards",
    "list_serial_ports",
    "resolve_port",
]