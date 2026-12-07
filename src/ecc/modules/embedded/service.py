"""Headless embedded service: port discovery, serial sessions, logs, channels.

Registered as ``"embedded"``.  **No Qt imports** - the reader threads and the
auto-rescan loop are plain :mod:`threading`, and every result is published on the
shared event bus, which the shell's bridge marshals onto the GUI thread.

Shape of the service
--------------------
One :class:`_PortState` per connected port owns a
:class:`~ecc.modules.embedded.serial.SerialSession`, a
:class:`~ecc.modules.embedded.serial.LineFramer`, a
:class:`~ecc.modules.embedded.serial.NumericParser` and a reader thread.  Each
received line is

1. classified (``info`` / ``warn`` / ``error``) by
   :func:`~ecc.modules.embedded.serial.detect_level`,
2. appended to ``serial_log`` (batched, so a chatty device does not open a
   transaction per line),
3. published as :data:`~ecc.core.events.Topic.DEVICE_DATA`, and
4. mined for numeric channels, which update ``device_channel.last_value``.

Failures are surfaced, not swallowed: :meth:`EmbeddedService.connect` raises
:class:`~ecc.core.errors.DeviceError` with actionable text (port busy, permission
denied, board not present), and unexpected reader-thread failures become
``Topic.DEVICE_ERROR`` events rather than dying silently.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import DeviceError, StorageError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger, redact
from ecc.data.models import Device, DeviceChannel, SerialLog
from ecc.data.repositories.devices import (
    DeviceCommandRepository,
    DeviceRepository,
    SerialLogRepository,
)
from ecc.modules.embedded.firmware import (
    DEFAULT_TIMEOUT,
    TARGETS,
    ChoiceStore,
    FirmwareChoice,
    FirmwareError,
    FirmwareJob,
    FirmwareProject,
    FirmwareResult,
    FirmwareTarget,
    Tool,
    detect_project,
    find_tools,
    get_target,
    plan_job,
    run_job,
    target_for_board,
)
from ecc.modules.embedded.serial import (
    COMMON_BAUDS,
    HAVE_PYSERIAL,
    NumericParser,
    PortInfo,
    SerialSession,
    default_baud_for,
    detect_level,
    get_board,
    identify_port,
    list_serial_ports,
    resolve_port,
)

_log = get_logger(__name__)

#: Seconds the reader thread sleeps when the port returned nothing.
READER_IDLE_SLEEP = 0.02

#: Log lines are written to SQLite in batches of this many, or every
#: :data:`LOG_FLUSH_INTERVAL` seconds, whichever comes first.  One transaction
#: per line at 10 kbaud would dominate the reader loop.
LOG_BATCH_SIZE = 64
LOG_FLUSH_INTERVAL = 0.25

#: How often the background loop re-scans ports while nothing is connected.
DEFAULT_RESCAN_INTERVAL = 3.0

#: Points kept per channel for the dashboard plot.
DEFAULT_PLOT_BUFFER = 2000


@dataclass
class ChannelSample:
    """One row of the plot buffer."""

    timestamp: float
    values: dict[str, float] = field(default_factory=dict)


@dataclass
class _PortState:
    """Everything the service tracks for one connected port."""

    port: str
    session: SerialSession
    baud: int
    connected_at: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    device_id: int | None = None
    board: str = ""
    error_count: int = 0
    warn_count: int = 0
    line_count: int = 0
    values: dict[str, float] = field(default_factory=dict)
    visible: dict[str, bool] = field(default_factory=dict)
    samples: deque[ChannelSample] = field(default_factory=deque)
    samples_enabled: bool = False
    pending_logs: list[tuple[str, str, str]] = field(default_factory=list)
    last_flush: float = field(default_factory=time.time)
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    dropped: bool = False

    @property
    def uptime(self) -> float:
        return max(0.0, time.time() - self.connected_at)

    def queue_log(self, text: str, direction: str = "rx", level: str = "info") -> None:
        self.pending_logs.append((text[:8000], direction, level))
        if len(self.pending_logs) >= LOG_BATCH_SIZE:
            self.last_flush = time.time()

    def needs_flush(self) -> bool:
        if not self.pending_logs:
            return False
        return (
            len(self.pending_logs) >= LOG_BATCH_SIZE
            or (time.time() - self.last_flush) >= LOG_FLUSH_INTERVAL
        )


class EmbeddedService:
    """Serial monitor backend: ports, sessions, logs and numeric channels."""

    name = "embedded"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self._embedded = self.config.embedded
        self._lock = threading.RLock()
        self._states: dict[str, _PortState] = {}
        self._known_ports: dict[str, PortInfo] = {}
        self._started = False
        self._stopping = False
        self._rescan_thread: threading.Thread | None = None
        self._rescan_event = threading.Event()
        self._rescan_interval = float(
            getattr(self._embedded, "auto_detect_interval", DEFAULT_RESCAN_INTERVAL)
            or DEFAULT_RESCAN_INTERVAL
        )
        self._plot_buffer = int(getattr(self._embedded, "plot_buffer", DEFAULT_PLOT_BUFFER) or DEFAULT_PLOT_BUFFER)
        self._device_ids: dict[str, int] = {}
        self._tools: dict[str, Tool | None] | None = None
        self._choices: ChoiceStore | None = None
        self._firmware_lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Start the background re-scan loop; its first pass runs immediately.

        The scan is not done here: enumerating serial ports can block for
        seconds on Windows (driver and Bluetooth stacks), and start-up must not
        wait for it.  Results arrive as ``DEVICE_LIST_CHANGED`` events.
        """
        if self._started:
            return
        self._started = True
        self._stopping = False
        self._start_rescan()
        _log.info("embedded.started")

    def stop(self) -> None:
        """Disconnect everything and stop the background loop."""
        self._stopping = True
        self._rescan_event.set()
        thread = self._rescan_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._rescan_thread = None
        try:
            self.disconnect_all()
        except Exception as exc:  # noqa: BLE001 - shutdown is best effort
            _log.warning("embedded.stop_disconnect_failed error=%s", exc)
        self._started = False

    def _start_rescan(self) -> None:
        if self._rescan_thread is not None and self._rescan_thread.is_alive():
            return

        def loop() -> None:
            while not self._rescan_event.is_set():
                # Only idle when nothing is open: with a live session the reader
                # threads are busy enough, and a rescan would fight for the port.
                if not self._states:
                    try:
                        self.scan_ports()
                    except Exception as exc:  # noqa: BLE001
                        _log.debug("embedded.rescan_failed error=%s", exc)
                self._rescan_event.wait(self._rescan_interval)

        self._rescan_event.clear()
        self._rescan_thread = threading.Thread(
            target=loop, name="ecc-embedded-rescan", daemon=True
        )
        self._rescan_thread.start()

    # ------------------------------------------------------------------ ports
    def scan_ports(self) -> list[PortInfo]:
        """Enumerate serial ports, upsert them as devices, publish the list.

        The upsert is what lets the module name a board it has never seen: the
        port's VID/PID are matched against :data:`BOARDS` and the best match is
        written to ``device.board``.
        """
        ports = list_serial_ports()
        with self._lock:
            self._known_ports = {info.port: info for info in ports}
        for info in ports:
            self._persist_discovered(info)
        self.events.publish(
            Topic.DEVICE_LIST_CHANGED,
            source=self.name,
            ports=[info.to_dict() for info in ports],
            count=len(ports),
        )
        return ports

    def ports(self) -> list[PortInfo]:
        """The last scan's result (rescans when nothing has been cached yet)."""
        with self._lock:
            known = list(self._known_ports.values())
        return known or self.scan_ports()

    def cached_ports(self) -> list[PortInfo]:
        """The last scan's result, never scanning (safe on the GUI thread)."""
        with self._lock:
            return list(self._known_ports.values())

    def connected_ports(self) -> list[str]:
        with self._lock:
            return sorted(self._states)

    def _persist_discovered(self, info: PortInfo) -> None:
        board = identify_port(info)
        try:
            with self._db().session() as session:
                repo = DeviceRepository(session)
                device = repo.upsert_discovered(
                    info.port,
                    description=info.description,
                    vid=info.vid,
                    pid=info.pid,
                    serial=info.serial,
                )
                if board is not None and not device.board:
                    repo.update(device, board=board.name)
                if board is not None and not device.baudrate:
                    repo.update(device, baudrate=board.default_baud)
        except StorageError as exc:
            _log.debug("embedded.device_upsert_failed port=%s error=%s", info.port, exc)

    # --------------------------------------------------------------- connect
    def connect(
        self,
        port: str,
        baud: int | None = None,
        device_id: int | None = None,
        *,
        timeout: float = 0.1,
    ) -> Device:
        """Open *port*, start its reader thread and return the ``Device`` row.

        Raises :class:`~ecc.core.errors.DeviceError` - never a bare
        ``SerialException`` - with a message that names the actual problem.
        """
        target = resolve_port(
            port, fallback=str(getattr(self._embedded, "default_port", "") or "")
        )
        if not target:
            raise DeviceError("No serial port selected", reason="no_port")
        if not HAVE_PYSERIAL:
            raise DeviceError(
                "pyserial is not installed - run `pip install pyserial` to use the monitor",
                port=target,
                reason="pyserial_missing",
            )
        with self._lock:
            if target in self._states:
                return self._device_row(self._states[target].device_id) or Device(port=target)

        rate = int(baud) if baud else self._default_baud(target, device_id)
        session = SerialSession(target, rate, timeout=timeout)
        session.open()

        # A port typed in by hand may never have been scanned, so make sure a
        # device row exists before anything attaches channels or logs to it.
        row_id = device_id if device_id is not None else self._ensure_device(target)
        state = _PortState(
            port=target,
            session=session,
            baud=rate,
            device_id=row_id,
            board=self._known_board(target),
        )

        with self._lock:
            self._states[target] = state
        self._sync_device(state, connected=True, baud=rate)
        state.thread = threading.Thread(
            target=self._reader_loop, args=(state,), name=f"ecc-serial-{target}", daemon=True
        )
        state.thread.start()
        _log.info("embedded.connected port=%s baud=%s", target, rate)
        self.events.publish(
            Topic.DEVICE_CONNECTED,
            source=self.name,
            port=target,
            baud=rate,
            device_id=state.device_id,
            board=state.board,
        )
        return self._device_row(state.device_id) or Device(port=target, baudrate=rate, is_connected=True)

    def disconnect(self, port: str) -> bool:
        """Close one session and publish ``DEVICE_DISCONNECTED``."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.pop(target, None)
        if state is None:
            return False
        self._shutdown_state(state)
        self._sync_device(state, connected=False)
        self.events.publish(
            Topic.DEVICE_DISCONNECTED,
            source=self.name,
            port=target,
            device_id=state.device_id,
            uptime=state.uptime,
        )
        _log.info("embedded.disconnected port=%s", target)
        return True

    def disconnect_all(self) -> int:
        """Close every session; returns how many were closed."""
        with self._lock:
            states = list(self._states.values())
            self._states.clear()
        for state in states:
            self._shutdown_state(state)
            self._sync_device(state, connected=False)
            self.events.publish(
                Topic.DEVICE_DISCONNECTED,
                source=self.name,
                port=state.port,
                device_id=state.device_id,
                uptime=state.uptime,
            )
        return len(states)

    def _shutdown_state(self, state: _PortState) -> None:
        """Stop the reader thread, drain its last lines, then close the port."""
        state.stop_event.set()
        thread = state.thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        state.thread = None
        self._flush_logs(state)
        state.session.close()

    # ------------------------------------------------------------------ send
    def send(self, port: str, text: str, newline: bool = True) -> int:
        """Send *text* to a connected port and record a ``DeviceCommand``."""
        if not text:
            raise DeviceError("Refusing to send an empty command", port=port)
        state = self._require_state(port)
        safe = redact(text)
        written = state.session.write(text, newline=newline)
        self._record_command(state, safe)
        state.queue_log(safe, direction="tx")
        self._flush_logs(state)
        self.events.publish(
            Topic.DEVICE_DATA,
            source=self.name,
            port=state.port,
            direction="tx",
            text=safe,
            level="info",
            bytes=written,
        )
        return written

    def send_bytes(self, port: str, data: bytes) -> int:
        """Send raw bytes; recorded with a hex preview so the log stays readable."""
        state = self._require_state(port)
        payload = bytes(data)
        if not payload:
            raise DeviceError("Refusing to send an empty payload", port=state.port)
        written = state.session.write(payload)
        preview = payload[:64].hex(" ")
        if len(payload) > 64:
            preview += " ..."
        self._record_command(state, preview)
        state.queue_log(f"< {preview}", direction="tx")
        self._flush_logs(state)
        self.events.publish(
            Topic.DEVICE_DATA,
            source=self.name,
            port=state.port,
            direction="tx",
            text=preview,
            level="info",
            bytes=written,
        )
        return written

    def reset_port(self, port: str) -> bool:
        """Pulse DTR/RTS to reboot an Arduino/ESP/Pico board."""
        state = self._require_state(port)
        state.session.reset()
        state.queue_log("< reset", direction="tx")
        self._flush_logs(state)
        return True

    def set_baud(self, port: str, baud: int) -> int:
        """Change the baud rate of an open session."""
        state = self._require_state(port)
        rate = state.session.set_baud(baud)
        state.baud = rate
        self._sync_device(state, connected=True, baud=rate)
        return rate

    def _record_command(self, state: _PortState, text: str) -> None:
        try:
            with self._db().session() as session:
                DeviceCommandRepository(session).send(state.device_id, text)
        except StorageError as exc:
            _log.debug("embedded.command_persist_failed port=%s error=%s", state.port, exc)

    # ----------------------------------------------------------- reader loop
    def _reader_loop(self, state: _PortState) -> None:
        """Pump one port until it closes.  Runs on the port's own thread."""
        session = state.session
        while not state.stop_event.is_set():
            try:
                lines = session.read_lines(max_bytes=8192)
            except DeviceError as exc:
                if not state.stop_event.is_set():
                    self._report_error(state, str(exc))
                break
            except Exception as exc:  # noqa: BLE001 - never let the thread die silently
                self._report_error(state, f"read failed: {exc}")
                break
            for line in lines:
                self._consume(state, line)
            if state.needs_flush():
                self._flush_logs(state)
            if not lines:
                state.stop_event.wait(READER_IDLE_SLEEP)
        # A final pump so the tail of a burst is not lost on disconnect.
        try:
            for line in session.read_all_lines():
                self._consume(state, line)
        except DeviceError:
            _log.debug("embedded.final_pump_skipped port=%s", state.port)
        self._flush_logs(state)
        if state.dropped:
            self.events.publish(
                Topic.DEVICE_ERROR,
                source=self.name,
                port=state.port,
                level="error",
                message="The port closed unexpectedly - the board may have reset or the cable was unplugged.",
            )

    def _consume(self, state: _PortState, line: str) -> None:
        """One received line: classify, log, publish, mine for channels."""
        text = (line or "").rstrip()
        if not text:
            return
        state.line_count += 1
        state.last_seen = time.time()
        level = detect_level_line(text)
        if level == "error":
            state.error_count += 1
        elif level == "warn":
            state.warn_count += 1
        state.queue_log(text, direction="rx", level=level)
        self._flush_logs(state)

        values = self._parse_values(state, text)
        self.events.publish(
            Topic.DEVICE_DATA,
            source=self.name,
            port=state.port,
            direction="rx",
            text=text,
            level=level,
            values=values,
            error_count=state.error_count,
        )
        if level == "error":
            self.events.publish(
                Topic.DEVICE_ERROR,
                source=self.name,
                port=state.port,
                level="error",
                message=text,
            )
        if values:
            self._update_channels(state, values)
            if state.samples_enabled:
                self.record_sample(state.port)

    def _parse_values(self, state: _PortState, text: str) -> dict[str, float]:
        """Numeric channels in *text*, filtered to the ones marked visible."""
        values = _PARSER.parse(text)
        if not values:
            return {}
        hidden = [key for key, shown in state.visible.items() if not shown]
        return {key: value for key, value in values.items() if key not in hidden}

    def _update_channels(self, state: _PortState, values: dict[str, float]) -> None:
        """Record the new values on the in-memory state and in ``device_channel``."""
        state.values.update(values)
        if state.device_id is None:
            # No device row yet (no scan, no upsert) - the in-memory values still
            # drive the plot, so this degrades instead of raising.
            _log.debug("embedded.channel_update_no_device port=%s", state.port)
            return
        try:
            with self._db().session() as session:
                repo = DeviceRepository(session)
                for name, value in values.items():
                    channel = repo.ensure_channel(state.device_id, name)
                    channel.last_value = value
                    session.flush()
                    state.visible.setdefault(name, channel.visible)
        except StorageError as exc:
            _log.debug("embedded.channel_update_failed port=%s error=%s", state.port, exc)

    def _flush_logs(self, state: _PortState) -> None:
        """Write the queued log lines in one transaction."""
        with self._lock:
            pending = state.pending_logs
            state.pending_logs = []
            state.last_flush = time.time()
        if not pending:
            return
        try:
            with self._db().session() as session:
                repo = SerialLogRepository(session)
                for text, direction, level in pending:
                    repo.append(state.device_id, text, direction=direction, level=level)
                repo.prune(state.device_id, keep=20000)
        except StorageError as exc:
            _log.debug("embedded.log_flush_failed port=%s error=%s", state.port, exc)

    def _report_error(self, state: _PortState, message: str) -> None:
        _log.warning("embedded.reader_error port=%s error=%s", state.port, message)
        state.dropped = True
        state.queue_log(message, direction="rx", level="error")
        self._flush_logs(state)
        self.events.publish(
            Topic.DEVICE_ERROR, source=self.name, port=state.port, level="error", message=message
        )

    # ------------------------------------------------------------------ logs
    def logs(self, port: str, limit: int = 500) -> list[SerialLog]:
        """The most recent log lines for *port*, oldest first."""
        device_id = self._device_id(port)
        try:
            with self._db().session() as session:
                return SerialLogRepository(session).recent(device_id, limit=limit)
        except StorageError as exc:
            _log.warning("embedded.logs_failed port=%s error=%s", port, exc)
            return []

    def search_logs(self, port: str, query: str, limit: int = 200) -> list[SerialLog]:
        """Log lines containing *query* (newest first)."""
        if not query.strip():
            return self.logs(port, limit)
        device_id = self._device_id(port)
        try:
            with self._db().session() as session:
                return SerialLogRepository(session).search(query, device_id, limit=limit)
        except StorageError as exc:
            _log.warning("embedded.log_search_failed port=%s query=%s error=%s", port, query, exc)
            return []

    def clear_logs(self, port: str) -> int:
        """Delete every stored log line for *port*; returns how many went."""
        device_id = self._device_id(port)
        try:
            with self._db().session() as session:
                return SerialLogRepository(session).delete_where(device_id=device_id)
        except StorageError as exc:
            _log.warning("embedded.clear_logs_failed port=%s error=%s", port, exc)
            return 0

    def error_count(self, port: str) -> int:
        device_id = self._device_id(port)
        try:
            with self._db().session() as session:
                return SerialLogRepository(session).error_count(device_id)
        except StorageError:
            return 0

    # -------------------------------------------------------------- channels
    def channels(self, port: str) -> list[DeviceChannel]:
        """Persisted channels for *port*, in name order."""
        device_id = self._device_id(port)
        if device_id is None:
            return []
        try:
            with self._db().session() as session:
                return DeviceRepository(session).channels(device_id)
        except StorageError as exc:
            _log.warning("embedded.channels_failed port=%s error=%s", port, exc)
            return []

    def set_channel_visibility(self, port: str, name: str, visible: bool) -> bool:
        """Show or hide one channel (drives the plot and the value table)."""
        device_id = self._device_id(port)
        if device_id is None:
            _log.debug("embedded.channel_visibility_no_device port=%s name=%s", port, name)
            return False
        try:
            with self._db().session() as session:
                repo = DeviceRepository(session)
                channel = repo.ensure_channel(device_id, name)
                repo.update(channel, visible=bool(visible))
        except StorageError as exc:
            _log.warning("embedded.channel_visibility_failed port=%s name=%s error=%s", port, name, exc)
            return False
        with self._lock:
            state = self._states.get(resolve_port(port))
            if state is not None:
                state.visible[name] = bool(visible)
        return True

    def latest_values(self, port: str) -> dict[str, float]:
        """The most recent value of every channel for *port*."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is not None:
                return dict(state.values)
        return {
            channel.name: float(channel.last_value)
            for channel in self.channels(target)
            if channel.last_value is not None
        }

    def record_sample(self, port: str) -> ChannelSample | None:
        """Snapshot the current channel values into the plot buffer."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is None:
                return None
            sample = ChannelSample(timestamp=time.time(), values=dict(state.values))
            state.samples.append(sample)
            while len(state.samples) > self._plot_buffer:
                state.samples.popleft()
            return sample

    def samples(self, port: str, limit: int | None = None) -> list[ChannelSample]:
        """Plot history for *port*, oldest first."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is None:
                return []
            data = list(state.samples)
        return data[-limit:] if limit else data

    def set_plotting(self, port: str, enabled: bool) -> bool:
        """Turn the per-line plot sampling on or off for *port*."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is None:
                return False
            state.samples_enabled = bool(enabled)
            if enabled:
                state.samples.clear()
        return True

    def plot_series(self, port: str, names: list[str] | None = None) -> dict[str, list[float]]:
        """``{channel: [values]}`` for the dashboard plot."""
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is None:
                return {}
            rows = [sample.values for sample in state.samples]
            keys = names if names is not None else sorted(state.values)
        return {key: [row[key] for row in rows if key in row] for key in keys}

    # --------------------------------------------------------------- devices
    def devices(self, *, connected_only: bool = False) -> list[Device]:
        """Every device row the service knows about."""
        try:
            with self._db().session() as session:
                repo = DeviceRepository(session)
                return repo.connected() if connected_only else repo.find_all()
        except StorageError as exc:
            _log.warning("embedded.devices_failed error=%s", exc)
            return []

    def device(self, port: str) -> Device | None:
        """The ``Device`` row for *port*, or ``None``."""
        device_id = self._device_id(port)
        return self._device_row(device_id) if device_id else None

    def device_cards(self) -> list[dict[str, Any]]:
        """Dashboard card data: name, port, board, uptime, errors, last seen."""
        cards: list[dict[str, Any]] = []
        for device in self.devices():
            port = device.port
            with self._lock:
                state = self._states.get(port)
            if state is not None:
                uptime = state.uptime
                last_seen = state.last_seen
                errors = state.error_count
                lines = state.line_count
                channels = sorted(state.values)
            else:
                opened = device.last_opened_at or 0.0
                uptime = max(0.0, time.time() - opened) if device.is_connected else 0.0
                last_seen = device.last_seen_at or 0.0
                errors = self.error_count(port)
                lines = 0
                channels = [channel.name for channel in self.channels(port)]
            cards.append(
                {
                    "id": device.id,
                    "name": device.name or f"Device {port}",
                    "port": port,
                    "board": device.board or "unknown",
                    "baudrate": device.baudrate,
                    "connected": bool(device.is_connected),
                    "uptime": uptime,
                    "error_count": errors,
                    "line_count": lines,
                    "last_seen": last_seen,
                    "channels": channels,
                }
            )
        return cards

    def board_notes(self, port: str) -> str:
        """Upload/serial notes for the board on *port*, for the UI hint bar."""
        device = self.device(port)
        name = (device.board if device else "") or ""
        if not name:
            info = self._known_port(resolve_port(port))
            board = identify_port(info) if info else None
            name = board.name if board else ""
        board = get_board(name)
        return board.serial_notes if board else ""

    def stats(self) -> dict[str, Any]:
        """Counters for the status bar / dashboard header."""
        with self._lock:
            states = list(self._states.values())
            known = len(self._known_ports)
        return {
            "ports": known,
            "connected": len(states),
            "pyserial": HAVE_PYSERIAL,
            "errors": sum(state.error_count for state in states),
            "lines": sum(state.line_count for state in states),
            "rescan_interval": self._rescan_interval,
            "channels": sorted({name for state in states for name in state.values}),
        }

    def baud_rates(self) -> tuple[int, ...]:
        """Baud rates for the monitor's combo box."""
        return COMMON_BAUDS

    # ------------------------------------------------------------- internals
    def _require_state(self, port: str) -> _PortState:
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
        if state is None:
            raise DeviceError(f"{target} is not connected", port=target, reason="not_connected")
        return state

    def _known_port(self, port: str) -> PortInfo | None:
        with self._lock:
            return self._known_ports.get(port)

    def _known_board(self, port: str) -> str:
        device = self.device(port)
        if device is not None and device.board:
            return device.board
        info = self._known_port(port)
        board = identify_port(info) if info else None
        return board.name if board else ""

    def _default_baud(self, port: str, device_id: int | None) -> int:
        if device_id is not None:
            device = self._device_row(device_id)
            if device is not None and device.baudrate:
                return int(device.baudrate)
        device = self.device(port)
        if device is not None and device.baudrate:
            return int(device.baudrate)
        info = self._known_port(port)
        if info is not None:
            return default_baud_for(info)
        return int(getattr(self._embedded, "default_baud", 115200) or 115200)

    def _device_id(self, port: str) -> int | None:
        target = resolve_port(port)
        with self._lock:
            state = self._states.get(target)
            if state is not None and state.device_id is not None:
                return state.device_id
            cached = self._device_ids.get(target)
        if cached is not None:
            return cached
        try:
            with self._db().session() as session:
                device = DeviceRepository(session).by_port(target)
        except StorageError:
            return None
        if device is None:
            return None
        with self._lock:
            self._device_ids[target] = device.id
        return device.id

    def _ensure_device(self, port: str) -> int | None:
        """Return the ``device`` row id for *port*, creating it if needed.

        Connecting to a port that was never scanned - the user typed it in, or
        the cable went in after the last re-scan - must still work, and logs
        and channels are foreign-keyed to the row.
        """
        existing = self._device_id(port)
        if existing is not None:
            return existing
        info = self._known_port(port) or PortInfo(port=port)
        try:
            with self._db().session() as session:
                device = DeviceRepository(session).upsert_discovered(
                    info.port,
                    description=info.description,
                    vid=info.vid,
                    pid=info.pid,
                    serial=info.serial,
                )
                row_id = device.id
        except StorageError as exc:
            _log.debug("embedded.ensure_device_failed port=%s error=%s", port, exc)
            return None
        with self._lock:
            self._device_ids[port] = row_id
        return row_id

    def _device_row(self, device_id: int | None) -> Device | None:
        if device_id is None:
            return None
        try:
            with self._db().session() as session:
                return DeviceRepository(session).get(device_id)
        except StorageError:
            return None

    def _sync_device(self, state: _PortState, *, connected: bool, baud: int | None = None) -> None:
        """Mirror the session's state onto the ``device`` row."""
        device_id = state.device_id
        if device_id is None:
            device_id = self._device_id(state.port)
            state.device_id = device_id
        if device_id is None:
            return
        try:
            with self._db().session() as session:
                repo = DeviceRepository(session)
                device = repo.get(device_id)
                if device is None:
                    return
                repo.set_connected(device, connected)
                if baud:
                    repo.update(device, baudrate=int(baud))
                if state.board and not device.board:
                    repo.update(device, board=state.board)
        except StorageError as exc:
            _log.debug("embedded.device_sync_failed port=%s error=%s", state.port, exc)

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            database = self.container.get("database")
            if database is not None:
                return database
        from ecc.data.db import db as default_db

        return default_db

    def iter_states(self) -> Iterator[_PortState]:
        """Snapshot of the connected states (used by the dashboard view)."""
        with self._lock:
            return iter(list(self._states.values()))

    # ------------------------------------------------------------- firmware
    def firmware_tools(self, *, refresh: bool = False) -> dict[str, Tool | None]:
        """arduino-cli and PlatformIO, as found on this machine (cached)."""
        if self._tools is None or refresh:
            self._tools = find_tools(overrides={
                "arduino-cli": str(getattr(self._embedded, "arduino_cli_path", "") or ""),
                "platformio": str(getattr(self._embedded, "platformio_path", "") or ""),
            })
        return dict(self._tools)

    def firmware_project(self, root: str | Path | None, active: str | Path | None = None) -> FirmwareProject | None:
        """The firmware project in *root* (the open file decides first), if any."""
        if not root:
            return None
        try:
            return detect_project(root, active)
        except OSError as exc:
            _log.debug("embedded.firmware_detect_failed error=%s", exc)
            return None

    @staticmethod
    def firmware_targets() -> tuple[FirmwareTarget, ...]:
        return TARGETS

    def _choice_store(self) -> ChoiceStore:
        if self._choices is None:
            from ecc.core.paths import get_paths

            self._choices = ChoiceStore(get_paths().state_dir / "firmware.json")
        return self._choices

    def firmware_choice(self, project: FirmwareProject) -> FirmwareChoice:
        """What was picked for *project* last time, with sensible gaps filled.

        A sketch with no board yet gets the board seen on a connected USB port;
        an empty port gets the only port present.
        """
        choice = self._choice_store().get(project.root)
        ports = self.cached_ports()
        if not choice.port and len(ports) == 1:
            choice.port = ports[0].port
        if project.kind == "arduino" and not get_target(choice.target):
            suggested = self.suggest_target(choice.port)
            choice.target = suggested.key if suggested else ""
        if project.kind == "platformio" and not choice.env:
            env = project.env()
            choice.env = env.name if env else ""
        target = get_target(choice.target)
        if target is not None:
            choice.method = target.method(choice.method).key
        return choice

    def save_firmware_choice(self, project: FirmwareProject, choice: FirmwareChoice) -> None:
        self._choice_store().put(project.root, choice)

    def suggest_target(self, port: str = "") -> FirmwareTarget | None:
        """The build target for the board on *port* (or on any known port)."""
        ports = self.cached_ports()
        ordered = [p for p in ports if p.port == port] + [p for p in ports if p.port != port]
        for info in ordered:
            board = identify_port(info)
            target = target_for_board(board.key) if board is not None else None
            if target is not None:
                return target
        return None

    def plan_firmware(self, project: FirmwareProject, task: str, choice: FirmwareChoice) -> FirmwareJob:
        from ecc.core.paths import get_paths

        return plan_job(
            project, task, self.firmware_tools(), target=choice.target, env=choice.env,
            port=choice.port, method=choice.method, cache_root=get_paths().cache_dir,
        )

    @property
    def firmware_busy(self) -> bool:
        return self._firmware_lock.locked()

    def run_firmware(
        self,
        project: FirmwareProject,
        task: str,
        choice: FirmwareChoice | None = None,
        *,
        on_line: Any = None,
        should_stop: Any = None,
    ) -> FirmwareResult:
        """Build or upload *project*; blocks, so call it from a worker thread.

        For an upload, a serial monitor ECC holds open on the port is closed
        first (the uploader needs the port) and opened again afterwards.
        Problems that stop the job from starting come back as
        :attr:`FirmwareResult.error`, never as an exception.
        """
        emit = on_line or (lambda _line: None)
        choice = choice or self.firmware_choice(project)
        try:
            job = self.plan_firmware(project, task, choice)
        except FirmwareError as exc:
            return FirmwareResult(task=task, error=str(exc))
        if not self._firmware_lock.acquire(blocking=False):
            return FirmwareResult(task=task, title=job.title,
                                  error="Another build or upload is still running.")
        paused: list[tuple[str, int]] = []
        try:
            if task == "upload":
                paused = self._pause_monitors(job.port, emit)
            timeout = float(getattr(self._embedded, "firmware_timeout", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT)
            result = run_job(job, on_line=emit, should_stop=should_stop, timeout=timeout)
        finally:
            if paused:
                self._resume_monitors(paused, emit)
            self._firmware_lock.release()
        _log.info("embedded.firmware task=%s ok=%s seconds=%.1f", task, result.ok, result.duration)
        # Enough for a journal entry, but never the output itself (it can be huge).
        errors = result.errors
        self.events.publish(
            Topic.FIRMWARE_FINISHED, source=self.name, task=task, ok=result.ok,
            project=str(project.root), board=job.board, port=job.port, summary=result.summary,
            tool=project.tool_name, cancelled=result.cancelled, timed_out=result.timed_out,
            duration=result.duration, memory=result.memory.summary if result.memory else "",
            error_count=len(errors), hint=result.hints[0] if result.hints else "",
            errors=[
                {"path": d.path, "line": d.line, "column": d.column, "message": d.message}
                for d in errors[:10]
            ],
        )
        return result

    def _pause_monitors(self, port: str, emit: Any) -> list[tuple[str, int]]:
        """Close ECC's monitors that would hold the upload port."""
        with self._lock:
            states = [s for s in self._states.values() if not port or s.port == port]
        paused = []
        for state in states:
            if self.disconnect(state.port):
                paused.append((state.port, state.baud))
                emit(f"Serial monitor on {state.port} paused for the upload.")
        return paused

    def _resume_monitors(self, paused: list[tuple[str, int]], emit: Any) -> None:
        """Reopen monitors after an upload; boards re-enumerate, so retry briefly."""
        for port, baud in paused:
            for attempt in range(6):
                try:
                    self.connect(port, baud)
                    emit(f"Serial monitor on {port} reopened.")
                    break
                except DeviceError as exc:
                    if attempt == 5:
                        emit(f"Could not reopen the serial monitor on {port}: {exc}")
                    else:
                        time.sleep(0.5)


#: One shared parser - :class:`NumericParser` is stateless apart from its flags.
_PARSER = NumericParser()


def detect_level_line(text: str) -> str:
    """Alias for :func:`~ecc.modules.embedded.serial.detect_level`.

    Named so the reader loop reads as ``detect_level_line(text)`` at the call
    site while the shared implementation stays in :mod:`.serial`.
    """
    return detect_level(text)


__all__ = [
    "ChannelSample",
    "EmbeddedService",
]