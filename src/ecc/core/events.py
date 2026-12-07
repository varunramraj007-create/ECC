"""The ECC event bus.

Every module talks to every other module through this bus instead of holding
direct references.  That keeps the dependency graph shallow and testable: a
service can be instantiated standalone and subscribed to, with no UI at all.

Design
------
* Topics are dotted strings, e.g. ``"ide.file.opened"``.
* Handlers are called synchronously on the publishing thread, in subscription
  order, wrapped in :func:`ecc.core.logging.get_logger`.
* A handler exception is logged and swallowed - one bad listener must never
  break the publisher.
* ``subscribe`` returns a :class:`Subscription` that is a context manager, so
  a service can scope listeners to its own lifetime::

      with bus.subscribe("git.status.changed", self.on_status):
          repo.open(path)
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ecc.core.errors import EventBusError

Handler = Callable[..., None]


class Topic(str, Enum):
    """Canonical topic names.

    Modules publish/subscribe with these constants rather than raw strings so
    typos surface immediately.  ``str`` subclassing keeps them usable as plain
    strings in logging and in the UI.
    """

    # ---- lifecycle -----------------------------------------------------
    APP_STARTED = "app.started"
    APP_SHUTDOWN = "app.shutdown"
    ERROR_RAISED = "app.error"

    # ---- navigation / shell --------------------------------------------
    NAV_REQUESTED = "nav.requested"
    COMMAND_REQUESTED = "command.requested"
    STATUS_MESSAGE = "app.status_message"
    NOTIFY = "app.notify"

    # ---- projects -------------------------------------------------------
    PROJECT_OPENED = "project.opened"
    PROJECT_CLOSED = "project.closed"
    PROJECT_CHANGED = "project.changed"

    # ---- ide / files ----------------------------------------------------
    FILE_OPENED = "ide.file.opened"
    FILE_CLOSED = "ide.file.closed"
    FILE_SAVED = "ide.file.saved"
    FILE_CHANGED_ON_DISK = "ide.file.changed_on_disk"
    FILE_CREATED = "ide.file.created"
    FILE_DELETED = "ide.file.deleted"
    FILE_RENAMED = "ide.file.renamed"
    EDITOR_SELECTION_CHANGED = "ide.selection.changed"
    CODE_RUN_STARTED = "ide.run.started"
    CODE_RUN_FINISHED = "ide.run.finished"

    # ---- terminal -------------------------------------------------------
    TERMINAL_OUTPUT = "terminal.output"
    TERMINAL_COMMAND_SUBMITTED = "terminal.command.submitted"
    TERMINAL_COMMAND_FINISHED = "terminal.command.finished"
    TERMINAL_CLOSED = "terminal.closed"

    # ---- git ------------------------------------------------------------
    GIT_STATUS_CHANGED = "git.status.changed"
    GIT_COMMIT = "git.commit"
    GIT_LOG = "git.log"
    GIT_BRANCH_CHANGED = "git.branch.changed"
    GIT_OPERATION_STARTED = "git.operation.started"
    GIT_OPERATION_FINISHED = "git.operation.finished"

    # ---- ai -------------------------------------------------------------
    AI_MESSAGE = "ai.message"
    AI_STREAM_CHUNK = "ai.stream.chunk"
    AI_REQUEST_STARTED = "ai.request.started"
    AI_REQUEST_FINISHED = "ai.request.finished"
    AI_CONTEXT_CHANGED = "ai.context.changed"
    #: The user applied (or undid) a change the folder agent proposed.
    AI_EDIT_APPLIED = "ai.edit.applied"
    #: Credentials or endpoints changed: drop cached provider probe verdicts.
    AI_CREDENTIALS_CHANGED = "ai.credentials.changed"

    # ---- embedded -------------------------------------------------------
    DEVICE_CONNECTED = "device.connected"
    DEVICE_DISCONNECTED = "device.disconnected"
    DEVICE_DATA = "device.data"
    DEVICE_ERROR = "device.error"
    #: A firmware build or upload finished (summary only, no output).
    FIRMWARE_FINISHED = "device.firmware.finished"

    # ---- computer vision ------------------------------------------------
    CV_FRAME_CAPTURED = "vision.frame.captured"
    CV_DETECTIONS = "vision.detections"
    CV_OCR_RESULT = "vision.ocr.result"
    CV_PIPELINE_ERROR = "vision.pipeline.error"

    # ---- dsa / learning -------------------------------------------------
    DSA_SUBMISSION = "dsa.submission"
    DSA_SOLVED = "dsa.solved"
    LEARNING_PROGRESS = "learning.progress"
    STREAK_UPDATED = "learning.streak"

    # ---- tasks / notes --------------------------------------------------
    TASK_CHANGED = "tasks.changed"
    NOTE_CHANGED = "notes.changed"
    #: An entry was added to (or folded into) a project's JOURNAL.md.
    JOURNAL_CHANGED = "journal.changed"

    # ---- monitoring -----------------------------------------------------
    METRICS_SAMPLED = "monitor.metrics"
    DEVICE_LIST_CHANGED = "monitor.devices"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


def _topic_str(topic: str | Topic) -> str:
    return topic.value if isinstance(topic, Topic) else str(topic)


@dataclass(eq=False)
class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`."""

    id: str
    topic: str
    handler: Handler
    bus_id: int
    once: bool = False
    _bus_ref: EventBus | None = field(default=None, repr=False, compare=False)

    def unsubscribe(self) -> None:
        if self._bus_ref is not None:
            self._bus_ref.unsubscribe(self.id)

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.unsubscribe()


@dataclass
class Event:
    """An immutable envelope delivered to subscribers."""

    topic: str
    payload: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    timestamp: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def get(self, key: str, default: Any = None) -> Any:
        return self.payload.get(key, default)


class EventBus:
    """Thread-safe, synchronous publish/subscribe hub."""

    MAX_HISTORY = 500

    def __init__(self, *, keep_history: bool = True) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[Subscription]] = defaultdict(list)
        self._wildcard: list[Subscription] = []
        self._history: deque[Event] = deque(maxlen=self.MAX_HISTORY)
        self._keep_history = keep_history
        self._seq = 0

    # ------------------------------------------------------------ subscribe
    def subscribe(
        self,
        topic: str | Topic,
        handler: Handler,
        *,
        once: bool = False,
        wildcard: bool = False,
    ) -> Subscription:
        if not callable(handler):
            raise EventBusError("Handler must be callable", topic=_topic_str(topic))
        key = "*" if wildcard else _topic_str(topic)
        sub = Subscription(
            id=uuid.uuid4().hex[:12],
            topic=key,
            handler=handler,
            bus_id=self._seq,
            once=once,
        )
        sub._bus_ref = self
        with self._lock:
            self._seq += 1
            if wildcard:
                self._wildcard.append(sub)
            else:
                self._subscribers[key].append(sub)
        return sub

    def subscribe_many(
        self, mapping: dict[str, Handler], *, wildcard: bool = False
    ) -> list[Subscription]:
        """Subscribe several topics at once; returns handles for teardown."""
        return [self.subscribe(t, h, wildcard=wildcard) for t, h in mapping.items()]

    def unsubscribe(self, subscription_id: str) -> bool:
        with self._lock:
            for bucket in (self._subscribers, {"*": self._wildcard}):
                for key, subs in bucket.items():
                    for sub in subs[:]:
                        if sub.id == subscription_id:
                            subs.remove(sub)
                            if not subs and bucket is self._subscribers:
                                self._subscribers.pop(key, None)
                            return True
        return False

    def unsubscribe_all(self, *, source_prefix: str | None = None) -> int:
        """Drop every subscription (optionally only those whose id matches)."""
        with self._lock:
            removed = 0
            for key in list(self._subscribers):
                self._subscribers.pop(key, None)
            removed += len(self._wildcard)
            self._wildcard.clear()
            if source_prefix:
                removed = 0
                for _key, subs in list(self._subscribers.items()):
                    for sub in subs[:]:
                        if sub.id.startswith(source_prefix):
                            subs.remove(sub)
                            removed += 1
            return removed

    # --------------------------------------------------------------- publish
    def publish(self, topic: str | Topic, /, **payload: Any) -> Event:
        """Publish an event.  Handler exceptions are logged, never raised."""
        event = Event(topic=_topic_str(topic), payload=dict(payload))
        return self.publish_event(event)

    def publish_event(self, event: Event) -> Event:
        from ecc.core.logging_setup import get_logger

        log = get_logger(__name__)
        with self._lock:
            if self._keep_history:
                self._history.append(event)
            targets = list(self._subscribers.get(event.topic, ())) + list(self._wildcard)
        for sub in targets:
            try:
                sub.handler(event)
            except Exception as exc:  # noqa: BLE001 - listeners must not break publishers
                log.exception(
                    "event.handler_failed topic=%s handler=%s", event.topic, getattr(sub.handler, "__qualname__", sub.handler), exc_info=exc
                )
            finally:
                if sub.once:
                    self.unsubscribe(sub.id)
        return event

    # ---------------------------------------------------------------- utils
    def history(self, topic: str | None = None, limit: int = 50) -> list[Event]:
        with self._lock:
            events = list(self._history)
        if topic:
            events = [e for e in events if e.topic == topic]
        return events[-limit:]

    def subscriber_count(self, topic: str | Topic | None = None) -> int:
        with self._lock:
            if topic is None:
                return sum(len(v) for v in self._subscribers.values()) + len(self._wildcard)
            key = _topic_str(topic)
            return len(self._subscribers.get(key, ())) + len(self._wildcard)

    def topics(self) -> list[str]:
        with self._lock:
            return sorted(self._subscribers.keys())

    def clear(self) -> None:
        with self._lock:
            self._subscribers.clear()
            self._wildcard.clear()
            self._history.clear()


class QtEventBridge:
    """Marshal events onto the Qt main thread.

    Services run on worker threads; widgets may only be touched from the GUI
    thread.  The shell installs one bridge, services call
    :meth:`publish_threadsafe` and the payload lands in the main loop.
    """

    def __init__(self, bus: EventBus) -> None:
        from PySide6.QtCore import QObject, Qt, Signal  # noqa: PLC0415

        class _Relay(QObject):
            fired = Signal(object)

        self._relay = _Relay()
        self._relay.fired.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        self._bus = bus
        self._sub = bus.subscribe("*", self._relay.fired.emit, wildcard=True)

    def _deliver(self, event: Event) -> None:
        self._bus.publish_event(event)

    def dispose(self) -> None:
        self._sub.unsubscribe()
        self._relay.deleteLater()


#: Process wide bus.  Tests build isolated buses instead of using this one.
bus = EventBus()


def publish(topic: str | Topic, /, **payload: Any) -> Event:
    """Convenience wrapper around the global :data:`bus`."""
    return bus.publish(topic, **payload)


def subscribe(topic: str | Topic, handler: Handler, **kwargs: Any) -> Subscription:
    return bus.subscribe(topic, handler, **kwargs)


def iter_topics() -> Iterator[str]:  # pragma: no cover - convenience
    yield from bus.topics()