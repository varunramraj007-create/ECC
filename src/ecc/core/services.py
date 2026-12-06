"""Service locator / plugin registry.

The application shell owns a :class:`ServiceContainer`.  Modules register their
headless services here at start-up; views look services up by name.  This is the
only sanctioned way for modules to reach each other - direct imports between
two module services are forbidden by ``tests/test_architecture.py``.

Services are plain objects with an optional ``start()`` / ``stop()`` lifecycle
and they should call ``container.register(self, name)`` in ``__init__``.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from ecc.core.errors import ServiceNotFoundError
from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger


@runtime_checkable
class Service(Protocol):
    """Optional lifecycle contract implemented by module services."""

    name: str

    def start(self) -> None: ...

    def stop(self) -> None: ...


class ServiceContainer:
    """Thread-safe registry of long-lived application services."""

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self._lock = threading.RLock()
        self._services: dict[str, Any] = {}
        self._order: list[str] = []
        self.events = event_bus or EventBus()

    # ------------------------------------------------------------- registry
    def register(self, service: Any, name: str | None = None, *, replace: bool = False) -> Any:
        key = name or getattr(service, "name", None) or type(service).__name__.lower()
        with self._lock:
            if key in self._services and not replace:
                raise ServiceNotFoundError(f"Service {key!r} is already registered", service=key)
            if key not in self._services:
                self._order.append(key)
            self._services[key] = service
        get_logger(__name__).debug("service.registered name=%s type=%s", key, type(service).__name__)
        return service

    def unregister(self, name: str) -> Any | None:
        with self._lock:
            if name in self._order:
                self._order.remove(name)
            return self._services.pop(name, None)

    def get(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return self._services.get(name, default)

    def require(self, name: str) -> Any:
        service = self.get(name)
        if service is None:
            raise ServiceNotFoundError(
                f"Service {name!r} is not registered",
                service=name,
                available=sorted(self._services),
            )
        return service

    def find(self, name: str) -> Any | None:
        return self.get(name)

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._services

    def names(self) -> list[str]:
        with self._lock:
            return list(self._order)

    def items(self) -> Iterator[tuple[str, Any]]:
        with self._lock:
            return iter([(name, self._services[name]) for name in self._order])

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.has(name)

    def __len__(self) -> int:
        return len(self._services)

    # ------------------------------------------------------------ lifecycle
    def start_all(self) -> None:
        log = get_logger(__name__)
        for name in self.names():
            service = self._services.get(name)
            starter = getattr(service, "start", None)
            if callable(starter):
                try:
                    starter()
                    log.debug("service.started name=%s", name)
                except Exception as exc:  # noqa: BLE001 - one bad service must not kill boot
                    log.exception("service.start_failed name=%s", name, exc_info=exc)
                    self.events.publish("app.error", source=name, message=str(exc))

    def stop_all(self) -> None:
        log = get_logger(__name__)
        for name in reversed(self.names()):
            service = self._services.get(name)
            stopper = getattr(service, "stop", None)
            if callable(stopper):
                try:
                    stopper()
                except Exception as exc:  # noqa: BLE001
                    log.exception("service.stop_failed name=%s", name, exc_info=exc)

    def __enter__(self) -> ServiceContainer:  # pragma: no cover - convenience
        return self

    def __exit__(self, *_exc: object) -> None:  # pragma: no cover
        self.stop_all()