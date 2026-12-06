"""Dynamic module loading and lifecycle management.

The shell never imports module packages directly; it walks
:data:`ecc.modules.MODULES`, imports ``ecc.modules.<id>`` and calls its
``register``/``create_view`` factories.  A module that fails to import is logged
and skipped rather than taking the whole application down.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.services import ServiceContainer
from ecc.modules import MODULES, ModuleSpec


@dataclass
class LoadedModule:
    spec: ModuleSpec
    service: Any = None
    view_factory: Any = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


@dataclass
class ModuleRegistry:
    """Imports modules, instantiates their services and tracks failures."""

    container: ServiceContainer
    events: EventBus
    modules: list[LoadedModule] = field(default_factory=list)

    def load_all(self) -> list[LoadedModule]:
        for spec in MODULES:
            self.modules.append(self.load(spec))
        return self.modules

    def load(self, spec: ModuleSpec) -> LoadedModule:
        log = get_logger(__name__)
        try:
            package = importlib.import_module(spec.import_path)
        except Exception as exc:  # noqa: BLE001 - a broken module must not kill boot
            log.exception("module.import_failed id=%s", spec.id, exc_info=exc)
            self.events.publish(Topic.ERROR_RAISED, source=spec.id, message=f"{exc}")
            return LoadedModule(spec=spec, error=f"import failed: {exc}")

        # Idempotent: a service that already belongs to this module is reused
        # rather than constructed twice, so repeated loading never orphans
        # state (reader threads, caches, DB handles).  Anything else under the
        # same name (e.g. the raw Database the bootstrap registers before the
        # database module wraps it) is replaced by running the factory.
        service: Any = None
        if self.container is not None:
            existing = self.container.get(spec.id)
            if existing is not None and type(existing).__module__.startswith(
                f"ecc.modules.{spec.id}."
            ):
                service = existing
                log.debug("module.reused id=%s", spec.id)
        if service is None:
            try:
                factory = getattr(package, spec.service_factory, None)
                if callable(factory):
                    service = factory(self.container, self.events)
            except Exception as exc:  # noqa: BLE001
                log.exception("module.service_failed id=%s", spec.id, exc_info=exc)
                self.events.publish(Topic.ERROR_RAISED, source=spec.id, message=f"{exc}")
                return LoadedModule(spec=spec, error=f"service failed: {exc}")

        view_factory = getattr(package, spec.view_factory, None)
        log.debug("module.loaded id=%s service=%s view=%s", spec.id, bool(service), bool(view_factory))
        return LoadedModule(spec=spec, service=service, view_factory=view_factory)

    def get(self, module_id: str) -> LoadedModule | None:
        return next((m for m in self.modules if m.spec.id == module_id), None)

    def view(self, module_id: str, parent: Any = None) -> Any | None:
        """Instantiate a module's main view (cached on the registry)."""
        loaded = self.get(module_id)
        if loaded is None or not loaded.ok or loaded.view_factory is None:
            return None
        if getattr(loaded, "_view", None) is None:
            loaded._view = loaded.view_factory(self.container, self.events, parent)
        return loaded._view

    def sidebar_entries(self) -> list[tuple[ModuleSpec, Any]]:
        """(spec, view) pairs for the sidebar; views are created lazily.

        Service-only modules are registered but have no row of their own.
        """
        return [(m.spec, None) for m in self.modules if m.ok and m.spec.in_sidebar]

    @property
    def failures(self) -> list[LoadedModule]:
        return [m for m in self.modules if not m.ok]