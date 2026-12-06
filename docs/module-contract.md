# Module contract

Every feature module under `src/ecc/modules/<id>/` must follow this shape.
`tests/test_architecture.py` enforces the import rules mechanically.

## Files

```
<id>/
  __init__.py   # register() + create_view() + __all__
  service.py    # headless logic — MUST NOT import PySide6.QtWidgets
  view.py       # PySide6 widgets — free to use Qt
  constants.py  # ids, labels, colours (optional)
```

## `__init__.py`

```python
from typing import Any
from ecc.core.events import EventBus

def register(container: Any, events: EventBus) -> Any:
    """Create the service, register it under its id, return it."""

def create_view(container: Any, events: EventBus, parent: Any = None) -> Any:
    """Create the module's main widget (lazily, once, by the shell)."""
```

## Registering a module

Modules are listed in `ecc/modules/__init__.py`. Everything in `MODULES` is
imported and registered; `SIDEBAR` is the subset with a clickable row.

A module that only supplies a service sets `in_sidebar=False`. `workspace` is
the example: the Home dashboard, the IDE and the status bar all call it, but the
user reaches those features elsewhere. Forgetting to register it is silent —
the consumer just sees `container.get(...)` return `None`.

## Rules

1. **Services never import Qt widgets.** `PySide6.QtCore` is allowed only for
   `Signal`/`Slot` free code — in practice, services should import no Qt at all.
2. **Services never import another module's `service.py`.** Cross-module access
   goes through `container.require("<id>")` or the event bus.
3. **Services talk to storage through repositories**, obtained from the session
   handed to them by the container's `database` service.
4. **Views never write to the database directly.** They call the service.
5. **Expose state consistently.** If a service publishes something as a
   *property*, consumers read it as an attribute. Routing a property through a
   `getattr(service, name)(...)` call raises `TypeError`, and a broad
   `except Exception` around it turns that into a permanently blank panel with
   only a DEBUG line to show for it.
6. **Every long operation publishes progress events** on the shared bus, so
   the shell can route them to the status bar / bottom panel without knowing
   what the operation was.
7. Public entry points are documented with a one-line summary and, where the
   behaviour is non-obvious, a note explaining *why*.
8. **`view.py.__init__` never blocks.** No `subprocess`, no socket, no
   filesystem walk — a constructor that blocks freezes the window with no way
   out. Do the slow part from a `Worker` or from `showEvent`. Module views are
   built lazily on first selection, so an expensive constructor delays only that
   module, not start-up; see [performance.md](performance.md).

## Service conventions

| Aspect | Convention |
|---|---|
| Naming | `name` class attribute equals the module id |
| Lifecycle | Optional `start()` / `stop()`; the container calls them |
| Errors | Raise `ecc.core.errors.ECCError` subclasses, never bare `Exception` |
| Logging | `get_logger(__name__)` — never `print` |
| Secrets | Never log or store a token; use `CredentialService` |
| Threads | Long work goes through `ecc.core.qt.Worker`, results published on the bus |

## Available services (register order)

| Id | Type | Provides |
|---|---|---|
| `database` | `ecc.data.db.Database` | `.session()` context manager, `.stats()`, `.integrity_check()`, `.vacuum()` |
| `config` | `ecc.core.config.AppConfig` | section objects: `ui`, `editor`, `terminal`, `execution`, `ai`, `embedded`, `vision`, `git`, `monitor` |
| `events` | `ecc.core.events.EventBus` | `.publish(topic, **payload)`, `.subscribe(topic, handler)` |
| `commands` | `ecc.core.command.CommandRegistry` | `.register(Command(...))` for the palette |
| `credentials` | `ecc.core.security.CredentialService` | `.get/set/delete/mask(key)` |
| `workspace` | `WorkspaceService` | active project, open files |
| `execution` | `ExecutionService` | run code |

New services register themselves the same way, so later modules may depend on
earlier ones.