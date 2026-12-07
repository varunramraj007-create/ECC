"""Architecture tests: the module contract, enforced mechanically.

Rules (see ``docs/module-contract.md``):

* headless files (``service.py`` plus the named helper modules) must not
  import ``PySide6.QtWidgets`` - services run without a display,
* headless files must not import another module's service/client/view at
  *module top level* (lazy, function-level imports of the Qt-free execution
  engine are tolerated),
* views must not touch the database directly (no sqlalchemy, no repositories,
  no ``.session()`` calls),
* every entry in ``MODULES`` resolves to a package exposing ``register`` and
  ``create_view``,
* every service registers headlessly under its module id.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ecc.modules import MODULES  # noqa: E402

# Files that must stay Qt-free, per module: service.py plus these helpers.
# An entry ending in "/" is a package: every .py file inside it is checked.
HEADLESS = {
    "ai": ["service.py", "providers.py", "context.py", "prompts.py", "router.py", "assistant.py",
           "agent.py"],
    "dsa": ["service.py", "judge.py", "problem_bank.py"],
    "embedded": ["service.py", "serial.py", "firmware.py"],
    "execution": ["engine.py"],
    "git": ["service.py", "client.py"],
    "ide": ["service.py", "documents.py", "fileio.py", "symbols.py", "highlighter.py"],
    "learning": ["service.py"],
    "home": ["service.py"],
    "projects": ["service.py"],
    "tasks": ["service.py"],
    "notes": ["service.py"],
    "journal": ["service.py"],
    "database": ["service.py"],
    "monitor": ["service.py"],
    "settings": ["service.py"],
    "terminal": ["service.py", "shells.py", "history.py", "explainer.py"],
    "vision": ["service.py", "pipeline/"],
    "workspace": ["service.py"],
}


def _module_files(module_id: str, names: list[str]) -> list[Path]:
    base = SRC / "ecc" / "modules" / module_id
    files: list[Path] = []
    for name in names:
        if name.endswith("/"):
            files.extend(sorted((base / name).glob("*.py")))
        elif (base / name).is_file():
            files.append(base / name)
    return files


def _top_level_imports(path: Path) -> list[str]:
    """Module-level ``from x import …`` / ``import x`` targets only."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    targets: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            targets.append(node.module)
    return targets


class TestHeadless:
    @pytest.mark.parametrize("module_id", sorted(HEADLESS))
    def test_headless_entries_exist(self, module_id: str):
        """A renamed or split file must not silently drop out of the Qt check."""
        base = SRC / "ecc" / "modules" / module_id
        missing = [
            name
            for name in HEADLESS[module_id]
            if not (base / name.rstrip("/")).exists()
            or (name.endswith("/") and not any((base / name).glob("*.py")))
        ]
        if module_id == "execution":
            missing = [m for m in missing if m != "service.py"]
        assert not missing, f"HEADLESS lists missing files for {module_id}: {missing}"

    @pytest.mark.parametrize("module_id", sorted(HEADLESS))
    def test_service_file_exists(self, module_id: str):
        base = SRC / "ecc" / "modules" / module_id
        assert (base / "service.py").is_file() or module_id == "execution", (
            f"{module_id} has no service.py"
        )

    @pytest.mark.parametrize("module_id", sorted(HEADLESS))
    def test_no_qt_widgets(self, module_id: str):
        offenders = []
        for path in _module_files(module_id, HEADLESS[module_id]):
            for target in _top_level_imports(path):
                if target.startswith("PySide6.QtWidgets"):
                    offenders.append(f"{path.name}: {target}")
            # function-level imports are tolerable only outside service.py
            if path.name != "service.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = (
                        [a.name for a in node.names]
                        if isinstance(node, ast.Import)
                        else [node.module or ""]
                    )
                    for mod in mods:
                        if "QtWidgets" in mod:
                            offenders.append(f"{path.name} (nested): {mod}")
        assert not offenders, f"QtWidgets in headless files: {offenders}"

    @pytest.mark.parametrize("module_id", sorted(HEADLESS))
    def test_no_cross_module_service_imports(self, module_id: str):
        """A service may only use its own package (plus the Qt-free engine)."""
        offenders = []
        for path in _module_files(module_id, HEADLESS[module_id]):
            for target in _top_level_imports(path):
                if not target.startswith("ecc.modules."):
                    continue
                own = f"ecc.modules.{module_id}."
                if target.startswith(own) or target == f"ecc.modules.{module_id}":
                    continue
                # the execution engine is headless and Qt-free: sharing it is fine
                if target.startswith("ecc.modules.execution.engine"):
                    continue
                offenders.append(f"{path.name}: {target}")
        assert not offenders, f"cross-module imports: {offenders}"


class TestViews:
    def _view_files(self) -> list[Path]:
        """Every view source: ``<id>/view.py``, or each file of a ``<id>/view/`` package.

        Without the package form, splitting a large view into a package would
        silently drop it out of every rule below.
        """
        modules = SRC / "ecc" / "modules"
        return sorted([*modules.glob("*/view.py"), *modules.glob("*/view/*.py")])

    def test_every_view_imports_qt(self):
        by_module: dict[str, bool] = {}
        for path in self._view_files():
            module = path.parent.name if path.name == "view.py" else path.parent.parent.name
            targets = _top_level_imports(path)
            by_module[module] = by_module.get(module, False) or any(
                t.startswith("PySide6") for t in targets
            )
        assert by_module, "no view files found"
        assert all(by_module.values()), f"views importing no Qt: {by_module}"

    def test_view_packages_are_covered(self):
        files = {str(p.relative_to(SRC)).replace("\\", "/") for p in self._view_files()}
        assert any("/ide/view/" in f for f in files), "ide view package not scanned"

    def test_views_do_not_touch_the_database(self):
        offenders = []
        for path in self._view_files():
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                    ("sqlalchemy", "ecc.data.repositories")
                ):
                    offenders.append(f"{path.relative_to(SRC)}: {node.module}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(("sqlalchemy", "ecc.data.repositories")):
                            offenders.append(f"{path.parent.name}: {alias.name}")
            for needle in (".session()", "session_factory()", "Database("):
                if needle in text:
                    offenders.append(f"{path.parent.name}: {needle}")
        assert not offenders, f"database access in views: {offenders}"

    def test_views_talk_to_services_not_clients(self):
        """Views may use their own service; raw clients belong to services."""
        offenders = []
        for path in self._view_files():
            for target in _top_level_imports(path):
                if target.startswith("ecc.modules.") and (
                    target.endswith(".client") or target.endswith(".judge")
                ):
                    offenders.append(f"{path.parent.name}: {target}")
        assert not offenders, f"client use in views: {offenders}"


class TestRegistry:
    def test_module_ids_are_unique(self):
        ids = [m.id for m in MODULES]
        assert len(ids) == len(set(ids))

    def test_expected_modules_present(self):
        ids = {m.id for m in MODULES}
        assert {
            "home", "projects", "ide", "terminal", "git", "ai", "embedded",
            "vision", "dsa", "learning", "tasks", "notes", "database",
            "monitor", "settings",
        } <= ids

    def test_service_only_modules_are_registered_but_not_in_the_sidebar(self):
        """A module can supply a service without owning a sidebar row.

        ``workspace`` is the reason this distinction exists: Home, the IDE and
        the status bar all call it, so it must be registered, but the user
        reaches those features through other modules.
        """
        from ecc.modules import SIDEBAR

        sidebar_ids = {m.id for m in SIDEBAR}
        assert "workspace" in {m.id for m in MODULES}
        assert "workspace" not in sidebar_ids
        # Everything clickable must still be a real, registered module.
        assert sidebar_ids.issubset({m.id for m in MODULES})
        expected = [m.id for m in MODULES if m.in_sidebar]
        assert [m.id for m in SIDEBAR] == expected

    @pytest.mark.parametrize("module_id", sorted(m.id for m in MODULES))
    def test_package_exposes_factories(self, module_id: str):
        import importlib

        package = importlib.import_module(f"ecc.modules.{module_id}")
        assert callable(getattr(package, "register", None)), f"{module_id} has no register()"
        assert callable(getattr(package, "create_view", None)), f"{module_id} has no create_view()"
        assert isinstance(getattr(package, "__all__", []), list)

    def test_register_all_headless(self, container, database):
        """Every service instantiates and registers without a Qt display."""
        import importlib

        container.register(database, "database", replace=True)
        failures = []
        for spec in MODULES:
            package = importlib.import_module(f"ecc.modules.{spec.id}")
            try:
                service = package.register(container, container.events)
            except Exception as exc:  # noqa: BLE001 - collected, asserted below
                failures.append(f"{spec.id}: {exc!r}")
                continue
            assert container.get(spec.id) is service, f"{spec.id} not registered"
            name = getattr(service, "name", "")
            assert name == spec.id, f"{spec.id} service reports name={name!r}"
        assert not failures, "service registration failed:\n" + "\n".join(failures)

    def test_container_start_stop_all(self, container, database):
        import importlib

        container.register(database, "database", replace=True)
        for spec in MODULES:
            importlib.import_module(f"ecc.modules.{spec.id}").register(container, container.events)
        container.start_all()  # must not raise
        container.stop_all()  # must not raise


# ------------------------------------------------------------ error handling
_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


def _handler_is_visible(handler: ast.ExceptHandler) -> bool:
    """True when a handler logs, re-raises or publishes what it caught."""
    for node in ast.walk(ast.Module(body=handler.body, type_ignores=[])):
        if isinstance(node, ast.Raise):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and (node.func.attr in _LOG_METHODS or node.func.attr == "publish")
        ):
            return True
    return False


class TestErrorHandling:
    def test_broad_excepts_are_visible_or_justified(self):
        """``except Exception`` must log, re-raise, publish - or say why not.

        Three defects in this codebase hid behind silent broad excepts and
        showed up only as permanently blank panels (docs/performance.md).  A
        handler that deliberately stays quiet documents itself with
        ``# noqa: BLE001 - <reason>`` on the ``except`` line.
        """
        offenders: list[str] = []
        for path in sorted((SRC / "ecc").rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            lines = source.splitlines()
            for node in ast.walk(ast.parse(source)):
                if not (
                    isinstance(node, ast.ExceptHandler)
                    and isinstance(node.type, ast.Name)
                    and node.type.id in {"Exception", "BaseException"}
                ):
                    continue
                line = lines[node.lineno - 1]
                if _handler_is_visible(node) or "BLE001 - " in line or "no cover - " in line:
                    continue
                offenders.append(f"{path.relative_to(SRC)}:{node.lineno}: {line.strip()}")
        assert not offenders, "silent broad excepts:\n" + "\n".join(offenders)
