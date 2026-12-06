"""Settings widgets: generated config forms, credentials and tool survey."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ecc.core.errors import ECCError
from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker

_log = get_logger(__name__)


class SectionForm(QWidget):
    """Auto-generated editor for one config section."""

    changed = Signal()

    def __init__(self, container: Any, section: str, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.section = section
        self._editors: dict[str, Any] = {}
        self.form = QFormLayout(self)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("settings") if self.container else None

    def refresh(self) -> None:
        service = self._service
        while self.form.rowCount():
            self.form.removeRow(0)
        self._editors.clear()
        if service is None:
            return
        try:
            entries = service.describe()[self.section]
        except ECCError as exc:
            _log.debug("settings.describe_failed error=%s", exc)
            return
        for entry in entries:
            key, value, kind = entry["key"], entry["value"], entry["kind"]
            editor = self._editor_for(key, value, kind)
            self._editors[key] = (editor, kind)
            self.form.addRow(f"{key}:", editor)

    def _editor_for(self, key: str, value: Any, kind: str) -> Any:
        if kind == "bool":
            box = QCheckBox()
            box.setChecked(bool(value))
            box.stateChanged.connect(lambda _s, k=key: self._write(k))
            return box
        if kind == "int":
            spin = QSpinBox()
            spin.setRange(-1_000_000, 1_000_000)
            spin.setValue(int(value or 0))
            spin.valueChanged.connect(lambda _v, k=key: self._write(k))
            return spin
        if kind == "float":
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1_000_000.0)
            spin.setValue(float(value or 0.0))
            spin.valueChanged.connect(lambda _v, k=key: self._write(k))
            return spin
        if kind == "list":
            edit = QLineEdit(", ".join(str(v) for v in (value or [])))
            edit.setPlaceholderText("comma, separated, values")
            edit.editingFinished.connect(lambda k=key: self._write(k))
            return edit
        if "theme" in key and isinstance(value, str) and value in ("dark", "light"):
            combo = QComboBox()
            combo.addItems(["dark", "light"])
            combo.setCurrentText(value)
            combo.currentTextChanged.connect(lambda _t, k=key: self._write(k))
            return combo
        if "provider" in key and isinstance(value, str):
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItems(["none", "openai", "anthropic", "gemini", "ollama", "echo"])
            combo.setCurrentText(value)
            combo.currentTextChanged.connect(lambda _t, k=key: self._write(k))
            return combo
        edit = QLineEdit(str(value or ""))
        edit.editingFinished.connect(lambda k=key: self._write(k))
        return edit

    def _coerce(self, key: str) -> Any:
        editor, kind = self._editors[key]
        if kind == "bool":
            return editor.isChecked()
        if kind in ("int", "float"):
            return editor.value()
        if kind == "list":
            return [part.strip() for part in editor.text().split(",") if part.strip()]
        if isinstance(editor, QComboBox):
            return editor.currentText()
        return editor.text()

    def _write(self, key: str) -> None:
        service = self._service
        if service is None:
            return
        try:
            service.set_value(self.section, key, self._coerce(key))
        except ECCError as exc:
            _log.warning("settings.write_failed error=%s", exc)


class CredentialsPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self.rows: list[tuple[str, QLineEdit]] = []
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "API keys are stored in the OS credential manager (or ECC_SECRET_* "
            "environment variables), never in settings.json."
        ))
        form = QFormLayout()
        service = self._service
        entries = service.credential_list() if service else []
        for entry in entries:
            edit = QLineEdit()
            edit.setEchoMode(QLineEdit.EchoMode.Password)
            edit.setPlaceholderText(entry["masked"] or "not set")
            save = QPushButton("Save")
            save.clicked.connect(lambda _c, k=entry["key"], e=edit: self._save(k, e))
            clear = QPushButton("Clear")
            clear.clicked.connect(lambda _c, k=entry["key"], e=edit: self._clear(k, e))
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(save)
            row.addWidget(clear)
            wrap = QWidget()
            wrap.setLayout(row)
            form.addRow(f"{entry['label']}:", wrap)
            self.rows.append((entry["key"], edit))
        save_all = QPushButton("Save settings to disk")
        save_all.clicked.connect(self._save_all)
        layout.addLayout(form)
        layout.addWidget(save_all)
        layout.addStretch(1)

    @property
    def _service(self) -> Any:
        return self.container.get("settings") if self.container else None

    def _save(self, key: str, edit: QLineEdit) -> None:
        service = self._service
        if service is None:
            return
        try:
            service.set_credential(key, edit.text().strip())
        except ECCError as exc:
            QMessageBox.warning(self, "Credential", str(exc))
            return
        edit.clear()
        edit.setPlaceholderText(service._credentials().mask(key))

    def _clear(self, key: str, edit: QLineEdit) -> None:
        service = self._service
        if service is None:
            return
        service.delete_credential(key)
        edit.clear()
        edit.setPlaceholderText("not set")

    def _save_all(self) -> None:
        service = self._service
        if service is not None:
            service.save()


class ToolsPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        self._auto_scanned = False
        self._scan_worker: Any = None
        self.tools = QListWidget()
        self.rescan_button = QPushButton("Re-scan tools")
        self.rescan_button.clicked.connect(self._rescan)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tools)
        layout.addWidget(self.rescan_button)
        self.refresh()

    @property
    def _service(self) -> Any:
        return self.container.get("settings") if self.container else None

    def refresh(self) -> None:
        """Render the cached survey; the expensive probe runs on demand."""
        service = self._service
        self.tools.clear()
        if service is None:
            return
        try:
            tools = service.tools()
        except ECCError as exc:
            _log.debug("settings.tools_failed error=%s", exc)
            return
        for tool in tools:
            mark = "✓" if tool["available"] else "✗"
            self.tools.addItem(f"{mark} {tool['tool']}: {tool['path'] or 'not found'}")
        if not tools:
            if not self._auto_scanned:
                # First launch: nothing surveyed yet.  Probe in the background so
                # the panel paints immediately instead of blocking on five
                # subprocesses, and so the result is persisted for next time.
                self._auto_scanned = True
                self.tools.addItem("Scanning for tools…")
                self._rescan()
            else:
                self.tools.addItem("No tools found - press Re-scan to probe again.")

    def _rescan(self) -> None:
        service = self._service
        if service is None or self._scan_worker is not None:
            return
        self.rescan_button.setEnabled(False)
        self.tools.clear()
        self.tools.addItem("Scanning…")
        # Probing shells out to every binary on PATH - keep it off the GUI thread.
        worker = Worker(service.detect_tools)
        self._scan_worker = worker
        worker.signals.finished.connect(self._on_scan_finished)
        worker.start()

    def _on_scan_finished(self) -> None:
        self._scan_worker = None
        self.rescan_button.setEnabled(True)
        # Guard the auto-scan: a probe that finds nothing would otherwise leave
        # the table empty and refresh() would immediately queue another one.
        self._auto_scanned = True
        self.refresh()


class PathsPanel(QWidget):
    def __init__(self, container: Any, parent: Any = None) -> None:
        super().__init__(parent)
        service = container.get("settings") if container else None
        form = QFormLayout(self)
        try:
            paths = service.paths() if service else {}
        except ECCError:
            paths = {}
        for key, value in paths.items():
            label = QLabel(str(value))
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow(f"{key}:", label)


class SettingsWidget(QWidget):
    """The module's main view."""

    def __init__(self, container: Any, events: EventBus, parent: Any = None) -> None:
        super().__init__(parent)
        self.container = container
        tabs = QTabWidget()
        service = container.get("settings") if container else None
        sections = service.sections() if service else []
        titles = {s: service.section_title(s) for s in sections} if service else {}
        left = QListWidget()
        self.forms: dict[str, SectionForm] = {}
        for section in sections:
            left.addItem(f"{titles.get(section, section)}")
            self.forms[section] = SectionForm(container, section)
        left.currentRowChanged.connect(self._show)

        self.pages = QStackedWidget()
        for section in sections:
            self.pages.addWidget(self.forms[section])
        left.setMaximumWidth(200)
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.pages)
        split.setSizes([180, 520])
        tabs.addTab(split, "General")
        tabs.addTab(CredentialsPanel(container), "Credentials")
        tabs.addTab(ToolsPanel(container), "Tools")
        tabs.addTab(PathsPanel(container), "Paths")

        save_button = QPushButton("Save all settings")
        save_button.clicked.connect(lambda: service.save() if service else None)
        reset_button = QPushButton("Reset to defaults")
        reset_button.clicked.connect(self._reset)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(reset_button)
        buttons.addWidget(save_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(tabs, 1)
        layout.addLayout(buttons)
        self._left = left

    def _show(self, row: int) -> None:
        self.pages.setCurrentIndex(max(row, 0))

    def _reset(self) -> None:
        service = self.container.get("settings") if self.container else None
        if service is None:
            return
        answer = QMessageBox.question(
            self, "Reset settings", "Reset ALL settings to defaults?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        service.reset_all()
        for form in self.forms.values():
            form.refresh()


__all__ = ["CredentialsPanel", "PathsPanel", "SectionForm", "SettingsWidget", "ToolsPanel"]
