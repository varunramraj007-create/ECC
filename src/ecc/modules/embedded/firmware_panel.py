"""The Firmware panel: Build and Upload for the open folder, under the editor.

A thin Qt view over :mod:`ecc.modules.embedded.firmware` and
:meth:`EmbeddedService.run_firmware`.  The panel knows nothing about the
editor: whoever embeds it passes callables for the open folder, the open file
and "save everything before building".

The same panel runs the builds the AI agent asks for (:meth:`start` with
callbacks), so there is one place that owns the port, the board choice and
the "a build is already running" rule.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, code_font, drop_subscriptions, icon
from ecc.modules.embedded.firmware import (
    FirmwareChoice,
    FirmwareError,
    FirmwareProject,
    FirmwareResult,
    get_target,
    parse_diagnostics,
)

_log = get_logger(__name__)

MUTED = "#8b93a5"
OK_COLOR = "#7ec97e"
WARN_COLOR = "#e5c07b"
ERROR_COLOR = "#f2777a"
#: Lines kept in the output pane.
OUTPUT_LINES = 5000


class _Relay(QObject):
    """Carries worker-thread output and bus events onto the GUI thread."""

    line = Signal(str)
    ports = Signal(list)


class _OutputHighlighter(QSyntaxHighlighter):
    """Errors red, warnings amber, the commands ECC ran muted."""

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API name
        color = ""
        lowered = text.lower()
        if text.startswith("> "):
            color = MUTED
        elif ": error:" in lowered or ": fatal error:" in lowered or lowered.startswith("error"):
            color = ERROR_COLOR
        elif ": warning:" in lowered:
            color = WARN_COLOR
        if color:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self.setFormat(0, len(text), fmt)


class FirmwarePanel(QFrame):
    """Board, port, Build / Upload, and the tool's output."""

    #: A compiler message was double-clicked: (absolute path, line).
    open_requested = Signal(str, int)
    #: A build or upload began ("build" / "upload"), whoever asked for it.
    started = Signal(str)
    #: A build or upload ended (``FirmwareResult``).
    finished = Signal(object)
    close_requested = Signal()

    def __init__(
        self,
        service: Any,
        events: EventBus,
        *,
        project_root: Callable[[], str | None],
        active_file: Callable[[], str] | None = None,
        before_run: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("firmwarePanel")
        self.service = service
        self.events = events
        self._project_root = project_root
        self._active_file = active_file or (lambda: "")
        self._before_run = before_run
        self._project: FirmwareProject | None = None
        self._busy = False
        self._stop = False
        self._loading = False
        self._on_line: Callable[[str], None] | None = None
        self._on_done: Callable[[FirmwareResult], None] | None = None
        self.last_result: FirmwareResult | None = None

        title = QLabel("<b>Firmware</b>")
        self.project_label = QLabel("")
        self.project_label.setObjectName("fwProject")
        self.project_label.setStyleSheet(f"color: {MUTED};")
        close = QToolButton()
        close.setText("✕")
        close.setToolTip("Hide the Firmware panel")
        close.clicked.connect(self.close_requested.emit)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(title)
        header.addWidget(self.project_label, 1)
        header.addWidget(close)

        self.board_combo = QComboBox()
        self.board_combo.setObjectName("fwBoard")
        self.board_combo.setMinimumContentsLength(18)
        self.port_combo = QComboBox()
        self.port_combo.setObjectName("fwPort")
        self.port_combo.setEditable(True)
        self.port_combo.setMinimumContentsLength(8)
        self.port_combo.setToolTip("The serial port the board is plugged into")
        self.refresh_ports_button = QToolButton()
        self.refresh_ports_button.setObjectName("fwRefreshPorts")
        self.refresh_ports_button.setIcon(icon("view-refresh"))
        self.refresh_ports_button.setToolTip("Look for boards again")
        self.method_label = QLabel("Upload via")
        self.method_combo = QComboBox()
        self.method_combo.setObjectName("fwMethod")
        self.build_button = QPushButton(icon("run-build"), "Build")
        self.build_button.setObjectName("fwBuild")
        self.build_button.setToolTip("Compile the firmware (Ctrl+Alt+B)")
        self.upload_button = QPushButton(icon("go-up"), "Upload")
        self.upload_button.setObjectName("fwUpload")
        self.upload_button.setToolTip("Compile and upload to the board (Ctrl+Alt+U)")
        self.stop_button = QPushButton(icon("process-stop"), "Stop")
        self.stop_button.setObjectName("fwStop")
        self.stop_button.setEnabled(False)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        self.board_label = QLabel("Board")
        controls.addWidget(self.board_label)
        controls.addWidget(self.board_combo, 2)
        controls.addWidget(QLabel("Port"))
        controls.addWidget(self.port_combo, 1)
        controls.addWidget(self.refresh_ports_button)
        controls.addWidget(self.method_label)
        controls.addWidget(self.method_combo, 1)
        controls.addStretch(0)
        controls.addWidget(self.build_button)
        controls.addWidget(self.upload_button)
        controls.addWidget(self.stop_button)

        self.output = QPlainTextEdit()
        self.output.setObjectName("fwOutput")
        self.output.setReadOnly(True)
        self.output.setFont(code_font(10))
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setMaximumBlockCount(OUTPUT_LINES)
        self.output.setPlaceholderText(
            "Build compiles the firmware; Upload also writes it to the board. "
            "Double-click an error to jump to it."
        )
        self.output.viewport().installEventFilter(self)
        self._highlighter = _OutputHighlighter(self.output.document())

        self.status = QLabel("")
        self.status.setObjectName("fwStatus")
        self.status.setWordWrap(True)
        self.hint = QLabel("")
        self.hint.setObjectName("fwHint")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet(f"color: {WARN_COLOR};")
        self.hint.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addLayout(controls)
        layout.addWidget(self.output, 1)
        layout.addWidget(self.hint)
        layout.addWidget(self.status)

        self.board_combo.currentIndexChanged.connect(self._board_changed)
        self.port_combo.currentTextChanged.connect(lambda _text: self._save_choice())
        self.method_combo.currentIndexChanged.connect(lambda _i: self._save_choice())
        self.refresh_ports_button.clicked.connect(self.scan_ports)
        self.build_button.clicked.connect(lambda: self._clicked("build"))
        self.upload_button.clicked.connect(lambda: self._clicked("upload"))
        self.stop_button.clicked.connect(self.stop)

        self._relay = _Relay(self)
        self._relay.line.connect(self.handle_line)
        self._relay.ports.connect(self.set_ports)
        self._subscriptions = [
            events.subscribe(Topic.DEVICE_LIST_CHANGED, self._on_ports_event),
        ]
        self.refresh()

    # ------------------------------------------------------------ project
    @property
    def project(self) -> FirmwareProject | None:
        return self._project

    @property
    def busy(self) -> bool:
        return self._busy

    def refresh(self) -> FirmwareProject | None:
        """Look at the open folder (and file) again; keep the user's picks."""
        if self._busy:
            return self._project
        try:
            root = self._project_root()
            active = self._active_file()
        except Exception as exc:  # noqa: BLE001 - the editor may be mid-close
            _log.debug("firmware.panel_context_failed error=%s", exc)
            root, active = None, ""
        project = self.service.firmware_project(root, active or None) if root else None
        same = (
            project is not None and self._project is not None
            and project.root == self._project.root and project.kind == self._project.kind
            and project.envs == self._project.envs
        )
        self._project = project
        if not same:
            self._load(project)
        self._update_buttons()
        return project

    def _load(self, project: FirmwareProject | None) -> None:
        """Fill the combos for *project* from its remembered choice."""
        self._loading = True
        try:
            self.board_combo.clear()
            self.method_combo.clear()
            self.hint.setVisible(False)
            if project is None:
                self.project_label.setText(
                    "No firmware project in this folder: open a folder with a platformio.ini "
                    "or an Arduino sketch (.ino)."
                )
                self.set_ports(self.service.cached_ports())
                return
            choice = self.service.firmware_choice(project)
            tools = self.service.firmware_tools()
            tool = tools.get(project.tool_name)
            label = f"{project.label} · {tool.display if tool else project.tool_name + ' not found'}"
            self.project_label.setText(label)
            if project.kind == "platformio":
                self.board_label.setText("Env")
                for env in project.envs:
                    self.board_combo.addItem(env.label, env.name)
                index = self.board_combo.findData(choice.env)
            else:
                self.board_label.setText("Board")
                self.board_combo.addItem("Choose a board…", "")
                for target in self.service.firmware_targets():
                    self.board_combo.addItem(target.name, target.key)
                index = self.board_combo.findData(choice.target)
            self.board_combo.setCurrentIndex(max(index, 0))
            self.set_ports(self.service.cached_ports(), selected=choice.port)
            self._fill_methods(choice.method)
            problem = project.problem or ("" if tool else _tool_help(project.tool_name))
            self.set_hint(problem)
        finally:
            self._loading = False

    def _fill_methods(self, selected: str = "") -> None:
        self.method_combo.blockSignals(True)
        self.method_combo.clear()
        target = get_target(self.board_combo.currentData() or "") if self._is_sketch else None
        methods = target.methods if target is not None else ()
        for method in methods:
            self.method_combo.addItem(method.label, method.key)
            self.method_combo.setItemData(self.method_combo.count() - 1, method.note,
                                          Qt.ItemDataRole.ToolTipRole)
        index = self.method_combo.findData(selected)
        self.method_combo.setCurrentIndex(max(index, 0))
        self.method_combo.blockSignals(False)
        many = len(methods) > 1
        self.method_combo.setVisible(many)
        self.method_label.setVisible(many)

    @property
    def _is_sketch(self) -> bool:
        return self._project is not None and self._project.kind == "arduino"

    def _board_changed(self, _index: int) -> None:
        if self._loading:
            return
        self._fill_methods(self.method_combo.currentData() or "")
        target = get_target(self.board_combo.currentData() or "") if self._is_sketch else None
        self.set_hint(target.note if target is not None else "")
        self._save_choice()

    def current_choice(self) -> FirmwareChoice:
        """The board/env, port and method shown now."""
        data = str(self.board_combo.currentData() or "")
        port = self.port_combo.currentText().strip()
        port = port.split(" ")[0] if port else ""
        if self._is_sketch:
            return FirmwareChoice(target=data, port=port, method=str(self.method_combo.currentData() or ""))
        return FirmwareChoice(env=data, port=port)

    def _save_choice(self) -> None:
        if self._loading or self._project is None:
            return
        try:
            self.service.save_firmware_choice(self._project, self.current_choice())
        except Exception as exc:  # noqa: BLE001 - remembering picks is a convenience
            _log.debug("firmware.choice_save_failed error=%s", exc)
        self._update_buttons()

    # -------------------------------------------------------------- ports
    def scan_ports(self) -> None:
        """Enumerate ports off the GUI thread (it can take seconds on Windows)."""
        worker = Worker(self.service.scan_ports)
        worker.signals.result.connect(lambda ports: self.set_ports(list(ports)))
        worker.signals.error.connect(lambda message: self.set_status(f"Port scan failed: {message}", "error"))
        worker.start()

    def _on_ports_event(self, event: Any) -> None:
        """``DEVICE_LIST_CHANGED`` (from the rescan thread): update on the GUI thread."""
        ports = event.get("ports") if hasattr(event, "get") else None
        if isinstance(ports, list):
            self._relay.ports.emit(ports)

    @Slot(list)
    def set_ports(self, ports: list[Any], selected: str = "") -> None:
        """Show *ports* (``PortInfo`` or dicts), keeping the current pick."""
        keep = selected or self.current_choice().port
        names: list[tuple[str, str]] = []
        for info in ports:
            port = info.get("port", "") if isinstance(info, dict) else getattr(info, "port", "")
            text = info.get("description", "") if isinstance(info, dict) else getattr(info, "description", "")
            if port:
                names.append((port, text))
        self.port_combo.blockSignals(True)
        self.port_combo.clear()
        for port, description in names:
            self.port_combo.addItem(port, port)
            if description:
                self.port_combo.setItemData(self.port_combo.count() - 1, description,
                                            Qt.ItemDataRole.ToolTipRole)
        if keep:
            index = self.port_combo.findData(keep)
            if index >= 0:
                self.port_combo.setCurrentIndex(index)
            else:
                self.port_combo.setEditText(keep)
        elif not names:
            self.port_combo.setEditText("")
        self.port_combo.blockSignals(False)
        self._update_buttons()

    # ---------------------------------------------------------------- run
    def _clicked(self, task: str) -> None:
        reason = self.start(task)
        if reason:
            self.set_status(reason, "error")

    def build(self) -> str:
        return self.start("build")

    def upload(self) -> str:
        return self.start("upload")

    def start(
        self,
        task: str,
        *,
        on_line: Callable[[str], None] | None = None,
        on_done: Callable[[FirmwareResult], None] | None = None,
    ) -> str:
        """Start *task*; returns ``""`` when it started, else why it did not.

        *on_line* and *on_done* are called on the GUI thread, so the agent's
        card can follow a build the panel runs.
        """
        if self._busy:
            return "A build or upload is already running."
        project = self.refresh()
        if project is None:
            return "This folder has no firmware project (platformio.ini or an Arduino sketch)."
        if self._before_run is not None:
            try:
                self._before_run()
            except Exception as exc:  # noqa: BLE001 - saving is best effort; the build reports
                _log.warning("firmware.save_before_run_failed error=%s", exc)
        choice = self.current_choice()
        try:
            job = self.service.plan_firmware(project, task, choice)
        except FirmwareError as exc:
            self.set_hint(str(exc))
            return str(exc)
        self._on_line, self._on_done = on_line, on_done
        self._stop = False
        self.output.clear()
        self.set_hint("")
        self.set_busy(True)
        self.set_status(f"{job.title}…", "busy")
        worker = Worker(
            self.service.run_firmware, project, task, choice,
            on_line=self._relay.line.emit, should_stop=lambda: self._stop,
        )
        worker.signals.result.connect(self.handle_result)
        worker.signals.error.connect(self.handle_error)
        worker.start()
        self.started.emit(task)
        return ""

    def stop(self) -> None:
        if self._busy:
            self._stop = True
            self.set_status("Stopping…", "busy")

    @Slot(str)
    def handle_line(self, text: str) -> None:
        self.output.appendPlainText(text)
        if self._on_line is not None:
            try:
                self._on_line(text)
            except Exception as exc:  # noqa: BLE001 - a follower must not stop the build view
                _log.debug("firmware.follower_line_failed error=%s", exc)

    @Slot(object)
    def handle_result(self, result: FirmwareResult) -> None:
        self.last_result = result
        self.set_busy(False)
        if result.error and not result.output:
            self.output.appendPlainText(result.error)
        level = "ok" if result.ok else ("warn" if result.cancelled else "error")
        self.set_status(result.summary, level)
        self.set_hint("\n".join(result.hints))
        self.finished.emit(result)
        done, self._on_done, self._on_line = self._on_done, None, None
        if done is not None:
            done(result)

    @Slot(str)
    def handle_error(self, message: str) -> None:
        """The worker itself failed (a bug, not a build error)."""
        _log.error("firmware.worker_failed error=%s", message)
        self.handle_result(FirmwareResult(task="build", error=message))

    # ------------------------------------------------------- for the agent
    def description(self) -> str:
        """What the agent is told about the project; ``""`` when there is none."""
        project = self.refresh()
        if project is None or project.problem:
            return ""
        choice = self.current_choice()
        port = f"port {choice.port}" if choice.port else "no port chosen yet"
        # Paths as the agent uses them: relative to the folder open in ECC,
        # which may be the project itself or a repository holding it.
        prefix = self._prefix(project)
        if project.kind == "platformio":
            env = project.env(choice.env)
            what = f"env {env.name} (board {env.board or '?'}, platform {env.platform or '?'})" if env else "no env"
            return (f"PlatformIO project, configured in {prefix}platformio.ini; {what}, {port}. "
                    f"Sources are usually in {prefix}src/ and {prefix}include/, libraries in "
                    f"{prefix}lib/ or lib_deps.")
        target = get_target(choice.target)
        board = f"{target.name} ({target.fqbn})" if target else "no board chosen yet"
        sketch = project.sketch.name if project.sketch else f"{project.root.name}.ino"
        where = f"in {prefix}" if prefix else "at the top of the project folder"
        return (f"Arduino sketch, main file {prefix}{sketch} ({where}), built with arduino-cli for "
                f"{board}, {port}. Other .ino/.cpp/.h files next to it are part of the sketch.")

    def _prefix(self, project: FirmwareProject) -> str:
        """``"firmware/blink/"`` for a project inside the open folder, ``""`` for the folder itself."""
        try:
            opened = Path(str(self._project_root() or "")).resolve()
            relative = project.root.resolve().relative_to(opened).as_posix()
        except (ValueError, OSError):
            return ""
        return "" if relative in ("", ".") else relative.rstrip("/") + "/"

    def task_label(self, task: str) -> str:
        """``"Upload blink to Arduino Uno on COM6"``, or why it cannot run."""
        project = self.refresh()
        if project is None:
            return "No firmware project in this folder"
        try:
            return self.service.plan_firmware(project, task, self.current_choice()).title
        except FirmwareError as exc:
            return str(exc)

    # -------------------------------------------------------------- state
    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        for widget in (self.board_combo, self.port_combo, self.method_combo, self.refresh_ports_button):
            widget.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self._update_buttons()

    def _update_buttons(self) -> None:
        ready = self._project is not None and not self._project.problem and not self._busy
        self.build_button.setEnabled(ready)
        self.upload_button.setEnabled(ready)

    def set_status(self, text: str, level: str = "info") -> None:
        color = {"ok": OK_COLOR, "error": ERROR_COLOR, "warn": WARN_COLOR}.get(level, MUTED)
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {color};")

    def set_hint(self, text: str) -> None:
        self.hint.setText(text)
        self.hint.setVisible(bool(text))

    def diagnostic_at(self, block_text: str) -> tuple[str, int] | None:
        """The file and line a compiler message points at."""
        root = self._project.root if self._project is not None else None
        found = parse_diagnostics(block_text, root)
        return (found[0].path, found[0].line) if found else None

    def eventFilter(self, obj: QObject, event: Any) -> bool:  # noqa: N802 - Qt API name
        from PySide6.QtCore import QEvent  # noqa: PLC0415 - only for this check

        if obj is self.output.viewport() and event.type() == QEvent.Type.MouseButtonDblClick:
            cursor = self.output.cursorForPosition(event.position().toPoint())
            target = self.diagnostic_at(cursor.block().text())
            if target is not None:
                self.open_requested.emit(*target)
                return True
        return super().eventFilter(obj, event)

    def dispose(self) -> None:
        self._stop = True
        drop_subscriptions(self._subscriptions)


def _tool_help(name: str) -> str:
    if name == "platformio":
        return "PlatformIO was not found. Install it (VS Code extension or `pip install platformio`)."
    return "arduino-cli was not found. Install Arduino IDE 2, which includes it."


__all__ = ["FirmwarePanel"]
