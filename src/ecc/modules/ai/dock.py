"""The assistant panel docked beside the editor.

Two modes:

* **Ask** - a thin Qt view over :mod:`ecc.modules.ai.assistant`: quick-action
  chips, a transcript and a composer, with switches for what the assistant may
  see (the file, the selection).
* **Agent** - the folder agent (:mod:`ecc.modules.ai.agent`): it reads files
  of the open folder as it needs them and proposes changes.  Each change is a
  card with a diff and **Apply** / **Reject**; nothing is written until the
  user applies it, and an applied change can be undone.  In a firmware
  project the agent may also ask to **build** or **upload**; that shows as a
  card with **Run** / **Skip**, the build runs in the Firmware panel, and a
  failed build goes back to the agent so it can fix its errors.

Every piece of text is scrubbed of credentials before it is sent.  The panel
knows nothing about the editor: whoever embeds it passes callables for the
editor snapshot, the open folder and whether a file has unsaved edits.

Like the chat tab it never touches the database; it asks the service.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QColor, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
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
from ecc.core.qt import Worker, code_font, icon
from ecc.modules.ai.agent import (
    AgentError,
    AgentResult,
    FileChange,
    ProjectFolder,
    agent_actions_for,
    apply_change,
    run_agent,
    run_result_message,
    undo_change,
    visible_text,
)
from ecc.modules.ai.assistant import (
    EDITOR_SYSTEM_PROMPT,
    EditorSnapshot,
    QuickAction,
    actions_for,
    build_request,
    describe,
    scrub,
)
from ecc.modules.ai.service import AIService
from ecc.modules.ai.view import (
    ERROR_COLOR,
    MUTED,
    OK_COLOR,
    WARN_COLOR,
    Composer,
    TranscriptView,
)

_log = get_logger(__name__)

#: Conversation ``kind`` of the editor assistant, so the chat tab can tell them apart.
CONVERSATION_KIND = "editor"
#: Conversation ``kind`` of the folder agent.
AGENT_KIND = "agent"
#: Diff lines shown before the view scrolls.
DIFF_VISIBLE_LINES = 16
#: Output lines a build card shows while it runs (the panel has all of them).
RUN_VISIBLE_LINES = 6


class _Relay(QObject):
    """Carries streamed text and agent progress from the request thread to the panel.

    A signal emitted on another thread is queued by Qt for the receiver's
    thread, which is the one safe way to hand text to widgets here.
    """

    chunk = Signal(int, str)
    step = Signal(str, str)


class _DiffHighlighter(QSyntaxHighlighter):
    """Green for added lines, red for removed ones, blue for hunk headers."""

    COLORS = {"+": "#7ec97e", "-": "#f2777a", "@": "#6cb6ff"}

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt API name
        if text.startswith(("+++", "---")):
            return
        color = self.COLORS.get(text[:1])
        if color:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self.setFormat(0, len(text), fmt)


class ChangeCard(QFrame):
    """One proposed change: file name, diff, and Apply / Reject / Undo."""

    apply_requested = Signal(object)
    reject_requested = Signal(object)
    undo_requested = Signal(object)
    open_requested = Signal(object)

    def __init__(self, change: FileChange, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.change = change
        # Which agent reply proposed it, and why - the journal records these.
        self.reply = ""
        self.request = ""
        self.explanation = ""
        self.setObjectName("aiChangeCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        added, removed = change.counts
        kind = "new file" if change.kind == "create" else "edit"
        self.title = QLabel(
            f"<b>{change.path}</b> &nbsp;<span style='color:{OK_COLOR}'>+{added}</span> "
            f"<span style='color:{ERROR_COLOR}'>-{removed}</span> &nbsp;({kind})"
        )
        self.title.setWordWrap(True)
        self.state = QLabel("Waiting for your approval")
        self.state.setObjectName("aiChangeState")
        self.state.setWordWrap(True)
        self.state.setStyleSheet(f"color: {MUTED};")

        self.diff = QPlainTextEdit(change.diff)
        self.diff.setObjectName("aiChangeDiff")
        self.diff.setReadOnly(True)
        self.diff.setFont(code_font(10))
        self.diff.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._highlighter = _DiffHighlighter(self.diff.document())
        lines = min(max(change.diff.count("\n"), 3), DIFF_VISIBLE_LINES)
        self.diff.setFixedHeight(self.diff.fontMetrics().lineSpacing() * (lines + 1) + 10)

        self.apply_button = QPushButton(icon("dialog-ok-apply"), "Apply")
        self.apply_button.setObjectName("aiChangeApply")
        self.apply_button.setToolTip("Write this change to the file")
        self.reject_button = QPushButton(icon("dialog-cancel"), "Reject")
        self.reject_button.setObjectName("aiChangeReject")
        self.undo_button = QPushButton(icon("edit-undo"), "Undo")
        self.undo_button.setObjectName("aiChangeUndo")
        self.undo_button.setVisible(False)
        self.open_button = QToolButton()
        self.open_button.setText("Open")
        self.open_button.setToolTip("Open the file in the editor")
        self.apply_button.clicked.connect(lambda: self.apply_requested.emit(self))
        self.reject_button.clicked.connect(lambda: self.reject_requested.emit(self))
        self.undo_button.clicked.connect(lambda: self.undo_requested.emit(self))
        self.open_button.clicked.connect(lambda: self.open_requested.emit(self))

        buttons = QHBoxLayout()
        buttons.addWidget(self.state, 1)
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.reject_button)
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.apply_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addWidget(self.title)
        layout.addWidget(self.diff)
        layout.addLayout(buttons)
        self.refresh()

    def refresh(self, message: str = "", level: str = "") -> None:
        """Show the change's status and the buttons that make sense for it."""
        status = self.change.status
        self.apply_button.setVisible(status in ("proposed", "undone"))
        self.reject_button.setVisible(status == "proposed")
        self.undo_button.setVisible(status == "applied")
        self.open_button.setVisible(status != "rejected")
        text = message or {
            "proposed": "Waiting for your approval",
            "applied": "Applied",
            "rejected": "Rejected",
            "undone": "Undone - the file is back as it was",
        }.get(status, status)
        color = {"error": ERROR_COLOR, "ok": OK_COLOR, "warn": WARN_COLOR}.get(
            level or ("ok" if status == "applied" else ""), MUTED
        )
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {color};")


class RunCard(QFrame):
    """A build or upload the agent asked for: Run / Skip, then how it went."""

    run_requested = Signal(object)
    skip_requested = Signal(object)

    def __init__(self, task: str, detail: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.task = task
        #: "proposed" -> "running" -> "ok" | "failed" | "stopped"; or "skipped".
        self.status = "proposed"
        self.result: Any = None
        self.setObjectName("aiRunCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        what = "Build and upload to the board" if task == "upload" else "Build the firmware"
        self.title = QLabel(f"<b>{what}</b>")
        self.detail = QLabel(detail)
        self.detail.setObjectName("aiRunDetail")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet(f"color: {MUTED};")
        self.pending = QLabel("")
        self.pending.setObjectName("aiRunPending")
        self.pending.setWordWrap(True)
        self.pending.setStyleSheet(f"color: {WARN_COLOR};")
        self.pending.setVisible(False)

        self.output = QPlainTextEdit()
        self.output.setObjectName("aiRunOutput")
        self.output.setReadOnly(True)
        self.output.setFont(code_font(9))
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.output.setMaximumBlockCount(200)
        self.output.setFixedHeight(self.output.fontMetrics().lineSpacing() * (RUN_VISIBLE_LINES + 1) + 10)
        self.output.setVisible(False)

        self.state = QLabel("Waiting for your approval")
        self.state.setObjectName("aiRunState")
        self.state.setWordWrap(True)
        self.state.setStyleSheet(f"color: {MUTED};")
        self.run_button = QPushButton(icon("media-play"), "Run")
        self.run_button.setObjectName("aiRunButton")
        self.run_button.setToolTip(
            "Run it now (the Firmware panel shows the full output)"
        )
        self.skip_button = QPushButton(icon("dialog-cancel"), "Skip")
        self.skip_button.setObjectName("aiRunSkip")
        self.run_button.clicked.connect(lambda: self.run_requested.emit(self))
        self.skip_button.clicked.connect(lambda: self.skip_requested.emit(self))

        buttons = QHBoxLayout()
        buttons.addWidget(self.state, 1)
        buttons.addWidget(self.skip_button)
        buttons.addWidget(self.run_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)
        layout.addWidget(self.title)
        layout.addWidget(self.detail)
        layout.addWidget(self.pending)
        layout.addWidget(self.output)
        layout.addLayout(buttons)

    def set_pending(self, waiting: int) -> None:
        """Warn that proposed changes are not on disk yet (the build uses the disk)."""
        if self.status != "proposed" or not waiting:
            self.pending.setVisible(False)
            return
        plural = "s are" if waiting != 1 else " is"
        self.pending.setText(
            f"{waiting} proposed change{plural} not applied yet - the build uses the files as they are on disk."
        )
        self.pending.setVisible(True)

    def set_running(self) -> None:
        self.status = "running"
        self.pending.setVisible(False)
        self.output.clear()
        self.output.setVisible(True)
        self.run_button.setVisible(False)
        self.skip_button.setVisible(False)
        self.set_state("Running...", "")

    def append_line(self, text: str) -> None:
        self.output.appendPlainText(text)

    def finish(self, result: Any) -> None:
        self.result = result
        if getattr(result, "cancelled", False):
            self.status = "stopped"
        else:
            self.status = "ok" if getattr(result, "ok", False) else "failed"
        level = {"ok": "ok", "stopped": "warn"}.get(self.status, "error")
        text = str(getattr(result, "summary", "") or self.status)
        hints = list(getattr(result, "hints", []) or [])
        if hints and self.status == "failed":
            text += "\n" + hints[0]
        self.set_state(text, level)

    def fail(self, message: str) -> None:
        """It could not start; the card can be run again once that is fixed."""
        self.status = "proposed"
        self.run_button.setVisible(True)
        self.skip_button.setVisible(True)
        self.set_state(message, "error")

    def skip(self) -> None:
        self.status = "skipped"
        self.pending.setVisible(False)
        self.run_button.setVisible(False)
        self.skip_button.setVisible(False)
        self.set_state("Skipped", "")

    def set_state(self, text: str, level: str) -> None:
        color = {"error": ERROR_COLOR, "ok": OK_COLOR, "warn": WARN_COLOR}.get(level, MUTED)
        self.state.setText(text)
        self.state.setStyleSheet(f"color: {color};")


class AssistantDock(QFrame):
    """Ask about the open file, or let the agent work on the open folder."""

    #: Emitted when the user asks to connect a router from the banner.
    connect_requested = Signal()
    #: Absolute paths the agent wrote (applied or undone), so the editor reloads them.
    files_changed = Signal(list)
    #: An absolute path the user wants to see in the editor.
    open_requested = Signal(str)

    def __init__(
        self,
        service: AIService,
        events: EventBus,
        snapshot: Callable[[], EditorSnapshot],
        *,
        project_id: Callable[[], int | None] | None = None,
        project_root: Callable[[], str | None] | None = None,
        has_unsaved: Callable[[str], bool] | None = None,
        firmware: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("aiAssistantDock")
        self.service = service
        self.events = events
        self._snapshot = snapshot
        self._project_id = project_id or (lambda: None)
        self._project_root = project_root or (lambda: None)
        self._has_unsaved = has_unsaved or (lambda _path: False)
        # Returns the object that builds/uploads (the IDE's Firmware panel), or
        # None when the open folder is not a firmware project.  It offers
        # description(), task_label(task), start(task, on_line=, on_done=), stop().
        self._firmware = firmware or (lambda: None)
        self._run_cards: list[RunCard] = []
        self._running: RunCard | None = None
        self._conversation_id: int | None = None
        self._busy = False
        self._worker: Any = None
        self._subscriptions: list[Any] = []
        self._folder: ProjectFolder | None = None
        self._cards: list[ChangeCard] = []
        self._round_text = ""
        self._stop_requested = False
        # The user's question the current agent work answers (kept for follow-ups).
        self._request = ""

        # -------------------------------------------------------------- header
        title = QLabel("Assistant")
        title.setObjectName("aiAssistantTitle")
        self.mode_ask = QToolButton()
        self.mode_ask.setObjectName("aiAssistantModeAsk")
        self.mode_ask.setText("Ask")
        self.mode_ask.setToolTip("Ask about the open file")
        self.mode_agent = QToolButton()
        self.mode_agent.setObjectName("aiAssistantModeAgent")
        self.mode_agent.setText("Agent")
        for button in (self.mode_ask, self.mode_agent):
            button.setCheckable(True)
        self.mode_ask.setChecked(True)
        self._modes = QButtonGroup(self)
        self._modes.setExclusive(True)
        self._modes.addButton(self.mode_ask)
        self._modes.addButton(self.mode_agent)
        self.mode_agent.toggled.connect(self._mode_changed)

        self.new_button = QPushButton(icon("list-add"), "New chat")
        self.new_button.setObjectName("aiAssistantNew")
        self.new_button.setToolTip("Start a fresh conversation")
        self.new_button.clicked.connect(self.new_chat)
        header = QHBoxLayout()
        header.setContentsMargins(6, 4, 6, 0)
        header.addWidget(title)
        header.addSpacing(8)
        header.addWidget(self.mode_ask)
        header.addWidget(self.mode_agent)
        header.addStretch(1)
        header.addWidget(self.new_button)

        # -------------------------------------------------------------- banner
        self.banner = QFrame()
        self.banner.setObjectName("aiAssistantBanner")
        self.banner_label = QLabel("Connect an AI router to use the assistant.")
        self.banner_label.setWordWrap(True)
        self.banner_button = QPushButton("Connect")
        self.banner_button.setObjectName("aiAssistantConnect")
        self.banner_button.clicked.connect(self.connect_requested.emit)
        banner_row = QHBoxLayout(self.banner)
        banner_row.setContentsMargins(8, 4, 8, 4)
        banner_row.addWidget(self.banner_label, 1)
        banner_row.addWidget(self.banner_button)

        # --------------------------------------------------------------- chips
        self.chips = QWidget()
        self.chips.setObjectName("aiAssistantChips")
        self._chip_row = QHBoxLayout(self.chips)
        self._chip_row.setContentsMargins(6, 0, 6, 0)
        self._chip_row.setSpacing(4)

        # ---------------------------------------------------------- transcript
        self.transcript = TranscriptView()
        self.transcript.on_copy = self._copy
        self.transcript.setMinimumWidth(240)

        self.apply_all_button = QPushButton(icon("dialog-ok-apply"), "Apply all")
        self.apply_all_button.setObjectName("aiAssistantApplyAll")
        self.apply_all_button.setVisible(False)
        self.apply_all_button.clicked.connect(self.apply_all)

        # ------------------------------------------------------------- context
        self.include_file = QCheckBox("File")
        self.include_file.setObjectName("aiAssistantIncludeFile")
        self.include_file.setChecked(True)
        self.include_file.setToolTip("Send the open file with your question")
        self.include_selection = QCheckBox("Selection")
        self.include_selection.setObjectName("aiAssistantIncludeSelection")
        self.include_selection.setChecked(True)
        self.include_selection.setToolTip("Point the assistant at the selected lines")
        self.include_file.toggled.connect(lambda _on: self.refresh_context())
        self.include_selection.toggled.connect(lambda _on: self.refresh_context())

        self.sees = QLabel("")
        self.sees.setObjectName("aiAssistantSees")
        self.sees.setStyleSheet(f"color: {MUTED};")
        self.sees.setWordWrap(True)
        self.sees.setToolTip(
            "Credentials such as keys, tokens and Wi-Fi passwords are replaced by "
            "<redacted> before anything is sent."
        )
        context_row = QHBoxLayout()
        context_row.setContentsMargins(6, 0, 6, 0)
        context_row.addWidget(self.include_file)
        context_row.addWidget(self.include_selection)
        context_row.addWidget(self.sees, 1)

        # ------------------------------------------------------------ composer
        self.composer = Composer()
        self.composer.context_button.setVisible(False)
        self.composer.regenerate_button.setVisible(False)
        self.composer.submitted.connect(self.ask)
        self.composer.stop_requested.connect(self.stop)

        self.status = QLabel("")
        self.status.setObjectName("aiAssistantStatus")
        self.status.setContentsMargins(6, 0, 6, 2)
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addWidget(self.banner)
        layout.addWidget(self.chips)
        layout.addWidget(self.transcript, 1)
        layout.addWidget(self.apply_all_button)
        layout.addLayout(context_row)
        layout.addWidget(self.composer)
        layout.addWidget(self.status)

        self._relay = _Relay(self)
        self._relay.chunk.connect(self.handle_chunk)
        self._relay.step.connect(self.handle_step)
        self._subscriptions = [
            self.events.subscribe(Topic.AI_STREAM_CHUNK, self.handle_stream_chunk),
        ]
        self.refresh_banner()
        self.refresh_context()

    # ------------------------------------------------------------- context
    @property
    def agent_mode(self) -> bool:
        return self.mode_agent.isChecked()

    def set_agent_mode(self, on: bool) -> None:
        (self.mode_agent if on else self.mode_ask).setChecked(True)

    def refresh_banner(self) -> None:
        """Show the connect banner while no router is configured."""
        try:
            configured = bool(self.service.router_settings().get("configured"))
        except Exception as exc:  # noqa: BLE001 - a settings hiccup must not break the editor
            _log.warning("ai.dock_router_state_failed error=%s", exc)
            configured = True
        self.banner.setVisible(not configured)

    def snapshot(self) -> EditorSnapshot:
        """What the editor shows now; an empty snapshot if it cannot be read."""
        try:
            return self._snapshot()
        except Exception as exc:  # noqa: BLE001 - the editor may be mid-close
            _log.debug("ai.dock_snapshot_failed error=%s", exc)
            return EditorSnapshot()

    def project_root(self) -> str:
        try:
            return str(self._project_root() or "")
        except Exception as exc:  # noqa: BLE001 - no folder is a normal state
            _log.debug("ai.dock_root_failed error=%s", exc)
            return ""

    def refresh_context(self) -> None:
        """Update the mode switch, chips and the "Sees:" line."""
        snap = self.snapshot()
        root = self.project_root()
        self.mode_agent.setEnabled(bool(root))
        self.mode_agent.setToolTip(
            "Let the AI read this folder and propose changes for you to approve"
            if root else "Open a folder first (File > Open Folder)"
        )
        if self.agent_mode and not root and not self._busy:
            self.set_agent_mode(False)
            return  # _mode_changed refreshes again
        self.include_file.setEnabled(snap.has_file)
        self.include_selection.setEnabled(snap.has_selection and not self.agent_mode)
        self.include_selection.setVisible(not self.agent_mode)
        if self.agent_mode:
            name = root.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            parts = [f"Agent: reads files in {name}, proposes changes for you to approve"]
            if snap.has_file and self.include_file.isChecked():
                parts.append(snap.path.replace("\\", "/").rsplit("/", 1)[-1] + " open")
            self.sees.setText(" · ".join(parts))
            self._rebuild_chips(agent_actions_for(snap.language))
        else:
            self.sees.setText(
                describe(
                    snap,
                    include_file=self.include_file.isChecked() and snap.has_file,
                    include_selection=self.include_selection.isChecked(),
                )
            )
            self._rebuild_chips(actions_for(snap.language, has_selection=snap.has_selection))

    def _mode_changed(self, _agent: bool) -> None:
        if not self._busy:
            self._conversation_id = None  # the two modes use different instructions
        placeholder = (
            "Ask the agent to change something in the project…  (Ctrl+Enter)"
            if self.agent_mode else "Ask about the code, the error, the board…  (Ctrl+Enter)"
        )
        self.composer.input.setPlaceholderText(placeholder)
        self.refresh_context()

    def _rebuild_chips(self, actions: list[QuickAction]) -> None:
        keys = [button.property("actionKey") for button in self._chip_buttons()]
        if keys == [a.key for a in actions]:
            return
        while self._chip_row.count():
            item = self._chip_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        for action in actions:
            button = QPushButton(action.label)
            button.setProperty("actionKey", action.key)
            button.setObjectName(f"aiAssistantChip_{action.key}")
            button.setToolTip(action.prompt)
            button.setEnabled(not self._busy)
            button.clicked.connect(lambda _checked=False, a=action: self.ask(a.prompt))
            self._chip_row.addWidget(button)
        self._chip_row.addStretch(1)

    def _chip_buttons(self) -> list[QPushButton]:
        found: list[QPushButton] = []
        for index in range(self._chip_row.count()):
            widget = self._chip_row.itemAt(index).widget()
            if isinstance(widget, QPushButton):
                found.append(widget)
        return found

    # ------------------------------------------------------------ messaging
    def new_chat(self) -> None:
        """Forget the conversation so the next question starts a new one."""
        if self._busy:
            return
        self._conversation_id = None
        self._cards = []
        self._run_cards = []
        self.apply_all_button.setVisible(False)
        self.transcript.clear()
        self.set_status("", "info")

    def ask(self, text: str) -> None:
        """Send *text*: to the assistant (Ask) or to the folder agent (Agent)."""
        text = (text or "").strip()
        if self._busy or not text:
            return
        if self.agent_mode:
            self._ask_agent(text)
            return
        snap = self.snapshot()
        try:
            request = build_request(
                snap,
                include_file=self.include_file.isChecked(),
                include_selection=self.include_selection.isChecked(),
                secrets=self.service.secret_values(),
            )
            self._ensure_conversation(text, CONVERSATION_KIND)
        except Exception as exc:  # noqa: BLE001 - report instead of leaving the panel dead
            _log.warning("ai.dock_prepare_failed error=%s", exc)
            self.set_status(f"Could not start: {exc}", "error")
            return

        self._begin(text)
        conversation_id = self._conversation_id
        self._start_worker(
            lambda: self.service.send(
                conversation_id,
                text,
                context=request,
                stream=True,
                purpose="editor",
                system=EDITOR_SYSTEM_PROMPT,
            ),
            self.handle_result,
        )

    def firmware_runner(self) -> Any:
        """The Firmware panel when the open folder is a firmware project."""
        try:
            return self._firmware()
        except Exception as exc:  # noqa: BLE001 - no firmware support is a normal state
            _log.debug("ai.dock_firmware_failed error=%s", exc)
            return None

    def _firmware_description(self) -> str:
        runner = self.firmware_runner()
        if runner is None:
            return ""
        try:
            return str(runner.description() or "")
        except Exception as exc:  # noqa: BLE001 - the agent still works without it
            _log.debug("ai.dock_firmware_description_failed error=%s", exc)
            return ""

    def _ask_agent(self, text: str, *, follow_up: bool = False, note: str = "") -> None:
        root = self.project_root()
        if not root:
            self.set_status("Open a folder first (File > Open Folder)", "warn")
            return
        snap = self.snapshot() if (self.include_file.isChecked() and not follow_up) else None
        try:
            folder = ProjectFolder(root, secrets=self.service.secret_values())
            self._ensure_conversation(text, AGENT_KIND)
        except Exception as exc:  # noqa: BLE001 - report instead of leaving the panel dead
            _log.warning("ai.agent_prepare_failed error=%s", exc)
            self.set_status(f"Could not start: {exc}", "error")
            return
        firmware = self._firmware_description()
        self._folder = folder
        self._stop_requested = False
        if follow_up:
            self._note(note or "Sent the result to the agent")
            self._begin_stream()
        else:
            self._request = text
            self._begin(text)
        conversation_id = self._conversation_id

        def send(message: str, *, context: Any = None, system: str = "") -> Any:
            return self.service.send(
                conversation_id, message, context=context, stream=True,
                purpose="agent", system=system,
            )

        self._start_worker(
            lambda: run_agent(
                send, folder, text, snapshot=snap,
                on_step=lambda kind, detail: self._relay.step.emit(kind, detail),
                should_stop=lambda: self._stop_requested,
                firmware=firmware, follow_up=follow_up,
            ),
            self.handle_agent_result,
        )

    def _ensure_conversation(self, text: str, kind: str) -> None:
        if self._conversation_id is None:
            conversation = self.service.create_conversation(
                _title(text), project_id=self._project_id(), kind=kind
            )
            self._conversation_id = conversation.id

    def _begin(self, text: str) -> None:
        self.composer.clear()
        self.transcript.add_message("user", text)
        self._begin_stream()

    def _begin_stream(self) -> None:
        self.transcript.start_stream()
        self._round_text = ""
        self._set_busy(True)
        self.set_status("Thinking...", "busy")

    def _start_worker(self, fn: Callable[[], Any], on_result: Callable[[Any], None]) -> None:
        self._worker = Worker(fn)
        self._worker.signals.result.connect(on_result)
        self._worker.signals.error.connect(self.handle_error)
        self._worker.start()

    def stop(self) -> None:
        """Cancel the running request (and, in Agent mode, the rounds after it)."""
        self._stop_requested = True
        if self._running is not None:
            runner = self.firmware_runner()
            if runner is not None:
                runner.stop()
            self.set_status("Stopping the build...", "busy")
            return
        if self._conversation_id is not None and self.service.stop_request(self._conversation_id):
            self.set_status("Stopping...", "busy")

    # --------------------------------------------------------------- events
    def handle_stream_chunk(self, event: Any) -> None:
        """A chunk arrived (on the request thread): pass it to the GUI thread."""
        conversation_id = event.get("conversation_id")
        if conversation_id is None or conversation_id != self._conversation_id:
            return
        self._relay.chunk.emit(int(conversation_id), str(event.get("text", "")))

    @Slot(int, str)
    def handle_chunk(self, conversation_id: int, text: str) -> None:
        """Append streamed text, if it still belongs to the open conversation."""
        if conversation_id == self._conversation_id and text:
            self._round_text += text
            self.transcript.append_chunk(text)

    @Slot(str, str)
    def handle_step(self, kind: str, detail: str) -> None:
        """Agent progress: close the round's bubble, note what happens next."""
        if kind == "thinking":
            if detail != "round 1":
                self.transcript.start_stream()
                self._round_text = ""
                self.set_status(f"Thinking ({detail})...", "busy")
            return
        self._finish_round()
        if kind == "read":
            names = ", ".join(f"`{name.strip()}`" for name in detail.split(","))
            self._note(f"Reading {names}")
            self.set_status("Reading files...", "busy")
        elif kind == "retry":
            self._note(f"{detail} - asking for corrected changes")

    def _finish_round(self) -> None:
        """Replace the streamed round with its readable form (no protocol tags)."""
        shown = visible_text(self._round_text)
        self.transcript.finish_stream(shown or "*(working…)*")
        self._round_text = ""

    def _note(self, markdown: str) -> QLabel:
        label = QLabel(markdown)
        label.setObjectName("aiAgentNote")
        label.setTextFormat(Qt.TextFormat.MarkdownText)
        label.setWordWrap(True)
        label.setStyleSheet(f"color: {MUTED}; padding: 0 6px;")
        self.transcript.add_widget(label)
        return label

    @Slot(object)
    def handle_result(self, result: Any) -> None:
        self._worker = None
        self._set_busy(False)
        finish = str(getattr(result, "finish_reason", "stop"))
        text = str(getattr(result, "text", "") or "")
        if finish == "error":
            message = str(getattr(result, "error", "")) or "Request failed"
            self.transcript.finish_stream(text or f"*No answer: {message}*")
            self.set_status(message, "error")
            self.refresh_banner()
        elif finish == "cancelled":
            self.transcript.finish_stream(text or "*Stopped.*")
            self.set_status("Stopped", "warn")
        else:
            self.transcript.finish_stream(text)
            tokens = int(getattr(result, "tokens_in", 0) or 0) + int(
                getattr(result, "tokens_out", 0) or 0
            )
            self.set_status(f"{tokens:,} tokens", "ok")

    @Slot(object)
    def handle_agent_result(self, result: AgentResult) -> None:
        """The agent finished: show its answer and a card per proposed change."""
        self._worker = None
        self._set_busy(False)
        shown = visible_text(self._round_text)
        if result.finish_reason == "error":
            self.transcript.finish_stream(shown or f"*No answer: {result.error}*")
            self.set_status(result.error or "Request failed", "error")
            self.refresh_banner()
        elif result.finish_reason == "cancelled":
            self.transcript.finish_stream(shown or "*Stopped.*")
            self.set_status("Stopped", "warn")
        else:
            self.transcript.finish_stream(shown or "*(no explanation)*")
        reply = uuid.uuid4().hex[:8]
        for change in result.changes:
            card = ChangeCard(change)
            card.reply, card.request, card.explanation = reply, self._request, shown
            card.apply_requested.connect(self.apply_card)
            card.reject_requested.connect(self.reject_card)
            card.undo_requested.connect(self.undo_card)
            card.open_requested.connect(self._open_card)
            self._cards.append(card)
            self.transcript.add_widget(card)
        if result.problems:
            self._note("Not proposed:\n\n" + "\n".join(f"- {p}" for p in result.problems))
        if result.run and result.finish_reason == "stop":
            self._add_run_card(result.run)
        self._update_apply_all()
        if result.finish_reason == "stop":
            tokens = result.tokens_in + result.tokens_out
            count = len(result.changes)
            what = f"{count} change{'s' if count != 1 else ''} to review" if count else "no changes"
            self.set_status(
                f"{what} · {tokens:,} tokens · {result.rounds} round{'s' if result.rounds != 1 else ''}",
                "ok",
            )
        self.transcript.scroll_to_bottom()

    # ---------------------------------------------------------- build / upload
    @property
    def run_cards(self) -> list[RunCard]:
        return list(self._run_cards)

    def _add_run_card(self, task: str) -> RunCard:
        runner = self.firmware_runner()
        detail = ""
        if runner is not None:
            try:
                detail = str(runner.task_label(task))
            except Exception as exc:  # noqa: BLE001 - the card still works without a label
                _log.debug("ai.dock_task_label_failed error=%s", exc)
        card = RunCard(task, detail or "No firmware project is open")
        card.run_requested.connect(self.run_card)
        card.skip_requested.connect(self.skip_card)
        self._run_cards.append(card)
        self.transcript.add_widget(card)
        self._update_apply_all()
        return card

    def run_card(self, card: RunCard) -> bool:
        """The user approved a build or upload: run it in the Firmware panel."""
        if self._busy:
            card.fail("Wait for the agent to finish first.")
            return False
        runner = self.firmware_runner()
        if runner is None:
            card.fail("This folder has no firmware project (platformio.ini or an Arduino sketch).")
            return False
        try:
            card.detail.setText(str(runner.task_label(card.task)))
        except Exception as exc:  # noqa: BLE001 - only the label is lost
            _log.debug("ai.dock_task_label_failed error=%s", exc)
        reason = runner.start(
            card.task, on_line=card.append_line,
            on_done=lambda result, c=card: self.handle_run_result(c, result),
        )
        if reason:
            card.fail(reason)
            self.set_status(reason, "error")
            return False
        card.set_running()
        self._running = card
        self._set_busy(True)
        self.set_status("Building..." if card.task == "build" else "Uploading...", "busy")
        return True

    def skip_card(self, card: RunCard) -> None:
        card.skip()

    def handle_run_result(self, card: RunCard, result: Any) -> None:
        """A build the agent asked for ended: show it; send failures back."""
        self._running = None
        self._set_busy(False)
        card.finish(result)
        summary = str(getattr(result, "summary", ""))
        if card.status == "ok":
            self.set_status(summary, "ok")
            return
        if card.status == "stopped" or getattr(result, "error", ""):
            self.set_status(summary, "warn" if card.status == "stopped" else "error")
            return
        self.set_status(summary, "error")
        root = self.project_root() or None
        report = result.for_agent(root=root) if hasattr(result, "for_agent") else summary
        report = scrub(report, secrets=self.service.secret_values())
        self._ask_agent(
            run_result_message(card.task, report, ok=False), follow_up=True,
            note=f"Sent the {'upload' if card.task == 'upload' else 'build'} errors to the agent",
        )

    @Slot(str)
    def handle_error(self, message: str) -> None:
        _log.error("ai.dock_worker_failed error=%s", message)
        self._worker = None
        self._set_busy(False)
        self.transcript.finish_stream(f"*No answer: {message}*")
        self.set_status(message, "error")

    # -------------------------------------------------------------- changes
    @property
    def cards(self) -> list[ChangeCard]:
        return list(self._cards)

    def apply_card(self, card: ChangeCard) -> bool:
        """Write one approved change."""
        folder = self._folder
        if folder is None:
            return False
        try:
            path = str(folder.resolve(card.change.path))
            if self._has_unsaved(path):
                card.refresh("This file has unsaved edits in the editor - save it first", "error")
                return False
            apply_change(folder, card.change)
        except AgentError as exc:
            card.refresh(str(exc), "error")
            return False
        card.refresh()
        self.files_changed.emit([path])
        self._update_apply_all()
        self._publish_edit(folder, card, "applied")
        return True

    def reject_card(self, card: ChangeCard) -> None:
        card.change.status = "rejected"
        card.refresh()
        self._update_apply_all()

    def undo_card(self, card: ChangeCard) -> bool:
        folder = self._folder
        if folder is None:
            return False
        try:
            path = str(folder.resolve(card.change.path))
            if self._has_unsaved(path):
                card.refresh("This file has unsaved edits in the editor - save it first", "error")
                return False
            undo_change(folder, card.change)
        except AgentError as exc:
            card.refresh(str(exc), "error")
            return False
        card.refresh()
        self.files_changed.emit([path])
        self._update_apply_all()
        self._publish_edit(folder, card, "undone")
        return True

    def _publish_edit(self, folder: ProjectFolder, card: ChangeCard, action: str) -> None:
        """Announce a written change (the journal records it)."""
        added, removed = card.change.counts
        secrets = self.service.secret_values()
        self.events.publish(
            Topic.AI_EDIT_APPLIED, source="ai", root=str(folder.root), path=card.change.path,
            kind=card.change.kind, action=action, added=added, removed=removed,
            reply=card.reply, request=scrub(card.request, secrets=secrets),
            explanation=scrub(card.explanation, secrets=secrets),
        )

    def apply_all(self) -> int:
        """Apply every change still waiting; returns how many were written."""
        return sum(1 for card in list(self._cards) if card.change.status == "proposed"
                   and self.apply_card(card))

    def _open_card(self, card: ChangeCard) -> None:
        if self._folder is not None:
            try:
                self.open_requested.emit(str(self._folder.resolve(card.change.path)))
            except AgentError as exc:
                card.refresh(str(exc), "error")

    def _update_apply_all(self) -> None:
        waiting = sum(1 for card in self._cards if card.change.status == "proposed")
        self.apply_all_button.setText(f"Apply all ({waiting})")
        self.apply_all_button.setVisible(waiting > 1)
        for card in self._run_cards:
            card.set_pending(waiting)

    # ---------------------------------------------------------------- state
    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.composer.set_busy(busy)
        self.new_button.setEnabled(not busy)
        self.mode_ask.setEnabled(not busy)
        self.mode_agent.setEnabled(not busy and bool(self.project_root()))
        for button in self._chip_buttons():
            button.setEnabled(not busy)

    def set_status(self, text: str, level: str = "info") -> None:
        color = {"ok": OK_COLOR, "error": ERROR_COLOR, "warn": WARN_COLOR}.get(level, MUTED)
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {color};")

    def _copy(self, text: str) -> None:
        from PySide6.QtWidgets import QApplication  # noqa: PLC0415 - only when copying

        QApplication.clipboard().setText(text)
        self.set_status("Copied", "ok")

    @property
    def busy(self) -> bool:
        return self._busy

    def dispose(self) -> None:
        """Drop this panel's bus subscriptions."""
        from ecc.core.qt import drop_subscriptions  # noqa: PLC0415 - teardown only

        drop_subscriptions(self._subscriptions)

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        self.dispose()
        super().closeEvent(event)


def _title(text: str) -> str:
    """A short conversation title from the first question."""
    line = " ".join(text.split())
    return (line[:48] + "…") if len(line) > 48 else (line or "Editor assistant")


__all__ = ["AGENT_KIND", "CONVERSATION_KIND", "AssistantDock", "ChangeCard", "RunCard"]
