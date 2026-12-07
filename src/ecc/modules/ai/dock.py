"""The assistant panel docked beside the editor.

A thin Qt view over :mod:`ecc.modules.ai.assistant` and
:class:`~ecc.modules.ai.service.AIService`: quick-action chips, a transcript, a
composer, and two switches saying what the assistant may see (the file, the
selection).  What it sees is shown in a line above the composer, and every piece
of text is scrubbed of credentials before it is attached.

The dock knows nothing about the editor: whoever embeds it passes a callable
returning an :class:`~ecc.modules.ai.assistant.EditorSnapshot`.

Like the chat tab it never touches the database; it asks the service.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.core.qt import Worker, icon
from ecc.modules.ai.assistant import (
    EDITOR_SYSTEM_PROMPT,
    EditorSnapshot,
    QuickAction,
    actions_for,
    build_request,
    describe,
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


class _ChunkRelay(QObject):
    """Carries streamed text from the request thread to the panel.

    A signal emitted on another thread is queued by Qt for the receiver's
    thread, which is the one safe way to hand text to widgets here.
    """

    chunk = Signal(int, str)


class AssistantDock(QFrame):
    """Ask about the open file; answers stream in below."""

    #: Emitted when the user asks to connect a router from the banner.
    connect_requested = Signal()

    def __init__(
        self,
        service: AIService,
        events: EventBus,
        snapshot: Callable[[], EditorSnapshot],
        *,
        project_id: Callable[[], int | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("aiAssistantDock")
        self.service = service
        self.events = events
        self._snapshot = snapshot
        self._project_id = project_id or (lambda: None)
        self._conversation_id: int | None = None
        self._busy = False
        self._worker: Any = None
        self._subscriptions: list[Any] = []

        # -------------------------------------------------------------- header
        title = QLabel("Assistant")
        title.setObjectName("aiAssistantTitle")
        self.new_button = QPushButton(icon("list-add"), "New chat")
        self.new_button.setObjectName("aiAssistantNew")
        self.new_button.setToolTip("Start a fresh conversation")
        self.new_button.clicked.connect(self.new_chat)
        header = QHBoxLayout()
        header.setContentsMargins(6, 4, 6, 0)
        header.addWidget(title)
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
        layout.addLayout(context_row)
        layout.addWidget(self.composer)
        layout.addWidget(self.status)

        self._relay = _ChunkRelay(self)
        self._relay.chunk.connect(self.handle_chunk)
        self._subscriptions = [
            self.events.subscribe(Topic.AI_STREAM_CHUNK, self.handle_stream_chunk),
        ]
        self.refresh_banner()
        self.refresh_context()

    # ------------------------------------------------------------- context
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

    def refresh_context(self) -> None:
        """Update the chips and the "Sees:" line after the file or selection changed."""
        snap = self.snapshot()
        self.include_file.setEnabled(snap.has_file)
        self.include_selection.setEnabled(snap.has_selection)
        self.sees.setText(
            describe(
                snap,
                include_file=self.include_file.isChecked() and snap.has_file,
                include_selection=self.include_selection.isChecked(),
            )
        )
        self._rebuild_chips(actions_for(snap.language, has_selection=snap.has_selection))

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
        self.transcript.clear()
        self.set_status("", "info")

    def ask(self, text: str) -> None:
        """Send *text* with the open file and selection attached."""
        text = (text or "").strip()
        if self._busy or not text:
            return
        snap = self.snapshot()
        try:
            request = build_request(
                snap,
                include_file=self.include_file.isChecked(),
                include_selection=self.include_selection.isChecked(),
                secrets=self.service.secret_values(),
            )
            if self._conversation_id is None:
                conversation = self.service.create_conversation(
                    _title(text), project_id=self._project_id(), kind=CONVERSATION_KIND
                )
                self._conversation_id = conversation.id
        except Exception as exc:  # noqa: BLE001 - report instead of leaving the panel dead
            _log.warning("ai.dock_prepare_failed error=%s", exc)
            self.set_status(f"Could not start: {exc}", "error")
            return

        self.composer.clear()
        self.transcript.add_message("user", text)
        self.transcript.start_stream()
        self._set_busy(True)
        self.set_status("Thinking...", "busy")
        conversation_id = self._conversation_id
        self._worker = Worker(
            lambda: self.service.send(
                conversation_id,
                text,
                context=request,
                stream=True,
                purpose="editor",
                system=EDITOR_SYSTEM_PROMPT,
            )
        )
        self._worker.signals.result.connect(self.handle_result)
        self._worker.signals.error.connect(self.handle_error)
        self._worker.start()

    def stop(self) -> None:
        """Cancel the running request."""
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
            self.transcript.append_chunk(text)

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

    @Slot(str)
    def handle_error(self, message: str) -> None:
        _log.error("ai.dock_worker_failed error=%s", message)
        self._worker = None
        self._set_busy(False)
        self.transcript.finish_stream(f"*No answer: {message}*")
        self.set_status(message, "error")

    # ---------------------------------------------------------------- state
    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.composer.set_busy(busy)
        self.new_button.setEnabled(not busy)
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


__all__ = ["CONVERSATION_KIND", "AssistantDock"]
