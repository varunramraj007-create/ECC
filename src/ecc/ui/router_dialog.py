"""The dialog that asks for the AI router's address and key.

It is shown before a folder is opened (the AI works on that folder through the
router) and from Tools > AI router.  The check runs off the GUI thread; the key
is typed into a password field and goes straight to the credential store - it
is never shown again or written to the settings file.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from ecc.core.qt import Worker
from ecc.modules.ai import router as router_lib

CONNECTED, SKIPPED, CANCELLED = "connected", "skipped", "cancelled"


class RouterDialog(QDialog):
    """Ask for, test and save the router connection."""

    def __init__(self, ai: Any, parent: Any = None, *, allow_skip: bool = True) -> None:
        super().__init__(parent)
        self.ai = ai
        self.outcome = CANCELLED
        self._worker: Worker | None = None
        saved = ai.router_settings()

        self.setWindowTitle("Connect the AI router")
        self.setMinimumWidth(480)

        intro = QLabel(
            "ECC's AI works on your folder through an AI router (9Router or any "
            "OpenAI-compatible one). Enter its address and your key."
        )
        intro.setWordWrap(True)

        self.url = QLineEdit(saved["url"])
        self.url.setPlaceholderText("http://localhost:20128/v1")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("saved - leave empty to keep it" if saved["has_key"] else "API key")
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.setCurrentText(saved["model"])
        self.model.lineEdit().setPlaceholderText("model (listed after Test connection)")

        form = QFormLayout()
        form.addRow("Address", self.url)
        form.addRow("Key", self.key)
        form.addRow("Model", self.model)

        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #d9a441;")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.url.textChanged.connect(self._update_warning)

        self.test_button = QPushButton("Test connection")
        self.save_button = QPushButton("Save && connect")
        self.save_button.setDefault(True)
        self.skip_button = QPushButton("Skip for now")
        self.skip_button.setVisible(allow_skip)
        self.cancel_button = QPushButton("Cancel")
        buttons = QDialogButtonBox()
        for button, role in (
            (self.test_button, QDialogButtonBox.ButtonRole.ActionRole),
            (self.save_button, QDialogButtonBox.ButtonRole.AcceptRole),
            (self.skip_button, QDialogButtonBox.ButtonRole.DestructiveRole),
            (self.cancel_button, QDialogButtonBox.ButtonRole.RejectRole),
        ):
            buttons.addButton(button, role)
        self.test_button.clicked.connect(self.test)
        self.save_button.clicked.connect(self.save)
        self.skip_button.clicked.connect(self.skip)
        self.cancel_button.clicked.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addLayout(form)
        layout.addWidget(self.warning)
        layout.addWidget(self.status)
        layout.addWidget(buttons)
        self._update_warning()

    # ----------------------------------------------------------------- state
    @property
    def checked_ok(self) -> bool:
        return self.outcome == CONNECTED

    def _update_warning(self) -> None:
        try:
            text = router_lib.url_warning(router_lib.normalise_router_url(self.url.text()))
        except Exception:  # noqa: BLE001 - an unparseable address is reported on Test/Save
            text = ""
        self.warning.setText(text)

    def _busy(self, busy: bool, message: str = "") -> None:
        for button in (self.test_button, self.save_button, self.skip_button):
            button.setEnabled(not busy)
        if message:
            self.status.setStyleSheet("")
            self.status.setText(message)

    # --------------------------------------------------------------- actions
    def test(self) -> None:
        """Check the typed details without saving them."""
        self._busy(True, "Testing…")
        self._run(self.ai.check_router, self.url.text(), self.key.text(), done=self._tested)

    def save(self) -> None:
        """Check, and only if that works, save and close."""
        self._busy(True, "Connecting…")
        self._run(
            self.ai.configure_router, self.url.text(), self.key.text(),
            model=self.model.currentText().strip(), done=self._saved,
        )

    def skip(self) -> None:
        self.outcome = SKIPPED
        self.accept()

    def _run(self, fn: Any, *args: Any, done: Any, **kwargs: Any) -> None:
        worker = Worker(fn, *args, **kwargs)
        worker.signals.result.connect(done)
        worker.signals.error.connect(self._failed)
        self._worker = worker.start()

    def _show(self, check: router_lib.RouterCheck) -> None:
        self.status.setStyleSheet("" if check.ok else "color: #e06c75;")
        self.status.setText(check.message)

    def _tested(self, check: router_lib.RouterCheck) -> None:
        self._busy(False)
        self._show(check)
        if check.ok and check.models:
            current = self.model.currentText().strip()
            self.model.clear()
            self.model.addItems(list(check.models))
            self.model.setCurrentText(current if current in check.models else check.models[0])

    def _saved(self, check: router_lib.RouterCheck) -> None:
        self._busy(False)
        self._show(check)
        if check.ok:
            self.outcome = CONNECTED
            self.accept()

    def _failed(self, message: str) -> None:
        self._busy(False)
        self.status.setStyleSheet("color: #e06c75;")
        self.status.setText(f"Something went wrong: {message}")
