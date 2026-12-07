"""UI shell tests: every view constructs offscreen, the window boots.

These run with the offscreen platform plugin when no display is available,
so they execute in CI as well as on a desktop.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))

from ecc.modules import MODULES, SIDEBAR  # noqa: E402


@pytest.fixture
def gui_container(qapp, database, bus, tmp_path):
    """A container with the raw database registered, like the real bootstrap."""
    from ecc.core.services import ServiceContainer

    container = ServiceContainer(bus)
    container.register(database, "database", replace=True)
    return container


@pytest.fixture
def loaded(gui_container, bus):
    """All module services registered (headless part of the boot)."""
    import importlib

    # Every module registers, not just the sidebar ones - the Home dashboard
    # and status bar consume service-only modules such as ``workspace``.
    for spec in MODULES:
        importlib.import_module(f"ecc.modules.{spec.id}").register(gui_container, bus)
    gui_container.start_all()
    yield gui_container
    gui_container.stop_all()


class TestThemes:
    def test_dark_and_light_differ(self):
        from ecc.ui.theme import stylesheet

        dark, light = stylesheet("dark"), stylesheet("light")
        assert dark and light and dark != light

    def test_unknown_theme_falls_back_to_dark(self):
        from ecc.ui.theme import dark_stylesheet, stylesheet

        assert stylesheet("nope") == dark_stylesheet()

    def test_accent_is_applied(self):
        from ecc.ui.theme import stylesheet

        assert "#ff0000" in stylesheet("dark", accent="#ff0000")


class TestViews:
    @pytest.mark.parametrize("module_id", sorted(m.id for m in MODULES))
    def test_view_constructs(self, loaded, bus, module_id: str):
        import importlib

        package = importlib.import_module(f"ecc.modules.{module_id}")
        widget = package.create_view(loaded, bus)
        try:
            assert widget is not None
            widget.show()
        finally:
            dispose = getattr(widget, "dispose", None)
            if callable(dispose):
                dispose()
            widget.deleteLater()

    def test_bottom_panel_constructs(self, loaded, bus):
        from ecc.ui.bottom import BottomPanel

        panel = BottomPanel(loaded, bus)
        try:
            panel.show()
            assert panel.count() == 5
            panel.show_tab("Logs")
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_bottom_tabs_are_lazy(self, loaded, bus, qapp):
        """Opening the panel must not build every tab's heavy contents."""
        from ecc.ui.bottom import BottomPanel

        panel = BottomPanel(loaded, bus)
        try:
            panel.show()
            # Titles are known; nothing is built yet.
            assert [panel.tabText(i) for i in range(panel.count())] == [
                "Terminal", "Output", "Serial", "Problems", "Logs"
            ]
            assert panel._built == set()

            panel.ensure_tab("Problems")
            assert "Problems" in panel._built
            # The placeholder was swapped in place, not appended.
            assert panel.count() == 5
            assert panel.indexOf(panel._tabs["Problems"]) == 3
            from ecc.ui.bottom import ProblemsPanel

            assert isinstance(panel._tabs["Problems"], ProblemsPanel)

            # A second visit reuses the cached widget.
            first = panel._tabs["Problems"]
            assert panel.ensure_tab("Problems") is first
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_bottom_tab_build_is_idempotent_under_repeat_activation(self, loaded, bus, qapp):
        from ecc.ui.bottom import BottomPanel

        panel = BottomPanel(loaded, bus)
        try:
            panel.show()
            for title in ("Logs", "Problems", "Logs", "Terminal"):
                panel.show_tab(title)
                qapp.processEvents()
            assert panel.count() == 5
            assert [panel.tabText(i) for i in range(panel.count())] == [
                "Terminal", "Output", "Serial", "Problems", "Logs"
            ]
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_log_viewer_receives_records(self, loaded, bus, qapp):
        from ecc.ui.bottom import LogViewer

        viewer = LogViewer(bus)
        try:
            bus.publish("log.record", level="INFO", levelno=20, logger="test",
                        message="hello logs", time=0.0)
            qapp.processEvents()
            assert "hello logs" in viewer.toPlainText()
        finally:
            viewer.dispose()
            viewer.deleteLater()

    def test_problems_panel_collects_errors(self, loaded, bus, qapp):
        from ecc.core.events import Topic
        from ecc.ui.bottom import ProblemsPanel

        panel = ProblemsPanel(bus)
        try:
            bus.publish(Topic.ERROR_RAISED, source="unit", message="boom")
            qapp.processEvents()
            assert "boom" in panel.toPlainText()
            panel.clear_problems()
            assert panel.toPlainText() == ""
        finally:
            panel.dispose()
            panel.deleteLater()


class TestPalette:
    def test_search_finds_commands(self, loaded):
        from ecc.core.command import Command, commands

        commands.register(Command(id="test.probe", title="Probe the palette",
                                  category="Test", handler=lambda: None))
        try:
            matches = commands.search("probe pal")
            assert matches and matches[0].command.id == "test.probe"
        finally:
            commands.unregister("test.probe")

    def test_palette_dialog_filters(self, loaded, qapp):
        from ecc.core.command import Command, commands
        from ecc.ui.palette import CommandPalette

        commands.register(Command(id="test.palette", title="Palette probe command",
                                  category="Test", handler=lambda: None))
        try:
            dialog = CommandPalette()
            try:
                assert dialog.results.count() > 0
                dialog.input.setText("palette probe")
                qapp.processEvents()
                assert dialog.results.count() == 1
                dialog.input.setText("definitely nothing matches this xyz")
                qapp.processEvents()
                assert dialog.results.count() == 0
            finally:
                dialog.deleteLater()
        finally:
            commands.unregister("test.palette")

    def test_window_registers_navigation_commands(self, loaded, bus, qapp):
        from ecc.core.command import commands
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            assert commands.get("nav.ide") is not None
            assert commands.get("shell.palette") is not None
            assert commands.search("go to git")
        finally:
            window.dispose()
            window.deleteLater()


class TestMainWindow:
    def test_builds_only_the_first_view(self, loaded, bus):
        """Views are lazy: opening the window must not build all fifteen."""
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            assert not window._failed
            # Only the module that was actually shown exists so far.
            assert len(window.built_views()) == 1, sorted(window.built_views())
            assert window.shell.current_module() in {m.id for m in SIDEBAR}
        finally:
            window.dispose()
            window.deleteLater()

    def test_every_view_builds_on_demand(self, loaded, bus, qapp):
        """Every module must still construct, just not all at start-up."""
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            for spec in SIDEBAR:
                assert window.shell.show_module(spec.id) is True, spec.id
                qapp.processEvents()
            assert not window._failed, window._failed
            assert set(window.built_views()) == {m.id for m in SIDEBAR}
        finally:
            window.dispose()
            window.deleteLater()

    def test_file_menu_opens_and_closes_folders(self, loaded, bus, qapp, tmp_path):
        """File > Open Folder / Open Recent / Close Folder drive the workspace."""
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            file_menu = next(
                a.menu() for a in window.menuBar().actions() if a.text().replace("&", "") == "File"
            )
            titles = [a.text().replace("&", "") for a in file_menu.actions()]
            assert {"Open Folder…", "Open Recent", "Close Folder"} <= set(titles)

            first, second = tmp_path / "first", tmp_path / "second"
            first.mkdir()
            second.mkdir()
            workspace = loaded.get("workspace")
            window._router_skipped = True  # the router gate has its own tests
            window._enter_folder(str(first))
            assert workspace.project_root == first.resolve()
            window._enter_folder(str(second))

            window._fill_recent_menu()
            recent = [a.text() for a in window.recent_menu.actions()]
            assert recent == ["first"]
            window.recent_menu.actions()[0].trigger()
            assert workspace.project_root == first.resolve()

            window._close_folder()
            assert workspace.project is None
        finally:
            window.dispose()
            window.deleteLater()

    @pytest.mark.parametrize(
        ("outcome", "opens", "asks_again"),
        [("connected", True, False), ("skipped", True, False), ("cancelled", False, True)],
    )
    def test_router_gate_before_a_folder_opens(
        self, loaded, bus, qapp, tmp_path, monkeypatch, outcome, opens, asks_again
    ):
        """No router yet: ask first; the folder opens only if they connect or skip."""
        import ecc.ui.window as window_module

        shown: list[bool] = []

        class FakeDialog:
            def __init__(self, ai, parent=None, *, allow_skip=True):
                self.outcome = outcome
                self.ai = ai
                shown.append(allow_skip)

            def exec(self):
                if outcome == "connected":  # the real dialog saves the router first
                    monkeypatch.setattr(
                        self.ai, "router_settings",
                        lambda: {"configured": True, "required": True},
                    )
                return 0

        monkeypatch.setattr(window_module, "RouterDialog", FakeDialog)
        window = window_module.MainWindow(loaded, bus)
        try:
            folder = tmp_path / "work"
            folder.mkdir()
            window._enter_folder(str(folder))
            assert shown == [True]
            assert (loaded.get("workspace").project is not None) is opens

            # Connected or skipped: not asked a second time.
            window._enter_folder(str(folder))
            assert len(shown) == (2 if asks_again else 1)
        finally:
            window.dispose()
            window.deleteLater()

    def test_router_gate_is_silent_when_configured_or_not_required(
        self, loaded, bus, qapp, tmp_path, monkeypatch
    ):
        import ecc.ui.window as window_module

        monkeypatch.setattr(
            window_module, "RouterDialog",
            lambda *a, **k: pytest.fail("the dialog should not appear"),
        )
        window = window_module.MainWindow(loaded, bus)
        ai = loaded.get("ai")
        try:
            folder = tmp_path / "work"
            folder.mkdir()
            monkeypatch.setattr(ai, "router_settings", lambda: {"configured": True, "required": True})
            assert window._ensure_router() is True
            monkeypatch.setattr(ai, "router_settings", lambda: {"configured": False, "required": False})
            assert window._ensure_router() is True
            window._enter_folder(str(folder))
            assert loaded.get("workspace").project is not None
        finally:
            window.dispose()
            window.deleteLater()

    def test_tools_menu_has_the_router_entry(self, loaded, bus, qapp):
        from ecc.core.command import commands
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            tools = next(
                a.menu() for a in window.menuBar().actions() if a.text().replace("&", "") == "Tools"
            )
            assert "AI router…" in [a.text() for a in tools.actions()]
            assert commands.get("shell.ai_router") is not None
        finally:
            window.dispose()
            window.deleteLater()

    def test_view_build_failure_is_isolated(self, loaded, bus, qapp):
        """One broken view must not take the window down with it."""
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            original = window._create_view

            def explode(module_id):
                if module_id == "git":
                    raise RuntimeError("boom")
                return original(module_id)

            # The shell captured the bound method, so patch its provider.
            window.shell._provider = explode
            assert window.shell.show_module("git") is False
            assert window.shell.show_module("notes") is True
            assert "git" in window._failed
        finally:
            window.dispose()
            window.deleteLater()

    def test_warming_builds_the_rest(self, loaded, bus, qapp):
        """warm_views() must build every remaining view, one per turn."""
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            window.warm_views()
            # The queue is one view per event-loop turn; drive the turns
            # directly rather than waiting on the timer.
            for _ in range(len(SIDEBAR) + 2):
                window._warm_step()
                qapp.processEvents()
            assert not window._warm_timer.isActive()
            assert set(window.built_views()) == {m.id for m in SIDEBAR}
        finally:
            window.dispose()
            window.deleteLater()

    def test_dispose_reaches_every_built_view(self, loaded, bus, qapp):
        """Teardown must dispose the views the shell owns, not an empty dict.

        The view cache moved into ShellWidget during the lazy-loading change;
        reading a stale window-local dict here disposed nothing and leaked
        every view's bus subscriptions.
        """
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        disposed: list[str] = []

        # Visit a few modules so real views exist to be torn down.
        for module_id in ("terminal", "notes", "tasks"):
            assert window.shell.show_module(module_id) is True
            qapp.processEvents()

        built = dict(window.shell.views)
        assert built, "expected some views to have been built"
        for module_id, view in built.items():
            if not hasattr(view, "dispose"):
                continue
            view.dispose = lambda mid=module_id: disposed.append(mid)

        window.dispose()
        assert sorted(disposed) == sorted(m for m in built if m in disposed)
        assert disposed, "dispose() did not reach any view"

    def test_failed_view_shows_a_message_not_an_endless_spinner(self, loaded, bus, qapp):
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            def explode(module_id):
                if module_id == "git":
                    raise RuntimeError("boom")
                return None

            window.shell._provider = explode
            assert window.shell.show_module("git") is False
            text = window.shell.placeholder.text()
            assert "Loading" not in text, "left showing a loading spinner"
            assert "unavailable" in text.lower()
        finally:
            window.dispose()
            window.deleteLater()

    def test_navigation(self, loaded, bus, qapp):
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            for spec in SIDEBAR:
                assert window.shell.show_module(spec.id) is True
                qapp.processEvents()
            assert window.shell.show_module("nope") is False
        finally:
            window.dispose()
            window.deleteLater()

    def test_toggle_bottom(self, loaded, bus, qapp):
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        window.show()
        qapp.processEvents()
        try:
            visible = window.bottom.isVisible()
            window.toggle_bottom()
            qapp.processEvents()
            assert window.bottom.isVisible() != visible
            window.toggle_bottom()
            qapp.processEvents()
            assert window.bottom.isVisible() == visible
        finally:
            window.dispose()
            window.deleteLater()

    def test_layout_roundtrip(self, loaded, bus):
        from ecc.data.repositories.activity import SettingsRepository
        from ecc.ui.window import LAYOUT_KEY, MainWindow

        window = MainWindow(loaded, bus)
        try:
            window.shell.show_module("tasks")
            window.save_layout()
            database = loaded.get("database")
            db = database.database if hasattr(database, "database") else database
            with db.session() as session:
                saved = SettingsRepository(session).get_value(LAYOUT_KEY, None)
            assert saved["module"] == "tasks"
            assert "geometry" in saved
        finally:
            window.dispose()
            window.deleteLater()

    def test_status_message_updates(self, loaded, bus, qapp):
        from ecc.core.events import Topic
        from ecc.ui.window import MainWindow

        window = MainWindow(loaded, bus)
        try:
            bus.publish(Topic.STATUS_MESSAGE, message="hello status")
            qapp.processEvents()
            assert window.message_label.text() == "hello status"
        finally:
            window.dispose()
            window.deleteLater()


class TestAppBootstrap:
    def test_build_services(self, bus, database):
        from ecc.ui.app import build_services

        container, events = build_services(bus)
        try:
            assert container.get("database") is not None
            assert container.get("credentials") is not None
        finally:
            container.stop_all()

    def test_parse_args_defaults(self):
        from ecc.ui.app import parse_args

        args = parse_args([])
        assert args.log_level == "INFO"
        assert args.profile is None


# ------------------------------------------------------------ editor assistant
GOOD_ROUTER_KEY = "sk-assistant-test-key-0001"
VERILOG = (
    "module blink(input clk, output reg led);\n"
    "  always @(posedge clk) led <= ~led;\n"
    "endmodule\n"
)


def _chat_server(script: list[str] | None = None):
    """A local router that records each chat request and streams a two-chunk answer.

    With a *script*, each request is answered with the next text from it
    (``server.script`` can be extended later); once it runs out, "Looks fine.".
    """
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server API
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            seen.append(body)
            text = self.server.script.pop(0) if self.server.script else "Looks fine."
            half = len(text) // 2
            lines = [
                {"choices": [{"delta": {"content": text[:half]}}]},
                {"choices": [{"delta": {"content": text[half:]}}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 3}},
            ]
            payload = "".join(f"data: {json.dumps(item)}\n\n" for item in lines) + "data: [DONE]\n\n"
            raw = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.script = list(script or [])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


@pytest.fixture
def fake_router():
    """The local router; tests can queue replies on ``server.script``."""
    server, seen = _chat_server()
    yield server, seen
    server.shutdown()
    server.server_close()


@pytest.fixture
def assistant_ai(loaded, monkeypatch, fake_router):
    """The real AI service pointed at a local fake router (key kept in the environment)."""
    server, seen = fake_router
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("ECC_SECRET_ROUTER_API_KEY", GOOD_ROUTER_KEY)
    monkeypatch.setenv("ECC_ROUTER_URL", url)
    ai = loaded.require("ai")
    monkeypatch.setattr(ai.ai_config, "router_url", url, raising=False)
    monkeypatch.setattr(ai.ai_config, "default_model", "test-model", raising=False)
    monkeypatch.setattr(ai.ai_config, "default_provider", "router", raising=False)
    return ai, seen


def _wait(qapp, condition, timeout=8.0):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end and not condition():
        qapp.processEvents()
        time.sleep(0.01)
    return condition()


class TestAssistantDock:
    def _dock(self, ai, bus, snapshot):
        from ecc.modules.ai.dock import AssistantDock

        dock = AssistantDock(ai, bus, lambda: snapshot)
        dock.show()
        return dock

    def test_chips_follow_language_and_selection(self, qapp, assistant_ai, bus):
        from ecc.modules.ai.assistant import EditorSnapshot

        ai, _ = assistant_ai
        state = {"snap": EditorSnapshot(path="a.v", text=VERILOG, language="verilog")}
        from ecc.modules.ai.dock import AssistantDock

        dock = AssistantDock(ai, bus, lambda: state["snap"])
        try:
            names = {b.objectName() for b in dock._chip_buttons()}
            assert "aiAssistantChip_hdl_review" in names
            assert "aiAssistantChip_fix" not in names
            state["snap"] = EditorSnapshot(
                path="a.py", text="x = 1", language="python",
                selection_text="x = 1", selection_start=1, selection_end=1,
            )
            dock.refresh_context()
            names = {b.objectName() for b in dock._chip_buttons()}
            assert "aiAssistantChip_fix" in names
            assert "aiAssistantChip_hdl_review" not in names
            assert "Sees: a.py" in dock.sees.text()
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_banner_shows_until_a_router_is_configured(self, qapp, loaded, bus, monkeypatch):
        from ecc.modules.ai.assistant import EditorSnapshot

        monkeypatch.delenv("ECC_SECRET_ROUTER_API_KEY", raising=False)
        ai = loaded.require("ai")
        monkeypatch.setattr(ai.ai_config, "router_url", "", raising=False)
        dock = self._dock(ai, bus, EditorSnapshot())
        try:
            assert not dock.banner.isHidden()
            asked = []
            dock.connect_requested.connect(lambda: asked.append(True))
            dock.banner_button.click()
            assert asked
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_question_streams_an_answer_and_sends_scrubbed_context(self, qapp, assistant_ai, bus):
        from ecc.modules.ai.assistant import EDITOR_SYSTEM_PROMPT, EditorSnapshot

        ai, seen = assistant_ai
        code = VERILOG + '// WiFi.begin("Home", "hunter2hunter2");\n'
        dock = self._dock(ai, bus, EditorSnapshot(path="blink.v", text=code, language="verilog"))
        try:
            assert dock.banner.isHidden()
            dock.ask("Review this")
            assert dock.busy
            assert _wait(qapp, lambda: not dock.busy), dock.status.text()
            assert dock.status.text() == "14 tokens"
            assert len(dock.transcript.bubbles()) == 2

            assert len(seen) == 1
            request = seen[0]
            assert request["messages"][0]["role"] == "system"
            assert EDITOR_SYSTEM_PROMPT in request["messages"][0]["content"]
            sent = json_text(request)
            assert "module blink" in sent  # the file went along
            assert "hunter2hunter2" not in sent  # the password did not
            assert GOOD_ROUTER_KEY not in sent
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_chip_asks_its_prompt(self, qapp, assistant_ai, bus):
        from ecc.modules.ai.assistant import QUICK_ACTIONS, EditorSnapshot

        ai, seen = assistant_ai
        dock = self._dock(ai, bus, EditorSnapshot(path="blink.v", text=VERILOG, language="verilog"))
        try:
            chip = next(b for b in dock._chip_buttons() if b.objectName() == "aiAssistantChip_hdl_review")
            chip.click()
            assert _wait(qapp, lambda: not dock.busy)
            prompt = next(a.prompt for a in QUICK_ACTIONS if a.key == "hdl_review")
            assert prompt in json_text(seen[0])
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_file_switch_leaves_the_file_out(self, qapp, assistant_ai, bus):
        from ecc.modules.ai.assistant import EditorSnapshot

        ai, seen = assistant_ai
        dock = self._dock(ai, bus, EditorSnapshot(path="blink.v", text=VERILOG, language="verilog"))
        try:
            dock.include_file.setChecked(False)
            assert "no file" in dock.sees.text()
            dock.ask("Hello")
            assert _wait(qapp, lambda: not dock.busy)
            assert "module blink" not in json_text(seen[0])
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_failure_is_shown_not_swallowed(self, qapp, loaded, bus, monkeypatch):
        from ecc.modules.ai.assistant import EditorSnapshot

        server, _seen = _chat_server()
        url = f"http://127.0.0.1:{server.server_address[1]}/v1"
        server.shutdown()
        server.server_close()  # nothing listens any more
        monkeypatch.setenv("ECC_SECRET_ROUTER_API_KEY", GOOD_ROUTER_KEY)
        monkeypatch.setenv("ECC_ROUTER_URL", url)
        ai = loaded.require("ai")
        monkeypatch.setattr(ai.ai_config, "router_url", url, raising=False)
        monkeypatch.setattr(ai.ai_config, "default_model", "test-model", raising=False)
        monkeypatch.setattr(ai.ai_config, "default_provider", "router", raising=False)
        dock = self._dock(ai, bus, EditorSnapshot(path="a.v", text=VERILOG, language="verilog"))
        try:
            dock.ask("Hi")
            assert _wait(qapp, lambda: not dock.busy, timeout=30)
            assert dock.status.text()
            assert dock.status.text() != "0 tokens"
            assert not dock.busy
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_new_chat_starts_a_fresh_conversation(self, qapp, assistant_ai, bus):
        from ecc.modules.ai.assistant import EditorSnapshot

        ai, _ = assistant_ai
        dock = self._dock(ai, bus, EditorSnapshot(path="a.v", text=VERILOG, language="verilog"))
        try:
            dock.ask("One")
            assert _wait(qapp, lambda: not dock.busy)
            first = dock._conversation_id
            dock.new_chat()
            assert dock.transcript.bubbles() == []
            dock.ask("Two")
            assert _wait(qapp, lambda: not dock.busy)
            assert dock._conversation_id not in (None, first)
        finally:
            dock.dispose()
            dock.deleteLater()


def json_text(request: dict) -> str:
    import json

    return json.dumps(request)


class TestIDEAssistant:
    def _widget(self, loaded, bus, tmp_path):
        import importlib

        ide = importlib.import_module("ecc.modules.ide")
        widget = ide.create_view(loaded, bus)
        widget.show()
        return widget

    def test_toggle_builds_and_shows_the_panel(self, qapp, assistant_ai, loaded, bus, tmp_path):
        widget = self._widget(loaded, bus, tmp_path)
        try:
            assert widget.assistant is None
            widget.assistant_toggle.setChecked(True)
            assert widget.assistant is not None and not widget.assistant.isHidden()
            widget.assistant_toggle.setChecked(False)
            assert widget.assistant.isHidden()
        finally:
            widget.dispose()
            widget.deleteLater()

    def test_snapshot_reports_file_language_and_selected_lines(self, qapp, loaded, bus, tmp_path):
        from PySide6.QtGui import QTextCursor

        source = tmp_path / "blink.v"
        source.write_text(VERILOG, encoding="utf-8")
        widget = self._widget(loaded, bus, tmp_path)
        try:
            assert not widget.editor_snapshot().has_file
            assert widget.open_path(str(source))
            snap = widget.editor_snapshot()
            assert snap.path.endswith("blink.v")
            assert snap.language == "verilog"
            assert "module blink" in snap.text
            assert not snap.has_selection

            editor = widget.current_editor
            cursor = editor.textCursor()
            cursor.setPosition(editor.document().findBlockByNumber(1).position())
            cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
            editor.setTextCursor(cursor)
            snap = widget.editor_snapshot()
            assert snap.has_selection
            assert (snap.selection_start, snap.selection_end) == (2, 2)
            assert "posedge clk" in snap.selection_text
        finally:
            widget.dispose()
            widget.deleteLater()

    def test_panel_follows_the_active_file(self, qapp, assistant_ai, loaded, bus, tmp_path):
        source = tmp_path / "blink.v"
        source.write_text(VERILOG, encoding="utf-8")
        widget = self._widget(loaded, bus, tmp_path)
        try:
            widget.assistant_toggle.setChecked(True)
            assert widget.open_path(str(source))
            assert _wait(qapp, lambda: "blink.v" in widget.assistant.sees.text())
            assert any(
                b.objectName() == "aiAssistantChip_hdl_review"
                for b in widget.assistant._chip_buttons()
            )
        finally:
            widget.dispose()
            widget.deleteLater()


# ---------------------------------------------------------------- folder agent
COUNTER = (
    "module counter(input clk, input rst, output reg [3:0] q);\n"
    "  always @(posedge clk) begin\n"
    "    if (rst) q = 0;\n"
    "    else q = q + 1;\n"
    "  end\n"
    "endmodule\n"
)


def _edit(path: str, search: str, replace: str) -> str:
    return f'<edit path="{path}">\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n</edit>'


def _shown_text(dock) -> str:
    """Everything the transcript displays, as plain text."""
    from PySide6.QtWidgets import QLabel, QTextBrowser

    host = dock.transcript.host
    parts = [w.toPlainText() for w in host.findChildren(QTextBrowser)]
    parts += [w.text() for w in host.findChildren(QLabel)]
    return "\n".join(parts)


@pytest.fixture
def blinky(tmp_path):
    root = tmp_path / "blinky"
    (root / "rtl").mkdir(parents=True)
    (root / "rtl" / "counter.v").write_text(COUNTER, encoding="utf-8")
    (root / "rtl" / "top.v").write_text("module top; endmodule\n", encoding="utf-8")
    return root


class TestAssistantAgent:
    def _dock(self, ai, bus, root, *, unsaved=lambda _p: False):
        from ecc.modules.ai.assistant import EditorSnapshot
        from ecc.modules.ai.dock import AssistantDock

        path = str(root / "rtl" / "counter.v") if root else "counter.v"
        snap = EditorSnapshot(path=path, text=COUNTER, language="verilog")
        dock = AssistantDock(
            ai, bus, lambda: snap, project_root=lambda: str(root) if root else None,
            has_unsaved=unsaved,
        )
        dock.show()
        return dock

    def _run(self, qapp, dock, question="Fix the counter"):
        dock.set_agent_mode(True)
        dock.ask(question)
        assert _wait(qapp, lambda: not dock.busy, timeout=20), dock.status.text()

    def test_agent_mode_needs_an_open_folder(self, qapp, assistant_ai, bus, blinky):
        ai, _ = assistant_ai
        without = self._dock(ai, bus, None)
        with_folder = self._dock(ai, bus, blinky)
        try:
            assert not without.mode_agent.isEnabled()
            assert "Open a folder" in without.mode_agent.toolTip()
            assert with_folder.mode_agent.isEnabled()
            with_folder.set_agent_mode(True)
            assert "Agent: reads files in blinky" in with_folder.sees.text()
            names = {b.objectName() for b in with_folder._chip_buttons()}
            assert {"aiAssistantChip_agent_fix", "aiAssistantChip_agent_testbench"} <= names
        finally:
            for dock in (without, with_folder):
                dock.dispose()
                dock.deleteLater()

    def test_reads_proposes_and_writes_only_when_applied(self, qapp, assistant_ai, fake_router, bus, blinky):
        ai, seen = assistant_ai
        server, _ = fake_router
        server.script += [
            'I need the counter first.\n<read path="rtl/counter.v"/>',
            "Clocked logic should use non-blocking assignments.\n"
            + _edit("rtl/counter.v", "    if (rst) q = 0;\n    else q = q + 1;",
                    "    if (rst) q <= 0;\n    else q <= q + 1;"),
        ]
        from ecc.core.events import Topic

        target = blinky / "rtl" / "counter.v"
        dock = self._dock(ai, bus, blinky)
        written: list = []
        dock.files_changed.connect(written.append)
        announced: list = []
        subscription = bus.subscribe(Topic.AI_EDIT_APPLIED, announced.append)
        try:
            self._run(qapp, dock)
            assert len(seen) == 2
            assert "rtl/top.v" in json_text(seen[0])  # the project map went first
            assert "module counter" in json_text(seen[1])  # then the file it asked for
            assert seen[0]["max_tokens"] > 2048  # the agent may write long replies
            [card] = dock.cards
            assert card.change.path == "rtl/counter.v"
            assert "+    if (rst) q <= 0;" in card.diff.toPlainText()
            shown = _shown_text(dock)
            assert "Reading `rtl/counter.v`" in shown
            assert "<read" not in shown and "SEARCH" not in shown
            assert "1 change to review" in dock.status.text()
            assert target.read_text(encoding="utf-8") == COUNTER  # nothing written yet

            card.apply_button.click()
            assert "q <= q + 1;" in target.read_text(encoding="utf-8")
            assert card.state.text() == "Applied"
            assert written == [[str(target)]]
            # The journal hears about it: which reply, what was asked and why.
            [applied] = announced
            assert applied.get("path") == "rtl/counter.v" and applied.get("action") == "applied"
            assert (applied.get("added"), applied.get("removed")) == (2, 2)
            assert applied.get("request") == "Fix the counter"
            assert "non-blocking" in applied.get("explanation")
            assert len(applied.get("reply")) == 8

            card.undo_button.click()
            assert target.read_text(encoding="utf-8") == COUNTER
            assert len(written) == 2
            assert announced[1].get("action") == "undone"
            assert announced[1].get("reply") == applied.get("reply")
        finally:
            subscription.unsubscribe()
            dock.dispose()
            dock.deleteLater()

    def test_unsaved_edits_block_the_write(self, qapp, assistant_ai, fake_router, bus, blinky):
        ai, _ = assistant_ai
        server, _ = fake_router
        server.script.append(_edit("rtl/counter.v", "q = 0;", "q <= 0;"))
        dock = self._dock(ai, bus, blinky, unsaved=lambda _path: True)
        try:
            self._run(qapp, dock)
            [card] = dock.cards
            card.apply_button.click()
            assert "unsaved" in card.state.text()
            assert card.change.status == "proposed"
            assert (blinky / "rtl" / "counter.v").read_text(encoding="utf-8") == COUNTER
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_apply_all_and_reject(self, qapp, assistant_ai, fake_router, bus, blinky):
        ai, _ = assistant_ai
        server, _ = fake_router
        server.script.append(
            _edit("rtl/counter.v", "q = 0;", "q <= 0;")
            + _edit("rtl/top.v", "module top; endmodule", "module top(); endmodule")
            + '<create path="sim/counter_tb.v">\nmodule counter_tb; endmodule\n</create>'
        )
        dock = self._dock(ai, bus, blinky)
        try:
            self._run(qapp, dock)
            assert len(dock.cards) == 3
            assert dock.apply_all_button.text() == "Apply all (3)"
            dock.cards[1].reject_button.click()
            assert dock.cards[1].change.status == "rejected"
            assert dock.apply_all_button.text() == "Apply all (2)"
            dock.apply_all_button.click()
            assert "q <= 0;" in (blinky / "rtl" / "counter.v").read_text(encoding="utf-8")
            assert (blinky / "rtl" / "top.v").read_text(encoding="utf-8") == "module top; endmodule\n"
            assert (blinky / "sim" / "counter_tb.v").exists()
            assert dock.apply_all_button.isHidden()
        finally:
            dock.dispose()
            dock.deleteLater()

    def test_agent_requests_show_in_the_ledger(self, qapp, assistant_ai, fake_router, bus, blinky):
        ai, _ = assistant_ai
        server, _ = fake_router
        server.script += ['<read path="rtl/counter.v"/>', "It looks correct."]
        dock = self._dock(ai, bus, blinky)
        try:
            self._run(qapp, dock, "Review")
            assert dock.cards == []
            assert "no changes" in dock.status.text()
            assert ai.token_usage()["by_feature"]["Folder agent"]["requests"] == 2
        finally:
            dock.dispose()
            dock.deleteLater()


class TestIDEAgent:
    def test_applied_change_reloads_the_open_tab(self, qapp, assistant_ai, fake_router, loaded, bus, blinky):
        import importlib

        server, _ = fake_router
        server.script.append(_edit("rtl/counter.v", "q = 0;", "q <= 0;"))
        loaded.require("workspace").open_folder(blinky)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        target = blinky / "rtl" / "counter.v"
        try:
            assert widget.open_path(str(target))
            widget.assistant_toggle.setChecked(True)
            dock = widget.assistant
            assert dock.mode_agent.isEnabled()
            dock.set_agent_mode(True)
            dock.ask("Fix the reset")
            assert _wait(qapp, lambda: not dock.busy, timeout=20), dock.status.text()
            [card] = dock.cards

            editor = widget.current_editor
            editor.insertPlainText("// typing ")
            assert widget.has_unsaved_edits(str(target))
            card.apply_button.click()
            assert "unsaved" in card.state.text()  # the user's typing wins

            editor.undo()
            assert widget.save_current()
            card.apply_button.click()
            assert card.change.status == "applied"
            assert _wait(qapp, lambda: "q <= 0;" in editor.toPlainText())
        finally:
            widget.dispose()
            widget.deleteLater()

    def test_closing_the_folder_leaves_agent_mode(self, qapp, assistant_ai, loaded, bus, blinky):
        import importlib

        workspace = loaded.require("workspace")
        workspace.open_folder(blinky)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        try:
            widget.assistant_toggle.setChecked(True)
            widget.assistant.set_agent_mode(True)
            workspace.close_project()
            assert _wait(qapp, lambda: not widget.assistant.agent_mode)
            assert not widget.assistant.mode_agent.isEnabled()
        finally:
            widget.dispose()
            widget.deleteLater()


# ------------------------------------------------------------------- firmware
BLINK_SKETCH = "void setup() {\n  pinMode(13, OUTPUT);\n}\nvoid loop() {}\n"


@pytest.fixture
def sketch(tmp_path):
    root = tmp_path / "blink"
    root.mkdir()
    (root / "blink.ino").write_text(BLINK_SKETCH, encoding="utf-8")
    return root


@pytest.fixture
def embedded(loaded, monkeypatch, fake_arduino_cli):
    """The real embedded service, building with the stand-in arduino-cli."""
    service = loaded.require("embedded")
    monkeypatch.setattr(service, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
    monkeypatch.setattr(service, "_known_ports", {})
    return service


class TestFirmwarePanel:
    def _panel(self, service, bus, root):
        from ecc.modules.embedded.firmware_panel import FirmwarePanel

        panel = FirmwarePanel(service, bus, project_root=lambda: str(root) if root else None)
        panel.show()
        return panel

    def test_no_project_disables_the_buttons(self, qapp, embedded, bus, tmp_path):
        panel = self._panel(embedded, bus, tmp_path)
        try:
            assert panel.project is None
            assert "No firmware project" in panel.project_label.text()
            assert not panel.build_button.isEnabled() and not panel.upload_button.isEnabled()
            assert panel.description() == ""
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_build_shows_output_and_memory(self, qapp, embedded, bus, sketch):
        panel = self._panel(embedded, bus, sketch)
        try:
            assert "Arduino sketch blink" in panel.project_label.text()
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("uno"))
            assert panel.method_combo.isHidden()  # Uno has one way to upload
            panel.build_button.click()
            assert panel.busy
            assert _wait(qapp, lambda: not panel.busy, timeout=20)
            assert panel.status.text().startswith("Build OK"), panel.status.text()
            assert "Flash 924 of 32,256 bytes" in panel.status.text()
            assert "Sketch uses 924 bytes" in panel.output.toPlainText()
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_upload_without_a_port_says_so(self, qapp, embedded, bus, sketch):
        panel = self._panel(embedded, bus, sketch)
        try:
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("esp32"))
            panel.port_combo.setEditText("")
            assert "serial port" in panel.upload()
            assert not panel.busy
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_upload_goes_to_the_chosen_port(self, qapp, embedded, bus, sketch):
        panel = self._panel(embedded, bus, sketch)
        try:
            panel.set_ports([{"port": "COM5", "description": "USB Serial"}])
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("nano"))
            panel.port_combo.setCurrentIndex(panel.port_combo.findData("COM5"))
            assert panel.task_label("upload") == "Upload blink to Arduino Nano (ATmega328P) on COM5"
            assert panel.upload() == ""
            assert _wait(qapp, lambda: not panel.busy, timeout=20)
            assert "uploading to COM5" in panel.output.toPlainText()
            assert panel.last_result.ok
        finally:
            panel.dispose()
            panel.deleteLater()

    def test_stm32_offers_upload_methods_and_choices_are_remembered(self, qapp, embedded, bus, sketch):
        panel = self._panel(embedded, bus, sketch)
        try:
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("bluepill"))
            assert not panel.method_combo.isHidden()
            assert panel.method_combo.currentData() == "stlink"
            panel.method_combo.setCurrentIndex(panel.method_combo.findData("stm32-serial"))
        finally:
            panel.dispose()
            panel.deleteLater()
        again = self._panel(embedded, bus, sketch)
        try:
            assert again.board_combo.currentData() == "bluepill"
            assert again.method_combo.currentData() == "stm32-serial"
            assert "STM32 Blue Pill" in again.description()
        finally:
            again.dispose()
            again.deleteLater()

    def test_errors_point_at_the_line(self, qapp, embedded, bus, sketch):
        (sketch / "blink.ino").write_text("void setup() {\n\n  BROKEN;\n}\n", encoding="utf-8")
        panel = self._panel(embedded, bus, sketch)
        try:
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("uno"))
            panel.build()
            assert _wait(qapp, lambda: not panel.busy, timeout=20)
            assert panel.status.text() == "Build failed (1 error)"
            line = next(text for text in panel.output.toPlainText().splitlines() if ": error:" in text)
            path, number = panel.diagnostic_at(line)
            assert path.endswith("blink.ino") and number == 3
        finally:
            panel.dispose()
            panel.deleteLater()


class TestIDEFirmware:
    def test_build_saves_and_shows_the_panel(self, qapp, embedded, loaded, bus, sketch):
        import importlib

        loaded.require("workspace").open_folder(sketch)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        target = sketch / "blink.ino"
        try:
            assert widget.open_path(str(target))
            widget.current_editor.insertPlainText("// edited\n")
            assert widget.show_firmware()
            panel = widget.firmware
            panel.board_combo.setCurrentIndex(panel.board_combo.findData("uno"))
            assert widget.build_firmware() == ""
            assert "// edited" in target.read_text(encoding="utf-8")  # saved before building
            assert _wait(qapp, lambda: not panel.busy, timeout=20)
            assert panel.isVisible() and panel.last_result.ok
        finally:
            widget.dispose()
            widget.deleteLater()

    def test_no_project_reports_instead_of_building(self, qapp, embedded, loaded, bus, blinky):
        import importlib

        loaded.require("workspace").open_folder(blinky)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        try:
            assert "no firmware project" in widget.build_firmware()
            assert widget.firmware_runner() is None
        finally:
            widget.dispose()
            widget.deleteLater()


class TestAgentFirmware:
    def test_failed_build_goes_back_to_the_agent(self, qapp, assistant_ai, fake_router, embedded,
                                                  bus, sketch):
        from ecc.modules.ai.assistant import EditorSnapshot
        from ecc.modules.ai.dock import AssistantDock
        from ecc.modules.embedded.firmware import FirmwareChoice
        from ecc.modules.embedded.firmware_panel import FirmwarePanel

        ai, seen = assistant_ai
        server, _ = fake_router
        (sketch / "blink.ino").write_text("void setup() {\n\n  BROKEN;\n}\nvoid loop() {}\n",
                                          encoding="utf-8")
        server.script += [
            "Let me check that it builds.\n<run task=\"build\"/>",
            "BROKEN is not defined; removing it.\n"
            + _edit("blink.ino", "  BROKEN;", "  pinMode(13, OUTPUT);") + '\n<run task="build"/>',
        ]
        root = str(sketch)
        embedded.save_firmware_choice(embedded.firmware_project(root), FirmwareChoice(target="uno"))
        panel = FirmwarePanel(embedded, bus, project_root=lambda: root)
        snap = EditorSnapshot(path=str(sketch / "blink.ino"), text="", language="cpp")
        dock = AssistantDock(ai, bus, lambda: snap, project_root=lambda: root, firmware=lambda: panel)
        dock.show()
        try:
            dock.set_agent_mode(True)
            dock.ask("Does it build?")
            assert _wait(qapp, lambda: not dock.busy, timeout=20), dock.status.text()
            assert "Arduino Uno" in json_text(seen[0])  # the agent was told about the board
            [card] = dock.run_cards
            assert card.detail.text() == "Build blink for Arduino Uno"
            assert "asks to build" in _shown_text(dock)

            card.run_button.click()
            assert card.status == "running"
            # the build fails, and its errors go back to the agent by themselves
            assert _wait(qapp, lambda: len(seen) == 2 and not dock.busy, timeout=30), dock.status.text()
            assert card.status == "failed"
            follow_up = json_text(seen[1])
            assert "it failed" in follow_up and "'BROKEN' was not declared" in follow_up
            assert str(sketch.parent) not in follow_up  # local paths are shortened

            [change] = dock.cards
            second = dock.run_cards[1]
            assert not second.pending.isHidden()  # the fix is not on disk yet
            change.apply_button.click()
            assert second.pending.isHidden()
            second.run_button.click()
            assert _wait(qapp, lambda: second.status == "ok", timeout=30), second.state.text()
            assert _wait(qapp, lambda: not dock.busy)
            assert len(seen) == 2  # a successful build costs no extra request
            assert "Build OK" in dock.status.text()
        finally:
            dock.dispose()
            dock.deleteLater()
            panel.dispose()
            panel.deleteLater()

    def test_skip_and_no_firmware(self, qapp, assistant_ai, fake_router, bus, blinky):
        from ecc.modules.ai.assistant import EditorSnapshot
        from ecc.modules.ai.dock import AssistantDock

        ai, seen = assistant_ai
        server, _ = fake_router
        server.script.append('<run task="upload"/>')
        snap = EditorSnapshot(path=str(blinky / "rtl" / "counter.v"), text=COUNTER, language="verilog")
        dock = AssistantDock(ai, bus, lambda: snap, project_root=lambda: str(blinky))
        dock.show()
        try:
            dock.set_agent_mode(True)
            dock.ask("Flash it")
            assert _wait(qapp, lambda: not dock.busy, timeout=20)
            assert dock.run_cards == []  # not a firmware project: the request is ignored
            system = next(m["content"] for m in seen[0]["messages"] if m["role"] == "system")
            assert "<run" not in system
        finally:
            dock.dispose()
            dock.deleteLater()


def test_firmware_description_uses_the_agents_paths(qapp, embedded, bus, tmp_path):
    """A sketch inside the open repository is described by its path from the repo."""
    from ecc.modules.embedded.firmware_panel import FirmwarePanel

    repo = tmp_path / "repo"
    (repo / "firmware" / "blink").mkdir(parents=True)
    (repo / "firmware" / "blink" / "blink.ino").write_text(BLINK_SKETCH, encoding="utf-8")
    nested = FirmwarePanel(embedded, bus, project_root=lambda: str(repo))
    top = FirmwarePanel(embedded, bus, project_root=lambda: str(repo / "firmware" / "blink"))
    try:
        assert "main file firmware/blink/blink.ino (in firmware/blink/)" in nested.description()
        assert "main file blink.ino (at the top of the project folder)" in top.description()
    finally:
        for panel in (nested, top):
            panel.dispose()
            panel.deleteLater()


def test_the_panel_appears_only_when_something_runs(qapp, embedded, loaded, bus, sketch):
    import importlib

    from ecc.modules.embedded.firmware import FirmwareChoice

    loaded.require("workspace").open_folder(sketch)
    embedded.save_firmware_choice(embedded.firmware_project(sketch), FirmwareChoice(target="uno"))
    widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
    widget.show()
    try:
        runner = widget.firmware_runner()  # what the agent asks for its description
        assert runner is not None and "Arduino Uno" in runner.description()
        assert runner.isHidden()  # asking about the project does not open the panel
        assert runner.start("build") == ""  # e.g. the agent's Run card
        assert not runner.isHidden()
        assert widget.editor_split.sizes()[0] > widget.editor_split.sizes()[1]  # code keeps the room
        assert _wait(qapp, lambda: not runner.busy, timeout=20)
    finally:
        widget.dispose()
        widget.deleteLater()


# ================================================================== journal
@pytest.fixture
def journal_folder(tmp_path):
    root = tmp_path / "robot"
    root.mkdir()
    return root


def _journal_service(bus, root):
    from types import SimpleNamespace

    from ecc.modules.journal.service import JournalService

    class _Container:
        def get(self, name):
            return SimpleNamespace(project_root=root) if name == "workspace" and root else None

    service = JournalService(_Container(), bus)
    service.start()
    return service


class TestJournalPanel:
    def _panel(self, service, bus, root):
        from ecc.modules.journal.panel import JournalPanel

        panel = JournalPanel(service, bus, project_root=lambda: root)
        panel.show()
        return panel

    def test_an_empty_journal_explains_itself_and_takes_a_note(self, qapp, bus, journal_folder):
        service = _journal_service(bus, journal_folder)
        panel = self._panel(service, bus, journal_folder)
        try:
            assert "No entries yet" in panel.view.toPlainText()
            assert "JOURNAL.md in robot" in panel.where.text()
            assert not panel.add_button.isEnabled()
            panel.note.setPlainText("Swapped the motor driver")
            assert panel.add_button.isEnabled()
            panel.add_button.click()
            text = (journal_folder / "JOURNAL.md").read_text(encoding="utf-8")
            assert "· Note\n" in text and "Swapped the motor driver" in text
            assert [e.body for e in panel.entries] == ["Swapped the motor driver"]
            assert panel.note.toPlainText() == "" and "Added at" in panel.status.text()
            assert "Swapped the motor driver" in panel.view.toPlainText()
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()

    def test_without_a_folder_nothing_can_be_written(self, qapp, bus):
        service = _journal_service(bus, None)
        panel = self._panel(service, bus, None)
        try:
            assert "Open a folder" in panel.where.text()
            assert not panel.note.isEnabled() and not panel.open_button.isEnabled()
            assert panel.add_note() is False and panel.open_file() is False
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()

    def test_newest_first_and_filtered_by_kind(self, qapp, bus, journal_folder):
        service = _journal_service(bus, journal_folder)
        service.add_note("first")
        service.record_firmware({"task": "upload", "ok": True, "board": "Uno", "port": "COM6"})
        service.add_note("second")
        panel = self._panel(service, bus, journal_folder)
        try:
            assert [e.kind for e in panel.visible_entries()] == ["note", "upload", "note"]
            panel.set_filter("note")
            assert [e.body for e in panel.visible_entries()] == ["second", "first"]
            assert "Upload OK" not in panel.view.toPlainText()
            panel.set_filter("build")
            assert "Nothing of this kind yet" in panel.view.toPlainText()
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()

    def test_ctrl_enter_adds_the_note(self, qapp, bus, journal_folder):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        service = _journal_service(bus, journal_folder)
        panel = self._panel(service, bus, journal_folder)
        try:
            panel.note.setPlainText("quick one")
            QTest.keyClick(panel.note, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
            assert [e.body for e in service.entries()] == ["quick one"]
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()

    def test_entries_written_on_a_worker_thread_appear(self, qapp, bus, journal_folder):
        import threading

        from ecc.core.events import Topic

        service = _journal_service(bus, journal_folder)
        panel = self._panel(service, bus, journal_folder)
        try:
            thread = threading.Thread(target=lambda: bus.publish(
                Topic.FIRMWARE_FINISHED, task="build", ok=True, board="Uno", project=str(journal_folder),
            ))
            thread.start()
            thread.join()
            assert _wait(qapp, lambda: len(panel.entries) == 1)
            assert "Build OK · Uno" in panel.view.toPlainText()
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()

    def test_open_file_creates_it_with_its_heading(self, qapp, bus, journal_folder):
        from ecc.modules.journal.service import HEADER

        service = _journal_service(bus, journal_folder)
        panel = self._panel(service, bus, journal_folder)
        opened: list = []
        panel.open_requested.connect(opened.append)
        try:
            assert panel.open_file()
            assert opened == [str(journal_folder / "JOURNAL.md")]
            assert (journal_folder / "JOURNAL.md").read_text(encoding="utf-8") == HEADER
        finally:
            panel.dispose()
            panel.deleteLater()
            service.stop()


class TestIDEJournal:
    def test_a_build_lands_in_the_journal_panel(self, qapp, embedded, loaded, bus, sketch):
        import importlib

        loaded.require("workspace").open_folder(sketch)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        try:
            widget.toggle_journal(True)
            panel = widget.journal
            assert panel is not None and panel.isVisible() and widget.journal_toggle.isChecked()
            assert widget.splitter.indexOf(panel) >= 0
            assert widget.show_firmware()
            widget.firmware.board_combo.setCurrentIndex(widget.firmware.board_combo.findData("uno"))
            assert widget.build_firmware() == ""
            assert _wait(qapp, lambda: len(panel.entries) == 1, timeout=20)
            assert panel.entries[0].title == "Build OK · Arduino Uno"
            assert "Build OK · Arduino Uno" in (sketch / "JOURNAL.md").read_text(encoding="utf-8")
            panel.close_button.click()
            assert panel.isHidden() and not widget.journal_toggle.isChecked()
        finally:
            widget.dispose()
            widget.deleteLater()

    def test_add_a_note_and_open_the_file_from_the_ide(self, qapp, loaded, bus, blinky):
        import importlib

        from ecc.core.events import Topic

        loaded.require("workspace").open_folder(blinky)
        widget = importlib.import_module("ecc.modules.ide").create_view(loaded, bus)
        widget.show()
        runs: list = []
        subscription = bus.subscribe(Topic.CODE_RUN_STARTED, runs.append)
        try:
            assert widget.open_journal_file()
            assert widget.journal.isHidden()  # opening the file does not need the panel
            assert widget._active.endswith("JOURNAL.md")
            widget.add_journal_note()
            assert widget.journal.isVisible()
            widget.journal.note.setPlainText("Checked the clock with a scope")
            widget.journal.note.setFocus()
            from PySide6.QtCore import Qt
            from PySide6.QtTest import QTest

            QTest.keyClick(widget.journal.note, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
            assert any("scope" in e.body for e in widget.journal.entries)
            assert runs == []  # Ctrl+Enter in the note box adds the note, never runs the file
        finally:
            subscription.unsubscribe()
            widget.dispose()
            widget.deleteLater()
