"""The project journal: JOURNAL.md format, folding and automatic entries."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ecc.core.events import EventBus, Topic  # noqa: E402
from ecc.modules.journal.service import (  # noqa: E402
    HEADER,
    MAX_ERRORS,
    Journal,
    JournalError,
    JournalService,
    ai_edit_entry,
    checksum,
    firmware_entry,
    parse_journal,
    render_entry,
    shorten_path,
    shorten_text,
)


class Clock:
    """A settable clock: tests decide what "now" is."""

    def __init__(self, when: str = "2026-12-07 14:20") -> None:
        self.now = datetime.fromisoformat(when)

    def set(self, when: str) -> None:
        self.now = datetime.fromisoformat(when)

    def __call__(self) -> datetime:
        return self.now


class Container:
    def __init__(self, **services) -> None:
        self.services = services

    def get(self, name: str):
        return self.services.get(name)


def _config(**journal) -> SimpleNamespace:
    values = {"file_name": "JOURNAL.md", "record_builds": True, "record_uploads": True,
              "record_ai_edits": True, **journal}
    return SimpleNamespace(journal=SimpleNamespace(**values))


@pytest.fixture
def folder(tmp_path) -> Path:
    root = tmp_path / "robot"
    root.mkdir()
    return root


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def journal_service(folder, clock):
    events = EventBus()
    container = Container(workspace=SimpleNamespace(project_root=folder))
    service = JournalService(container, events, config=_config(), clock=clock)
    service.start()
    yield service
    service.stop()


def _build(ok: bool = True, **extra) -> dict:
    payload = {"task": "build", "ok": ok, "board": "Arduino Uno", "port": "", "tool": "arduino-cli",
               "memory": "Flash 924 of 32,256 bytes (2.9%)" if ok else "", "duration": 2.5}
    payload.update(extra)
    return payload


# ================================================================= format
class TestFormat:
    def test_entries_are_read_with_their_day_kind_and_meta(self):
        text = HEADER + (
            "\n## 2026-12-07\n\n"
            + render_entry("14:20", "Build OK · Uno", "- Flash 1 of 2", {"kind": "build", "runs": 1})
            + "\n### 15:00 · My own heading\nwritten by hand\n"
        )
        first, second = parse_journal(text)
        assert (first.day, first.time, first.title, first.kind) == ("2026-12-07", "14:20", "Build OK · Uno", "build")
        assert first.meta["runs"] == 1 and first.body == "- Flash 1 of 2"
        assert not first.modified
        assert (second.kind, second.title, second.body) == ("", "My own heading", "written by hand")
        assert second.modified  # not ECC's, so never folded

    def test_a_heading_of_the_users_ends_the_day(self):
        text = "## 2026-12-07\n### 10:00 · a\n## Ideas\n### b\ntext\n"
        a, b = parse_journal(text)
        assert a.day == "2026-12-07" and b.day == "" and b.time == ""

    def test_marker_survives_double_dashes_and_reads_back(self):
        block = render_entry("09:00", "Note", "x", {"kind": "note", "branch": "feat--x"})
        marker = block.splitlines()[1]
        assert "--" not in marker[4:-3]  # nothing that would close the HTML comment
        (entry,) = parse_journal("## 2026-12-07\n" + block)
        assert entry.meta["branch"] == "feat--x" and not entry.modified

    def test_crlf_and_bom_are_read(self):
        text = "﻿## 2026-12-07\r\n" + render_entry("09:00", "Note", "hi", {"kind": "note"}).replace("\n", "\r\n")
        (entry,) = parse_journal(text)
        assert entry.body == "hi" and not entry.modified

    def test_editing_an_entry_changes_its_checksum(self):
        assert checksum("A", "b") != checksum("A", "b plus")
        assert checksum("A", "b\n") == checksum("A", "b")


# ================================================================= the file
class TestJournalFile:
    def test_first_entry_writes_the_header_and_the_day(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("note", "Note", "first")
        text = journal.path.read_text(encoding="utf-8")
        assert text.startswith(HEADER)
        assert "\n## 2026-12-07\n\n### 14:20 · Note\n" in text
        assert [e.body for e in journal.entries()] == ["first"]

    def test_a_new_day_gets_its_own_heading(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("note", "Note", "one")
        clock.set("2026-12-07 18:00")
        journal.add("note", "Note", "two")
        clock.set("2026-12-08 09:00")
        journal.add("note", "Note", "three")
        text = journal.read()
        assert text.count("## 2026-12-07") == 1 and text.count("## 2026-12-08") == 1
        assert [(e.day, e.body) for e in journal.entries()] == [
            ("2026-12-07", "one"), ("2026-12-07", "two"), ("2026-12-08", "three")]

    def test_writing_after_the_users_own_section_starts_the_day_again(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("note", "Note", "one")
        journal.path.write_text(journal.read() + "\n## Ideas\n\nsomething\n", encoding="utf-8")
        journal.add("note", "Note", "two")
        assert journal.entries()[-1].day == "2026-12-07"
        assert "something" in journal.read()

    def test_text_the_user_wrote_is_kept(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.path.write_text("# My robot\n\nWiring notes here.\n", encoding="utf-8")
        journal.add("note", "Note", "added")
        text = journal.read()
        assert text.startswith("# My robot\n\nWiring notes here.\n")
        assert text.endswith("### 14:20 · Note\n" + text.split("### 14:20 · Note\n")[1])

    def test_line_endings_and_bom_are_kept(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.path.write_bytes(b"\xef\xbb\xbf# Log\r\n\r\nold\r\n")
        journal.add("note", "Note", "new")
        raw = journal.path.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf# Log\r\n")
        assert b"\n" not in raw.replace(b"\r\n", b"")

    def test_create_writes_only_the_header_once(self, folder, clock):
        journal = Journal(folder, clock=clock)
        assert journal.create() is True
        assert journal.read() == HEADER
        assert journal.create() is False

    def test_unknown_kinds_are_refused(self, folder, clock):
        with pytest.raises(JournalError):
            Journal(folder, clock=clock).add("commit", "x", "y")

    def test_a_folder_that_cannot_be_written_is_a_journal_error(self, tmp_path, clock):
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        with pytest.raises(JournalError):
            Journal(blocker / "sub", clock=clock).add("note", "Note", "x")


class TestFolding:
    @staticmethod
    def _merge(last):
        return "merged", f"{last.body} +1", {"n": last.meta.get("n", 1) + 1}

    def test_the_last_entry_is_replaced(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("build", "first", "b", {"n": 1})
        clock.set("2026-12-07 14:30")
        journal.add("build", "second", "unused", merge=self._merge)
        (entry,) = journal.entries()
        assert (entry.title, entry.body, entry.meta["n"], entry.time) == ("merged", "b +1", 2, "14:30")

    def test_a_hand_edited_entry_is_never_rewritten(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("build", "first", "b")
        journal.path.write_text(journal.read().replace("\nb\n", "\nb\nmy remark\n"), encoding="utf-8")
        journal.add("build", "second", "c", merge=self._merge)
        assert [e.title for e in journal.entries()] == ["first", "second"]
        assert "my remark" in journal.read()

    def test_text_below_the_entry_stops_the_fold(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("build", "first", "b")
        journal.path.write_text(journal.read() + "\nloose text\n", encoding="utf-8")
        journal.add("build", "second", "c", merge=self._merge)
        assert [e.title for e in journal.entries()] == ["first", "second"]

    def test_other_kinds_and_other_days_are_not_folded(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("build", "b1", "x")
        journal.add("note", "n", "y", merge=self._merge)
        journal.add("build", "b2", "x", merge=self._merge)
        clock.set("2026-12-08 08:00")
        journal.add("build", "b3", "x", merge=self._merge)
        assert [e.title for e in journal.entries()] == ["b1", "n", "b2", "b3"]

    def test_merge_can_decline(self, folder, clock):
        journal = Journal(folder, clock=clock)
        journal.add("build", "b1", "x")
        journal.add("build", "b2", "x", merge=lambda _last: None)
        assert len(journal.entries()) == 2


# ================================================================= entry text
class TestEntryText:
    def test_successful_build(self):
        title, body = firmware_entry(task="build", ok=True, board="Arduino Uno", memory="Flash 1 of 2",
                                     duration=2.0, tool="arduino-cli")
        assert title == "Build OK · Arduino Uno"
        assert body.splitlines() == ["- Flash 1 of 2", "- Took 2.0 s, with arduino-cli"]

    def test_failed_build_lists_errors_and_the_hint(self):
        errors = [f"`a.ino:{n}` bad" for n in range(MAX_ERRORS + 3)]
        title, body = firmware_entry(task="build", ok=False, board="Uno", errors=errors,
                                     error_count=len(errors), hint="Check the spelling")
        assert title == "Build failed · Uno"
        assert f"- {len(errors)} errors:" in body
        assert body.count("  - `a.ino") == MAX_ERRORS and "…and 3 more" in body
        assert "- Hint: Check the spelling" in body

    def test_folded_builds_say_how_many(self):
        _, body = firmware_entry(task="build", ok=True, board="Uno", runs=3, failed=2, since="14:20")
        assert "- 3 builds since 14:20: 2 failed, 1 OK" in body

    def test_upload_names_the_port_and_timeouts_say_so(self):
        title, _ = firmware_entry(task="upload", ok=True, board="Uno", port="COM6")
        assert title == "Upload OK · Uno on COM6"
        title, body = firmware_entry(task="upload", ok=False, board="Uno", port="COM6", timed_out=True)
        assert title == "Upload timed out · Uno on COM6" and "time limit" in body

    def test_ai_edit_lists_files_request_and_explanation(self):
        title, body = ai_edit_entry(
            [["src/main.cpp", "edited", 2, 1], ["README.md", "created", 5, 0]],
            request="make the   LED\nblink faster", explanation="## Plan\nHalve the delay.",
        )
        assert title == "AI edit · 2 files"
        lines = body.splitlines()
        assert lines[0] == "Asked: make the LED blink faster"
        assert "- `src/main.cpp` edited (+2 −1)" in lines and "- `README.md` created (+5)" in lines
        assert "> **Plan**" in lines and "> Halve the delay." in lines  # headings cannot split the file

    def test_undone_edits(self):
        title, body = ai_edit_entry([["a.c", "undone", 3, 1]])
        assert title == "AI edit undone · a.c" and "- `a.c` change undone" in body

    def test_paths_never_carry_this_pc(self, tmp_path):
        root = tmp_path / "robot"
        home = tmp_path
        assert shorten_path(str(root / "src" / "a.c"), root, home) == "src/a.c"
        assert shorten_path(str(tmp_path / "lib" / "b.h"), root, home) == "~/lib/b.h"
        text = f"see {root / 'src' / 'a.c'} and {tmp_path / 'x.h'}"
        assert shorten_text(text, root, home) == f"see {Path('src') / 'a.c'} and ~/x.h"


# ================================================================= service
class TestService:
    def test_builds_in_a_row_become_one_entry(self, journal_service, clock):
        journal_service.record_firmware(_build(ok=False, errors=[], error_count=0))
        clock.set("2026-12-07 14:31")
        entry = journal_service.record_firmware(_build(ok=True))
        assert entry is not None and entry.title == "Build OK · Arduino Uno"
        (only,) = journal_service.entries()
        assert only.meta["runs"] == 2 and only.meta["failed"] == 1 and only.meta["since"] == "14:20"
        assert "- 2 builds since 14:20: 1 failed, 1 OK" in only.body

    def test_another_board_or_an_upload_starts_a_new_entry(self, journal_service):
        journal_service.record_firmware(_build())
        journal_service.record_firmware(_build(board="ESP32 Dev Module"))
        journal_service.record_firmware({**_build(), "task": "upload", "port": "COM6"})
        journal_service.record_firmware(_build())
        assert [e.kind for e in journal_service.entries()] == ["build", "build", "upload", "build"]

    def test_errors_are_written_relative_to_the_folder(self, journal_service, folder):
        source = folder / "blink" / "blink.ino"
        journal_service.record_firmware(_build(
            ok=False, error_count=1, hint="Declare it first",
            errors=[{"path": str(source), "line": 3, "column": 5, "message": "'x' was not declared"}],
        ))
        (entry,) = journal_service.entries()
        assert "`blink/blink.ino:3:5` 'x' was not declared" in entry.body
        assert str(folder) not in journal_service.journal().read()

    def test_stopped_jobs_other_folders_and_switched_off_kinds_are_skipped(self, folder, tmp_path, clock):
        events = EventBus()
        container = Container(workspace=SimpleNamespace(project_root=folder))
        service = JournalService(container, events, config=_config(record_uploads=False), clock=clock)
        assert service.record_firmware(_build(cancelled=True)) is None
        assert service.record_firmware(_build(project=str(tmp_path / "elsewhere"))) is None
        assert service.record_firmware({**_build(), "task": "upload"}) is None
        assert service.record_firmware(_build(project=str(folder / "blink"))) is not None
        assert len(service.entries()) == 1

    def test_without_an_open_folder_nothing_is_written(self, tmp_path, clock):
        service = JournalService(Container(), EventBus(), config=_config(), clock=clock)
        assert service.record_firmware(_build()) is None
        with pytest.raises(JournalError, match="Open a folder"):
            service.add_note("hello")

    def test_ai_edits_of_one_reply_share_an_entry(self, journal_service, folder):
        base = {"root": str(folder), "reply": "r1", "request": "blink faster",
                "explanation": "Halved the delay.", "kind": "edit", "action": "applied"}
        journal_service.record_ai_edit({**base, "path": "blink/blink.ino", "added": 1, "removed": 1})
        journal_service.record_ai_edit({**base, "path": "README.md", "kind": "create", "added": 4})
        journal_service.record_ai_edit({**base, "path": "blink/blink.ino", "action": "undone"})
        (entry,) = journal_service.entries()
        assert entry.title == "AI edit · README.md"
        assert "- `blink/blink.ino` change undone" in entry.body
        assert "- `README.md` created (+4)" in entry.body
        journal_service.record_ai_edit({**base, "reply": "r2", "path": "x.c", "added": 1})
        assert len(journal_service.entries()) == 2

    def test_notes_are_stamped_with_the_branch_and_commit(self, folder, clock):
        active = SimpleNamespace(path=folder, client=SimpleNamespace(head_sha=lambda: "15e44b1abcdef"))
        git = SimpleNamespace(active=active, current_branch=lambda: "main")
        container = Container(workspace=SimpleNamespace(project_root=folder), git=git)
        service = JournalService(container, EventBus(), config=_config(), clock=clock)
        entry = service.add_note("Swapped the 220R for 330R\n# Result\nDimmer")
        assert entry.title == "Note (main @ 15e44b1)"
        assert entry.meta["commit"] == "15e44b1"
        assert entry.body == "Swapped the 220R for 330R\n**Result**\nDimmer"
        with pytest.raises(JournalError):
            service.add_note("   ")

    def test_a_note_without_git_is_just_a_note(self, journal_service):
        assert journal_service.add_note("hello").title == "Note"

    def test_events_on_the_bus_are_recorded_and_announced(self, journal_service, folder):
        changed: list = []
        journal_service.events.subscribe(Topic.JOURNAL_CHANGED, changed.append)
        journal_service.events.publish(Topic.FIRMWARE_FINISHED, **_build(project=str(folder)))
        journal_service.events.publish(
            Topic.AI_EDIT_APPLIED, root=str(folder), path="a.c", kind="edit", action="applied",
            added=1, removed=0, reply="r", request="", explanation="",
        )
        assert [e.kind for e in journal_service.entries()] == ["build", "ai-edit"]
        assert [e.get("kind") for e in changed] == ["build", "ai-edit"]
        assert changed[0].get("path") == str(folder / "JOURNAL.md")
        journal_service.stop()
        journal_service.events.publish(Topic.FIRMWARE_FINISHED, **_build(board="Mega"))
        assert len(journal_service.entries()) == 2

    def test_a_real_build_through_the_embedded_service(self, folder, clock, fake_arduino_cli, monkeypatch):
        from ecc.modules.embedded.firmware import FirmwareChoice, detect_project
        from ecc.modules.embedded.service import EmbeddedService

        events = EventBus()
        container = Container(workspace=SimpleNamespace(project_root=folder))
        journal = JournalService(container, events, config=_config(), clock=clock)
        journal.start()
        embedded = EmbeddedService(None, events)
        monkeypatch.setattr(embedded, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
        sketch = folder / "blink"
        sketch.mkdir()
        (sketch / "blink.ino").write_text("void setup() {\n}\n  BROKEN;\nvoid loop() {}\n", encoding="utf-8")
        result = embedded.run_firmware(detect_project(sketch), "build", FirmwareChoice(target="uno"))
        assert not result.ok
        (entry,) = journal.entries()
        assert entry.title == "Build failed · Arduino Uno"
        assert "`blink/blink.ino:3:5` 'BROKEN' was not declared in this scope" in entry.body
        (sketch / "blink.ino").write_text("void setup() {}\nvoid loop() {}\n", encoding="utf-8")
        assert embedded.run_firmware(detect_project(sketch), "build", FirmwareChoice(target="uno")).ok
        (entry,) = journal.entries()
        assert entry.title == "Build OK · Arduino Uno"
        assert "Flash 924 of 32,256 bytes" in entry.body and "1 failed, 1 OK" in entry.body
        journal.stop()
