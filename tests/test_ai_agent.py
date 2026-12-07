"""The folder agent's headless core: safe reads, the edit protocol, apply/undo.

The model is replaced by a scripted ``send`` so each round is predictable.
The rule checked throughout: nothing touches the disk until a change is
explicitly applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from ecc.modules.ai.agent import (
    MAX_READS_PER_ROUND,
    AgentError,
    ProjectFolder,
    apply_change,
    files_message,
    parse_reply,
    prepare_changes,
    run_agent,
    undo_change,
    visible_text,
)
from ecc.modules.ai.assistant import MARK, EditorSnapshot

COUNTER = """\
module counter(input clk, input rst, output reg [3:0] q);
  always @(posedge clk) begin
    if (rst) q = 0;
    else q = q + 1;
  end
endmodule
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "blinky"
    (root / "rtl").mkdir(parents=True)
    (root / "rtl" / "counter.v").write_text(COUNTER, encoding="utf-8")
    (root / "firmware").mkdir()
    (root / "firmware" / "main.ino").write_text(
        'void setup() { WiFi.begin("Lab", "hunter2hunter2"); }\n', encoding="utf-8"
    )
    (root / ".env").write_text("API_KEY=abcdef123456\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "node_modules" / "x").mkdir(parents=True)
    (root / "node_modules" / "x" / "index.js").write_text("x", encoding="utf-8")
    return root


@pytest.fixture
def folder(project: Path) -> ProjectFolder:
    return ProjectFolder(project)


def edit(path: str, search: str, replace: str) -> str:
    return f'<edit path="{path}">\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n</edit>'


# ---------------------------------------------------------------- the folder
@pytest.mark.parametrize(
    "path",
    ["", "C:/Windows/win.ini", "/etc/passwd", "../outside.txt", "rtl/../../outside.txt",
     ".git/config", ".env", "node_modules/x/index.js", "keys/server.pem", "id_rsa"],
)
def test_off_limits_paths_are_refused(folder: ProjectFolder, path: str):
    with pytest.raises(AgentError):
        folder.resolve(path)


def test_normal_paths_resolve(folder: ProjectFolder, project: Path):
    assert folder.resolve("rtl/counter.v") == project / "rtl" / "counter.v"
    assert folder.resolve("rtl\\counter.v") == project / "rtl" / "counter.v"
    assert folder.resolve(".env.example").name == ".env.example"  # a template is fine


def test_tree_lists_project_files_only(folder: ProjectFolder):
    tree = folder.tree()
    assert "rtl/counter.v" in tree
    assert "firmware/main.ino" in tree
    for hidden in (".env", ".git", "node_modules"):
        assert hidden not in tree


def test_tree_is_capped(folder: ProjectFolder):
    assert "more files" in folder.tree(limit=1)


def test_read_scrubs_credentials(folder: ProjectFolder):
    text = folder.read("firmware/main.ino")
    assert "hunter2hunter2" not in text
    assert MARK in text


def test_read_scrubs_exact_secret_values(project: Path):
    (project / "notes.txt").write_text("router key: zzSecretValue99\n", encoding="utf-8")
    folder = ProjectFolder(project, secrets=["zzSecretValue99"])
    assert "zzSecretValue99" not in folder.read("notes.txt")


def test_read_cuts_long_files(project: Path, folder: ProjectFolder):
    (project / "big.txt").write_text("x" * 500, encoding="utf-8")
    text = folder.read("big.txt", limit=100)
    assert text.startswith("x" * 100)
    assert "cut" in text


def test_binary_and_missing_files_are_refused(project: Path, folder: ProjectFolder):
    (project / "image.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(AgentError, match="binary"):
        folder.read("image.bin")
    with pytest.raises(AgentError, match="no such file"):
        folder.read("rtl/missing.v")


def test_files_message_reports_what_it_could_not_read(folder: ProjectFolder):
    message, done = files_message(folder, ["rtl/counter.v", ".env", "nope.v"])
    assert done == ["rtl/counter.v"]
    assert "module counter" in message
    assert "abcdef123456" not in message
    assert message.count("not available") == 2


def test_files_message_limits_reads_per_round(project: Path, folder: ProjectFolder):
    names = []
    for i in range(MAX_READS_PER_ROUND + 2):
        (project / f"f{i}.txt").write_text("x", encoding="utf-8")
        names.append(f"f{i}.txt")
    _message, done = files_message(folder, names)
    assert len(done) == MAX_READS_PER_ROUND


# -------------------------------------------------------------- the protocol
def test_parse_reads_edits_and_creates():
    text = (
        'Let me look.\n<read path="rtl/counter.v"/>\n<read path=\'rtl/counter.v\'></read>\n'
        + edit("rtl/counter.v", "a", "b")
        + '\n<create path="sim/tb.v">\n```verilog\nmodule tb; endmodule\n```\n</create>'
    )
    reply = parse_reply(text)
    assert reply.reads == ("rtl/counter.v",)
    assert [e.kind for e in reply.edits] == ["edit", "create"]
    assert reply.edits[0].blocks[0].search == "a"
    assert reply.edits[1].content == "module tb; endmodule\n"  # fence removed


def test_edit_block_with_several_pairs():
    body = (
        '<edit path="a.v">\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\n'
        "<<<<<<< SEARCH\ntwo\n=======\n2\n>>>>>>> REPLACE\n</edit>"
    )
    blocks = parse_reply(body).edits[0].blocks
    assert [(b.search, b.replace) for b in blocks] == [("one", "1"), ("two", "2")]


def test_malformed_edit_is_reported():
    reply = parse_reply('<edit path="a.v">just text</edit>')
    assert not reply.edits
    assert "no SEARCH/REPLACE" in reply.problems[0]


def test_visible_text_hides_the_tags():
    shown = visible_text('Reading.\n<read path="a.v"/>\n' + edit("a.v", "x", "y"))
    assert "<read" not in shown and "SEARCH" not in shown
    assert "`a.v`" in shown


# ------------------------------------------------------------ the changes
def test_exact_edit_becomes_a_diff(folder: ProjectFolder, project: Path):
    reply = parse_reply(edit("rtl/counter.v", "    if (rst) q = 0;\n    else q = q + 1;",
                             "    if (rst) q <= 0;\n    else q <= q + 1;"))
    changes, problems = prepare_changes(folder, reply.edits)
    assert problems == []
    [change] = changes
    assert change.counts == (2, 2)
    assert "+    if (rst) q <= 0;" in change.diff
    assert (project / "rtl" / "counter.v").read_text(encoding="utf-8") == COUNTER  # not written


def test_trailing_spaces_do_not_stop_a_match(folder: ProjectFolder):
    reply = parse_reply(edit("rtl/counter.v", "    if (rst) q = 0;   ", "    if (rst) q <= 0;"))
    changes, problems = prepare_changes(folder, reply.edits)
    assert problems == [] and len(changes) == 1


@pytest.mark.parametrize(
    ("search", "replace", "message"),
    [
        ("this line is not there", "x", "not found"),
        ("q", "x", "appears"),
        ("", "x", "empty"),
        (MARK, "x", "credentials"),
        ("    if (rst) q = 0;", f'password = "{MARK}"', "credentials"),
    ],
)
def test_bad_edits_are_explained(folder: ProjectFolder, search: str, replace: str, message: str):
    changes, problems = prepare_changes(folder, parse_reply(edit("rtl/counter.v", search, replace)).edits)
    assert changes == []
    assert message in problems[0]


def test_edits_to_one_file_are_combined(folder: ProjectFolder):
    text = edit("rtl/counter.v", "if (rst) q = 0;", "if (rst) q <= 0;") + edit(
        "rtl/counter.v", "else q = q + 1;", "else q <= q + 1;"
    )
    changes, _ = prepare_changes(folder, parse_reply(text).edits)
    assert len(changes) == 1
    assert changes[0].counts == (2, 2)


def test_creating_an_existing_file_is_refused(folder: ProjectFolder):
    reply = parse_reply('<create path="rtl/counter.v">x</create>')
    changes, problems = prepare_changes(folder, reply.edits)
    assert changes == [] and "already exists" in problems[0]


def test_deleting_lines_removes_them(folder: ProjectFolder):
    reply = parse_reply(edit("rtl/counter.v", "    else q = q + 1;", ""))
    [change] = prepare_changes(folder, reply.edits)[0]
    assert "else" not in change.after
    assert "q = 0;\n  end" in change.after


# ------------------------------------------------------------- apply / undo
def test_apply_and_undo(folder: ProjectFolder, project: Path):
    target = project / "rtl" / "counter.v"
    [change] = prepare_changes(folder, parse_reply(edit("rtl/counter.v", "q = 0;", "q <= 0;")).edits)[0]
    apply_change(folder, change)
    assert "q <= 0;" in target.read_text(encoding="utf-8")
    assert change.status == "applied"
    undo_change(folder, change)
    assert target.read_text(encoding="utf-8") == COUNTER
    assert change.status == "undone"


def test_apply_refuses_a_file_that_changed_meanwhile(folder: ProjectFolder, project: Path):
    target = project / "rtl" / "counter.v"
    [change] = prepare_changes(folder, parse_reply(edit("rtl/counter.v", "q = 0;", "q <= 0;")).edits)[0]
    target.write_text(COUNTER + "// edited by hand\n", encoding="utf-8")
    with pytest.raises(AgentError, match="changed since"):
        apply_change(folder, change)
    assert target.read_text(encoding="utf-8").endswith("// edited by hand\n")


def test_undo_refuses_after_further_edits(folder: ProjectFolder, project: Path):
    target = project / "rtl" / "counter.v"
    [change] = prepare_changes(folder, parse_reply(edit("rtl/counter.v", "q = 0;", "q <= 0;")).edits)[0]
    apply_change(folder, change)
    target.write_text("something else\n", encoding="utf-8")
    with pytest.raises(AgentError, match="changed after"):
        undo_change(folder, change)


def test_crlf_files_keep_their_line_endings(folder: ProjectFolder, project: Path):
    target = project / "rtl" / "counter.v"
    target.write_bytes(COUNTER.replace("\n", "\r\n").encode())
    [change] = prepare_changes(folder, parse_reply(edit("rtl/counter.v", "q = 0;", "q <= 0;")).edits)[0]
    apply_change(folder, change)
    data = target.read_bytes()
    assert b"q <= 0;" in data
    assert data.count(b"\r\n") == COUNTER.count("\n")


def test_create_and_undo_a_new_file(folder: ProjectFolder, project: Path):
    [change] = prepare_changes(
        folder, parse_reply('<create path="sim/tb.v">\nmodule tb; endmodule\n</create>').edits
    )[0]
    assert change.kind == "create" and change.before == ""
    apply_change(folder, change)
    assert (project / "sim" / "tb.v").read_text(encoding="utf-8") == "module tb; endmodule\n"
    undo_change(folder, change)
    assert not (project / "sim" / "tb.v").exists()


# ------------------------------------------------------------------ the loop
@dataclass
class Reply:
    text: str
    tokens_in: int = 100
    tokens_out: int = 20
    finish_reason: str = "stop"
    error: str = ""


class ScriptedModel:
    """Answers each round with the next scripted reply and records what it was sent."""

    def __init__(self, *replies: str | Reply) -> None:
        self.replies = [r if isinstance(r, Reply) else Reply(r) for r in replies]
        self.sent: list[dict] = []

    def __call__(self, text: str, *, context=None, system: str = ""):
        self.sent.append({"text": text, "context": context, "system": system})
        return self.replies.pop(0) if self.replies else Reply("Done.")


def test_reads_then_proposes_without_writing(folder: ProjectFolder, project: Path):
    model = ScriptedModel(
        'I need the counter.\n<read path="rtl/counter.v"/>',
        "Use non-blocking assignments in clocked logic.\n"
        + edit("rtl/counter.v", "if (rst) q = 0;\n    else q = q + 1;",
               "if (rst) q <= 0;\n    else q <= q + 1;"),
    )
    steps: list[tuple[str, str]] = []
    result = run_agent(model, folder, "Fix the counter", on_step=lambda k, d: steps.append((k, d)))
    assert result.ok and result.rounds == 2
    assert result.reads == ["rtl/counter.v"]
    assert [c.path for c in result.changes] == ["rtl/counter.v"]
    assert "non-blocking" in result.text and "SEARCH" not in result.text
    assert result.tokens_in == 200
    # first round: question + project map; second: the file's contents
    assert "Fix the counter" in model.sent[0]["text"] and "rtl/counter.v" in model.sent[0]["text"]
    assert "module counter" in model.sent[1]["text"]
    assert "SEARCH" in model.sent[0]["system"]
    assert ("read", "rtl/counter.v") in steps
    assert (project / "rtl" / "counter.v").read_text(encoding="utf-8") == COUNTER


def test_open_file_goes_with_the_first_round_only(folder: ProjectFolder):
    model = ScriptedModel('<read path="rtl/counter.v"/>', "Looks fine.")
    snap = EditorSnapshot(path="rtl/counter.v", text=COUNTER, language="verilog")
    run_agent(model, folder, "Review", snapshot=snap)
    assert model.sent[0]["context"].include_file
    assert model.sent[1]["context"] is None


def test_a_change_that_does_not_match_is_retried_once(folder: ProjectFolder):
    model = ScriptedModel(
        edit("rtl/counter.v", "q = 7;", "q <= 7;"),
        edit("rtl/counter.v", "q = 0;", "q <= 0;"),
    )
    result = run_agent(model, folder, "Fix it")
    assert result.rounds == 2
    assert "not found" in model.sent[1]["text"]
    assert len(result.changes) == 1 and result.problems == []


def test_problems_left_after_the_retry_are_reported(folder: ProjectFolder):
    model = ScriptedModel(edit("rtl/counter.v", "nope", "x"), edit("rtl/counter.v", "still nope", "x"))
    result = run_agent(model, folder, "Fix it")
    assert result.rounds == 2
    assert result.changes == [] and "not found" in result.problems[0]


def test_a_failed_request_stops_the_loop(folder: ProjectFolder):
    model = ScriptedModel(Reply("", finish_reason="error", error="Request timed out"))
    result = run_agent(model, folder, "Fix it")
    assert not result.ok and result.error == "Request timed out" and result.rounds == 1


def test_rounds_are_capped(folder: ProjectFolder):
    model = ScriptedModel(*['<read path="rtl/counter.v"/>'] * 10)
    result = run_agent(model, folder, "Loop forever", max_rounds=3)
    assert result.rounds == 3


def test_stop_ends_the_loop(folder: ProjectFolder):
    model = ScriptedModel('<read path="rtl/counter.v"/>', "never sent")
    result = run_agent(model, folder, "Fix it", should_stop=lambda: True)
    assert result.finish_reason == "cancelled" and result.rounds == 1


# ------------------------------------------------------------ build / upload
FIRMWARE = "Arduino sketch main.ino in firmware/, built with arduino-cli for Arduino Uno, port COM6."


def test_parse_run_requests():
    reply = parse_reply('Fixed it.\n<run task="build"/>\n<RUN task=\'upload\'></RUN>')
    assert reply.runs == ("build", "upload")
    assert reply.run == "upload"  # an upload includes the build
    assert parse_reply("<run task='build' />").run == "build"
    assert parse_reply('<run task="erase"/>').run == ""
    shown = visible_text(reply.text)
    assert "<run" not in shown.lower() and "asks to build and upload" in shown


def test_firmware_projects_get_the_run_instructions(folder: ProjectFolder):
    from ecc.modules.ai.agent import system_prompt

    assert "<run" not in system_prompt("")
    prompt = system_prompt(FIRMWARE)
    assert FIRMWARE in prompt and '<run task="upload"/>' in prompt
    model = ScriptedModel("Done.")
    run_agent(model, folder, "Build it", firmware=FIRMWARE)
    assert FIRMWARE in model.sent[0]["system"]


def test_a_run_request_is_returned_for_approval(folder: ProjectFolder, project: Path):
    model = ScriptedModel(
        '<read path="firmware/main.ino"/>',
        edit("firmware/main.ino", "void setup() {", "void setup() {\n  Serial.begin(9600);")
        + '\n<run task="build"/>',
    )
    result = run_agent(model, folder, "Add serial output and check it builds", firmware=FIRMWARE)
    assert result.run == "build" and len(result.changes) == 1
    assert "Serial.begin" not in (project / "firmware" / "main.ino").read_text(encoding="utf-8")


def test_run_requests_are_ignored_without_a_firmware_project(folder: ProjectFolder):
    result = run_agent(ScriptedModel('<run task="upload"/>'), folder, "Flash it")
    assert result.run == ""


def test_follow_up_sends_the_message_as_it_is(folder: ProjectFolder):
    from ecc.modules.ai.agent import run_result_message

    message = run_result_message("build", "Build failed (1 error)\n- main.ino:3:5: error: x", ok=False)
    assert "failed" in message and "main.ino:3:5" in message and "another build" in message
    model = ScriptedModel("Fixed.")
    run_agent(model, folder, message, follow_up=True, firmware=FIRMWARE)
    assert model.sent[0]["text"] == message.strip()  # no project map the second time
    assert "Its files" not in model.sent[0]["text"]
    assert "succeeded" in run_result_message("upload", "Upload OK", ok=True)


def test_a_missed_read_suggests_files_with_that_name(project: Path, folder: ProjectFolder):
    message, done = files_message(folder, ["firmware/firmware/main.ino", "counter.v"])
    assert done == []
    assert "did you mean `firmware/main.ino`?" in message
    assert "did you mean `rtl/counter.v`?" in message
    assert folder.similar(".env") == []  # secret files are never suggested


def test_the_file_list_says_paths_are_relative(folder: ProjectFolder):
    from ecc.modules.ai.agent import first_message

    text = first_message("Fix it", folder)
    assert "without blinky/ in front" in text and "rtl/counter.v" in text


def test_imagined_answers_after_a_read_are_dropped():
    from ecc.modules.ai.agent import trim_after_reads

    reply = (
        'Let me look.\n<read path="blink.ino"/>\n  <read path="lib/x.h"/>\n'
        "ECC replies with its contents. Let's assume it is:\n```\nvoid setup(){}\n```\n"
        '<run task="build"/>\n[[A0]] la la la'
    )
    trimmed = trim_after_reads(reply)
    assert trimmed.endswith('<read path="lib/x.h"/>')
    assert parse_reply(trimmed).reads == ("blink.ino", "lib/x.h")
    assert "assume" not in visible_text(reply) and "la la" not in visible_text(reply)
    assert trim_after_reads("No reads here.") == "No reads here."


def test_the_model_only_acts_on_real_file_contents(folder: ProjectFolder, project: Path):
    model = ScriptedModel(
        '<read path="firmware/main.ino"/>\nECC replies: (imagined)\n'
        + edit("firmware/main.ino", "imagined line", "x") + '\n<run task="build"/>',
        "Looks fine as it is.",
    )
    result = run_agent(model, folder, "Build it", firmware=FIRMWARE)
    assert result.run == "" and result.changes == [] and result.problems == []
    assert "WiFi.begin" in model.sent[1]["text"]  # the real file went back
