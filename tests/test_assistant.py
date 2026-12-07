"""The editor assistant's headless half: quick actions, snapshots and scrubbing.

What matters most here is :func:`scrub`: a file leaves the machine for a
router, so credentials in it must not go with it - and ordinary code must come
through untouched.
"""

from __future__ import annotations

import pytest

from ecc.modules.ai.assistant import (
    EDITOR_SYSTEM_PROMPT,
    HDL_LANGUAGES,
    MARK,
    EditorSnapshot,
    actions_for,
    build_request,
    describe,
    scrub,
)


# ------------------------------------------------------------------ actions
def keys(language: str, *, selection: bool) -> list[str]:
    return [a.key for a in actions_for(language, has_selection=selection)]


def test_hdl_files_get_the_hdl_actions():
    for language in sorted(HDL_LANGUAGES):
        assert {"hdl_review", "testbench"} <= set(keys(language, selection=False))


def test_other_languages_do_not():
    for language in ("python", "cpp", "text", ""):
        assert not {"hdl_review", "testbench"} & set(keys(language, selection=False))


def test_selection_actions_need_a_selection():
    assert "fix" not in keys("python", selection=False)
    assert {"fix", "simplify"} <= set(keys("python", selection=True))


def test_language_match_ignores_case():
    assert "hdl_review" in keys("VHDL", selection=False)


def test_prompt_admits_it_cannot_run_tools():
    assert "cannot run a compiler" in EDITOR_SYSTEM_PROMPT


# ----------------------------------------------------------------- snapshot
def test_empty_snapshot_has_nothing():
    snap = EditorSnapshot()
    assert not snap.has_file
    assert not snap.has_selection
    assert describe(snap, include_file=True, include_selection=True).startswith("No file open")


def test_whitespace_selection_does_not_count():
    assert not EditorSnapshot(path="a.v", text="x", selection_text="  \n ").has_selection


def test_describe_names_file_and_lines():
    snap = EditorSnapshot(
        path="C:\\proj\\rtl\\counter.v", text="x", selection_text="y",
        selection_start=3, selection_end=7,
    )
    line = describe(snap, include_file=True, include_selection=True)
    assert "counter.v" in line
    assert "lines 3-7 selected" in line
    assert "rtl" not in line  # only the file name, not the folder layout


def test_describe_follows_the_switches():
    snap = EditorSnapshot(path="a.v", text="x", selection_text="y", selection_start=1, selection_end=2)
    assert "no file" in describe(snap, include_file=False, include_selection=False)
    assert "selected" not in describe(snap, include_file=True, include_selection=False)


# ------------------------------------------------------------ build_request
def test_request_carries_file_and_selection():
    snap = EditorSnapshot(
        path="a.v", text="module a; endmodule", language="verilog", cursor_line=0,
        selection_text="endmodule", selection_start=1, selection_end=1,
    )
    request = build_request(snap)
    assert request.include_file and request.file_text == "module a; endmodule"
    assert request.file_language == "verilog"
    assert request.cursor_line == 1  # never below the first line
    assert request.include_selection and request.selection_text == "endmodule"


def test_request_omits_what_is_switched_off():
    snap = EditorSnapshot(path="a.v", text="module a; endmodule", selection_text="a")
    request = build_request(snap, include_file=False, include_selection=False)
    assert not request.include_file and request.file_text == ""
    assert not request.include_selection and request.selection_text == ""


def test_request_without_a_file_attaches_nothing():
    request = build_request(EditorSnapshot())
    assert not request.include_file
    assert not request.include_selection


def test_request_scrubs_both_pieces_of_text():
    snap = EditorSnapshot(
        path="a.ino",
        text='WiFi.begin("HomeNet", "hunter2hunter2");',
        selection_text='WiFi.begin("HomeNet", "hunter2hunter2");',
    )
    request = build_request(snap)
    assert "hunter2" not in request.file_text
    assert "hunter2" not in request.selection_text
    assert "HomeNet" in request.file_text  # the network name is not a secret


# -------------------------------------------------------------------- scrub
@pytest.mark.parametrize(
    ("source", "secret"),
    [
        ('WiFi.begin("HomeNet", "hunter2hunter2");', "hunter2hunter2"),
        ('WiFi.softAP("ecc-ap", "supersecret1");', "supersecret1"),
        ('const char *password = "correct horse";', "correct horse"),
        ('String apiKey = "abcd1234efgh";', "abcd1234efgh"),
        ("API_KEY=abcd1234efgh", "abcd1234efgh"),
        ("password: hunter2hunter2", "hunter2hunter2"),
        ("url = https://user:pa55word@host.example/path", "pa55word"),
        ("Authorization: Bearer abcdef0123456789abcdef", "abcdef0123456789abcdef"),
        ("token = ghp_" + "a" * 36, "ghp_" + "a" * 36),
        ("key = sk-" + "b" * 32, "sk-" + "b" * 32),
        ("AKIA" + "C" * 16, "AKIA" + "C" * 16),
        ("g = AIza" + "d" * 35, "AIza" + "d" * 35),
    ],
)
def test_scrub_removes_credentials(source: str, secret: str):
    cleaned = scrub(source)
    assert secret not in cleaned
    assert MARK in cleaned


def test_scrub_removes_a_private_key_block():
    # Assembled at run time so the push check does not take this file for a real key.
    label = "RSA " + "PRIVATE KEY"
    text = f"a\n-----BEGIN {label}-----\nMIIEabc\ndef\n-----END {label}-----\nb"
    cleaned = scrub(text)
    assert "MIIEabc" not in cleaned
    assert cleaned.startswith("a\n") and cleaned.endswith("\nb")


def test_scrub_removes_exact_secrets_anywhere():
    assert "zzTopSecret" not in scrub("# call with zzTopSecret", secrets=["zzTopSecret"])


def test_scrub_ignores_tiny_secrets():
    # A 3-character "secret" would shred ordinary words.
    assert scrub("a cat sat", secrets=["cat"]) == "a cat sat"


@pytest.mark.parametrize(
    "code",
    [
        "char ***p; /***/ int next_token = lex();",
        "token = next_token();",
        "assign data_out = data_in & mask;",
        "always @(posedge clk) begin q <= d; end",
        "password_ok = check(user);",
        'print("password:", "ok")',
        "entity counter is port (clk : in std_logic); end counter;",
        "x = 0  # a perfectly ordinary comment",
    ],
)
def test_scrub_leaves_ordinary_code_alone(code: str):
    assert scrub(code) == code


def test_scrub_handles_empty_input():
    assert scrub("") == ""
    assert scrub(None) == ""  # type: ignore[arg-type]
