"""Firmware build and upload: tools, projects, commands, output parsing, runs.

No board and no real toolchain are needed: a small Python script stands in
for arduino-cli (it prints what the real tool prints and exits the same way),
so the planning, the subprocess handling and the parsing are all exercised
for real.
"""

from __future__ import annotations

import os
import textwrap
import time
from pathlib import Path

import pytest

from ecc.core.events import EventBus, Topic
from ecc.modules.embedded.firmware import (
    MASS_STORAGE,
    SERIAL,
    STLINK,
    TARGETS,
    ChoiceStore,
    FirmwareChoice,
    FirmwareError,
    FirmwareJob,
    FirmwareProject,
    FirmwareResult,
    PioEnv,
    Tool,
    detect_project,
    find_tools,
    get_target,
    hints_for,
    parse_diagnostics,
    parse_memory,
    parse_platformio_ini,
    plan_job,
    run_job,
    shorten_paths,
    target_for_board,
    with_options,
)
from ecc.modules.embedded.serial import BOARDS_BY_KEY, PortInfo

BLINK = "void setup() {\n  pinMode(13, OUTPUT);\n}\nvoid loop() {}\n"

def _sketch(parent: Path, name: str = "blink", source: str = BLINK) -> Path:
    folder = parent / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.ino").write_text(source, encoding="utf-8")
    return folder


def _pio(parent: Path, ini: str, name: str = "fw") -> Path:
    folder = parent / name
    (folder / "src").mkdir(parents=True, exist_ok=True)
    (folder / "platformio.ini").write_text(textwrap.dedent(ini), encoding="utf-8")
    (folder / "src" / "main.cpp").write_text("#include <Arduino.h>\n", encoding="utf-8")
    return folder


# ================================================================== boards
class TestTargets:
    def test_keys_are_unique_and_fqbns_well_formed(self):
        keys = [t.key for t in TARGETS]
        assert len(keys) == len(set(keys))
        for target in TARGETS:
            assert len(target.fqbn.split(":")) >= 3, target.fqbn
            assert target.family in {"avr", "esp32", "stm32"}
            assert target.methods

    def test_the_three_families_are_covered(self):
        assert {t.family for t in TARGETS} == {"avr", "esp32", "stm32"}

    def test_board_keys_point_at_known_serial_boards(self):
        for target in TARGETS:
            for key in target.board_keys:
                assert key in BOARDS_BY_KEY, f"{target.key}: unknown board {key}"

    def test_stm32_defaults_to_st_link_and_avr_to_serial(self):
        assert get_target("bluepill").default_method is STLINK
        assert get_target("nucleo-f401re").method("mass-storage") is MASS_STORAGE
        assert get_target("uno").default_method is SERIAL
        assert get_target("uno").method("nonsense") is SERIAL

    def test_lookup_by_detected_board(self):
        assert target_for_board("uno-clone").key == "uno"
        assert target_for_board("esp32").key == "esp32"
        assert target_for_board("blue-pill").key == "bluepill"
        assert target_for_board("ftdi") is None
        assert get_target(" UNO ").key == "uno"


class TestWithOptions:
    def test_nothing_to_add(self):
        assert with_options("arduino:avr:uno", ()) == "arduino:avr:uno"

    def test_first_option(self):
        assert with_options("arduino:avr:uno", ("a=1",)) == "arduino:avr:uno:a=1"

    def test_merges_into_existing_options_with_a_comma(self):
        # arduino-cli's --board-options joins these with ':' and then rejects the FQBN
        fqbn = "STMicroelectronics:stm32:GenF1:pnum=BLUEPILL_F103C8"
        assert with_options(fqbn, ("upload_method=OpenOCDSTLink",)) == (
            "STMicroelectronics:stm32:GenF1:pnum=BLUEPILL_F103C8,upload_method=OpenOCDSTLink"
        )

    def test_replaces_an_option_already_there(self):
        assert with_options("a:b:c:x=1,y=2", ("x=9",)) == "a:b:c:y=2,x=9"


# =================================================================== tools
class TestFindTools:
    def test_nothing_installed(self, tmp_path):
        tools = find_tools(which=lambda _name: None, env={}, home=tmp_path)
        assert tools == {"arduino-cli": None, "platformio": None}

    def test_on_path(self, tmp_path):
        found = {"arduino-cli": "/usr/bin/arduino-cli", "pio": "/usr/bin/pio"}
        tools = find_tools(which=found.get, env={}, home=tmp_path)
        assert tools["arduino-cli"].argv == ("/usr/bin/arduino-cli",)
        assert tools["arduino-cli"].source == "path"
        assert tools["platformio"].argv == ("/usr/bin/pio",)

    def test_arduino_ide_bundle_and_platformio_python(self, tmp_path):
        """Arduino IDE 2's copy and PlatformIO's own Python, neither on PATH."""
        ide = tmp_path / "Programs" / "Arduino IDE" / "resources" / "app" / "lib" / "backend" / "resources"
        ide.mkdir(parents=True)
        exe = "arduino-cli.exe" if os.name == "nt" else "arduino-cli"
        (ide / exe).write_text("", encoding="utf-8")
        python = tmp_path / ".platformio" / "penv" / ("Scripts" if os.name == "nt" else "bin")
        python.mkdir(parents=True)
        (python / ("python.exe" if os.name == "nt" else "python")).write_text("", encoding="utf-8")

        tools = find_tools(which=lambda _n: None, env={"LOCALAPPDATA": str(tmp_path)}, home=tmp_path)
        assert tools["arduino-cli"].path == str(ide / exe)
        assert tools["arduino-cli"].source == "installed"
        # PlatformIO runs through its Python: Smart App Control often blocks pio.exe
        assert tools["platformio"].argv[1:] == ("-m", "platformio")

    def test_settings_win(self, tmp_path):
        cli = tmp_path / "my-cli"
        cli.write_text("", encoding="utf-8")
        python = tmp_path / "python3"
        python.write_text("", encoding="utf-8")
        tools = find_tools(
            overrides={"arduino-cli": str(cli), "platformio": str(python)},
            which=lambda _n: "/elsewhere/tool", env={}, home=tmp_path,
        )
        assert tools["arduino-cli"] == Tool("arduino-cli", (str(cli),), "settings")
        assert tools["platformio"].argv == (str(python), "-m", "platformio")

    def test_a_missing_settings_path_is_ignored(self, tmp_path):
        tools = find_tools(overrides={"arduino-cli": str(tmp_path / "gone")},
                           which={"arduino-cli": "/bin/arduino-cli"}.get, env={}, home=tmp_path)
        assert tools["arduino-cli"].source == "path"


# ================================================================ projects
class TestPlatformioIni:
    def test_envs_defaults_and_shared_section(self, tmp_path):
        root = _pio(tmp_path, """
            [platformio]
            default_envs = esp32, uno

            [env]
            framework = arduino
            upload_port = COM9 ; the usual one

            [env:uno]
            platform = atmelavr
            board = uno

            [env:esp32]
            platform = espressif32
            board = esp32dev
            upload_port = COM4
        """)
        envs, defaults = parse_platformio_ini(root / "platformio.ini")
        assert [e.name for e in envs] == ["uno", "esp32"]
        assert defaults == ("esp32", "uno")
        uno, esp = envs
        assert uno.framework == "arduino" and uno.upload_port == "COM9"
        assert esp.upload_port == "COM4"
        assert uno.label == "uno (uno)"

    def test_unparsable_file_still_lists_envs(self, tmp_path):
        path = tmp_path / "platformio.ini"
        path.write_text("board = x\n[env:only]\nboard = uno\n", encoding="utf-8")
        envs, defaults = parse_platformio_ini(path)
        assert [e.name for e in envs] == ["only"] and defaults == ()

    def test_which_envs_need_a_port(self):
        assert PioEnv("a", platform="atmelavr").needs_port
        assert not PioEnv("b", platform="ststm32").needs_port
        assert PioEnv("c", platform="ststm32", upload_protocol="serial").needs_port
        assert not PioEnv("d", platform="espressif32", upload_protocol="esp-prog").needs_port

    def test_env_choice_falls_back_to_default_then_first(self, tmp_path):
        project = FirmwareProject("platformio", tmp_path, (PioEnv("a"), PioEnv("b")), ("b",))
        assert project.env().name == "b"
        assert project.env("a").name == "a"
        assert project.env("gone").name == "a"


class TestDetectProject:
    def test_platformio_at_the_root(self, tmp_path):
        root = _pio(tmp_path, "[env:uno]\nboard = uno\n")
        project = detect_project(root)
        assert project.kind == "platformio" and project.root == root.resolve()
        assert not project.problem

    def test_open_file_inside_a_nested_platformio_project(self, tmp_path):
        repo = tmp_path / "repo"
        firmware = _pio(repo, "[env:uno]\nboard = uno\n", name="firmware")
        _sketch(repo, "other")  # a sketch elsewhere does not win
        project = detect_project(repo, firmware / "src" / "main.cpp")
        assert project.kind == "platformio" and project.root == firmware.resolve()

    def test_sketch_at_the_root(self, tmp_path):
        root = _sketch(tmp_path)
        project = detect_project(root)
        assert project.kind == "arduino"
        assert project.sketch.name == "blink.ino" and not project.problem
        assert project.label == "Arduino sketch blink"

    def test_open_sketch_in_a_subfolder(self, tmp_path):
        _sketch(tmp_path / "repo", "a")
        b = _sketch(tmp_path / "repo", "b")
        project = detect_project(tmp_path / "repo", b / "b.ino")
        assert project.root == b.resolve()

    def test_sketch_named_differently_from_its_folder(self, tmp_path):
        folder = tmp_path / "project"
        folder.mkdir()
        (folder / "main.ino").write_text(BLINK, encoding="utf-8")
        project = detect_project(folder)
        assert project.kind == "arduino"
        assert "rename main.ino to project.ino" in project.problem

    def test_a_sketch_one_level_down(self, tmp_path):
        _sketch(tmp_path / "repo", "blink")
        (tmp_path / "repo" / "README.md").write_text("hi", encoding="utf-8")
        assert detect_project(tmp_path / "repo").name == "blink"

    def test_not_a_firmware_project(self, tmp_path):
        (tmp_path / "main.c").write_text("int main(void){return 0;}\n", encoding="utf-8")
        assert detect_project(tmp_path) is None
        assert detect_project(tmp_path / "missing") is None

    def test_empty_ini_is_reported(self, tmp_path):
        root = _pio(tmp_path, "[platformio]\n")
        assert "no [env:" in detect_project(root).problem


class TestChoiceStore:
    def test_round_trip_and_separate_projects(self, tmp_path):
        store = ChoiceStore(tmp_path / "state" / "firmware.json")
        store.put(tmp_path / "a", FirmwareChoice(target="uno", port="COM3"))
        store.put(tmp_path / "b", FirmwareChoice(env="esp32"))
        assert store.get(tmp_path / "a") == FirmwareChoice(target="uno", port="COM3")
        assert store.get(tmp_path / "b").env == "esp32"
        assert store.get(tmp_path / "c") == FirmwareChoice()

    def test_corrupt_file_gives_defaults(self, tmp_path):
        path = tmp_path / "firmware.json"
        path.write_text("{not json", encoding="utf-8")
        assert ChoiceStore(path).get(tmp_path) == FirmwareChoice()

    def test_lives_outside_the_project(self, tmp_path):
        root = _sketch(tmp_path)
        ChoiceStore(tmp_path / "state" / "firmware.json").put(root, FirmwareChoice(target="uno"))
        assert sorted(p.name for p in root.iterdir()) == ["blink.ino"]


# ==================================================================== plan
class TestPlanJob:
    def test_arduino_build(self, tmp_path, fake_arduino_cli):
        root = _sketch(tmp_path)
        job = plan_job(detect_project(root), "build", {"arduino-cli": fake_arduino_cli}, target="uno",
                       cache_root=tmp_path / "cache")
        [step] = job.steps
        assert step[:2] == fake_arduino_cli.argv
        assert step[2:5] == ("compile", "--fqbn", "arduino:avr:uno")
        build_path = Path(step[step.index("--build-path") + 1])
        assert build_path.is_relative_to(tmp_path / "cache")  # never inside the project
        assert step[-1] == str(root.resolve())
        assert job.title == "Build blink for Arduino Uno"

    def test_arduino_upload_compiles_then_uploads_to_the_port(self, tmp_path, fake_arduino_cli):
        root = _sketch(tmp_path)
        job = plan_job(detect_project(root), "upload", {"arduino-cli": fake_arduino_cli}, target="nano",
                       port="COM7", cache_root=tmp_path)
        compile_step, upload_step = job.steps
        assert "compile" in compile_step and "upload" in upload_step
        assert upload_step[upload_step.index("-p") + 1] == "COM7"
        same = compile_step.index("--build-path")
        assert compile_step[same + 1] == upload_step[upload_step.index("--build-path") + 1]
        assert job.title == "Upload blink to Arduino Nano (ATmega328P) on COM7"

    def test_serial_upload_needs_a_port(self, tmp_path, fake_arduino_cli):
        project = detect_project(_sketch(tmp_path))
        with pytest.raises(FirmwareError, match="serial port"):
            plan_job(project, "upload", {"arduino-cli": fake_arduino_cli}, target="esp32", cache_root=tmp_path)

    def test_st_link_upload_needs_no_port_and_sets_the_method(self, tmp_path, fake_arduino_cli):
        project = detect_project(_sketch(tmp_path))
        job = plan_job(project, "upload", {"arduino-cli": fake_arduino_cli}, target="bluepill",
                       port="COM3", cache_root=tmp_path)
        compile_step, upload_step = job.steps
        fqbn = compile_step[compile_step.index("--fqbn") + 1]
        assert fqbn.endswith("pnum=BLUEPILL_F103C8,upload_method=OpenOCDSTLink")
        assert "-p" not in upload_step and job.port == ""
        assert "via ST-Link" in job.title

    def test_platformio_build_and_upload(self, tmp_path):
        root = _pio(tmp_path, "[env:uno]\nboard = uno\n[env:esp32]\nboard = esp32dev\n")
        pio = Tool("platformio", ("python", "-m", "platformio"))
        project = detect_project(root)
        build = plan_job(project, "build", {"platformio": pio}, env="esp32", cache_root=tmp_path)
        assert build.steps == (("python", "-m", "platformio", "run", "-d", str(root.resolve()),
                                "-e", "esp32"),)
        upload = plan_job(project, "upload", {"platformio": pio}, env="esp32", port="COM4",
                          cache_root=tmp_path)
        assert upload.steps[0][-4:] == ("-t", "upload", "--upload-port", "COM4")
        assert upload.title == "Upload fw (esp32) on COM4"

    def test_refusals_say_what_to_do(self, tmp_path, fake_arduino_cli):
        project = detect_project(_sketch(tmp_path))
        with pytest.raises(FirmwareError, match="Arduino IDE 2"):
            plan_job(project, "build", {"arduino-cli": None}, target="uno", cache_root=tmp_path)
        with pytest.raises(FirmwareError, match="Choose the board"):
            plan_job(project, "build", {"arduino-cli": fake_arduino_cli}, cache_root=tmp_path)
        with pytest.raises(FirmwareError, match="Unknown task"):
            plan_job(project, "erase", {"arduino-cli": fake_arduino_cli}, target="uno", cache_root=tmp_path)
        broken = FirmwareProject("arduino", tmp_path, problem="rename it")
        with pytest.raises(FirmwareError, match="rename it"):
            plan_job(broken, "build", {"arduino-cli": fake_arduino_cli}, target="uno", cache_root=tmp_path)
        pio = FirmwareProject("platformio", tmp_path, (PioEnv("uno"),))
        with pytest.raises(FirmwareError, match="pip install platformio"):
            plan_job(pio, "build", {}, cache_root=tmp_path)


# ================================================================== output
ARDUINO_ERRORS = r"""
In file included from C:\Users\me\blink\blink.ino:1:
C:\Users\me\blink\blink.ino:3:5: error: 'LED' was not declared in this scope
    3 |   pinMode(LED, OUTPUT)
C:\Users\me\blink\blink.ino:3:5: error: 'LED' was not declared in this scope
C:\Users\me\AppData\Local\Arduino15\packages\arduino\hardware\avr\1.8.8\cores\arduino\Arduino.h:9:1: note: declared here
src/main.cpp:12:9: warning: unused variable 'x' [-Wunused-variable]
lib/drv/drv.h:4: fatal error: missing.h: No such file or directory
collect2.exe: error: ld returned 1 exit status
"""


class TestParsing:
    def test_diagnostics(self, tmp_path):
        found = parse_diagnostics(ARDUINO_ERRORS, tmp_path)
        assert [(d.severity, d.line, d.column) for d in found] == [
            ("error", 3, 5), ("note", 9, 1), ("warning", 12, 9), ("error", 4, 0),
        ]
        first = found[0]
        assert first.path.endswith("blink.ino") and "'LED' was not declared" in first.message
        warning = found[2]
        assert Path(warning.path) == tmp_path / "src" / "main.cpp"  # relative to the project
        assert str(warning) == "src/main.cpp:12:9: warning: unused variable 'x' [-Wunused-variable]"

    def test_memory_arduino_and_platformio(self):
        arduino = parse_memory(
            "Sketch uses 1958 bytes (6%) of program storage space. Maximum is 32256 bytes.\n"
            "Global variables use 192 bytes (9%) of dynamic memory, leaving 1856 bytes for local "
            "variables. Maximum is 2048 bytes."
        )
        assert (arduino.flash_used, arduino.flash_max, arduino.ram_used, arduino.ram_max) == (
            1958, 32256, 192, 2048)
        assert arduino.summary == "Flash 1,958 of 32,256 bytes (6.1%) · RAM 192 of 2,048 bytes (9.4%)"
        pio = parse_memory(
            "RAM:   [          ]   0.4% (used 9 bytes from 2048 bytes)\n"
            "Flash: [          ]   3.0% (used 958 bytes from 32256 bytes)"
        )
        assert (pio.flash_used, pio.ram_used) == (958, 9)
        assert parse_memory("nothing here") is None

    @pytest.mark.parametrize(("output", "expected"), [
        ("fatal error: Servo.h: No such file or directory", "Servo.h is missing"),
        ("avrdude: stk500_recv(): programmer is not responding", "old bootloader"),
        ("A fatal error occurred: Failed to connect to ESP32: No serial data received.", "BOOT"),
        ("could not open port 'COM3': PermissionError(13, 'Access is denied.')", "port is busy"),
        ("Error: open failed\nin procedure 'program'", "No ST-Link answered"),
        ("STM32CubeProgrammer not found (STM32_Programmer_CLI).", "STM32CubeProgrammer"),
        ("region `FLASH' overflowed by 2048 bytes", "larger than the chip's flash"),
        ("main.cpp:(.text+0x8): undefined reference to `setup'", "linker could not find"),
        ("fork/exec C:/x/arm-none-eabi-g++.exe: An Application Control policy has blocked this file.",
         "Windows blocked"),
        ("'C:/x/ranlib.exe' was blocked by your organization's Device Guard policy.",
         "Windows blocked"),
        ("Error: Please specify `upload_port` for environment", "choose its port"),
    ])
    def test_hints(self, output, expected):
        [hint] = hints_for(output)
        assert expected in hint

    def test_hints_are_capped_and_absent_for_clean_output(self):
        noisy = "Servo.h: No such file\nfatal error: Servo.h: No such file or directory\n" \
                "undefined reference to x\nregion `FLASH' overflowed"
        assert len(hints_for(noisy)) == 2
        assert hints_for("Sketch uses 10 bytes") == []

    def test_paths_are_shortened_for_the_ai(self, tmp_path):
        home = tmp_path / "home"
        root = home / "proj" / "blink"
        text = f"{root}{os.sep}blink.ino:3: error\n{home}{os.sep}tools{os.sep}gcc failed\n" + \
               str(home).replace("\\", "/") + "/x"
        short = shorten_paths(text, root, home=home)
        assert str(home) not in short and str(home).replace("\\", "/") not in short
        # inside the agent's folder: the same relative path the agent reads and edits
        assert short.splitlines()[0] == "blink.ino:3: error"
        assert short.splitlines()[1].startswith("~")
        assert shorten_paths(f"cd {root}", root, home=home) == "cd ."


# ===================================================================== run
def _job(root: Path, tool: Tool, task: str = "build", **kwargs) -> FirmwareJob:
    return plan_job(detect_project(root), task, {"arduino-cli": tool}, target="uno",
                    cache_root=root.parent / "cache", **kwargs)


class TestRunJob:
    def test_successful_build_streams_and_reads_memory(self, tmp_path, fake_arduino_cli, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", "should-not-leak")
        lines: list[str] = []
        result = run_job(_job(_sketch(tmp_path), fake_arduino_cli), on_line=lines.append)
        assert result.ok and result.exit_code == 0, result.output
        assert lines[0].startswith("> ")  # the command ECC ran comes first
        assert "Sketch uses 924 bytes" in result.output
        assert result.memory.flash_used == 924
        assert "PYTHONPATH=<unset>" in result.output
        assert result.summary.startswith("Build OK in ")
        assert "Flash 924 of 32,256 bytes" in result.summary

    def test_failed_build_has_clickable_errors(self, tmp_path, fake_arduino_cli):
        root = _sketch(tmp_path, source="void setup() {\n\n  BROKEN;\n}\n")
        result = run_job(_job(root, fake_arduino_cli))
        assert not result.ok and result.exit_code == 1
        [error] = result.errors
        assert error.line == 3 and error.shown == "blink.ino"
        assert result.summary == "Build failed (1 error)"
        report = result.for_agent(root=root)
        assert "- blink.ino:3:5: error: 'BROKEN' was not declared" in report
        assert "Last" in report and str(tmp_path) not in report

    def test_agent_paths_are_relative_to_the_open_folder(self, tmp_path, fake_arduino_cli):
        """A sketch inside a repository: errors name it the way the agent does."""
        repo = tmp_path / "repo"
        root = _sketch(repo / "firmware", source="void setup() {\n\n  BROKEN;\n}\n")
        result = run_job(_job(root, fake_arduino_cli))
        report = result.for_agent(root=repo)
        assert "- firmware/blink/blink.ino:3:5: error:" in report
        assert str(repo) not in report

    def test_upload_runs_both_steps_and_splits_progress_lines(self, tmp_path, fake_arduino_cli):
        result = run_job(_job(_sketch(tmp_path), fake_arduino_cli, "upload", port="COM5"))
        assert result.ok, result.output
        assert "uploading to COM5" in result.output
        assert "Writing | 50%" in result.output.splitlines()
        assert "Writing | 100%" in result.output.splitlines()

    def test_a_failed_first_step_skips_the_upload(self, tmp_path, fake_arduino_cli):
        root = _sketch(tmp_path, source="BROKEN\n")
        result = run_job(_job(root, fake_arduino_cli, "upload", port="COM5"))
        assert not result.ok
        assert "uploading to" not in result.output

    def test_upload_failure_gets_a_hint(self, tmp_path, fake_arduino_cli, monkeypatch):
        monkeypatch.setenv("FAKE_UPLOAD_FAIL", "1")
        result = run_job(_job(_sketch(tmp_path), fake_arduino_cli, "upload", port="COM5"))
        assert not result.ok and result.summary == "Upload failed (exit code 1)"
        assert any("bootloader" in hint for hint in result.hints)

    def test_stop_kills_the_tool(self, tmp_path, fake_arduino_cli):
        root = _sketch(tmp_path, source="SLOW\n")
        started = time.monotonic()
        seen: list[str] = []
        result = run_job(_job(root, fake_arduino_cli), on_line=seen.append,
                         should_stop=lambda: len(seen) > 3)
        assert result.cancelled and not result.ok
        assert time.monotonic() - started < 15
        assert result.summary == "Build stopped"

    def test_timeout(self, tmp_path, fake_arduino_cli):
        result = run_job(_job(_sketch(tmp_path, source="SLOW\n"), fake_arduino_cli), timeout=1.0)
        assert result.timed_out and "took too long" in result.summary

    def test_missing_program(self, tmp_path):
        ghost = Tool("arduino-cli", (str(tmp_path / "no-such-cli"),))
        result = run_job(_job(_sketch(tmp_path), ghost))
        assert not result.ok and "Cannot start" in result.error


# ================================================================= service
@pytest.fixture
def embedded(tmp_path):
    from ecc.modules.embedded.service import EmbeddedService

    events = EventBus()
    service = EmbeddedService(None, events)
    return service, events


class TestService:
    def test_choice_defaults_from_the_connected_board(self, embedded, tmp_path):
        service, _ = embedded
        service._known_ports = {"COM6": PortInfo("COM6", "USB-SERIAL CH340", "1A86", "7523"),
                                }
        project = detect_project(_sketch(tmp_path))
        choice = service.firmware_choice(project)
        assert choice.port == "COM6"  # the only port
        # a CH340 alone does not name a board, so no guess
        assert choice.target == ""
        service._known_ports = {"COM3": PortInfo("COM3", "Arduino Uno (COM3)", "2341", "0043")}
        assert service.firmware_choice(project).target == "uno"

    def test_choice_is_remembered(self, embedded, tmp_path):
        service, _ = embedded
        service._known_ports = {}
        project = detect_project(_pio(tmp_path, "[env:a]\nboard=uno\n[env:b]\nboard=esp32dev\n"))
        assert service.firmware_choice(project).env == "a"
        service.save_firmware_choice(project, FirmwareChoice(env="b", port="COM8"))
        assert service.firmware_choice(project) == FirmwareChoice(env="b", port="COM8")

    def test_run_builds_and_publishes(self, embedded, tmp_path, fake_arduino_cli, monkeypatch):
        service, events = embedded
        monkeypatch.setattr(service, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
        seen: list = []
        events.subscribe(Topic.FIRMWARE_FINISHED, seen.append)
        project = detect_project(_sketch(tmp_path))
        result = service.run_firmware(project, "build", FirmwareChoice(target="uno"))
        assert result.ok, result.output
        assert _wait_for(lambda: seen)
        assert seen[0].get("ok") is True and seen[0].get("board") == "Arduino Uno"
        assert "output" not in seen[0].payload

    def test_problems_come_back_as_results(self, embedded, tmp_path, fake_arduino_cli, monkeypatch):
        service, _ = embedded
        monkeypatch.setattr(service, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
        project = detect_project(_sketch(tmp_path))
        result = service.run_firmware(project, "upload", FirmwareChoice(target="uno"))
        assert not result.ok and "serial port" in result.error

    def test_one_job_at_a_time(self, embedded, tmp_path, fake_arduino_cli, monkeypatch):
        service, _ = embedded
        monkeypatch.setattr(service, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
        project = detect_project(_sketch(tmp_path))
        with service._firmware_lock:
            assert service.firmware_busy
            result = service.run_firmware(project, "build", FirmwareChoice(target="uno"))
        assert "still running" in result.error

    def test_upload_pauses_and_reopens_the_monitor(self, embedded, tmp_path, fake_arduino_cli, monkeypatch):
        service, _ = embedded
        monkeypatch.setattr(service, "firmware_tools", lambda **_kw: {"arduino-cli": fake_arduino_cli})
        calls: list = []

        class _State:
            port, baud = "COM5", 9600

        service._states = {"COM5": _State(), "COM9": _State()}
        service._states["COM9"].port = "COM9"
        monkeypatch.setattr(service, "disconnect", lambda port: calls.append(("close", port)) or True)
        monkeypatch.setattr(service, "connect", lambda port, baud: calls.append(("open", port, baud)))
        lines: list[str] = []
        project = detect_project(_sketch(tmp_path))
        result = service.run_firmware(project, "upload", FirmwareChoice(target="uno", port="COM5"),
                                      on_line=lines.append)
        assert result.ok, result.output
        assert calls == [("close", "COM5"), ("open", "COM5", 9600)]  # COM9 is left alone
        assert lines[0] == "Serial monitor on COM5 paused for the upload."
        assert lines[-1] == "Serial monitor on COM5 reopened."


def _wait_for(condition, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end and not condition():
        time.sleep(0.01)
    return bool(condition())


def test_results_summaries():
    assert FirmwareResult("upload", error="no port").summary == "Upload did not start: no port"
    assert FirmwareResult("build", ok=True, duration=1.25).summary == "Build OK in 1.2 s"


def test_a_sketch_two_levels_down_is_found(tmp_path):
    _sketch(tmp_path / "repo" / "firmware", "blink")
    (tmp_path / "repo" / "docs").mkdir()
    project = detect_project(tmp_path / "repo")
    assert project is not None and project.root.name == "blink"


def test_the_nearest_project_wins(tmp_path):
    _sketch(tmp_path / "repo" / "a" / "deep", "deep")
    near = _pio(tmp_path / "repo", "[env:uno]\nboard = uno\n", name="b")
    assert detect_project(tmp_path / "repo").root == near.resolve()
