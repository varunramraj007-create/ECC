"""Build C/C++ firmware and upload it to a board ("code dumping").

Headless (no Qt).  ECC does not ship a compiler for microcontrollers; it drives
the two tools almost every Arduino, ESP32 and STM32 user already has:

* **PlatformIO** - used when the folder has a ``platformio.ini``.  The board,
  framework and upload protocol come from that file.
* **arduino-cli** - used for Arduino-style sketches (a ``.ino`` file in a
  folder of the same name).  The board comes from :data:`TARGETS`, picked by
  the user.  Arduino IDE 2 bundles arduino-cli, so it is usually present even
  when it is not on ``PATH``.

The pieces, in the order a build uses them:

1. :func:`find_tools` locates both tools (``PATH``, then where their
   installers put them, then explicit paths from the settings).
2. :func:`detect_project` decides what kind of project the folder holds.
3. :func:`plan_job` turns project + board + port into argument lists.  No
   shell is involved, so a file named ``a; rm -rf ~`` is just a file name.
4. :func:`run_job` runs them, streaming each output line, and can be stopped.
5. :func:`parse_diagnostics`, :func:`parse_memory` and :func:`hints_for` turn
   the output into clickable errors, flash/RAM use and a plain-language hint
   for the usual upload failures (wrong port, BOOT button, no ST-Link...).
"""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import ECCError
from ecc.core.logging_setup import get_logger
from ecc.modules.execution.engine import ExecutionEngine

_log = get_logger(__name__)

#: Longest a single build or upload may run before it is stopped.  A first
#: ESP32 build compiles the whole framework and can take several minutes.
DEFAULT_TIMEOUT = 900.0
#: Output kept per job; older lines are dropped from the stored text.
MAX_OUTPUT_CHARS = 1_000_000
#: Output lines sent to the AI agent after a failed build.
AGENT_TAIL_LINES = 60
#: Diagnostics listed for the agent.
AGENT_MAX_DIAGNOSTICS = 25

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class FirmwareError(ECCError):
    """A build or upload could not be started (no tool, no board, no port)."""

    code = "firmware.error"


# ================================================================== boards
@dataclass(frozen=True)
class UploadMethod:
    """How the program gets onto the chip."""

    key: str
    label: str
    needs_port: bool
    #: Extra arduino-cli board option selecting this method, if any.
    arduino_option: str = ""
    note: str = ""


SERIAL = UploadMethod("serial", "USB serial", True)
STLINK = UploadMethod(
    "stlink", "ST-Link (SWD)", False, "upload_method=OpenOCDSTLink",
    "Wire the ST-Link's SWDIO, SWCLK, GND and 3.3V to the board.",
)
STM32_UART = UploadMethod(
    "stm32-serial", "USB-UART bootloader", True, "upload_method=serialMethod",
    "Set BOOT0 to 1 and press reset before uploading. Needs STM32CubeProgrammer.",
)
MASS_STORAGE = UploadMethod(
    "mass-storage", "Copy to the board's drive", False, "upload_method=MassStorage",
    "The Nucleo shows up as a USB drive (NODE_...); the program is copied onto it.",
)


@dataclass(frozen=True)
class FirmwareTarget:
    """A board ECC can build for with arduino-cli (sketches)."""

    key: str
    name: str
    family: str  # "avr" | "esp32" | "stm32"
    fqbn: str
    #: The arduino-cli core that provides the board, for install hints.
    core: str
    methods: tuple[UploadMethod, ...] = (SERIAL,)
    #: Matching key in :data:`ecc.modules.embedded.serial.BOARDS`, so a
    #: detected port can suggest the board.
    board_keys: tuple[str, ...] = ()
    note: str = ""

    @property
    def default_method(self) -> UploadMethod:
        return self.methods[0]

    def method(self, key: str) -> UploadMethod:
        """The method called *key*, or the default one."""
        return next((m for m in self.methods if m.key == key), self.default_method)


TARGETS: tuple[FirmwareTarget, ...] = (
    FirmwareTarget("uno", "Arduino Uno", "avr", "arduino:avr:uno", "arduino:avr",
                   board_keys=("uno", "uno-clone")),
    FirmwareTarget("nano", "Arduino Nano (ATmega328P)", "avr", "arduino:avr:nano:cpu=atmega328",
                   "arduino:avr", board_keys=("nano", "nano-ch9102"),
                   note="If the upload times out, try 'Arduino Nano (old bootloader)'."),
    FirmwareTarget("nano-old", "Arduino Nano (old bootloader)", "avr",
                   "arduino:avr:nano:cpu=atmega328old", "arduino:avr",
                   note="Most CH340 clone Nanos use the old bootloader."),
    FirmwareTarget("mega", "Arduino Mega 2560", "avr", "arduino:avr:mega:cpu=atmega2560",
                   "arduino:avr", board_keys=("mega",)),
    FirmwareTarget("esp32", "ESP32 Dev Module", "esp32", "esp32:esp32:esp32", "esp32:esp32",
                   board_keys=("esp32", "esp32-ch340"),
                   note="If the upload stops at 'Connecting...', hold the BOOT button."),
    FirmwareTarget("esp32-s3", "ESP32-S3 Dev Module", "esp32", "esp32:esp32:esp32s3",
                   "esp32:esp32", board_keys=("esp32-s3",)),
    FirmwareTarget("esp32-c3", "ESP32-C3 Dev Module", "esp32", "esp32:esp32:esp32c3",
                   "esp32:esp32", board_keys=("esp32-c3",)),
    FirmwareTarget("bluepill", "STM32 Blue Pill (F103C8)", "stm32",
                   "STMicroelectronics:stm32:GenF1:pnum=BLUEPILL_F103C8", "STMicroelectronics:stm32",
                   methods=(STLINK, STM32_UART), board_keys=("blue-pill",)),
    FirmwareTarget("nucleo-f401re", "STM32 Nucleo F401RE", "stm32",
                   "STMicroelectronics:stm32:Nucleo_64:pnum=NUCLEO_F401RE", "STMicroelectronics:stm32",
                   methods=(STLINK, MASS_STORAGE), board_keys=("nucleo",)),
    FirmwareTarget("nucleo-f446re", "STM32 Nucleo F446RE", "stm32",
                   "STMicroelectronics:stm32:Nucleo_64:pnum=NUCLEO_F446RE", "STMicroelectronics:stm32",
                   methods=(STLINK, MASS_STORAGE)),
    FirmwareTarget("nucleo-f103rb", "STM32 Nucleo F103RB", "stm32",
                   "STMicroelectronics:stm32:Nucleo_64:pnum=NUCLEO_F103RB", "STMicroelectronics:stm32",
                   methods=(STLINK, MASS_STORAGE)),
)
TARGETS_BY_KEY: dict[str, FirmwareTarget] = {t.key: t for t in TARGETS}


def get_target(key: str) -> FirmwareTarget | None:
    return TARGETS_BY_KEY.get((key or "").strip().lower())


def target_for_board(board_key: str) -> FirmwareTarget | None:
    """The build target matching a board found on a serial port."""
    key = (board_key or "").strip().lower()
    return next((t for t in TARGETS if key and key in t.board_keys), None)


# =================================================================== tools
@dataclass(frozen=True)
class Tool:
    """A located build tool: the argument prefix that runs it."""

    name: str  # "arduino-cli" | "platformio"
    argv: tuple[str, ...]
    source: str = ""  # "path" | "installed" | "settings"

    @property
    def path(self) -> str:
        return self.argv[0]

    @property
    def display(self) -> str:
        return " ".join(Path(part).name if i == 0 else part for i, part in enumerate(self.argv))


def arduino_cli_candidates(env: dict[str, str] | None = None, home: Path | None = None) -> list[Path]:
    """Where Arduino IDE 2 keeps its bundled arduino-cli, per platform."""
    env = os.environ if env is None else env
    home = home or Path.home()
    inner = Path("resources") / "app" / "lib" / "backend" / "resources"
    exe = "arduino-cli.exe" if os.name == "nt" else "arduino-cli"
    roots = []
    for var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        if env.get(var):
            roots.append(Path(env[var]) / "Arduino IDE")
    if env.get("LOCALAPPDATA"):
        roots.append(Path(env["LOCALAPPDATA"]) / "Programs" / "Arduino IDE")
    found = [root / inner / exe for root in roots]
    found.append(Path("/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources")
                 / "arduino-cli")
    found.extend([Path("/opt/arduino-ide") / inner / exe, home / "bin" / exe,
                  home / ".local" / "bin" / exe])
    return found


def platformio_candidates(home: Path | None = None) -> list[Path]:
    """PlatformIO's own Python, inside the virtualenv its installer creates.

    ``python -m platformio`` is preferred over ``pio.exe``: Windows Smart App
    Control often blocks the unsigned ``pio.exe`` launcher but not Python.
    """
    home = home or Path.home()
    penv = home / ".platformio" / "penv"
    return [penv / "Scripts" / "python.exe", penv / "bin" / "python"]


def find_tools(
    *,
    overrides: dict[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    env: dict[str, str] | None = None,
    home: Path | None = None,
) -> dict[str, Tool | None]:
    """Locate arduino-cli and PlatformIO.  Missing tools map to ``None``."""
    overrides = {k: v for k, v in (overrides or {}).items() if v}
    tools: dict[str, Tool | None] = {"arduino-cli": None, "platformio": None}

    path = overrides.get("arduino-cli", "")
    if path and Path(path).is_file():
        tools["arduino-cli"] = Tool("arduino-cli", (path,), "settings")
    elif which("arduino-cli"):
        tools["arduino-cli"] = Tool("arduino-cli", (str(which("arduino-cli")),), "path")
    else:
        bundled = next((p for p in arduino_cli_candidates(env, home) if p.is_file()), None)
        if bundled is not None:
            tools["arduino-cli"] = Tool("arduino-cli", (str(bundled),), "installed")

    path = overrides.get("platformio", "")
    if path and Path(path).is_file():
        is_python = Path(path).name.lower().startswith("python")
        argv = (path, "-m", "platformio") if is_python else (path,)
        tools["platformio"] = Tool("platformio", argv, "settings")
    else:
        python = next((p for p in platformio_candidates(home) if p.is_file()), None)
        if python is not None:
            tools["platformio"] = Tool("platformio", (str(python), "-m", "platformio"), "installed")
        elif which("pio") or which("platformio"):
            found = which("pio") or which("platformio")
            tools["platformio"] = Tool("platformio", (str(found),), "path")
    return tools


# ================================================================ projects
@dataclass(frozen=True)
class PioEnv:
    """One ``[env:...]`` section of a ``platformio.ini``."""

    name: str
    board: str = ""
    platform: str = ""
    framework: str = ""
    upload_protocol: str = ""
    upload_port: str = ""

    @property
    def needs_port(self) -> bool:
        """Whether uploading talks to a serial port (as opposed to a probe)."""
        protocol = self.upload_protocol.lower()
        if protocol:
            return protocol in _SERIAL_PROTOCOLS
        return "ststm32" not in self.platform.lower()

    @property
    def label(self) -> str:
        return f"{self.name} ({self.board})" if self.board else self.name


_SERIAL_PROTOCOLS = frozenset({
    "serial", "esptool", "arduino", "wiring", "stk500", "stk500v1", "stk500v2", "urclock",
    "avr109", "sam-ba", "nrfutil",
})


@dataclass(frozen=True)
class FirmwareProject:
    """A folder ECC knows how to build."""

    kind: str  # "platformio" | "arduino"
    root: Path
    envs: tuple[PioEnv, ...] = ()
    default_envs: tuple[str, ...] = ()
    #: The sketch's main ``.ino`` file (Arduino projects).
    sketch: Path | None = None
    #: Why it cannot be built as it is, in words the user can act on.
    problem: str = ""

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def tool_name(self) -> str:
        return "platformio" if self.kind == "platformio" else "arduino-cli"

    @property
    def label(self) -> str:
        what = "PlatformIO project" if self.kind == "platformio" else "Arduino sketch"
        return f"{what} {self.name}"

    def env(self, name: str = "") -> PioEnv | None:
        """The env called *name*, else the first default one, else the first."""
        wanted = name or (self.default_envs[0] if self.default_envs else "")
        found = next((e for e in self.envs if e.name == wanted), None)
        return found or (self.envs[0] if self.envs else None)


def parse_platformio_ini(path: Path) -> tuple[tuple[PioEnv, ...], tuple[str, ...]]:
    """The envs of a ``platformio.ini`` and its ``default_envs``.

    Values in the common ``[env]`` section apply to every env, as in
    PlatformIO.  An unreadable file yields no envs rather than an exception:
    PlatformIO itself will then report what is wrong with it.
    """
    parser = configparser.ConfigParser(interpolation=None, strict=False, inline_comment_prefixes=(";", "#"))
    try:
        parser.read_string(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, configparser.Error) as exc:
        _log.debug("firmware.ini_unreadable path=%s error=%s", path, exc)
        names = re.findall(r"^\s*\[env:([^\]]+)\]", _safe_read(path), re.MULTILINE)
        return tuple(PioEnv(n.strip()) for n in names), ()
    common = dict(parser.items("env")) if parser.has_section("env") else {}
    envs: list[PioEnv] = []
    for section in parser.sections():
        if not section.startswith("env:"):
            continue
        values = {**common, **dict(parser.items(section))}
        envs.append(PioEnv(
            name=section[4:].strip(),
            board=values.get("board", "").strip(),
            platform=values.get("platform", "").strip(),
            framework=values.get("framework", "").strip(),
            upload_protocol=values.get("upload_protocol", "").strip(),
            upload_port=values.get("upload_port", "").strip(),
        ))
    defaults: tuple[str, ...] = ()
    if parser.has_option("platformio", "default_envs"):
        raw = parser.get("platformio", "default_envs")
        defaults = tuple(p.strip() for p in re.split(r"[,\s]+", raw) if p.strip())
    return tuple(envs), defaults


def _safe_read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _platformio_project(folder: Path) -> FirmwareProject:
    envs, defaults = parse_platformio_ini(folder / "platformio.ini")
    problem = "" if envs else "platformio.ini has no [env:...] section, so there is no board to build for."
    return FirmwareProject("platformio", folder, envs, defaults, problem=problem)


def _sketch_project(ino: Path) -> FirmwareProject:
    folder = ino.parent
    problem = ""
    if ino.stem != folder.name:
        problem = (
            f"arduino-cli needs the sketch file named after its folder: rename {ino.name} to "
            f"{folder.name}.ino, or move it into a folder called {ino.stem}."
        )
    return FirmwareProject("arduino", folder, sketch=ino, problem=problem)


def _sketch_in(folder: Path) -> Path | None:
    """The main sketch of *folder*: ``<folder>.ino``, else its only ``.ino``."""
    main = folder / f"{folder.name}.ino"
    if main.is_file():
        return main
    try:
        inos = sorted(p for p in folder.glob("*.ino") if p.is_file())
    except OSError:
        return None
    return inos[0] if len(inos) == 1 else None


_SKIP_DIRS = frozenset({".git", ".pio", ".vscode", "build", "node_modules", "__pycache__", ".ecc"})


def detect_project(root: str | Path, active: str | Path | None = None) -> FirmwareProject | None:
    """What firmware project *root* holds, if any.

    The open file decides first: a ``platformio.ini`` in its folder or any
    folder above it (up to *root*) wins, then a sketch folder.  Otherwise the
    root itself, then up to :data:`SEARCH_DEPTH` levels of sub-folders, are
    checked, nearest first.
    """
    base = Path(root).expanduser()
    try:
        base = base.resolve()
    except OSError:
        return None
    if not base.is_dir():
        return None

    if active:
        current = Path(active).expanduser()
        try:
            current = current.resolve()
        except OSError:
            current = Path(active)
        if current.is_relative_to(base):
            folder = current.parent
            while True:
                if (folder / "platformio.ini").is_file():
                    return _platformio_project(folder)
                if folder == base or folder.parent == folder:
                    break
                folder = folder.parent
            if current.suffix.lower() == ".ino":
                return _sketch_project(current)

    # The root, then its sub-folders, then theirs (repo/firmware/blink/blink.ino):
    # nearer wins, and PlatformIO wins over a sketch at the same depth.
    level = [base]
    for _depth in range(SEARCH_DEPTH + 1):
        for folder in level:
            if (folder / "platformio.ini").is_file():
                return _platformio_project(folder)
        for folder in level:
            sketch = _sketch_in(folder)
            if sketch is not None:
                return _sketch_project(sketch)
        level = [child for folder in level for child in _subfolders(folder)][:SEARCH_MAX_FOLDERS]
        if not level:
            break
    return None


#: How many folder levels below the open folder a project is looked for.
SEARCH_DEPTH = 2
#: Folders checked per level, so opening a huge folder stays quick.
SEARCH_MAX_FOLDERS = 200


def _subfolders(folder: Path) -> list[Path]:
    try:
        return sorted(
            p for p in folder.iterdir()
            if p.is_dir() and p.name not in _SKIP_DIRS and not p.name.startswith(".")
        )
    except OSError:
        return []


# ================================================================== choices
@dataclass
class FirmwareChoice:
    """What the user picked for one project: board or env, port, method."""

    target: str = ""
    env: str = ""
    port: str = ""
    method: str = ""


class ChoiceStore:
    """Remembers :class:`FirmwareChoice` per project folder in one JSON file.

    Kept in ECC's state folder, not in the project, so building never adds
    files to the user's repository.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    @staticmethod
    def key(root: str | Path) -> str:
        return os.path.normcase(os.path.abspath(str(root)))

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, root: str | Path) -> FirmwareChoice:
        with self._lock:
            raw = self._load().get(self.key(root), {})
        known = {k: str(v) for k, v in raw.items() if k in FirmwareChoice.__dataclass_fields__} \
            if isinstance(raw, dict) else {}
        return FirmwareChoice(**known)

    def put(self, root: str | Path, choice: FirmwareChoice) -> None:
        with self._lock:
            data = self._load()
            data[self.key(root)] = asdict(choice)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError as exc:
                _log.warning("firmware.choice_save_failed error=%s", exc)


# ===================================================================== jobs
@dataclass(frozen=True)
class FirmwareJob:
    """Everything needed to run one build or upload."""

    task: str  # "build" | "upload"
    project: FirmwareProject
    steps: tuple[tuple[str, ...], ...]
    cwd: Path
    #: Human description: "Build blink for Arduino Uno".
    title: str
    port: str = ""
    target: FirmwareTarget | None = None
    env: str = ""
    method: UploadMethod | None = None

    @property
    def board(self) -> str:
        if self.target is not None:
            return self.target.name
        return self.env

    def command_line(self) -> str:
        """The commands as one line, for the output pane."""
        return " && ".join(_quote_argv(step) for step in self.steps)


def _quote_argv(argv: tuple[str, ...]) -> str:
    parts = []
    for i, part in enumerate(argv):
        shown = Path(part).name if i == 0 else part
        parts.append(f'"{shown}"' if (" " in shown or not shown) else shown)
    return " ".join(parts)


def build_dir_for(cache_root: Path, sketch_root: Path, fqbn: str, options: tuple[str, ...]) -> Path:
    """A stable build folder per sketch and board, outside the project.

    Reusing it keeps rebuilds incremental (an ESP32 core takes minutes the
    first time and seconds after).
    """
    digest = hashlib.sha1(
        "|".join([ChoiceStore.key(sketch_root), fqbn, *options]).encode("utf-8")
    ).hexdigest()[:12]
    return Path(cache_root) / "firmware" / f"{sketch_root.name}-{digest}"


def plan_job(
    project: FirmwareProject,
    task: str,
    tools: dict[str, Tool | None],
    *,
    target: str = "",
    env: str = "",
    port: str = "",
    method: str = "",
    cache_root: Path,
) -> FirmwareJob:
    """The commands for *task* on *project*; :class:`FirmwareError` if it cannot run."""
    if task not in ("build", "upload"):
        raise FirmwareError(f"Unknown task {task!r}: use build or upload")
    if project.problem:
        raise FirmwareError(project.problem)
    tool = tools.get(project.tool_name)
    if tool is None:
        raise FirmwareError(_missing_tool_message(project.tool_name))
    port = (port or "").strip()

    if project.kind == "platformio":
        chosen = project.env(env)
        args = ["run", "-d", str(project.root)]
        if chosen is not None:
            args += ["-e", chosen.name]
        title = f"Build {project.name}" + (f" ({chosen.name})" if chosen else "")
        if task == "upload":
            args += ["-t", "upload"]
            if port:
                args += ["--upload-port", port]
            elif chosen is not None and chosen.needs_port and not chosen.upload_port:
                _log.info("firmware.upload_without_port env=%s - PlatformIO will look for one", chosen.name)
            title = f"Upload {project.name}" + (f" ({chosen.name})" if chosen else "") + (
                f" on {port}" if port else "")
        return FirmwareJob(task, project, ((*tool.argv, *args),), project.root, title, port=port,
                           env=chosen.name if chosen else "")

    board = get_target(target)
    if board is None:
        raise FirmwareError("Choose the board to build for (Board in the Firmware panel).")
    how = board.method(method)
    options = (how.arduino_option,) if how.arduino_option else ()
    fqbn = with_options(board.fqbn, options)
    build_path = build_dir_for(cache_root, project.root, fqbn, ())
    compile_step = (*tool.argv, "compile", "--fqbn", fqbn,
                    "--warnings", "default", "--build-path", str(build_path), str(project.root))
    if task == "build":
        return FirmwareJob(task, project, (compile_step,), project.root,
                           f"Build {project.name} for {board.name}", target=board, method=how)
    if how.needs_port and not port:
        raise FirmwareError(f"Choose the serial port {board.name} is plugged into.")
    upload_step = (*tool.argv, "upload", "--fqbn", fqbn, "--build-path", str(build_path))
    if how.needs_port:
        upload_step += ("-p", port)
    upload_step += (str(project.root),)
    where = f" on {port}" if how.needs_port else f" via {how.label}"
    return FirmwareJob(task, project, (compile_step, upload_step), project.root,
                       f"Upload {project.name} to {board.name}{where}", port=port if how.needs_port else "",
                       target=board, method=how)


def with_options(fqbn: str, options: tuple[str, ...] | list[str]) -> str:
    """*fqbn* with extra ``key=value`` board options merged in.

    ``arduino-cli --board-options`` mangles an FQBN that already carries
    options (``...:pnum=X:upload_method=Y`` is rejected), so they are merged
    here into the one valid form, ``vendor:arch:board:k1=v1,k2=v2``.  An
    option already present is replaced.
    """
    extra = [o for o in options if o and "=" in o]
    if not extra:
        return fqbn
    parts = fqbn.split(":", 3)
    current = [o for o in parts[3].split(",") if o] if len(parts) == 4 else []
    keys = {o.split("=", 1)[0] for o in extra}
    merged = [o for o in current if o.split("=", 1)[0] not in keys] + extra
    return ":".join(parts[:3]) + ":" + ",".join(merged)


def _missing_tool_message(name: str) -> str:
    if name == "platformio":
        return ("PlatformIO is not installed. Install the PlatformIO extension in VS Code, or "
                "run: pip install platformio")
    return ("arduino-cli was not found. Install Arduino IDE 2 (it includes arduino-cli) or "
            "arduino-cli itself, or set its path in Settings.")


# ================================================================== results
@dataclass(frozen=True)
class Diagnostic:
    """One compiler message that points at a line."""

    path: str
    line: int
    column: int
    severity: str  # "error" | "warning" | "note"
    message: str
    #: Path as printed, relative to the project when it is inside it.
    shown: str = ""

    def __str__(self) -> str:
        where = f"{self.shown or self.path}:{self.line}" + (f":{self.column}" if self.column else "")
        return f"{where}: {self.severity}: {self.message}"


@dataclass(frozen=True)
class MemoryUsage:
    flash_used: int = 0
    flash_max: int = 0
    ram_used: int = 0
    ram_max: int = 0

    @property
    def summary(self) -> str:
        parts = []
        if self.flash_used:
            parts.append("Flash " + _usage(self.flash_used, self.flash_max))
        if self.ram_used:
            parts.append("RAM " + _usage(self.ram_used, self.ram_max))
        return " · ".join(parts)


def _usage(used: int, total: int) -> str:
    if total:
        return f"{used:,} of {total:,} bytes ({used * 100 / total:.1f}%)"
    return f"{used:,} bytes"


@dataclass
class FirmwareResult:
    """How a build or upload went."""

    task: str
    title: str = ""
    ok: bool = False
    exit_code: int | None = None
    cancelled: bool = False
    timed_out: bool = False
    output: str = ""
    diagnostics: list[Diagnostic] = field(default_factory=list)
    memory: MemoryUsage | None = None
    hints: list[str] = field(default_factory=list)
    duration: float = 0.0
    command: str = ""
    #: Set when the job could not start at all.
    error: str = ""

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def summary(self) -> str:
        """One line for a status bar."""
        verb = "Upload" if self.task == "upload" else "Build"
        if self.error:
            return f"{verb} did not start: {self.error}"
        if self.cancelled:
            return f"{verb} stopped"
        if self.timed_out:
            return f"{verb} took too long and was stopped"
        if self.ok:
            parts = [f"{verb} OK in {self.duration:.1f} s"]
            if self.memory and self.memory.summary:
                parts.append(self.memory.summary)
            if self.warnings:
                parts.append(f"{len(self.warnings)} warning{'s' if len(self.warnings) != 1 else ''}")
            return " · ".join(parts)
        count = len(self.errors)
        detail = f"{count} error{'s' if count != 1 else ''}" if count else f"exit code {self.exit_code}"
        return f"{verb} failed ({detail})"

    def for_agent(self, *, tail: int = AGENT_TAIL_LINES, root: Path | str | None = None) -> str:
        """The result as text for the AI agent: errors first, then the output's end.

        *root* is the folder the agent works in: paths inside it become
        relative to it (the same paths the agent reads and edits), and the home
        folder becomes ``~``, so the user's name and layout do not leave the
        machine.
        """
        lines = [self.summary + (f" - {self.title}" if self.title else "")]
        if self.error:
            return shorten_paths(lines[0], root)
        if self.diagnostics:
            shown = [d for d in self.diagnostics if d.severity != "note"][:AGENT_MAX_DIAGNOSTICS]
            if shown:
                lines.append("\nCompiler messages:")
                for d in shown:
                    where = _relative_to(d.path, root) if root else (d.shown or d.path)
                    column = f":{d.column}" if d.column else ""
                    lines.append(f"- {where}:{d.line}{column}: {d.severity}: {d.message}")
        if self.hints:
            lines.append("\nECC's reading of the output:")
            lines.extend(f"- {h}" for h in self.hints)
        if not self.ok:
            end = [line for line in self.output.splitlines() if line.strip()][-tail:]
            if end:
                lines.append(f"\nLast {len(end)} lines of output:\n```\n" + "\n".join(end) + "\n```")
        return shorten_paths("\n".join(lines), root)


def _relative_to(path: str, root: Path | str) -> str:
    """*path* relative to *root* with forward slashes, or unchanged if outside it."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return path


def shorten_paths(text: str, root: Path | str | None = None, home: Path | str | None = None) -> str:
    """*text* with paths inside *root* made relative and the home folder as ``~``.

    Both slash styles are replaced (tools print the same path either way),
    ignoring case on Windows.  The project folder goes first: it usually sits
    inside the home folder.
    """
    pairs: list[tuple[str, str]] = []
    if root:
        base = str(Path(root))
        pairs += [(base + "\\", ""), (base + "/", ""), (base, ".")]
    pairs.append((str(Path(home) if home else Path.home()), "~"))
    flags = re.IGNORECASE if os.name == "nt" else 0
    for path, short in pairs:
        if len(path.rstrip("\\/")) < 4:  # never rewrite "/", "C:\" and the like
            continue
        for variant in {path, path.replace("\\", "/"), path.replace("/", "\\")}:
            text = re.sub(re.escape(variant), lambda _m, s=short: s, text, flags=flags)
    return text


_DIAG = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^:\n]+?):(?P<line>\d+):(?:(?P<col>\d+):)?\s+"
    r"(?P<sev>fatal error|error|warning|note):\s+(?P<msg>.+?)\s*$"
)


def parse_diagnostics(output: str, root: Path | str | None = None) -> list[Diagnostic]:
    """Compiler messages (``file:line:col: error: text``) found in *output*."""
    base = Path(root) if root else None
    found: list[Diagnostic] = []
    seen: set[tuple[str, int, int, str]] = set()
    for raw in output.splitlines():
        match = _DIAG.match(raw.strip())
        if not match:
            continue
        printed = match.group("file").strip()
        path = Path(printed)
        if not path.is_absolute() and base is not None:
            path = base / path
        severity = match.group("sev")
        severity = "error" if severity == "fatal error" else severity
        absolute = os.path.normpath(str(path))
        shown = printed
        if base is not None:
            try:
                shown = Path(absolute).resolve().relative_to(base.resolve()).as_posix()
            except (ValueError, OSError):
                shown = printed
        line, column = int(match.group("line")), int(match.group("col") or 0)
        key = (os.path.normcase(absolute), line, column, match.group("msg"))
        if key in seen:
            continue
        seen.add(key)
        found.append(Diagnostic(absolute, line, column, severity, match.group("msg"), shown))
    return found


_ARDUINO_FLASH = re.compile(
    r"Sketch uses (\d+) bytes .*?of program storage space\. Maximum is (\d+) bytes", re.IGNORECASE)
_ARDUINO_RAM = re.compile(
    r"Global variables use (\d+) bytes .*?Maximum is (\d+) bytes", re.IGNORECASE)
_PIO_FLASH = re.compile(r"Flash:\s*\[[^\]]*\]\s*[\d.]+%\s*\(used (\d+) bytes from (\d+) bytes\)")
_PIO_RAM = re.compile(r"RAM:\s*\[[^\]]*\]\s*[\d.]+%\s*\(used (\d+) bytes from (\d+) bytes\)")


def parse_memory(output: str) -> MemoryUsage | None:
    """Flash and RAM use as printed by arduino-cli or PlatformIO."""
    flash = _ARDUINO_FLASH.search(output) or _PIO_FLASH.search(output)
    ram = _ARDUINO_RAM.search(output) or _PIO_RAM.search(output)
    if not flash and not ram:
        return None
    return MemoryUsage(
        flash_used=int(flash.group(1)) if flash else 0,
        flash_max=int(flash.group(2)) if flash else 0,
        ram_used=int(ram.group(1)) if ram else 0,
        ram_max=int(ram.group(2)) if ram else 0,
    )


#: Output pattern -> what to do about it.  Upload errors are cryptic, and the
#: fix is nearly always one of these.
HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Application Control policy has blocked|blocked by your organization's "
                r"Device Guard policy|\] Error 4551", re.IGNORECASE),
     "Windows blocked one of this board's compiler tools from running (Smart App Control or "
     "a Device Guard / application control policy). Nothing is wrong with the code; this "
     "board cannot be built on this PC until Windows allows that tool (Windows Security > "
     "App & browser control)."),
    (re.compile(r"fatal error: ([\w./+-]+\.h(?:pp)?): No such file or directory"),
     "The header {0} is missing: the library that provides it is not installed. For a sketch, "
     "install it with Library Manager in Arduino IDE or `arduino-cli lib install <name>`; for "
     "PlatformIO add it to lib_deps in platformio.ini."),
    (re.compile(r"stk500_(?:recv|getsync)\(\)|programmer is not responding|not in sync", re.IGNORECASE),
     "The board did not answer its bootloader. Check the port and the board choice; a clone "
     "Nano usually needs 'Arduino Nano (old bootloader)'. Close anything else using the port."),
    (re.compile(r"Failed to connect to ESP32|Wrong boot mode detected|No serial data received",
                re.IGNORECASE),
     "The ESP32 did not enter download mode. Hold the BOOT button when 'Connecting...' "
     "appears and release it once writing starts."),
    (re.compile(r"could not open port|Access is denied|PermissionError|Resource busy|"
                r"ser_open\(\): can't open device|port is busy", re.IGNORECASE),
     "The serial port is busy or gone. Close other serial monitors (Arduino IDE, PuTTY), "
     "check the cable, and pick the port again."),
    (re.compile(r"No ST-?LINK detected|unable to open (?:CMSIS-DAP|ST-?Link)|"
                r"Error: open failed|LIBUSB_ERROR|init mode failed", re.IGNORECASE),
     "No ST-Link answered. Connect it (SWDIO, SWCLK, GND, 3.3V) and install its USB driver; "
     "if the chip is asleep, hold RESET while the upload starts."),
    (re.compile(r"STM32CubeProgrammer|STM32_Programmer_CLI", re.IGNORECASE),
     "This upload method needs STM32CubeProgrammer from st.com. Or switch 'Upload via' to "
     "ST-Link (SWD), which works with the tools already installed."),
    (re.compile(r"Platform '[^']+' (?:not found|is not installed)|platform not installed|"
                r"Unknown board ID|Error resolving FQBN", re.IGNORECASE),
     "The board support package is not installed: for a sketch run "
     "`arduino-cli core install <core>` (or use Boards Manager), for PlatformIO run "
     "`pio pkg install` in the project."),
    (re.compile(r"region [`']?FLASH'? overflowed|will not fit in region|Sketch too big|"
                r"text section exceeds available space", re.IGNORECASE),
     "The program is larger than the chip's flash. Remove unused libraries or debug output, "
     "or pick a board with more flash."),
    (re.compile(r"undefined reference to", re.IGNORECASE),
     "The linker could not find a function: check that its library is installed and that "
     "names (including setup() and loop()) are spelled the same everywhere."),
    (re.compile(r"No upload port|upload port not found|Please specify .?upload_port|"
                r"no device found on", re.IGNORECASE),
     "No board port was found. Plug the board in, then choose its port."),
)


def hints_for(output: str, *, limit: int = 2) -> list[str]:
    """Plain-language advice for recognised failures in *output*."""
    found: list[str] = []
    for pattern, advice in HINTS:
        match = pattern.search(output)
        if match:
            text = advice.format(*match.groups()) if match.groups() else advice
            if text not in found:
                found.append(text)
        if len(found) >= limit:
            break
    return found


# =================================================================== runner
def clean_line(text: str) -> str:
    return _ANSI.sub("", text).rstrip()


def run_job(
    job: FirmwareJob,
    *,
    on_line: Callable[[str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    env: dict[str, str] | None = None,
) -> FirmwareResult:
    """Run *job*'s steps in order, streaming output; stop at the first failure."""
    emit = on_line or (lambda _line: None)
    stop = should_stop or (lambda: False)
    result = FirmwareResult(task=job.task, title=job.title, command=job.command_line())
    started = time.monotonic()
    collected: list[str] = []
    size = 0

    def add(line: str) -> None:
        nonlocal size
        collected.append(line)
        size += len(line) + 1
        while size > MAX_OUTPUT_CHARS and len(collected) > 1:
            size -= len(collected.pop(0)) + 1
        emit(line)

    child_env = dict(os.environ if env is None else env)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    child_env["PLATFORMIO_NO_ANSI"] = "true"
    child_env.pop("PYTHONPATH", None)  # ECC's own path must not leak into PlatformIO's Python

    for argv in job.steps:
        add(f"> {_quote_argv(argv)}")
        code, status = _run_step(argv, job.cwd, child_env, add, stop, started, timeout)
        result.exit_code = code
        if status == "cancelled":
            result.cancelled = True
            add("Stopped.")
            break
        if status == "timeout":
            result.timed_out = True
            add(f"Stopped after {timeout:g} s.")
            break
        if status != "ok":
            result.error = status
            add(status)
            break
        if code != 0:
            break
    result.duration = time.monotonic() - started
    result.output = "\n".join(collected)
    result.ok = not (result.cancelled or result.timed_out or result.error) and result.exit_code == 0
    result.diagnostics = parse_diagnostics(result.output, job.project.root)
    result.memory = parse_memory(result.output)
    if not result.ok:
        result.hints = hints_for(result.output)
    return result


def _run_step(
    argv: tuple[str, ...],
    cwd: Path,
    env: dict[str, str],
    add: Callable[[str], None],
    stop: Callable[[], bool],
    started: float,
    timeout: float,
) -> tuple[int | None, str]:
    """Run one command; returns (exit code, "ok" | "cancelled" | "timeout" | error text)."""
    kwargs: dict[str, Any] = {
        "cwd": str(cwd), "env": env, "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(
            subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(list(argv), **kwargs)  # noqa: S603 - argv list, no shell
    except FileNotFoundError:
        return None, f"Cannot start {Path(argv[0]).name}: it is not installed where it was found."
    except OSError as exc:
        if getattr(exc, "winerror", None) in (4551, 1260):
            return None, (f"Windows blocked {Path(argv[0]).name} (Smart App Control or an "
                          "application control policy).")
        return None, f"Cannot start {Path(argv[0]).name}: {exc}"

    lines: queue.Queue[str | None] = queue.Queue()
    reader = threading.Thread(target=_pump, args=(proc, lines), name="ecc-firmware-output", daemon=True)
    reader.start()
    status = "ok"
    while True:
        try:
            item = lines.get(timeout=0.1)
        except queue.Empty:
            item = ""
        if item is None:
            break
        if item:
            add(item)
        if stop():
            status = "cancelled"
        elif time.monotonic() - started > timeout:
            status = "timeout"
        if status != "ok":
            ExecutionEngine._kill_tree(proc)  # noqa: SLF001 - the engine's tree kill is shared
            break
    reader.join(timeout=5)
    while True:  # whatever the reader queued before the kill
        try:
            item = lines.get_nowait()
        except queue.Empty:
            break
        if item:
            add(item)
    try:
        code = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:  # pragma: no cover - killed above
        code = None
    return code, status


def _pump(proc: subprocess.Popen, lines: queue.Queue[str | None]) -> None:
    """Read the child's output as lines; ``\\r`` progress updates count as lines too."""
    stream = proc.stdout
    if stream is None:  # pragma: no cover - always piped
        lines.put(None)
        return
    pending = b""
    try:
        while True:
            chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
            if not chunk:
                break
            pending += chunk
            parts = re.split(rb"\r\n|\n|\r", pending)
            pending = parts.pop()
            for part in parts:
                text = clean_line(part.decode("utf-8", errors="replace"))
                if text:
                    lines.put(text)
        if pending:
            text = clean_line(pending.decode("utf-8", errors="replace"))
            if text:
                lines.put(text)
    except (OSError, ValueError) as exc:  # the pipe closes when the process is killed
        _log.debug("firmware.pump_closed error=%s", exc)
    finally:
        lines.put(None)


__all__ = [
    "DEFAULT_TIMEOUT",
    "MASS_STORAGE",
    "SERIAL",
    "STLINK",
    "STM32_UART",
    "TARGETS",
    "TARGETS_BY_KEY",
    "ChoiceStore",
    "Diagnostic",
    "FirmwareChoice",
    "FirmwareError",
    "FirmwareJob",
    "FirmwareProject",
    "FirmwareResult",
    "FirmwareTarget",
    "MemoryUsage",
    "PioEnv",
    "Tool",
    "UploadMethod",
    "arduino_cli_candidates",
    "build_dir_for",
    "clean_line",
    "detect_project",
    "find_tools",
    "get_target",
    "hints_for",
    "parse_diagnostics",
    "parse_memory",
    "parse_platformio_ini",
    "plan_job",
    "platformio_candidates",
    "run_job",
    "shorten_paths",
    "target_for_board",
    "with_options",
]
