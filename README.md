# Engineering Command Center (ECC)

A personal engineering operating environment: a single modular desktop
application combining an IDE, terminal, Git client, AI coding assistant,
embedded-device lab, computer-vision lab, DSA practice platform, learning
tracker, task board, notes, local database and system monitor.

Built with Python 3.12+ and PySide6, backed by a local SQLite database
(SQLAlchemy).

## Quick start

```powershell
# from the repository root
pip install -e ".[dev]"

# run the application
ecc

# open a specific project folder on start
ecc --project D:\path\to\project

# run the full test suite (~3 min)
python -m pytest

# quick run while working: skips tests that spawn git/compilers (~1 min)
python -m pytest -m "not slow"

# lint (CI runs this too)
python -m ruff check src tests
```

Optional extras:

```powershell
pip install -e ".[cv]"    # OpenCV capture pipelines
pip install -e ".[ocr]"   # Tesseract OCR
```

## Layout

```
src/ecc/
  core/        configuration, logging, event bus, services, Qt helpers
  data/        SQLAlchemy models, sessions, migrations, repositories
  modules/     home, projects, ide, terminal, git, ai, embedded, vision,
               dsa, learning, tasks, notes, database, monitor, settings,
               execution, workspace
  ui/          application shell (sidebar, bottom panel, palette, window)
tests/         core, data, execution, git, architecture and module tests
docs/          module-contract.md - the rules every module follows
              performance.md     - why the app is fast, and how to keep it so
```

Every module owns a headless `service.py` (no Qt widgets) and a `view.py`
(PySide6 widgets). Modules communicate through the central event bus and the
service container - never through direct imports. `tests/test_architecture.py`
enforces these boundaries mechanically.

Module views are built **lazily**, on first selection, and the rest are warmed
in the background afterwards, so start-up does not pay for fifteen widgets the
user has not asked for. See [docs/performance.md](docs/performance.md).

## Changing the database schema

The schema is versioned with Alembic (`src/ecc/data/migrations/versions/`).
After changing a model in `src/ecc/data/models.py`, generate a migration and
review it before committing (this uses a throwaway database, never yours):

```powershell
python tools/new_migration.py "describe the change"
```

`tests/test_data.py::TestSchema::test_migrations_match_models` fails in CI if
a model changes without a matching migration.  Existing databases are upgraded
automatically on the next launch.

## Configuration

* Settings live in `<ECC_HOME>/config/settings.json` and are editable from
  the Settings module (`ECC_HOME` defaults to the platform app-data dir).
* Secrets (API keys, tokens) live in the OS credential manager or
  `ECC_SECRET_*` environment variables - never in settings files.
* The local database is SQLite at `<ECC_HOME>/<profile>/data/ecc.db`,
  with backups under `<ECC_HOME>/<profile>/backups/`.

## AI providers

OpenAI, Anthropic, Gemini, Ollama (local) and an offline echo stub.
Set the default provider in Settings; provide keys via the Credentials tab
or environment variables. Without a key, ECC uses the echo stub so the UI
stays fully testable offline.

### AI router (9Router and similar)

ECC's AI works on an open folder through any OpenAI-compatible router.
Connect yours in **Tools > AI router**: enter its address and your key, then
*Test connection*. Opening a folder asks for this first (or lets you skip).

The address and key are **yours alone**. They are stored in your ECC home and
your OS credential store, never in the repository, so everyone who clones the
project connects their own router. To make sure yours never leaves your
machine, turn on the push check once per clone:

```
python tools/install_hooks.py
```

It runs `tools/check_secrets.py` before every push and refuses a push whose
commits (including ones that were later "removed") contain your saved router
address or key, key-shaped secrets, or files such as `.env`. CI runs the same
check for key shapes on every push.

### Assistant in the editor

Press **Assistant** in the editor toolbar (Ctrl+Shift+J) to open a chat panel
beside your code. Ask anything, or use the one-click actions: *Explain*,
*Find bugs*, *Fix selection*, *Simplify*, and for Verilog, SystemVerilog and
VHDL files *HDL review* and *Testbench*. The panel says what it will send (the
open file, the selected lines) and you can switch either off. Before anything
is sent, credentials in the file - keys, tokens, Wi-Fi passwords - are replaced
by `<redacted>`. The assistant cannot run a simulator or compiler, so it will
tell you what to run (iverilog, verilator, ghdl) rather than claim code works.

**Agent mode** (switch at the top of the panel, once a folder is open) lets the
AI work on the whole folder: it reads the files it needs and proposes changes.
Each change appears as a diff with **Apply** and **Reject**; nothing is written
until you apply it, and an applied change can be undone. It never reads or
changes `.env`, key files or anything under `.git`, files are scrubbed of
credentials before they are sent, and a file with unsaved edits in the editor
is left alone until you save it. Every request it makes shows up in the AI
**Usage** tab.

## Firmware: build and upload

Open a folder holding a **PlatformIO project** (`platformio.ini`) or an
**Arduino sketch** (`blink/blink.ino`) and press **Build** (Ctrl+Alt+B) or
**Upload** (Ctrl+Alt+U) in the editor toolbar. The Firmware panel opens under
the code with the board, the port and the tool's output; double-click an
error to jump to its line. Open files are saved first, and a serial monitor
ECC has open on the port is paused during the upload and reopened after it.

| Boards | Sketch (arduino-cli) | PlatformIO |
|---|---|---|
| Arduino Uno, Nano, Mega (AVR) | USB serial | from `platformio.ini` |
| ESP32, ESP32-S3, ESP32-C3 | USB serial | from `platformio.ini` |
| STM32 Blue Pill, Nucleo F401RE/F446RE/F103RB | ST-Link (SWD), USB-UART bootloader, or Nucleo drive | from `platformio.ini` |

ECC drives the tools you already have rather than shipping compilers:
`arduino-cli` (Arduino IDE 2 includes one, which ECC finds without it being on
`PATH`) and PlatformIO (found in `~/.platformio`). The board cores come from
those tools: `arduino-cli core install esp32:esp32`, Boards Manager, or
PlatformIO's own installer. Explicit tool paths can be set in the settings
(`embedded.arduino_cli_path`, `embedded.platformio_path`). Build files go to
ECC's cache, not into your project.

When a build fails, the panel names the usual fix: a missing library, a Nano
that needs the old bootloader, holding BOOT on an ESP32, a busy port, an
ST-Link that does not answer, or Windows blocking a compiler.

In **Agent mode** the assistant can ask to build or upload. It shows as a card
with **Run** and **Skip**; nothing runs until you click Run. If the build
fails, its errors (with your home folder shortened to `~`) go back to the
agent so it can propose a fix.

## Project journal

Each opened folder keeps a journal in `JOURNAL.md` at its top level, a plain
markdown file that goes into git with your code. ECC adds to it by itself:

- **Builds**: board, result, flash/RAM use, or the first errors and the hint.
  Builds in a row are folded into one entry ("3 builds since 14:20: 2 failed,
  1 OK") so the journal stays readable.
- **Uploads**: board, port and result.
- **AI edits you apply**: what you asked, what the agent said, and which files
  changed (+/- lines). Undoing a change is recorded too.

Press **Journal** (Ctrl+Shift+L) in the editor toolbar to read it newest first,
filter it by kind, and add your own notes; Ctrl+Enter adds the note, stamped
with the time and the git branch and commit. **Open file** opens `JOURNAL.md`
in the editor, where you can write anything; ECC only adds to the end, and it
never rewrites an entry you have changed. Paths are written relative to the
folder (or with your home folder as `~`), so the file carries nothing specific
to your PC. Each kind of automatic entry, and the file name, can be switched in
the settings (`journal.record_builds`, `journal.record_uploads`,
`journal.record_ai_edits`, `journal.file_name`).

## License

MIT
