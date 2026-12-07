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

## License

MIT
