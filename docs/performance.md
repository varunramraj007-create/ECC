# Performance notes

Measured on the development machine (Windows, Python 3.14, PySide6, offscreen
platform) with `profile_boot.py`-style instrumentation.  Numbers are wall clock
and will differ on your hardware; the *shape* of the costs is what matters.

## The rule this document encodes

**Nothing slow may run on the GUI thread, and nothing slow may run before the
first pixel.**  Two separate mistakes produce almost every slowdown in this
app:

1. *Eager construction* - building a widget the user has not asked to see yet.
2. *Blocking I/O in a constructor* - a subprocess, a socket, or a filesystem
   walk inside `__init__`, where it freezes the window with no way out.

Both were present.  Fixing them took start-up from **17.8 s to ~2.3 s**.

## Start-up, before and after

| Phase | Before | After |
| --- | --- | --- |
| Import Qt + QApplication | 279 ms | 140 ms |
| Import packages, open DB, create schema | 1794 ms | ~40 ms (warm) |
| Register 15 services | 566 ms | 450 ms |
| **Build 15 views** | **14 520 ms** | **~520 ms (one view)** |
| Start services | 503 ms | 500 ms |
| **Time to first paint** | **17 814 ms** | **~2 300 ms** |
| Sum over all 15 first visits | 17 814 ms | ~2 300 ms |

The `import ecc.data + modules` and `create_all` rows collapse on a warm
database, which is the normal case after the first launch.

## What was actually slow, and why

### 1. All fifteen views built at start-up (14.5 s)

`MainWindow._build_views` constructed every module widget before showing the
window.  Constructing the AI view took 4.9 s, the monitor 3.7 s, settings
2.6 s - none of which the user was looking at.

**Fix:** views are built on first selection.  `ShellWidget` asks a
`view_provider` callback for a widget, caches it for the session, and shows a
"Loading …" placeholder while it builds.  After the window is up,
`MainWindow.warm_views()` pre-builds the remaining views **one per event-loop
turn** (120 ms apart), so the second and later visits are instantaneous without
paying 14 s before the user sees anything.

Consequence: `tests/test_ui.py` no longer asserts "all views exist"; it asserts
the opposite (only the shown module exists) and separately walks every module to
prove each one still builds.

### 2. Monitor: psutil in the constructor (3.7 s)

`MonitorWidget.__init__` called `_tick()` directly, which sampled metrics **and
called `psutil.process_iter` over every process on the machine**.  Worse, the
2 s `QTimer` re-ran the whole process walk on *every* tick, so it burned CPU
continuously for as long as the panel was open.

**Fix:** the first sample is deferred to `QTimer.singleShot(0, …)`, sampling runs
on a `Worker` so the GUI thread never blocks, and the process table refreshes
every third tick instead of every tick.  3352 ms -> 11 ms.

### 3. AI: a network probe on the GUI thread (3.7 s)

`AIWidget.__init__` -> `reload_providers()` -> `default_provider_name()` ->
`ProviderRegistry._usable()`.  For a **keyless** provider that means an HTTP
`GET /api/tags` against `localhost:11434` to ask "is Ollama running?".

On a machine where nothing is listening, that single probe measured **2.1 s** -
and httpx walks every resolved address, so a 0.75 s timeout took closer to 2 s
in practice.  It was being paid while the chat panel was being constructed.

**Fix, two parts:**

* `ProviderRegistry` caches each probe verdict for `USABLE_CACHE_TTL` (30 s) in
  `_usable_cache`, so selection is O(1) after the first answer.  A local server's
  liveness changes on a human timescale, so 30 s is short enough that starting
  Ollama is picked up almost immediately.
* The view populates the choosers from a `Worker` and paints first.
* `SettingsService.set_credential` / `delete_credential` publish
  `Topic.AI_CREDENTIALS_CHANGED`; `AIService` subscribes and calls
  `registry.invalidate()`.  So a newly entered key takes effect at once rather
  than after the TTL.  This goes through the event bus - neither module imports
  the other.

`LOCAL_PROBE_TIMEOUT` was lowered 1.5 s -> 0.75 s: loopback either answers in
single-digit milliseconds or is not there at all.

4913 ms -> 598 ms.

### 4. Settings: five subprocesses in the constructor (2.6 s)

`ToolsPanel.refresh()` called `SettingsService.tools()`, which fell back to
`detect_tools()` whenever the `tool_preference` table was empty - i.e. on every
first launch.  `detect_tools` runs `--version` per tool; `subprocess.run` alone
was 2.3 s of the 2.6 s, dominated by `CreateProcess` on Windows.

**Fix:** `tools()` now *only* reads the persisted survey and never probes.
`ToolsPanel` shows "Scanning for tools …" and runs the probe on a `Worker`; the
result is persisted, so every later launch reads it from SQLite.  `rescan=True`
is the only path that probes synchronously, and no widget uses it.

2789 ms -> 54 ms.

### 5. Terminal built twice, and it spawns a process (1.8 s)

Two separate costs:

* `BottomPanel` constructed its own `TerminalPanel` and `SerialMonitor`, so the
  terminal was built twice - once for the sidebar module, once for the bottom
  dock.  Now all five bottom tabs are placeholders that build on first
  activation.
* `TerminalPanel.__init__` called `new_session()`, which `CreateProcess`es a
  real shell.  Now the first session is opened from `showEvent` (with a
  `singleShot(0)` fallback), so the widget exists before the shell does and the
  panel shows "Starting shell …".

### 6. Schema: 398 SQL statements on every boot (1.3 s)

`ensure_schema` called `create_all(checkfirst=True)` unconditionally.  With 41
tables and 180 indexes that is 398 reflection statements - about a second on a
cold disk cache - even when there was nothing to do.

**Fix:** `ensure_schema` first calls `_schema_is_current`, which compares the
stored schema fingerprint against the declared one with two cheap queries.  Only
on a mismatch does it run the full `create_all` + stamp pass.  `LOCAL`-only
bootstraps are handled by `_bootstrap_schema_present`.

1256 ms -> 10 ms.

## A latent bug this uncovered

`_fallback_path` **raised `MigrationError`** whenever the recorded fingerprint
differed from the models.  Since `create_all` has already run by that point, the
database genuinely matched the schema - so the effect was that *adding one column
to any model locked the user out of their own database on next launch*.  It now
re-stamps the fingerprint and logs `migrate.schema_changed`.

## Also fixed while profiling

* `MainWindow.dispose()` iterated a window-local `self._views` dict that became
  empty when the cache moved into `ShellWidget`, so **no view was ever disposed**
  - leaking every view's bus subscriptions and worker threads.  Teardown now
  asks the shell.
* The View menu and the "Back up database now" action checked `"database" in
  self._views`, which was always false, so they silently did nothing.
* `ShellWidget._build` did not guard against a view provider raising.  Because
  builds are lazy, that path is reached from a sidebar click and from the warm
  timer - an uncaught exception there kills the event loop.  It is caught now,
  the module is marked unbuildable, and `MainWindow` is notified so the module
  disappears from the View menu and command palette.  A module that cannot be
  built now says so, instead of leaving "Loading ..." on screen forever.
* `ProviderRegistry._probe` only caught `ProviderError` around construction; a
  third-party factory raising anything else escaped provider selection.
* `default_provider()` documented `echo` as the guaranteed fallback but raised
  `ProviderError` when a registry was built with an explicit factory map that
  omitted it.
* `git.py` annotated with `Any` without importing it (latent - only
  `typing.get_type_hints()` would have raised), and the curl flag table in
  `explainer.py` listed `-L` twice.

## Three silent-failure bugs found by reading the logs

The dashboard and services use broad `except Exception` wrappers that return a
default.  That is the right call for resilience and the wrong one for
discoverability: three defects produced *no* visible error, only a DEBUG line.

1. **The `workspace` service was never registered.**  It is not in `MODULES`,
   and nothing else registered it, so `container.get("workspace")` was always
   `None`.  The Home dashboard's *Project* and *Recent Files* cards were
   therefore permanently empty.  Fixed by adding it to `MODULES` with a new
   `in_sidebar=False` flag and a derived `SIDEBAR` tuple - it provides a service
   without owning a sidebar row.
2. **`HomeService` passed a limit to two methods that take none.**
   `TasksService.overdue()` and `EmbeddedService.device_cards()` were called as
   `overdue(8)` and `device_cards(6)`, so both raised `TypeError` on every
   dashboard build and the cards were always blank.
3. **`SettingsService.tools()` fell back to a live probe** whenever the survey
   table was empty, i.e. on every first launch - five subprocesses inside a
   widget constructor (see above).

Tests now assert on the absence of `home.section_failed` log records rather than
on the shape of the data, because a blank card and a correct empty list look
identical otherwise.

## How to measure again

The scratch profilers used here were deleted deliberately - they were built to
answer specific questions and would rot.  To re-measure:

```powershell
# cold start, one process, offscreen
$env:QT_QPA_PLATFORM="offscreen"
python -X importtime -m ecc --project .   # import cost, sorted, at exit
```

For a phase breakdown, wrap the calls in `ecc/ui/app.py:build_app` with
`time.perf_counter()`.  The per-view build cost is already logged: set the log
level to `DEBUG` and read `shell.view_built id=<module> ms=<n>`.

## Rules for new modules

1. `service.py` may block - it is allowed to do slow work, off the GUI thread.
2. `view.py.__init__` must not spawn a process, open a socket, or walk the
   filesystem.  If the view needs one, do it from a `Worker` or `showEvent`.
3. Anything expensive and idempotent should be cached in the service, not
   recomputed per widget.
4. If a view is expensive to construct, the shell already handles laziness for
   you.  Do not try to make it cheap to work around it - fix the blocking I/O.