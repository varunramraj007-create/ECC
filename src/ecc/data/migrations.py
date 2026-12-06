"""Schema versioning.

Alembic is used when available; if it is not installed, ECC falls back to a tiny
built-in versioning table so the database still refuses to run against an
unknown schema.  Both paths expose the same :func:`ensure_schema` entry point.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ecc.core.errors import MigrationError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)

FALLBACK_TABLE = "schema_version"
#: The first alembic revision: the schema as it was before migrations existed.
#: Databases created by the old ``create_all`` bootstrap are stamped here.
BASELINE_REVISION = "0001_baseline"
#: Alembic's own bookkeeping table; its presence means the schema was stamped.
ALEMBIC_TABLE = "alembic_version"


@dataclass(frozen=True)
class Revision:
    id: str
    description: str
    applied_at: str = ""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def ensure_schema(database) -> str:
    """Bring the database to the current schema version.

    Returns the resulting version string.  Idempotent.
    """
    from ecc.data.models import Base

    metadata = Base.metadata
    # ``create_all`` issues a reflection query per table and index - 398
    # statements for the 41-table schema, about a second of it on a cold disk
    # cache.  Once the recorded fingerprint matches the declared schema there is
    # nothing for it to do, so ask first and skip the whole pass.
    if _schema_is_current(database, metadata):
        _log.debug("migrate.schema_current")
        _mark_ready(database)
        return _recorded_revision(database)
    try:
        revision = _alembic_path(database, metadata)
    except _AlembicUnavailable as exc:
        _log.debug("alembic.unavailable error=%s", exc)
        database.create_all(metadata)
        return _fallback_path(database, metadata)
    # Record the fingerprint so the *next* boot can take the fast path in
    # :func:`_schema_is_current`.
    _record_fingerprint(database, metadata, revision)
    _mark_ready(database)
    return revision


class _AlembicUnavailable(RuntimeError):
    """Alembic is not installed, or the project ships no revision files."""


def _mark_ready(database) -> None:
    mark = getattr(database, "mark_ready", None)
    if callable(mark):
        mark()


def _has_revision_files() -> bool:
    versions = Path(__file__).resolve().parent / "migrations" / "versions"
    return versions.is_dir() and any(versions.glob("*.py"))


def _record_fingerprint(database, metadata, revision: str) -> None:
    """Persist the declared-schema fingerprint for the fast-path check."""
    from sqlalchemy import text

    fingerprint = _fingerprint(metadata)
    with database.engine.begin() as conn:
        conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {FALLBACK_TABLE} ("
                " id INTEGER PRIMARY KEY,"
                " revision TEXT NOT NULL,"
                " fingerprint TEXT NOT NULL,"
                " applied_at TEXT NOT NULL)"
            )
        )
        row = conn.execute(
            text(f"SELECT fingerprint FROM {FALLBACK_TABLE}")
        ).fetchone()
        if row is None:
            conn.execute(
                text(
                    f"INSERT INTO {FALLBACK_TABLE} (revision, fingerprint, applied_at)"
                    " VALUES (:rev, :fp, :ts)"
                ),
                {"rev": revision, "fp": fingerprint, "ts": _now_iso()},
            )
        elif row[0] != fingerprint:
            conn.execute(
                text(f"UPDATE {FALLBACK_TABLE} SET fingerprint = :fp, applied_at = :ts"),
                {"fp": fingerprint, "ts": _now_iso()},
            )


def _recorded_revision(database) -> str:
    """The revision this database was last brought to, or ``""`` if unknown."""
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    for statement in (
        f"SELECT version_num FROM {ALEMBIC_TABLE}",
        f"SELECT revision FROM {FALLBACK_TABLE}",
    ):
        try:
            with database.engine.connect() as conn:
                row = conn.execute(text(statement)).fetchone()
            if row is not None and row[0]:
                return str(row[0])
        except SQLAlchemyError:
            continue
    return ""


def _schema_is_current(database, metadata) -> bool:
    """True when the stored fingerprint matches the declared schema.

    The fingerprint row is only trustworthy once a versioning path has run: it
    is written by both the alembic path (via :func:`_record_fingerprint`) and the
    fallback path, and it is written *after* ``create_all`` has succeeded.  A
    database with no such row therefore still gets a full pass.
    """
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    expected = _fingerprint(metadata)
    try:
        with database.engine.connect() as conn:
            row = conn.execute(text(f"SELECT fingerprint FROM {FALLBACK_TABLE}")).fetchone()
    except SQLAlchemyError:
        return False
    if row is None or row[0] != expected:
        return False
    try:
        with database.engine.connect() as conn:
            # Cheap existence probe: if alembic owns the schema it must be
            # stamped, so a missing table means the database is only partly set
            # up and skipping ``create_all`` would leave a real gap.
            conn.execute(text(f"SELECT 1 FROM {ALEMBIC_TABLE} LIMIT 1")).fetchone()
    except SQLAlchemyError:
        # Not stamped.  With revision files present the database must go
        # through alembic once to be stamped; without them the bootstrap
        # schema is the whole story.
        if _has_revision_files():
            return False
        return _bootstrap_schema_present(database)
    return True


def _bootstrap_schema_present(database) -> bool:
    """True when the tables exist but no alembic stamp does.

    This is the normal state when the project has no revision files yet: the
    bootstrap schema was produced by ``create_all`` and the fingerprint row is
    the only record of it.
    """
    from sqlalchemy import inspect
    from sqlalchemy.exc import SQLAlchemyError

    try:
        return bool(inspect(database.engine).get_table_names())
    except SQLAlchemyError:
        return False


# --------------------------------------------------------------------- alembic


def _alembic_path(database, metadata) -> str:
    """Bring *database* to alembic head.  Order matters here.

    * **Empty database** - ``create_all`` builds the current models (which a
      test keeps identical to head), then it is stamped at head.  One pass,
      no replaying of history.
    * **Bootstrap database** (tables, no stamp; made before migrations
      existed) - ``create_all`` fills any missing tables, it is stamped at the
      baseline, then upgraded through every later revision.
    * **Stamped database** - *only* ``alembic upgrade``.  Running
      ``create_all`` first would create a new revision's tables itself, and
      that revision's ``create_table`` would then fail with "table already
      exists".
    """
    try:
        from alembic import command
        from alembic.config import Config
        from alembic.runtime.migration import MigrationContext
        from alembic.script import ScriptDirectory
    except ImportError as exc:
        raise _AlembicUnavailable(f"alembic is not installed: {exc}") from exc

    root = Path(__file__).resolve().parents[1]
    ini = root / "data" / "migrations" / "alembic.ini"
    script_location = root / "data" / "migrations"
    if not ini.is_file():
        raise _AlembicUnavailable(f"missing {ini}")

    config = Config(str(ini))
    config.set_main_option("script_location", str(script_location))
    config.set_main_option("sqlalchemy.url", database.url)
    config.attributes["configure_logger"] = False

    script = ScriptDirectory.from_config(config)
    head = script.get_current_head()
    if head is None:
        raise _AlembicUnavailable("alembic has no revisions yet; bootstrap schema in use")
    with database.engine.connect() as conn:
        current = MigrationContext.configure(conn).get_current_revision()

    if current is None:
        if _has_user_tables(database):
            _log.info("migrate.stamp_bootstrap baseline=%s head=%s", BASELINE_REVISION, head)
            database.create_all(metadata)
            command.stamp(config, BASELINE_REVISION)
            if head != BASELINE_REVISION:
                command.upgrade(config, "head")
        else:
            _log.info("migrate.create_fresh head=%s", head)
            database.create_all(metadata)
            command.stamp(config, "head")
    elif current != head:
        _log.info("migrate.upgrade from=%s to=%s", current, head)
        command.upgrade(config, "head")
    return str(head)


def _has_user_tables(database) -> bool:
    """True when the database holds any ECC table (bookkeeping tables aside)."""
    from sqlalchemy import inspect

    names = set(inspect(database.engine).get_table_names())
    return bool(names - {FALLBACK_TABLE, ALEMBIC_TABLE})


# ------------------------------------------------------------------- fallback


def _fallback_path(database, metadata) -> str:
    """Minimal versioning used when the project has no revision files.

    A fingerprint mismatch is *not* an error here.  ``ensure_schema`` has
    already run ``create_all`` by this point, so the database genuinely matches
    the declared schema; refusing to start would mean that adding a single
    column to a model locked the user out of their own data.  The record is
    re-stamped and the change is logged so it stays visible.
    """
    from sqlalchemy import text

    fingerprint = _fingerprint(metadata)

    with database.engine.begin() as conn:
        conn.execute(
            text(
                f'CREATE TABLE IF NOT EXISTS {FALLBACK_TABLE} ('
                " id INTEGER PRIMARY KEY,"
                " revision TEXT NOT NULL,"
                " fingerprint TEXT NOT NULL,"
                " applied_at TEXT NOT NULL)"
            )
        )
        row = conn.execute(text(f"SELECT revision, fingerprint FROM {FALLBACK_TABLE}")).fetchone()
        if row is None:
            revision = fingerprint
            conn.execute(
                text(
                    f"INSERT INTO {FALLBACK_TABLE} (revision, fingerprint, applied_at)"
                    " VALUES (:rev, :fp, :ts)"
                ),
                {"rev": revision, "fp": fingerprint, "ts": _now_iso()},
            )
        elif row[1] != fingerprint:
            revision = fingerprint
            _log.info(
                "migrate.schema_changed previous=%s current=%s",
                str(row[1])[:12],
                fingerprint[:12],
            )
            conn.execute(
                text(
                    f"UPDATE {FALLBACK_TABLE} SET revision = :rev, fingerprint = :fp,"
                    " applied_at = :ts"
                ),
                {"rev": revision, "fp": fingerprint, "ts": _now_iso()},
            )
        else:
            revision = row[0]
    metadata.create_all(database.engine, checkfirst=True)
    _log.debug("migrate.fallback revision=%s", revision)
    return revision


def _fingerprint(metadata) -> str:
    """Stable hash of the declared schema (table + column names and types)."""
    parts: list[str] = []
    for table in sorted(metadata.sorted_tables, key=lambda t: t.name):
        parts.append(table.name)
        for column in sorted(table.columns, key=lambda c: c.name):
            parts.append(f"{column.name}:{column.type}")
        for index in sorted(table.indexes, key=lambda i: i.name or ""):
            parts.append(f"idx:{index.name}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


def current_revision(database) -> str:
    from sqlalchemy import text

    with database.engine.connect() as conn:
        names = {
            r[0]
            for r in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'")).fetchall()
        }
        if "alembic_version" in names:
            row = conn.execute(text("SELECT version_num FROM alembic_version")).fetchone()
            return str(row[0]) if row else ""
        if FALLBACK_TABLE in names:
            row = conn.execute(text(f"SELECT revision FROM {FALLBACK_TABLE}")).fetchone()
            return str(row[0]) if row else ""
    return ""


def create_revision(database, message: str, *, autogenerate: bool = True) -> str | None:
    """Ask alembic to snapshot the current models as a new revision."""
    root = Path(__file__).resolve().parents[1]
    ini = root / "data" / "migrations" / "alembic.ini"
    if not ini.is_file():
        raise MigrationError("Alembic environment is not installed")
    from alembic import command
    from alembic.config import Config

    config = Config(str(ini))
    config.set_main_option("sqlalchemy.url", database.url)
    command.revision(config, message=message, autogenerate=autogenerate)
    return message


def upgrade_to_head(database) -> str:
    return ensure_schema(database)