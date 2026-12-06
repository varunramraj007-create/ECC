"""Engine, session factory and lifecycle for the local SQLite database.

SQLite is the default store.  It is configured for correctness over raw
speed:

* ``PRAGMA foreign_keys=ON``  - referential integrity is enforced
* ``WAL`` journal mode        - readers never block the writer
* ``busy_timeout``            - concurrent UI/worker writes wait instead of
  failing with "database is locked"
* ``synchronous=NORMAL``      - safe with WAL, noticeably faster than FULL

The engine is exposed as a single :data:`db` singleton so the whole process
shares one connection pool.  Tests create their own :class:`Database` against a
temporary file instead.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from ecc.core.errors import StorageError
from ecc.core.logging_setup import get_logger
from ecc.core.paths import get_paths

_log = get_logger(__name__)


class Database:
    """Owns the engine + sessionmaker for one database file."""

    def __init__(
        self,
        url: str | Path,
        *,
        echo: bool = False,
        pool_size: int = 5,
        timeout: float = 30.0,
        enable_wal: bool = True,
    ) -> None:
        self.url = f"sqlite:///{Path(url).as_posix()}" if not str(url).startswith("sqlite") else str(url)
        self._echo = echo
        self._enable_wal = enable_wal
        self._lock = threading.RLock()
        self._ready = False
        connect_args: dict[str, Any] = {
            "check_same_thread": False,
            "timeout": timeout,
            "detect_types": sqlite3.PARSE_DECLTYPES,
        }
        self._engine: Engine = create_engine(
            self.url,
            echo=echo,
            future=True,
            connect_args=connect_args,
            pool_pre_ping=True,
        )
        if self._engine.url.get_backend_name() == "sqlite":
            event.listen(self._engine, "connect", self._on_connect)
        self._session_factory = sessionmaker(
            bind=self._engine, expire_on_commit=False, class_=Session, future=True
        )

    # ---------------------------------------------------------------- setup
    @staticmethod
    def _on_connect(dbapi_connection: Any, _record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=15000")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.close()

    def configure_journal(self) -> str:
        """Enable WAL where possible; returns the resulting journal mode."""
        if self._engine.url.get_backend_name() != "sqlite":
            return "n/a"
        with self._engine.connect() as conn:
            if self._enable_wal:
                try:
                    conn.exec_driver_sql("PRAGMA journal_mode=WAL")
                except OperationalError as exc:  # e.g. network shares
                    _log.warning("wal_unavailable error=%s", exc)
            mode = conn.exec_driver_sql("PRAGMA journal_mode").scalar()
        return str(mode)

    def create_all(self, metadata: Any) -> None:
        metadata.create_all(self._engine, checkfirst=True)
        self._ready = True
        _log.info("schema_created url=%s", self.url)

    def mark_ready(self) -> None:
        """Record that the schema is in place (set by ``ensure_schema``)."""
        self._ready = True

    def drop_all(self, metadata: Any) -> None:  # pragma: no cover - destructive, tests only
        metadata.drop_all(self._engine)
        self._ready = False

    # -------------------------------------------------------------- sessions
    @contextmanager
    def session(self) -> Iterator[Session]:
        """Transactional scope: commit on success, rollback on error."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise StorageError(
                f"Integrity constraint violated: {_friendly_integrity(exc)}", original=str(exc.orig)
            ) from exc
        except SQLAlchemyError as exc:
            session.rollback()
            raise StorageError(f"Database error: {exc}") from exc
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def session_factory(self) -> sessionmaker[Session]:
        return self._session_factory

    @property
    def engine(self) -> Engine:
        return self._engine

    @property
    def is_ready(self) -> bool:
        return self._ready

    # ---------------------------------------------------------------- health
    def integrity_check(self) -> tuple[bool, list[str]]:
        """Run ``PRAGMA integrity_check``; returns ``(ok, problems)``."""
        if self._engine.url.get_backend_name() != "sqlite":
            return True, []
        with self._engine.connect() as conn:
            rows = conn.exec_driver_sql("PRAGMA integrity_check").fetchall()
        problems = [str(r[0]) for r in rows if str(r[0]).lower() != "ok"]
        return (not problems), problems

    def foreign_key_check(self) -> list[str]:
        if self._engine.url.get_backend_name() != "sqlite":
            return []
        with self._engine.connect() as conn:
            rows = conn.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
        return [str(tuple(r)) for r in rows]

    def vacuum(self) -> None:
        if self._engine.url.get_backend_name() == "sqlite":
            with self._engine.connect() as conn:
                conn.exec_driver_sql("VACUUM")

    def stats(self) -> dict[str, Any]:
        """Table/row/column counts and on-disk size, for the Database view."""
        inspector = inspect(self._engine)
        tables = inspector.get_table_names()
        counts: dict[str, int] = {}
        with self._engine.connect() as conn:
            for table in tables:
                try:
                    counts[table] = int(
                        conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar() or 0  # noqa: S608
                    )
                except SQLAlchemyError:
                    counts[table] = -1
        page_count = page_size = 0
        if self._engine.url.get_backend_name() == "sqlite":
            with self._engine.connect() as conn:
                page_count = int(conn.exec_driver_sql("PRAGMA page_count").scalar() or 0)
                page_size = int(conn.exec_driver_sql("PRAGMA page_size").scalar() or 0)
        return {
            "database": self.url,
            "tables": tables,
            "row_counts": counts,
            "size_bytes": page_count * page_size,
            "indexes": sum(len(inspector.get_indexes(t)) for t in tables),
            "foreign_keys": sum(len(inspector.get_foreign_keys(t)) for t in tables),
        }

    def dispose(self) -> None:
        with self._lock:
            self._engine.dispose()


def _friendly_integrity(exc: IntegrityError) -> str:
    """Turn SQLite's ``UNIQUE constraint failed: x.y`` into an actionable hint."""
    raw = str(getattr(exc, "orig", exc))
    if "UNIQUE constraint failed" in raw:
        return f"{raw}. A record with these unique values already exists."
    if "FOREIGN KEY constraint failed" in raw:
        return f"{raw}. The referenced row is missing or still in use."
    if "NOT NULL constraint failed" in raw:
        return f"{raw}. A required field was left empty."
    return raw


def create_default_database() -> Database:
    """Create (and prepare) the database at the configured ECC location."""
    path = get_paths().database_file
    path.parent.mkdir(parents=True, exist_ok=True)
    database = Database(path)
    journal = database.configure_journal()
    _log.debug("database.ready path=%s journal=%s", path, journal)
    return database


_default_db: Database | None = None
_default_lock = threading.Lock()


def __getattr__(name: str) -> Any:
    """Create the process-wide ``db`` on first use, not at import time.

    ``from ecc.data.db import db`` used to open (and configure) the database at
    the real user location as a side effect of *importing* this module - before
    tests had a chance to point ``ECC_HOME`` elsewhere, and before the app had
    parsed ``--profile``.  PEP 562 module ``__getattr__`` keeps that import
    statement working while deferring the work until something needs it.
    """
    global _default_db
    if name == "db":
        with _default_lock:
            if _default_db is None:
                _default_db = create_default_database()
        return _default_db
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")