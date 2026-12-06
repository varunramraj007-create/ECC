"""Database service: inspection, integrity, backup and maintenance.

Wraps :class:`~ecc.data.db.Database` plus the backup/migration helpers so the
Database module has one headless API.  No Qt widgets here.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ecc.core.errors import ECCError, StorageError
from ecc.core.events import EventBus
from ecc.core.logging_setup import get_logger
from ecc.data.backup import (
    BackupInfo,
    backup_database,
    export_snapshot,
    list_backups,
    prune_backups,
    restore_database,
    verify_backup,
)
from ecc.data.migrations import current_revision, ensure_schema
from ecc.data.models import Base

_log = get_logger(__name__)


class DatabaseService:
    """Database inspection and maintenance backend."""

    name = "database"

    def __init__(self, container: Any = None, events: EventBus | None = None) -> None:
        self.container = container
        self.events = events or EventBus()
        self._raw: Any = None

    @property
    def database(self) -> Any:
        """The raw :class:`~ecc.data.db.Database`.

        The registry installs this service under ``"database"``, shadowing
        whatever raw object the bootstrap registered first - so the raw object
        is captured from the container at registration time (see
        :mod:`ecc.modules.database`), falling back to the process default.
        """
        if self._raw is not None:
            return self._raw
        from ecc.data.db import db as default_db

        return default_db

    # ------------------------------------------------- Database passthroughs
    # Services look up ``container.get("database")`` and call ``.session()``
    # on whatever they get.  These proxies keep that working whether the
    # lookup returns the raw Database (bootstrap order) or this service
    # (after the module registry runs).
    def session(self) -> Any:
        return self.database.session()

    def session_factory(self) -> Any:
        return self.database.session_factory()

    @property
    def engine(self) -> Any:
        return self.database.engine

    def start(self) -> None:
        try:
            ensure_schema(self.database)
        except ECCError as exc:
            _log.warning("database.schema_failed error=%s", exc)

    def stop(self) -> None:
        pass

    # ---------------------------------------------------------------- inspect
    def stats(self) -> dict[str, Any]:
        return self.database.stats()

    def tables(self) -> list[dict[str, Any]]:
        """Name, row count, columns and indexes per table."""
        database = self.database
        inspector = sa_inspect(database.engine)
        names = inspector.get_table_names()
        counts = database.stats().get("row_counts", {})
        return [
            {
                "name": name,
                "rows": counts.get(name, -1),
                "columns": [c["name"] for c in inspector.get_columns(name)],
                "indexes": [i["name"] for i in inspector.get_indexes(name)],
                "foreign_keys": len(inspector.get_foreign_keys(name)),
            }
            for name in sorted(names)
        ]

    def columns(self, table: str) -> list[dict[str, Any]]:
        inspector = sa_inspect(self.database.engine)
        return [
            {"name": c["name"], "type": str(c["type"]), "nullable": c.get("nullable", True)}
            for c in inspector.get_columns(table)
        ]

    def rows(self, table: str, *, limit: int = 200, offset: int = 0) -> dict[str, Any]:
        """One page of rows plus the total count.  Binary cells are elided."""
        database = self.database
        names = sa_inspect(database.engine).get_table_names()
        if table not in names:
            raise StorageError(f"No such table: {table!r}", table=table)
        with database.engine.connect() as conn:
            total = int(conn.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar() or 0)  # noqa: S608
            raw = conn.execute(
                text(f'SELECT * FROM "{table}" LIMIT :limit OFFSET :offset'),  # noqa: S608
                {"limit": max(limit, 1), "offset": max(offset, 0)},
            ).mappings().all()
        return {
            "table": table,
            "total": total,
            "offset": offset,
            "limit": limit,
            "rows": [_jsonable(dict(r)) for r in raw],
        }

    def query(self, sql: str, *, limit: int = 200) -> dict[str, Any]:
        """Run a read-only SELECT.  Anything else is refused."""
        cleaned = sql.strip().rstrip(";")
        first = cleaned.split(None, 1)[0].upper() if cleaned.split() else ""
        if first not in ("SELECT", "WITH", "EXPLAIN", "PRAGMA"):
            raise StorageError(
                "Only read-only queries are allowed (SELECT/WITH/EXPLAIN/PRAGMA)",
                statement=cleaned[:120],
            )
        started = time.time()
        try:
            with self.database.engine.connect() as conn:
                cursor = conn.execute(text(cleaned))  # noqa: S608 - user-confirmed, read-only
                columns = list(cursor.keys())
                raw = cursor.fetchmany(limit)
        except SQLAlchemyError as exc:
            raise StorageError(f"Query failed: {exc}", statement=cleaned[:200]) from exc
        return {
            "columns": columns,
            "rows": [_jsonable(dict(zip(columns, r, strict=True))) for r in raw],
            "truncated": len(raw) >= limit,
            "duration_ms": (time.time() - started) * 1000,
        }

    def schema_models(self) -> list[dict[str, Any]]:
        """ORM model inventory for the schema viewer."""
        from ecc.data import models as model_module

        names = getattr(model_module, "ALL_MODELS", None) or [
            mapper.class_ for mapper in Base.registry.mappers
        ]
        out = []
        for model in names:
            table = getattr(model, "__table__", None)
            if table is None:
                continue
            out.append(
                {
                    "model": getattr(model, "__name__", str(model)),
                    "table": table.name,
                    "columns": [c.name for c in table.columns],
                }
            )
        return sorted(out, key=lambda m: m["table"])

    # ---------------------------------------------------------------- health
    def integrity_check(self) -> dict[str, Any]:
        ok, problems = self.database.integrity_check()
        fk = self.database.foreign_key_check()
        return {"ok": ok and not fk, "problems": problems, "foreign_key_violations": fk}

    def revision(self) -> str:
        return current_revision(self.database)

    def migrate(self) -> str:
        return ensure_schema(self.database)

    def vacuum(self) -> None:
        self.database.vacuum()

    # ---------------------------------------------------------------- backup
    def backup(self, *, label: str = "manual") -> dict[str, Any]:
        info = backup_database(self.database, label=label)
        return self._backup_dict(info)

    def backups(self) -> list[dict[str, Any]]:
        return [self._backup_dict(info) for info in list_backups()]

    def verify(self, path: str | Path) -> dict[str, Any]:
        ok, problems = verify_backup(Path(path))
        return {"ok": ok, "problems": problems, "path": str(path)}

    def restore(self, path: str | Path) -> dict[str, Any]:
        safety = restore_database(self.database, Path(path), confirm=True)
        ensure_schema(self.database)
        return {"restored": str(path), "safety_copy": str(safety)}

    def prune(self, keep: int = 10) -> list[str]:
        return [str(p) for p in prune_backups(keep)]

    def export_snapshot(self, destination: str | Path) -> str:
        return str(export_snapshot(self.database, Path(destination)))

    @staticmethod
    def _backup_dict(info: BackupInfo) -> dict[str, Any]:
        return {
            "path": str(info.path),
            "size_bytes": info.size_bytes,
            "created_at": info.created_at,
            "kind": info.kind,
            "verified": info.verified,
        }


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in row.items():
        if isinstance(value, (bytes, bytearray, memoryview)):
            out[key] = f"<{len(value)} bytes>"
        else:
            out[key] = value
    return out


__all__ = ["DatabaseService"]
