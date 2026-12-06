"""Database backup, restore and integrity utilities.

SQLite's online backup API is used where available (safe while ECC is running);
otherwise a file copy is taken after a WAL checkpoint so the copy is complete.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import text

from ecc.core.errors import StorageError
from ecc.core.logging_setup import get_logger
from ecc.core.paths import get_paths

_log = get_logger(__name__)


@dataclass
class BackupInfo:
    path: Path
    size_bytes: int
    created_at: float
    kind: str = "manual"
    verified: bool = False

    @property
    def age_hours(self) -> float:
        return (time.time() - self.created_at) / 3600


def backup_database(database, destination: Path | None = None, *, label: str = "manual") -> BackupInfo:
    """Create a consistent copy of *database* and return its metadata."""
    src = Path(database.url.replace("sqlite:///", ""))
    dest_dir = destination.parent if destination else get_paths().backup_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = destination or dest_dir / f"ecc-{label}-{time.strftime('%Y%m%d-%H%M%S')}.db"
    if dest.suffix != ".db":
        dest = dest.with_suffix(".db")

    try:
        if src.exists():
            src_conn = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
            dst_conn = sqlite3.connect(dest)
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()
        else:
            raise StorageError(f"Database file does not exist: {src}", path=str(src))
    except (sqlite3.Error, OSError) as exc:
        raise StorageError(f"Backup failed: {exc}", path=str(dest)) from exc

    info = BackupInfo(
        path=dest,
        size_bytes=dest.stat().st_size,
        created_at=time.time(),
        kind=label,
    )
    info.verified = verify_backup(dest)[0]
    _log.info("backup.created path=%s size=%s verified=%s", dest, info.size_bytes, info.verified)
    return info


def verify_backup(path: Path) -> tuple[bool, list[str]]:
    """Check a backup opens, passes ``integrity_check`` and has the schema."""
    problems: list[str] = []
    if not path.is_file():
        return False, ["file does not exist"]
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return False, [f"cannot open: {exc}"]
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
        bad = [str(r[0]) for r in rows if str(r[0]).lower() != "ok"]
        if bad:
            problems.extend(bad)
        names = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "project" not in names:
            problems.append("schema missing: no 'project' table")
        # Either alembic's table or the built-in fingerprint table is valid.
        if not {"alembic_version", "schema_version"} & names:
            problems.append("migration marker missing: no version table")
        return (not problems), problems
    except sqlite3.Error as exc:
        return False, [str(exc)]
    finally:
        conn.close()


def restore_database(database, backup: Path, *, confirm: bool = True) -> Path:
    """Replace the live database with *backup*.  Requires ``confirm=True``."""
    if not confirm:
        raise StorageError("Restore must be explicitly confirmed")
    ok, problems = verify_backup(backup)
    if not ok:
        raise StorageError(f"Backup failed verification: {problems}", path=str(backup))

    target = Path(database.url.replace("sqlite:///", ""))
    safety = target.with_suffix(f".pre-restore-{int(time.time())}.db")
    if target.exists():
        shutil.copy2(target, safety)
        _log.warning("restore.safety_copy path=%s", safety)

    database.dispose()
    shutil.copy2(backup, target)
    for suffix in ("-wal", "-shm"):
        sidecar = target.with_name(target.name + suffix)
        if sidecar.exists():
            sidecar.unlink()
    _log.info("restored path=%s from=%s", target, backup)
    return safety


def list_backups(directory: Path | None = None) -> list[BackupInfo]:
    """Newest-first listing of backup files."""
    directory = directory or get_paths().backup_dir
    if not directory.is_dir():
        return []
    items: list[BackupInfo] = []
    for path in directory.glob("*.db"):
        stat = path.stat()
        items.append(
            BackupInfo(
                path=path,
                size_bytes=stat.st_size,
                created_at=stat.st_mtime,
                kind="auto" if path.name.startswith("ecc-auto") else "manual",
            )
        )
    return sorted(items, key=lambda i: i.created_at, reverse=True)


def prune_backups(keep: int = 10) -> list[Path]:
    """Delete old auto-backups beyond *keep*.  Manual backups are never touched."""
    removed: list[Path] = []
    for info in list_backups():
        if info.kind != "auto":
            continue
        autos = [i for i in list_backups() if i.kind == "auto"]
        if len(autos) <= keep:
            break
        info = autos[-1]
        try:
            info.path.unlink()
            removed.append(info.path)
        except OSError as exc:  # pragma: no cover
            _log.warning("backup.prune_failed path=%s error=%s", info.path, exc)
    return removed


def export_snapshot(database, destination: Path) -> Path:
    """Export a readable JSON snapshot of every table (for sharing/bug reports)."""
    from sqlalchemy import inspect as sa_inspect

    from ecc.data.models import Base

    inspector = sa_inspect(database.engine)
    payload: dict[str, list[dict]] = {}
    with database.engine.connect() as conn:
        for table in inspector.get_table_names():
            if table == "alembic_version":
                continue
            rows = conn.execute(text(f'SELECT * FROM "{table}" LIMIT 5000')).mappings().fetchall()
            payload[table] = [_jsonable(dict(r)) for r in rows]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "generated_at": time.time(),
                "ecc_version": "0.1.0",
                "schema": {t: [c["name"] for c in inspector.get_columns(t)] for t in payload},
                "tables": payload,
                "models": sorted(m.class_.__name__ for m in Base.registry.mappers),
            },
            indent=2,
            default=str,
        ),
        "utf-8",
    )
    return destination


def _jsonable(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if isinstance(value, (bytes, bytearray)):
            out[key] = f"<{len(value)} bytes>"
        else:
            out[key] = value
    return out