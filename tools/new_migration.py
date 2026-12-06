"""Generate an Alembic migration for model changes.

Usage (from the repository root):

    python tools/new_migration.py "add due date to tasks"

Builds a throwaway database at the current migration head, compares it with
``ecc.data.models``, and writes the difference as a new file under
``src/ecc/data/migrations/versions/``.  Your real ECC database is never
touched.  Always read the generated file before committing it.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

from ecc.data.db import Database  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print('usage: python tools/new_migration.py "describe the change"', file=sys.stderr)
        return 2
    message = sys.argv[1].strip()

    migrations = ROOT / "src" / "ecc" / "data" / "migrations"
    with tempfile.TemporaryDirectory(prefix="ecc-migration-") as tmp:
        db = Database(Path(tmp) / "head.db")
        config = Config(str(migrations / "alembic.ini"))
        config.set_main_option("script_location", str(migrations))
        config.set_main_option("sqlalchemy.url", db.url)
        config.attributes["configure_logger"] = False

        command.upgrade(config, "head")
        script = command.revision(config, message=message, autogenerate=True)
        db.dispose()

    path = getattr(script, "path", None)
    print(f"created: {path}" if path else "created a new revision")
    print("Review it, then run: python -m pytest tests/test_data.py -k migrations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
