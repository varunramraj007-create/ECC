"""Engineering Command Center entry point (``ecc`` console script)."""

from __future__ import annotations

from ecc.ui.app import main

if __name__ == "__main__":  # pragma: no cover - exercised via `ecc`
    raise SystemExit(main())
