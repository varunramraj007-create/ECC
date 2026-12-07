"""Turn on ECC's git hooks for this clone.

    python tools/install_hooks.py

Points git at ``tools/hooks`` so ``pre-push`` runs ``check_secrets.py`` before
anything leaves this machine.  Safe to run again.  The setting is local to this
clone (it is not pushed), so every person who clones the project runs it once.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOKS = "tools/hooks"


def main() -> int:
    if not (ROOT / HOOKS / "pre-push").is_file():
        print(f"{HOOKS}/pre-push is missing", file=sys.stderr)
        return 1
    result = subprocess.run(
        ["git", "config", "core.hooksPath", HOOKS], cwd=ROOT, capture_output=True, text=True
    )
    if result.returncode:
        print(result.stderr.strip() or "git config failed", file=sys.stderr)
        return 1
    # Git for Windows ignores the executable bit, but Linux and macOS clones need it.
    subprocess.run(
        ["git", "update-index", "--chmod=+x", f"{HOOKS}/pre-push"], cwd=ROOT, capture_output=True
    )
    print(f"Hooks installed: git now runs {HOOKS}/pre-push before every push.")
    print("It blocks pushes that contain this device's router address/key or key-shaped secrets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
