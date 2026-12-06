"""Cross cutting infrastructure for ECC.

Import rules (enforced by ``tests/test_architecture.py``):

* ``ecc.core`` must not import from ``ecc.modules`` or ``ecc.ui``.
* ``ecc.data`` may import ``ecc.core`` only.
* Services in ``ecc.modules`` may not import Qt widgets (``PySide6.QtWidgets``).
"""

from __future__ import annotations

__all__ = [
    "config",
    "errors",
    "events",
    "logging_setup",
    "paths",
    "services",
]