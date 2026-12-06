"""Optional numpy / OpenCV imports, availability flags and install hints."""

from __future__ import annotations

from typing import Any

from ecc.core.errors import VisionError
from ecc.core.logging_setup import get_logger

_log = get_logger(__name__)


try:  # pragma: no cover - depends on the install
    import numpy as np
except Exception as exc:  # noqa: BLE001
    np = None  # type: ignore[assignment]
    _log.debug("vision.numpy_unavailable error=%s", exc)


try:  # pragma: no cover - depends on the install
    import cv2
except Exception as exc:  # noqa: BLE001
    cv2 = None  # type: ignore[assignment]
    _log.debug("vision.cv2_unavailable error=%s", exc)


#: True when numpy could be imported.
HAVE_NUMPY = np is not None


#: True when OpenCV could be imported.
HAVE_CV2 = cv2 is not None


_NUMPY_HINT = (
    "numpy is required for this - install it with `pip install numpy` "
    "(it usually arrives with opencv-python, e.g. `pip install opencv-python`)"
)


_CV2_HINT = (
    "OpenCV is required for this step - install it with `pip install opencv-python`. "
    "Grayscale, threshold, brightness/contrast and geometry work without it."
)


_TESSERACT_HINT = (
    "tesseract is not installed or not on PATH. Install the Tesseract OCR engine "
    "(Windows: https://github.com/UB-Mannheim/tesseract/wiki, "
    "Debian/Ubuntu: `sudo apt install tesseract-ocr`, macOS: `brew install tesseract`) "
    "and, on Windows, set vision.tesseract_cmd in settings."
)


_EASYOCR_HINT = "easyocr is not installed - `pip install easyocr` (it pulls torch, ~2GB)"


def require_numpy(feature: str = "this feature") -> Any:
    """Return the numpy module or raise :class:`VisionError` with an install hint."""
    if np is None:
        raise VisionError(_NUMPY_HINT, reason="numpy_missing", feature=feature)
    return np


def require_cv2(feature: str = "this feature") -> Any:
    """Return the cv2 module or raise :class:`VisionError` with an install hint."""
    if cv2 is None:
        raise VisionError(
            f"{_CV2_HINT} (needed for {feature})", reason="cv2_missing", feature=feature
        )
    return cv2


def have(framework: str) -> bool:
    """``have("cv2")`` / ``have("numpy")`` - availability without importing."""
    return {"cv2": HAVE_CV2, "opencv": HAVE_CV2, "numpy": HAVE_NUMPY}.get(
        framework.lower(), False
    )
