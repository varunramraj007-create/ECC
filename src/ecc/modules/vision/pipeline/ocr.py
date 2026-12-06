"""OCR backends (Tesseract, EasyOCR) and backend discovery."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from ecc.core.errors import OCRError

from ._deps import _EASYOCR_HINT, _TESSERACT_HINT
from .imaging import _cleanup, _image_to_path


class OCRBackend:
    """Base class for a text-recognition backend."""

    name: str = "ocr"

    @property
    def available(self) -> bool:  # noqa: D102
        return False

    def read(self, image: Any, language: str = "eng") -> tuple[str, list[dict[str, Any]], float]:
        """Return ``(text, word_boxes, confidence)``.

        Raises :class:`~ecc.core.errors.OCRError` with an install hint when the
        backend is not installed - never a bare ``ImportError``.
        """
        raise OCRError(f"{self.name} is not available", engine=self.name)


@dataclass
class TesseractOCR(OCRBackend):
    """Shells out to the ``tesseract`` binary.

    A subprocess rather than a Python binding: the Tesseract CLI is what most
    engineers already have installed, and ``pytesseract`` would only add an
    import-time dependency that the CLI path does not need.
    """

    command: str = ""
    timeout: float = 30.0
    psm: int = 3

    @property
    def name(self) -> str:  # noqa: D102
        return "tesseract"

    @property
    def available(self) -> bool:
        return bool(self._binary())

    def _binary(self) -> str | None:
        return self.command or shutil.which("tesseract") or None

    def read(self, image: Any, language: str = "eng") -> tuple[str, list[dict[str, Any]], float]:
        binary = self._binary()
        if binary is None:
            raise OCRError(_TESSERACT_HINT, engine="tesseract", reason="binary_missing")
        path = _image_to_path(image)
        try:
            # ``stdout`` makes tesseract write the recognised text to the pipe
            # and leaves no output file behind.
            proc = subprocess.run(  # noqa: S603 - argv list, never a shell string
                [binary, path, "stdout", "-l", language, "--psm", str(int(self.psm))],
                capture_output=True, text=True, timeout=self.timeout, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OCRError(f"Cannot run tesseract: {exc}", engine="tesseract") from exc
        finally:
            _cleanup(path)
        if proc.returncode != 0:
            detail = (proc.stderr or "").strip()[:400]
            raise OCRError(
                f"tesseract failed (exit {proc.returncode}). "
                + (detail or "Is the language pack installed? `tesseract --list-langs`"),
                engine="tesseract", exit_code=proc.returncode, stderr=detail,
            )
        text = (proc.stdout or "").strip()
        return text, [], 0.0


@dataclass
class EasyOCRBackend(OCRBackend):
    """EasyOCR when it is importable (it pulls in torch, so it is optional)."""

    languages: tuple[str, ...] = ("en",)

    @property
    def name(self) -> str:  # noqa: D102
        return "easyocr"

    @property
    def available(self) -> bool:
        return _easyocr_module() is not None

    def read(self, image: Any, language: str = "eng") -> tuple[str, list[dict[str, Any]], float]:
        module = _easyocr_module()
        if module is None:
            raise OCRError(_EASYOCR_HINT, engine="easyocr", reason="package_missing")
        import numpy as np_module  # noqa: PLC0415 - only needed on this path

        codes = [str(language)]
        try:
            reader = module.Reader(codes, gpu=False)
            result = reader.readtext(np_module.asarray(image), detail=1)
        except Exception as exc:  # noqa: BLE001 - easyocr raises many types
            raise OCRError(f"EasyOCR failed: {exc}", engine="easyocr") from exc
        text = "\n".join(str(item[1]) for item in result or [])
        boxes = [
            {"text": str(item[1]), "box": item[0], "confidence": float(item[2])}
            for item in result or []
        ]
        confidence = (
            sum(box["confidence"] for box in boxes) / len(boxes) if boxes else 0.0
        )
        return text, boxes, confidence


def _easyocr_module() -> Any:
    try:
        import easyocr  # noqa: PLC0415 - deliberately optional
    except Exception:  # noqa: BLE001 - easyocr is optional and may fail on import
        return None
    return easyocr


def ocr_available(command: str = "") -> bool:
    """True when *some* OCR engine can run (tesseract on PATH or easyocr installed)."""
    if shutil.which(command or "tesseract"):
        return True
    return _easyocr_module() is not None


def available_ocr_backends(command: str = "") -> list[str]:
    """Names of the OCR engines that are usable right now."""
    engines: list[str] = []
    if shutil.which(command or "tesseract"):
        engines.append("tesseract")
    if _easyocr_module() is not None:
        engines.append("easyocr")
    return engines


def make_ocr(preferred: str = "tesseract", command: str = "") -> OCRBackend:
    """Build an OCR backend by name, or the first available one.

    Raises :class:`~ecc.core.errors.OCRError` - with an install hint - when
    nothing is installed.
    """
    key = (preferred or "").strip().lower()
    if key in {"tesseract", ""} and TesseractOCR(command=command).available:
        return TesseractOCR(command=command)
    if key == "easyocr" and EasyOCRBackend().available:
        return EasyOCRBackend()
    engines = available_ocr_backends(command)
    if engines:
        return TesseractOCR(command=command) if engines[0] == "tesseract" else EasyOCRBackend()
    raise OCRError(_TESSERACT_HINT, engine=preferred or "tesseract", reason="none_installed")


def ocr_install_hint() -> str:
    """The message shown in the UI when OCR is unavailable."""
    return _TESSERACT_HINT
