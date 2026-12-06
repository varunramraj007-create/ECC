"""Frame sources, processing steps, detectors and OCR.

No Qt, and - crucially - **no hard dependency on OpenCV or numpy at import
time**.  Both are optional:

* With ``cv2`` present every step runs at full speed.
* Without it, the steps that genuinely need it (:class:`CannyEdgeStep`,
  :class:`ContourStep`, :class:`HsvColorMaskStep`, the HOG detector) raise
  :class:`~ecc.core.errors.VisionError` **when invoked**, with an install hint -
  never at import time.
* Grayscale, threshold, blur, brightness/contrast, flip/rotate, crop and text
  overlay all have a pure-numpy fallback, so the module still demos on a bare
  install.

:class:`SyntheticSource` generates frames with no hardware at all, which is what
makes the whole module testable offline: the smoke path is
``SyntheticSource -> grayscale -> threshold -> contour detector``, and it
produces real detections without a camera, OpenCV or numpy.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ecc.core.errors import OCRError, VisionError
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


# ==================================================================== types


@runtime_checkable
class Source(Protocol):
    """Anything that yields frames: a camera, an image, a video, a generator.

    ``read()`` returns a ``numpy.ndarray`` (H x W x 3 BGR, as OpenCV produces) or
    ``None`` when the stream has ended.  A source must never raise for a routine
    condition - a camera unplugged mid-run returns ``None``.
    """

    def read(self) -> Any: ...

    def release(self) -> None: ...

    @property
    def is_open(self) -> bool: ...


@dataclass
class Detection:
    """One thing the pipeline found in a frame."""

    label: str = "object"
    confidence: float = 0.0
    x: int = 0
    y: int = 0
    width: int = 0
    height: int = 0
    tracker_id: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> int:
        return max(0, int(self.width)) * max(0, int(self.height))

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": float(self.confidence),
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
            "tracker_id": self.tracker_id,
            "meta": dict(self.meta),
        }


@dataclass
class FrameResult:
    """Everything one pass of a pipeline produced."""

    frame: Any = None
    detections: list[Detection] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    fps: float = 0.0
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [item.to_dict() for item in self.detections],
            "stats": dict(self.stats),
            "timestamp": self.timestamp,
            "fps": self.fps,
            "error": self.error,
            "frame_shape": tuple(self.frame.shape) if self.frame is not None else None,
        }


# =================================================================== sources


class BaseSource:
    """Shared ``is_open`` / ``release`` plumbing for the concrete sources."""

    def __init__(self) -> None:
        self._released = False

    @property
    def is_open(self) -> bool:
        return not self._released

    def release(self) -> None:  # noqa: D102 - Protocol member
        self._released = True

    def read(self) -> Any:  # noqa: D102 - Protocol member
        raise NotImplementedError

    def __enter__(self) -> BaseSource:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def _check(self) -> None:
        if self._released:
            raise VisionError("This source has been released", reason="released")


class SyntheticSource(BaseSource):
    """Generates frames in software - no camera, no files, no OpenCV.

    This is what makes the module testable offline and what powers the demo when
    no webcam is attached.  Patterns:

    ``gradient``
        a moving diagonal ramp (motion, and something to threshold);
    ``shapes``
        solid rectangles on a dark field - the colour-blob and contour
        detectors find these immediately, which is what the smoke path asserts;
    ``noise``
        pseudo-random grain (deterministic seed, so runs are reproducible);
    ``gradient+shapes``
        a gradient with a few bright blocks on top.

    Each pattern is generated with numpy when available; without numpy only
    ``shapes`` works, because it is the one that can be built from nested lists.
    """

    PATTERNS = ("gradient", "shapes", "noise", "gradient+shapes")

    #: Patterns that cannot be generated without numpy.  ``shapes`` is built from
    #: nested lists, so it is the one that keeps the demo working on a bare
    #: install - see the fallback in :meth:`read`.
    NUMPY_PATTERNS = frozenset({"gradient", "noise", "gradient+shapes"})

    def __init__(
        self,
        pattern: str = "shapes",
        width: int = 320,
        height: int = 240,
        fps: float = 15.0,
        *,
        max_frames: int | None = None,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.pattern = pattern if pattern in self.PATTERNS else "shapes"
        self.width = max(int(width), 16)
        self.height = max(int(height), 16)
        self.fps = float(fps)
        self.max_frames = max_frames
        self.seed = int(seed)
        self.frame_count = 0
        self._rng = None
        if np is not None:
            self._rng = np.random.default_rng(seed)

    def effective_pattern(self) -> str:
        """The pattern actually produced - ``shapes`` if numpy is missing."""
        if np is None and self.pattern in self.NUMPY_PATTERNS:
            return "shapes"
        return self.pattern

    def read(self) -> Any:
        """The next frame, or ``None`` once ``max_frames`` is reached.

        A numpy-only pattern silently becomes ``shapes`` on an install without
        numpy: a demo that shows *something* beats one that refuses to run.
        """
        self._check()
        if self.max_frames is not None and self.frame_count >= self.max_frames:
            return None
        self.frame_count += 1
        pattern = self.effective_pattern()
        builder = getattr(self, f"_make_{pattern.replace('+', '_')}", None)
        if builder is None:  # pragma: no cover - pattern is validated above
            builder = self._make_shapes
        return builder(self.frame_count)

    # ------------------------------------------------------------- patterns
    def _make_gradient(self, index: int) -> Any:
        """A diagonal ramp that scrolls one pixel per frame."""
        require_numpy()
        ys = np.arange(self.height, dtype=np.float32).reshape(-1, 1)
        xs = np.arange(self.width, dtype=np.float32).reshape(1, -1)
        base = (xs + ys + index * 2.0) % 255.0
        gray = np.clip(base, 0, 255).astype(np.uint8)
        return _gray_to_bgr(gray)

    def _make_gradient_shapes(self, index: int) -> Any:
        """The scrolling ramp plus a few bright, moving blocks."""
        require_numpy()
        frame = self._make_gradient(index)
        for slot in range(3):
            bx = (index * 3 + slot * 90) % max(self.width - 40, 1)
            by = (slot * 55 + index) % max(self.height - 40, 1)
            frame[by : by + 40, bx : bx + 50] = (240, 240, 240)
        return frame

    def _make_noise(self, index: int) -> Any:
        """Deterministic grain - same seed, same frames, every run."""
        require_numpy()
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed)
        gray = self._rng.integers(0, 256, size=(self.height, self.width), dtype=np.uint8)
        return _gray_to_bgr(gray)

    def _make_shapes(self, index: int) -> Any:
        """Solid blocks on a dark field.

        Written as nested lists rather than numpy calls so it produces a usable
        frame on an install with neither numpy nor OpenCV; the detectors'
        fallback paths understand the same list-of-lists shape.
        """
        dark = 24
        frame = [[[dark, dark, dark] for _ in range(self.width)] for _ in range(self.height)]
        # Blocks sit in fixed lanes a third of the frame apart, so they never
        # merge into one blob - three detections is what a tracker/demo wants.
        block_width = max(self.width // 5, 6)
        block_height = max(self.height // 5, 6)
        for slot, color in enumerate(
            ((60, 200, 255), (200, 80, 255), (90, 240, 120))
        ):
            lane_x = slot * (self.width // 3)
            lane_y = slot * (self.height // 3)
            # Drift a little each frame so a tracker has motion to follow.
            bx = (lane_x + index * 2) % max(self.width - block_width, 1)
            by = (lane_y + index) % max(self.height - block_height, 1)
            for row in range(by, min(by + block_height, self.height)):
                line = frame[row]
                for column in range(bx, min(bx + block_width, self.width)):
                    line[column] = [color[2], color[1], color[0]]  # BGR
        return frame

    def info(self) -> dict[str, Any]:
        return {
            "kind": "synthetic",
            "pattern": self.effective_pattern(),
            "requested_pattern": self.pattern,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frames": self.frame_count,
        }


class ImageSource(BaseSource):
    """A single still image, read once and then repeated (so loops can run)."""

    def __init__(self, path: str | Path, *, loop: bool = True) -> None:
        super().__init__()
        self.path = Path(path)
        self.loop = bool(loop)
        self._frame: Any = None
        self._loaded = False

    def read(self) -> Any:
        """The image, or ``None`` once exhausted (unless *loop*)."""
        self._check()
        if self._loaded:
            if self.loop:
                return self._frame
            self.release()
            return None
        if not self.path.is_file():
            raise VisionError(f"No such image: {self.path}", path=str(self.path))
        module = require_cv2("reading images")
        frame = module.imread(str(self.path), module.IMREAD_COLOR)
        if frame is None:
            raise VisionError(
                f"Cannot decode {self.path} - is it a supported image format?",
                path=str(self.path),
            )
        self._frame = frame
        self._loaded = True
        return frame

    def info(self) -> dict[str, Any]:
        return {"kind": "image", "path": str(self.path), "loop": self.loop}


class VideoSource(BaseSource):
    """A video file, read frame by frame until the end."""

    def __init__(self, path: str | Path, *, fps: float | None = None) -> None:
        super().__init__()
        self.path = Path(path)
        self.fps = float(fps or 0.0)
        self._capture: Any = None

    def read(self) -> Any:
        """The next video frame, or ``None`` at end of stream."""
        self._check()
        if self._capture is None:
            if not self.path.is_file():
                raise VisionError(f"No such video: {self.path}", path=str(self.path))
            module = require_cv2("reading video files")
            capture = module.VideoCapture(str(self.path))
            if not capture.isOpened():
                raise VisionError(
                    f"Cannot open video {self.path} - the codec may be unsupported.",
                    path=str(self.path),
                )
            self._capture = capture
            if not self.fps:
                self.fps = float(capture.get(module.CAP_PROP_FPS) or 0.0)
        ok, frame = self._capture.read()
        return frame if ok else None

    def release(self) -> None:
        """Release the decoder."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception as exc:  # noqa: BLE001
                _log.debug("vision.video_release_failed error=%s", exc)
            self._capture = None
        super().release()

    def info(self) -> dict[str, Any]:
        return {"kind": "video", "path": str(self.path), "fps": self.fps}


class CameraSource(BaseSource):
    """A webcam, opened with ``cv2.VideoCapture``.

    Construction is cheap and does not touch the hardware - the device is opened
    on the first :meth:`read`, so a missing camera surfaces as a
    :class:`VisionError` at run time with a useful message rather than as an
    exception in a widget constructor.
    """

    def __init__(
        self,
        device: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
    ) -> None:
        super().__init__()
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._capture: Any = None
        self._failed = False

    def read(self) -> Any:
        """The next camera frame, or ``None`` if the camera is gone."""
        self._check()
        if self._failed:
            return None
        if self._capture is None:
            module = require_cv2("camera capture")
            capture = module.VideoCapture(self.device)
            if not capture.isOpened():
                raise VisionError(
                    f"Cannot open camera {self.device}. Check that it is connected and "
                    "not already in use by another application.",
                    device=str(self.device),
                )
            capture.set(module.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(module.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(module.CAP_PROP_FPS, self.fps)
            self._capture = capture
        ok, frame = self._capture.read()
        if not ok or frame is None:
            # A camera unplugged mid-run ends the stream; that is not an error.
            _log.warning("vision.camera_stream_ended device=%s", self.device)
            self._failed = True
            return None
        return frame

    def release(self) -> None:
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception as exc:  # noqa: BLE001
                _log.debug("vision.camera_release_failed error=%s", exc)
            self._capture = None
        super().release()

    def info(self) -> dict[str, Any]:
        return {
            "kind": "camera",
            "device": str(self.device),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }


def make_source(spec: str | Source) -> Source:
    """Build a source from a spec string or return one unchanged.

    ``"camera:0"``, ``"image:/tmp/a.png"``, ``"video:/tmp/a.mp4"``,
    ``"synthetic:shapes"``.
    """
    if not isinstance(spec, str):
        return spec
    kind, _, argument = spec.partition(":")
    key = kind.strip().lower()
    if key in {"camera", "cam", "webcam"}:
        return CameraSource(int(argument) if argument.strip().isdigit() else (argument or 0))
    if key in {"image", "img", "still"}:
        return ImageSource(argument)
    if key in {"video", "movie", "file"}:
        return VideoSource(argument)
    if key in {"synthetic", "test", "demo"}:
        return SyntheticSource(argument or "shapes")
    raise VisionError(
        f"Unknown source {kind!r}. Use camera:<n>, image:<path>, video:<path> "
        "or synthetic:<pattern>.",
        source=spec,
    )


# ===================================================================== steps


@runtime_checkable
class Step(Protocol):
    """One processing stage: ``apply(frame, state) -> (frame, info)``.

    ``state`` is a per-run mutable dict shared by every step and detector, so a
    step can hand values (a threshold, a mask, a frame index) downstream.
    """

    name: str
    enabled: bool

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]: ...


@dataclass
class GrayscaleStep:
    """Collapse BGR to one channel.  Falls back to a pure-numpy luma."""

    name: str = "grayscale"
    enabled: bool = True

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        if cv2 is not None and hasattr(array, "shape") and getattr(array, "ndim", 2) == 3:
            return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY), {"channels": 1}
        return _luma(array), {"channels": 1, "fallback": "pure"}


@dataclass
class GaussianBlurStep:
    """Smooth the frame; a separable box blur stands in for OpenCV's."""

    name: str = "blur"
    enabled: bool = True
    kernel: int = 5
    sigma: float = 0.0

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        size = max(int(self.kernel) | 1, 3)
        array = _as_array(frame)
        if cv2 is not None and hasattr(array, "shape"):
            return cv2.GaussianBlur(array, (size, size), self.sigma or 0), {"kernel": size}
        return _box_blur(array, size), {"kernel": size, "fallback": "pure"}


@dataclass
class ThresholdStep:
    """Binarise: Otsu's method, an adaptive mean, or a fixed level."""

    name: str = "threshold"
    enabled: bool = True
    mode: str = "otsu"  # otsu | adaptive | manual
    value: int = 127
    max_value: int = 255
    block_size: int = 11
    c: int = 2

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Returns ``(mask, info)`` with ``info['threshold']`` filled in."""
        gray = _as_gray(frame)
        mode = (self.mode or "otsu").lower()
        if mode == "adaptive":
            if cv2 is not None and hasattr(gray, "shape"):
                block = max(int(self.block_size) | 1, 3)
                mask = cv2.adaptiveThreshold(
                    gray, self.max_value, cv2.ADAPTIVE_THRESH_MEAN_C,
                    cv2.THRESH_BINARY, block, int(self.c),
                )
                return mask, {"mode": mode, "block_size": block, "c": int(self.c)}
            level = _mean(gray)
            mask = _threshold_image(gray, level, self.max_value)
            return mask, {"mode": mode, "threshold": level, "fallback": "pure"}
        if mode == "manual":
            level = float(self.value)
        elif cv2 is not None and hasattr(gray, "shape"):
            level, mask = cv2.threshold(
                gray, 0, self.max_value, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            return mask, {"mode": "otsu", "threshold": float(level)}
        else:
            level = float(_otsu(gray))
        return _threshold_image(gray, level, self.max_value), {"mode": mode, "threshold": level}


def _threshold_image(gray: Any, level: float, high: int) -> Any:
    """Pixels above *level* become *high*, everything else 0."""
    if np is not None and hasattr(gray, "shape"):
        return np.where(gray > level, high, 0).astype("uint8")
    return [[high if value > level else 0 for value in row] for row in gray]


@dataclass
class CannyEdgeStep:
    """Sobel magnitude edges via OpenCV, or a pure-numpy Sobel."""

    name: str = "canny"
    enabled: bool = True
    low: int = 50
    high: int = 150

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        module = require_cv2("Canny edge detection")
        require_numpy()
        gray = _as_gray(frame)
        edges = module.Canny(gray, int(self.low), int(self.high))
        return edges, {"low": int(self.low), "high": int(self.high)}


@dataclass
class MorphStep:
    """Erode or dilate - OpenCV morphology, or a min/max filter fallback."""

    name: str = "morph"
    enabled: bool = True
    operation: str = "open"  # open | close | erode | dilate
    kernel: int = 3
    iterations: int = 1

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_gray(frame)
        size = max(int(self.kernel) | 1, 3)
        op = (self.operation or "open").lower()
        if op not in {"open", "close", "erode", "dilate"}:
            raise VisionError(
                f"Unknown morph operation: {self.operation!r}",
                operation=self.operation,
            )
        if cv2 is not None and hasattr(array, "shape"):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
            functions = {
                "erode": cv2.erode, "dilate": cv2.dilate,
                "open": lambda src, k: cv2.morphologyEx(src, cv2.MORPH_OPEN, k),
                "close": lambda src, k: cv2.morphologyEx(src, cv2.MORPH_CLOSE, k),
            }
            return functions[op](array, kernel, iterations=max(int(self.iterations), 1)), {
                "operation": op, "kernel": size,
            }
        result = array
        for _ in range(max(int(self.iterations), 1)):
            result = (
                _erode(result, size) if op in {"erode", "open"}
                else _dilate(result, size)
            )
        if op == "close":
            result = _erode(_dilate(result, size), size)
        return result, {"operation": op, "kernel": size, "fallback": "pure"}


@dataclass
class ContourStep:
    """Find external contours and draw them back onto the frame."""

    name: str = "contours"
    enabled: bool = True
    min_area: int = 250
    thickness: int = 2

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        module = require_cv2("contour detection")
        require_numpy()
        gray = _as_gray(frame)
        binary = gray if _is_binary(gray) else (gray > 127).astype("uint8")
        found, _hierarchy = module.findContours(binary, module.RETR_EXTERNAL, module.CHAIN_APPROX_SIMPLE)
        boxes = [
            module.boundingRect(contour)
            for contour in found
            if module.contourArea(contour) >= self.min_area
        ]
        canvas = _as_bgr(frame).copy()
        for x, y, width, height in boxes:
            module.rectangle(canvas, (x, y), (x + width, y + height), (0, 255, 0), int(self.thickness))
        state["contours"] = boxes
        return canvas, {"count": len(boxes), "boxes": boxes}


@dataclass
class HsvColorMaskStep:
    """Keep the pixels inside an HSV window.  Params only - no trackbars."""

    name: str = "hsv_mask"
    enabled: bool = True
    h_min: int = 0
    h_max: int = 179
    s_min: int = 80
    s_max: int = 255
    v_min: int = 60
    v_max: int = 255
    invert: bool = False

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        module = require_cv2("HSV colour masking")
        require_numpy()
        hsv = module.cvtColor(_as_bgr(frame), module.COLOR_BGR2HSV)
        lower = (int(self.h_min), int(self.s_min), int(self.v_min))
        upper = (int(self.h_max), int(self.s_max), int(self.v_max))
        mask = module.inRange(hsv, lower, upper)
        if self.invert:
            mask = module.bitwise_not(mask)
        state["hsv_mask"] = mask
        return mask, {"lower": lower, "upper": upper, "invert": bool(self.invert)}


@dataclass
class BrightnessContrastStep:
    """Alpha/beta gain - identical semantics to OpenCV's, so the fallback matches."""

    name: str = "brightness_contrast"
    enabled: bool = True
    alpha: float = 1.0
    beta: int = 0

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        if cv2 is not None and hasattr(array, "shape"):
            return cv2.convertScaleAbs(array, alpha=float(self.alpha), beta=float(self.beta)), {
                "alpha": float(self.alpha), "beta": int(self.beta),
            }
        if np is not None and hasattr(array, "shape"):
            scaled = np.clip(array.astype("float32") * float(self.alpha) + float(self.beta), 0, 255)
            return scaled.astype("uint8"), {
                "alpha": float(self.alpha), "beta": int(self.beta), "fallback": "numpy",
            }
        return _scale_image(array, float(self.alpha), float(self.beta)), {
            "alpha": float(self.alpha), "beta": int(self.beta), "fallback": "pure",
        }


def _scale_image(frame: Any, alpha: float, beta: float) -> Any:
    """``alpha * pixel + beta`` clamped to 0..255, on nested lists."""
    def scale(value: Any) -> int:
        return max(0, min(255, int(value * alpha + beta)))

    if _shape_of(frame)[2] == 1:
        return [[scale(value) for value in row] for row in frame]
    return [[[scale(channel) for channel in pixel] for pixel in row] for row in frame]


@dataclass
class SharpenStep:
    """Unsharp mask - OpenCV's kernel or a numpy convolution with the same kernel."""

    name: str = "sharpen"
    enabled: bool = True
    amount: float = 1.0

    KERNEL = ((0.0, -1.0, 0.0), (-1.0, 5.0, -1.0), (0.0, -1.0, 0.0))

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        weight = float(self.amount)
        if cv2 is not None and hasattr(array, "shape"):
            kernel = np.array(self.KERNEL, dtype="float32")
            sharpened = cv2.filter2D(array, -1, kernel)
            return cv2.addWeighted(sharpened, weight, array, 1 - weight, 0), {"amount": weight}
        if np is not None and hasattr(array, "shape"):
            convolved = _convolve3(array, np.array(self.KERNEL, dtype="float32"))
            blended = convolved * weight + array.astype("float32") * (1 - weight)
            return np.clip(blended, 0, 255).astype("uint8"), {
                "amount": weight, "fallback": "numpy",
            }
        return _blend_sharpen(array, weight), {"amount": weight, "fallback": "pure"}


def _blend_sharpen(gray: Any, weight: float) -> Any:
    """Unsharp mask over nested lists, using the same 3x3 kernel."""
    height, width = len(gray), len(gray[0]) if gray else 0

    def at(row: int, column: int) -> float:
        return float(gray[max(0, min(row, height - 1))][max(0, min(column, width - 1))])

    out = []
    for row in range(height):
        line = []
        for column in range(width):
            value = gray[row][column]
            sharpened = (
                -at(row - 1, column) - at(row + 1, column)
                - at(row, column - 1) - at(row, column + 1)
                + 5 * value
            )
            blended = sharpened * weight + value * (1 - weight)
            line.append(max(0, min(255, int(blended))))
        out.append(line)
    return out


@dataclass
class FlipRotateStep:
    """Flip horizontally/vertically and rotate 0/90/180/270 degrees."""

    name: str = "flip_rotate"
    enabled: bool = True
    flip_horizontal: bool = False
    flip_vertical: bool = False
    rotate: int = 0

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        degrees = int(self.rotate) % 360
        if cv2 is not None and hasattr(array, "shape"):
            if self.flip_horizontal:
                array = cv2.flip(array, 1)
            if self.flip_vertical:
                array = cv2.flip(array, 0)
            if degrees:
                code = {
                    90: cv2.ROTATE_90_CLOCKWISE,
                    180: cv2.ROTATE_180,
                    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
                }[degrees]
                array = cv2.rotate(array, code)
            return array, {"rotate": degrees}
        result = array
        if self.flip_horizontal:
            result = [list(reversed(row)) for row in result] if not hasattr(result, "shape") else result[:, ::-1]
        if self.flip_vertical:
            result = list(reversed(result)) if not hasattr(result, "shape") else result[::-1]
        if degrees:
            turns = degrees // 90
            result = _rot90(result, turns) if not hasattr(result, "shape") else np.rot90(result, k=turns)
        if hasattr(result, "shape"):
            result = np.ascontiguousarray(result)
        return result, {"rotate": degrees, "fallback": "pure" if not hasattr(array, "shape") else "numpy"}


def _rot90(frame: Any, turns: int) -> Any:
    """Rotate nested lists by ``turns * 90`` degrees clockwise."""
    result = frame
    for _ in range(turns % 4):
        result = [list(row) for row in zip(*result[::-1])]
    return result


@dataclass
class CropRoiStep:
    """Crop to a fixed region of interest, in absolute pixel coordinates."""

    name: str = "crop_roi"
    enabled: bool = True
    roi: list[int] = field(default_factory=list)  # [x, y, width, height]

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        box = self.rect(state)
        if box is None:
            return array, {"roi": None}
        x, y, width, height = box
        cropped = (
            array[y : y + height, x : x + width]
            if hasattr(array, "shape")
            else [row[x : x + width] for row in array[y : y + height]]
        )
        return cropped, {"roi": list(box)}

    def rect(self, state: dict[str, Any] | None = None) -> tuple[int, int, int, int] | None:
        """The ROI to use: *state*'s selection wins over the configured one."""
        source: Any = self.roi
        if state:
            source = state.get("roi") or source
        if not source or len(source) != 4:
            return None
        x, y, width, height = (int(value) for value in source)
        return (x, y, width, height) if width > 0 and height > 0 else None


@dataclass
class OverlayTextStep:
    """Stamp text and, optionally, a detection box, onto the frame."""

    name: str = "overlay_text"
    enabled: bool = True
    text: str = ""
    position: tuple[int, int] = (10, 24)
    color: tuple[int, int, int] = (255, 255, 255)
    scale: float = 0.6
    thickness: int = 1

    def apply(self, frame: Any, state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        array = _as_array(frame)
        label = self.text or str(state.get("overlay", "") or "")
        if not label:
            return array, {"text": ""}
        if cv2 is not None and hasattr(array, "shape"):
            canvas = array.copy()
            cv2.putText(
                canvas, label, tuple(int(value) for value in self.position),
                cv2.FONT_HERSHEY_SIMPLEX, float(self.scale),
                tuple(int(value) for value in self.color), int(self.thickness), cv2.LINE_AA,
            )
            return canvas, {"text": label}
        # Without a font rasteriser, mark the overlay in the corner instead of
        # pretending: the result still shows that text was requested.
        row = max(int(self.position[1]) - 10, 0)
        column = max(int(self.position[0]), 0)
        if hasattr(array, "shape"):
            canvas = array.copy()
            canvas[row : row + 12, column : column + 8 * len(label)] = list(self.color)
            return canvas, {"text": label, "fallback": "numpy"}
        canvas = [list(line) for line in array]
        for y in range(row, min(row + 12, len(canvas))):
            for x in range(column, min(column + 8 * len(label), len(canvas[y]))):
                canvas[y][x] = list(self.color)
        return canvas, {"text": label, "fallback": "pure"}


#: ``type name`` -> instance, so a pipeline can be stored as JSON and rebuilt.
STEP_TYPES: dict[str, Callable[[], Step]] = {
    "grayscale": GrayscaleStep,
    "blur": GaussianBlurStep,
    "threshold": ThresholdStep,
    "canny": CannyEdgeStep,
    "morph": MorphStep,
    "contours": ContourStep,
    "hsv_mask": HsvColorMaskStep,
    "brightness_contrast": BrightnessContrastStep,
    "sharpen": SharpenStep,
    "flip_rotate": FlipRotateStep,
    "crop_roi": CropRoiStep,
    "overlay_text": OverlayTextStep,
}


def step_from_dict(data: dict[str, Any]) -> Step:
    """Rebuild a step from its serialised form (``{"type": "blur", "kernel": 7}``)."""
    payload = dict(data or {})
    kind = str(payload.pop("type", "") or payload.pop("name", "")).strip().lower()
    factory = STEP_TYPES.get(kind)
    if factory is None:
        raise VisionError(
            f"Unknown pipeline step {kind!r}. Known steps: {', '.join(sorted(STEP_TYPES))}.",
            step=kind,
        )
    step = factory()
    for key, value in payload.items():
        if hasattr(step, key):
            setattr(step, key, value)
    return step


def _to_dict(obj: Any) -> dict[str, Any]:
    """``{"type": "blur", "kernel": 7, ...}`` for one step or detector."""
    entry: dict[str, Any] = {"type": getattr(obj, "name", type(obj).__name__)}
    for key, value in vars(obj).items():
        if key != "name":
            entry[key] = list(value) if isinstance(value, tuple) else value
    return entry


def steps_to_dicts(steps: Iterable[Any]) -> list[dict[str, Any]]:
    """Serialise steps/detectors for storage in ``cv_pipeline.steps``."""
    return [_to_dict(item) for item in steps or ()]


def build_steps(specs: Iterable[Any]) -> list[Step]:
    """Turn dicts, step instances or ``"name"`` strings into step instances."""
    steps: list[Step] = []
    for spec in specs or ():
        if isinstance(spec, str):
            steps.append(step_from_dict({"type": spec}))
        elif isinstance(spec, dict):
            steps.append(step_from_dict(spec))
        else:
            steps.append(spec)
    return steps


# ================================================================ detectors


class Detector:
    """Base class: ``detect(frame, state) -> list[Detection]``."""

    name: str = "detector"
    label: str = "object"

    def detect(self, frame: Any, state: dict[str, Any]) -> list[Detection]:  # noqa: D102
        raise NotImplementedError


@dataclass
class ColorBlobDetector(Detector):
    """Connected bright (or coloured) regions in a binarised frame.

    OpenCV's contours when available; otherwise a numpy flood fill over the
    mask, so the demo still finds the synthetic blocks.
    """

    name: str = "color_blob"
    label: str = "blob"
    min_area: int = 200
    max_area: int = 0  # 0 = unlimited
    threshold: int = 127
    color: tuple[int, int, int] | None = None  # BGR; None = any bright pixel

    def detect(self, frame: Any, state: dict[str, Any]) -> list[Detection]:
        """Boxes around the connected regions of interest.

        OpenCV's connected-components when both numpy and cv2 are present;
        otherwise the same flood fill in pure Python, so the demo still reports
        the synthetic blocks on a bare install.
        """
        array = _as_array(frame)
        if hasattr(array, "shape"):
            mask = self._numpy_mask(array)
            if cv2 is not None:
                return self._cv2_blobs(mask)
            return [
                self._detection(x, y, width, height, area, float(array.shape[0] * array.shape[1]))
                for x, y, width, height, area in _components_numpy(mask)
                if not self._filtered(area)
            ]
        mask = self._list_mask(array)
        height, width = len(mask), len(mask[0]) if mask else 0
        return [
            self._detection(x, y, box_width, box_height, area, float(height * width))
            for x, y, box_width, box_height, area in _components_list(mask)
            if not self._filtered(area)
        ]

    def _filtered(self, area: float) -> bool:
        return area < self.min_area or bool(self.max_area and area > self.max_area)

    def _detection(
        self, x: int, y: int, width: int, height: int, area: float, total: float
    ) -> Detection:
        return Detection(
            label=self.label,
            confidence=min(1.0, area / max(total, 1.0) * 8),
            x=x, y=y, width=width, height=height,
            meta={"area": int(area)},
        )

    # ---------------------------------------------------------- mask builders
    def _numpy_mask(self, array: Any) -> Any:
        """Binary image where the pixels of interest are 255."""
        if self.color is not None and getattr(array, "ndim", 2) == 3 and array.shape[2] >= 3:
            blue, green, red = (int(value) for value in self.color)
            hit = (
                (array[:, :, 0] >= blue - 40)
                & (array[:, :, 1] >= green - 40)
                & (array[:, :, 2] >= red - 40)
            )
            return hit.astype("uint8") * 255
        gray = _as_gray(array)
        return (gray >= int(self.threshold)).astype("uint8") * 255

    def _list_mask(self, frame: Any) -> list[list[int]]:
        """The same mask over nested lists, one int per pixel."""
        mask: list[list[int]] = []
        colour = tuple(int(value) for value in self.color) if self.color else None
        for row in frame:
            line: list[int] = []
            for pixel in row:
                if isinstance(pixel, (list, tuple)):
                    if colour is not None:
                        blue, green, red = pixel[0], pixel[1], pixel[2]
                        hit = (
                            blue >= colour[0] - 40
                            and green >= colour[1] - 40
                            and red >= colour[2] - 40
                        )
                        line.append(255 if hit else 0)
                        continue
                    value = _luma_pixel(pixel)
                else:
                    value = int(pixel)
                line.append(255 if value >= int(self.threshold) else 0)
            mask.append(line)
        return mask

    def _cv2_blobs(self, mask: Any) -> list[Detection]:
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        detections: list[Detection] = []
        total = float(mask.shape[0] * mask.shape[1]) or 1.0
        for index in range(1, count):
            x, y, width, height, area = (int(value) for value in stats[index][:5])
            if self._filtered(area):
                continue
            detections.append(
                self._detection(x, y, width, height, area, total)
            )
            detections[-1].meta["center"] = (
                float(centroids[index][0]),
                float(centroids[index][1]),
            )
        return detections


def _components_numpy(mask: Any) -> list[tuple[int, int, int, int, int]]:
    """Connected components of a numpy mask, 8-connectivity.

    An explicit stack rather than recursion: a 720p mask can hold far more
    components than the interpreter's recursion limit.
    """
    binary = mask > 0
    height, width = binary.shape
    seen = np.zeros((height, width), dtype=bool)
    found: list[tuple[int, int, int, int, int]] = []
    for row in range(height):
        for column in range(width):
            if not binary[row, column] or seen[row, column]:
                continue
            stack: list[tuple[int, int]] = [(row, column)]
            seen[row, column] = True
            min_x = max_x = column
            min_y = max_y = row
            area = 0
            while stack:
                current_row, current_column = stack.pop()
                area += 1
                min_x = min(min_x, current_column)
                max_x = max(max_x, current_column)
                min_y = min(min_y, current_row)
                max_y = max(max_y, current_row)
                for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    next_row = current_row + delta_row
                    next_column = current_column + delta_column
                    if (
                        0 <= next_row < height
                        and 0 <= next_column < width
                        and binary[next_row, next_column]
                        and not seen[next_row, next_column]
                    ):
                        seen[next_row, next_column] = True
                        stack.append((next_row, next_column))
            found.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))
    return found


def _components_list(mask: list[list[int]]) -> list[tuple[int, int, int, int, int]]:
    """Connected components of a nested-list mask, 8-connectivity."""
    height = len(mask)
    width = len(mask[0]) if height else 0
    seen = [[False] * width for _ in range(height)]
    found: list[tuple[int, int, int, int, int]] = []
    for row in range(height):
        for column in range(width):
            if not mask[row][column] or seen[row][column]:
                continue
            stack = [(row, column)]
            seen[row][column] = True
            min_x = max_x = column
            min_y = max_y = row
            area = 0
            while stack:
                current_row, current_column = stack.pop()
                area += 1
                min_x = min(min_x, current_column)
                max_x = max(max_x, current_column)
                min_y = min(min_y, current_row)
                max_y = max(max_y, current_row)
                for delta_row, delta_column in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    next_row = current_row + delta_row
                    next_column = current_column + delta_column
                    if (
                        0 <= next_row < height
                        and 0 <= next_column < width
                        and mask[next_row][next_column]
                        and not seen[next_row][next_column]
                    ):
                        seen[next_row][next_column] = True
                        stack.append((next_row, next_column))
            found.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1, area))
    return found


@dataclass
class ContourDetector(Detector):
    """Bounding boxes around external contours of a thresholded image."""

    name: str = "contour"
    label: str = "contour"
    min_area: int = 250
    max_area: int = 0
    threshold: int = 127

    def detect(self, frame: Any, state: dict[str, Any]) -> list[Detection]:
        module = require_cv2("contour detection")
        require_numpy()
        gray = _as_gray(frame)
        binary = (
            gray if _is_binary(gray)
            else (gray > int(self.threshold)).astype("uint8")
        )
        found, _hierarchy = module.findContours(binary, module.RETR_EXTERNAL, module.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in found:
            area = float(module.contourArea(contour))
            if area < self.min_area or (self.max_area and area > self.max_area):
                continue
            x, y, width, height = module.boundingRect(contour)
            detections.append(
                Detection(
                    label=self.label,
                    confidence=min(1.0, area / max(float(binary.size), 1.0) * 12),
                    x=int(x), y=int(y), width=int(width), height=int(height),
                    meta={"area": area},
                )
            )
        return detections


@dataclass
class HOGPersonDetector(Detector):
    """People via OpenCV's HOG descriptor (needs ``cv2``, model on disk).

    The pre-trained model ships with OpenCV's data files, so this works out of
    the box on a full install and raises a clear :class:`VisionError` without
    one.
    """

    name: str = "hog_person"
    label: str = "person"
    min_confidence: float = 0.3
    scale_step: float = 1.12

    def detect(self, frame: Any, state: dict[str, Any]) -> list[Detection]:
        module = require_cv2("HOG person detection")
        require_numpy()
        gray = _as_gray(frame)
        detector = module.HOGDescriptor()
        detector.setSVMDetector(module.HOGDescriptor_getDefaultPeopleDetector())
        # Shrink once to the detector's expected 64x128 window; running HOG on a
        # 4K frame directly is slow enough to starve the pipeline loop.
        scale = 64.0 / max(float(gray.shape[0]), 1.0)
        if scale < 1.0:
            gray = module.resize(gray, None, fx=scale, fy=scale, interpolation=module.INTER_AREA)
        boxes, weights = detector.detectMultiScale(
            gray, winStride=(8, 8), padding=(8, 8), scale=float(self.scale_step)
        )
        detections: list[Detection] = []
        for (x, y, width, height), weight in zip(boxes, weights):
            confidence = float(abs(weight))
            if confidence < self.min_confidence:
                continue
            detections.append(
                Detection(
                    label=self.label,
                    confidence=confidence,
                    x=int(x / scale), y=int(y / scale),
                    width=int(width / scale), height=int(height / scale),
                    meta={"raw_weight": float(weight)},
                )
            )
        return detections


DETECTOR_TYPES: dict[str, Callable[[], Detector]] = {
    "color_blob": ColorBlobDetector,
    "contour": ContourDetector,
    "hog_person": HOGPersonDetector,
}


def detector_from_dict(data: dict[str, Any]) -> Detector:
    """Rebuild a detector from its serialised form."""
    payload = dict(data or {})
    kind = str(payload.pop("type", "") or payload.pop("name", "")).strip().lower()
    factory = DETECTOR_TYPES.get(kind)
    if factory is None:
        raise VisionError(
            f"Unknown detector {kind!r}. Known detectors: {', '.join(sorted(DETECTOR_TYPES))}.",
            detector=kind,
        )
    detector = factory()
    for key, value in payload.items():
        if hasattr(detector, key):
            setattr(detector, key, value)
    return detector


# ====================================================================== OCR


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


# ================================================================= pipeline


@dataclass
class CVPipelineSpec:
    """A runnable pipeline: where frames come from, what happens to them."""

    name: str = "pipeline"
    source: Source | str = field(default_factory=lambda: SyntheticSource())
    steps: list[Step] = field(default_factory=list)
    roi: list[int] = field(default_factory=list)  # [x, y, width, height]
    loop_interval: float = 0.0  # 0 = run as fast as the source produces
    #: Detectors run after the steps.  Defaults to blob + contour when left empty.
    detectors: list[Detector] = field(default_factory=list)
    #: Stop the loop after this many frames (0 = unlimited).
    max_frames: int = 0
    #: Keep the last N frames' results for the view to poll.
    history: int = 8

    def resolved_source(self) -> Source:
        """The source as a :class:`Source` instance."""
        return make_source(self.source)

    def resolved_steps(self) -> list[Step]:
        """The steps, in order, skipping any that are disabled."""
        steps = self.steps if all(not isinstance(item, dict) for item in self.steps or ()) else build_steps(self.steps)
        return [step for step in steps if getattr(step, "enabled", True)]

    def resolved_detectors(self) -> list[Detector]:
        """Detectors to run; defaults to a blob detector plus contours.

        The blob detector is the one that works without OpenCV, so a bare install
        still reports detections instead of an empty list.
        """
        if self.detectors:
            return list(self.detectors)
        return [ColorBlobDetector(), ContourDetector()]

    def to_dict(self) -> dict[str, Any]:
        source = self.source if isinstance(self.source, str) else self.source.info()
        return {
            "name": self.name,
            "source": source if isinstance(source, str) else str(source.get("kind", "")),
            "steps": steps_to_dicts(self.resolved_steps()),
            "detectors": steps_to_dicts(self.resolved_detectors()),
            "roi": list(self.roi),
            "loop_interval": self.loop_interval,
        }

    @classmethod
    def from_row(cls, row: Any) -> CVPipelineSpec:
        """Build a spec from a persisted ``CVPipeline`` row."""
        return spec_from_row(row)


def spec_from_row(row: Any) -> CVPipelineSpec:
    """Rehydrate a :class:`CVPipelineSpec` from a ``CVPipeline`` model row.

    Stored steps/detectors that name something this build does not know are
    skipped rather than raising: a pipeline saved by a newer build must still
    open.
    """
    steps: list[Step] = []
    for entry in (getattr(row, "steps", None) or []):
        try:
            steps.append(step_from_dict(entry))
        except VisionError as exc:
            _log.warning("vision.step_skipped error=%s", exc)
    roi = list(getattr(row, "roi", None) or [])
    return CVPipelineSpec(
        name=getattr(row, "name", "pipeline"),
        source=str(getattr(row, "source", "synthetic:shapes")),
        steps=steps,
        roi=roi,
    )


def apply_steps(frame: Any, steps: Sequence[Step], state: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Run *steps* in order, collecting each step's ``info`` into ``state['steps']``."""
    info_log: dict[str, Any] = {}
    current = frame
    for index, step in enumerate(steps):
        try:
            current, info = step.apply(current, state)
        except VisionError:
            raise
        except Exception as exc:  # noqa: BLE001 - one bad step must not kill the run
            raise VisionError(
                f"Step {getattr(step, 'name', index)!r} failed: {exc}",
                step=getattr(step, "name", str(index)),
            ) from exc
        info_log[getattr(step, "name", f"step{index}")] = info
    state["steps"] = info_log
    return current, info_log


def detect(frame: Any, detectors: Sequence[Detector], state: dict[str, Any]) -> list[Detection]:
    """Run every detector over *frame*, concatenating the results.

    A detector that is unavailable is recorded in ``state['detector_errors']``
    and skipped: an absent OpenCV should not stop a colour-blob detection from
    being reported.
    """
    found: list[Detection] = []
    errors: list[str] = []
    for detector in detectors:
        try:
            found.extend(detector.detect(frame, state))
        except VisionError as exc:
            errors.append(str(exc))
            _log.debug("vision.detector_unavailable detector=%s error=%s", detector.name, exc)
    state["detector_errors"] = errors
    return found


def run_once(spec: CVPipelineSpec) -> FrameResult:
    """Read one frame, run the pipeline, release the source.

    Never raises for a runtime condition: a failure becomes
    :attr:`FrameResult.error` so a worker thread can publish it and stop cleanly.
    """
    started = time.perf_counter()
    source = spec.resolved_source()
    state: dict[str, Any] = {"name": spec.name, "roi": list(spec.roi) or None}
    try:
        frame = source.read()
        if frame is None:
            return FrameResult(
                frame=None, stats={"source": _source_info(source)},
                error="The source produced no frame.",
            )
        processed, info = apply_steps(frame, spec.resolved_steps(), state)
        detections = detect(processed, spec.resolved_detectors(), state)
    except VisionError as exc:
        return FrameResult(
            frame=None, stats={"source": _source_info(source)}, error=str(exc)
        )
    except Exception as exc:  # noqa: BLE001 - a pipeline must not kill its worker
        _log.exception("vision.run_once_failed name=%s", spec.name)
        return FrameResult(
            frame=None, stats={"source": _source_info(source)},
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        source.release()
    duration = time.perf_counter() - started
    stats = {
        "source": _source_info(source),
        "steps": info,
        "detector_errors": state.get("detector_errors", []),
        "duration_ms": duration * 1000,
        "frame_count": 1,
        "numpy": HAVE_NUMPY,
        "cv2": HAVE_CV2,
    }
    if np is not None and processed is not None:
        stats["shape"] = tuple(int(value) for value in getattr(processed, "shape", ()))
    return FrameResult(
        frame=processed,
        detections=detections,
        stats=stats,
        fps=1.0 / duration if duration > 0 else 0.0,
    )


def run_forever(
    spec: CVPipelineSpec,
    stop_event: threading.Event,
    on_frame: Callable[[FrameResult], None] | None = None,
) -> int:
    """Loop the pipeline until *stop_event* is set; returns the frame count.

    This is the worker-thread entry point for the service.  ``on_frame`` is
    called on this thread, so a GUI subscriber must marshal through
    ``run_on_gui_thread``.
    """
    source = spec.resolved_source()
    state: dict[str, Any] = {"name": spec.name, "roi": list(spec.roi) or None}
    steps = spec.resolved_steps()
    detectors = spec.resolved_detectors()
    count = 0
    last = time.perf_counter()
    fps = 0.0
    try:
        while not stop_event.is_set():
            frame = source.read()
            if frame is None:
                if not on_frame:
                    break
                on_frame(FrameResult(stats={"source": _source_info(source)}, error="Source ended"))
                break
            started = time.perf_counter()
            try:
                processed, info = apply_steps(frame, steps, state)
                detections = detect(processed, detectors, state)
                error = ""
            except VisionError as exc:
                processed, detections, info, error = frame, [], {}, str(exc)
            now = time.perf_counter()
            fps = fps * 0.9 + (1.0 / max(now - started, 1e-6)) * 0.1
            count += 1
            if on_frame is not None:
                on_frame(
                    FrameResult(
                        frame=processed,
                        detections=detections,
                        stats={
                            "source": _source_info(source),
                            "steps": info,
                            "detector_errors": state.get("detector_errors", []),
                            "frame_count": count,
                        },
                        fps=fps,
                        error=error,
                    )
                )
            if spec.max_frames and count >= spec.max_frames:
                break
            if spec.loop_interval > 0:
                # Event.wait, not sleep, so a stop takes effect immediately.
                stop_event.wait(spec.loop_interval)
            elapsed = time.perf_counter() - last
            if elapsed < 0.005:
                stop_event.wait(0.005 - elapsed)
            last = time.perf_counter()
    finally:
        source.release()
    _log.info("vision.pipeline_stopped name=%s frames=%s", spec.name, count)
    return count


def _source_info(source: Any) -> dict[str, Any]:
    info = getattr(source, "info", None)
    if callable(info):
        try:
            return dict(info())
        except Exception as exc:  # noqa: BLE001 - returned to the caller as an error field
            return {"error": str(exc)}
    return {"kind": type(source).__name__}


# ================================================================== helpers


def _as_array(frame: Any) -> Any:
    """A numpy array for *frame*, or the nested lists unchanged.

    Returning the lists untouched when numpy is missing is what lets the whole
    module keep working on a bare install; the pure-Python helpers below accept
    either representation.
    """
    if hasattr(frame, "shape"):
        return frame
    if np is None:
        return frame
    return np.asarray(frame)


def _shape_of(frame: Any) -> tuple[int, ...]:
    """``(height, width[, channels])`` for either representation."""
    if hasattr(frame, "shape"):
        return tuple(int(value) for value in frame.shape)
    height = len(frame)
    width = len(frame[0]) if height else 0
    first = frame[0][0] if height and width else None
    channels = len(first) if isinstance(first, (list, tuple)) else 1
    return (height, width, channels)


def _as_bgr(frame: Any) -> Any:
    """A 3-channel BGR view of *frame* (a gray frame is broadcast to 3)."""
    array = _as_array(frame)
    if hasattr(array, "shape"):
        if getattr(array, "ndim", 2) == 2:
            module = require_numpy("colour conversion")
            return module.repeat(array[:, :, None], 3, axis=2)
        return array
    # Nested lists: a gray pixel list becomes three copies of the value.
    if _shape_of(array)[2] == 1:
        return [[[value, value, value] for value in row] for row in array]
    return array


def _as_gray(frame: Any) -> Any:
    """A single-channel view of *frame* (a BGR frame is reduced with luma)."""
    array = _as_array(frame)
    if hasattr(array, "shape"):
        if getattr(array, "ndim", 2) == 2:
            return array
        if cv2 is not None and array.shape[2] >= 3:
            return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        return _luma(array)
    if _shape_of(array)[2] == 1:
        return array
    return _luma(array)


def _gray_to_bgr(gray: Any) -> Any:
    if cv2 is not None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if np is not None:
        return np.repeat(gray[:, :, None], 3, axis=2)
    return [[value for value in row] for row in gray]


#: Rec.601 luma weights, in BGR order - the same ones OpenCV uses.
_LUMA_WEIGHTS = (0.114, 0.587, 0.299)


def _luma_pixel(pixel: Any) -> int:
    """Rec.601 luma of a single BGR pixel, clamped to 0..255."""
    value = (
        pixel[0] * _LUMA_WEIGHTS[0]
        + pixel[1] * _LUMA_WEIGHTS[1]
        + pixel[2] * _LUMA_WEIGHTS[2]
    )
    return int(max(0.0, min(255.0, value)))


def _luma(array: Any) -> Any:
    """Rec.601 luma - the same weights OpenCV uses, so results agree."""
    if np is not None and hasattr(array, "shape"):
        weights = (0.114, 0.587, 0.299)  # B, G, R
        total = np.zeros(array.shape[:2], dtype="float32")
        for index, weight in enumerate(weights):
            total += array[:, :, index].astype("float32") * weight
        return np.clip(total, 0, 255).astype("uint8")
    weights = _LUMA_WEIGHTS
    return [
        [
            int(
                min(
                    255.0,
                    max(
                        0.0,
                        pixel[0] * weights[0] + pixel[1] * weights[1] + pixel[2] * weights[2],
                    ),
                )
            )
            for pixel in row
        ]
        for row in array
    ]


def _mean(gray: Any) -> float:
    if np is not None and hasattr(gray, "shape"):
        return float(gray.astype("float32").mean())
    total = 0
    count = 0
    for row in gray:
        for value in row:
            total += float(value)
            count += 1
    return total / count if count else 0.0


def _is_binary(gray: Any) -> bool:
    """True when the image is already a 0/255 mask (only those two values)."""
    if np is not None and hasattr(gray, "shape"):
        values = np.unique(gray)
        return bool(len(values) <= 2 and set(int(value) for value in values) <= {0, 255})
    seen: set[int] = set()
    for row in gray:
        for value in row:
            seen.add(int(value))
            if len(seen) > 2 or not seen <= {0, 255}:
                return False
    return True


def _otsu(gray: Any) -> int:
    """Otsu's threshold: the level with the largest between-class variance.

    Computed from the 256-bin histogram, so it costs the same whatever the frame
    size.  Works on either representation.
    """
    histogram = [0] * 256
    if np is not None and hasattr(gray, "shape"):
        counts = np.bincount(gray.astype("uint8").ravel(), minlength=256)[:256]
        for index in range(256):
            histogram[index] = int(counts[index])
    else:
        for row in gray:
            for value in row:
                histogram[max(0, min(255, int(value)))] += 1
    total = sum(histogram)
    if total <= 0:
        return 127
    sum_all = sum(level * count for level, count in enumerate(histogram))
    weight_background = 0
    sum_background = 0
    best_level, best_variance = 127, -1.0
    for level in range(256):
        weight_background += histogram[level]
        sum_background += level * histogram[level]
        weight_foreground = total - weight_background
        if weight_background <= 0 or weight_foreground <= 0:
            continue
        mean_background = sum_background / weight_background
        mean_foreground = (sum_all - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if variance > best_variance:
            best_level, best_variance = level, variance
    return best_level


def _box_blur(array: Any, size: int) -> Any:
    """Separable box blur via an integral image - O(n) regardless of radius.

    A straight sliding-window mean would cost ``O(n * size)``; the running-sum
    formulation gives the same result (edge-replicated) at a fixed cost, so a
    large kernel cannot stall a 720p pipeline.
    """
    if not hasattr(array, "shape"):
        return _box_blur_list(array, size)
    radius = max(size // 2, 1)
    single = array if array.ndim == 2 else array[:, :, :1]
    source = single.astype("float32")
    height, width = source.shape[:2]
    padded = np.pad(source, ((0, 0), (radius, radius)), mode="edge")
    integral = np.cumsum(padded, axis=1)
    integral = np.concatenate([np.zeros((height, 1), dtype="float32"), integral], axis=1)
    integral = np.cumsum(integral, axis=0)
    integral = np.concatenate(
        [np.zeros((1, integral.shape[1]), dtype="float32"), integral], axis=0
    )
    span = 2 * radius + 1
    totals = (
        integral[span : span + height, span : span + width]
        - integral[0:height, span : span + width]
        - integral[span : span + height, 0:width]
        + integral[0:height, 0:width]
    ) / float(span)
    blurred = np.clip(totals, 0, 255).astype("uint8")
    if array.ndim == 2:
        return blurred
    return np.repeat(blurred[:, :, None], array.shape[2], axis=2).astype("uint8")


def _box_blur_list(frame: Any, size: int) -> Any:
    """The same box blur over nested lists."""
    radius = max(size // 2, 1)
    span = 2 * radius + 1
    height, width = _shape_of(frame)[:2]
    colour = _shape_of(frame)[2] > 1

    def at(row: int, column: int, channel: int) -> float:
        pixel = frame[max(0, min(row, height - 1))][max(0, min(column, width - 1))]
        return float(pixel[channel] if colour else pixel)

    out = []
    for row in range(height):
        line = []
        for column in range(width):
            channels = range(3) if colour else (None,)
            values = []
            for channel in channels:
                total = 0.0
                for delta_row in range(-radius, radius + 1):
                    for delta_column in range(-radius, radius + 1):
                        total += at(row + delta_row, column + delta_column, channel)
                values.append(int(max(0, min(255, total / span))))
            line.append(values if colour else values[0])
        out.append(line)
    return out


def _erode(gray: Any, size: int) -> Any:
    """A minimum filter - the stand-in for ``cv2.erode``."""
    return _morph(gray, size, minimum=True)


def _dilate(gray: Any, size: int) -> Any:
    """A maximum filter - the stand-in for ``cv2.dilate``."""
    return _morph(gray, size, minimum=False)


def _morph(gray: Any, size: int, *, minimum: bool) -> Any:
    """Separable min/max filter over a square window (border replicated).

    Implemented with a running maximum/minimum over a monotonic deque rather
    than ``sliding_window_view``, which would materialise a
    ``(h, w, size, size)`` view and exhaust memory on a large frame.
    """
    if hasattr(gray, "shape"):
        return _morph_numpy(gray, size, minimum=minimum)
    return _morph_list(gray, size, minimum=minimum)


def _morph_numpy(gray: Any, size: int, *, minimum: bool) -> Any:
    single = gray if gray.ndim == 2 else gray[:, :, 0]
    source = single.astype("float32")
    height, width = source.shape[:2]
    reduced = np.asarray(_sweep_numpy(source, 2 * max(size // 2, 1) + 1, minimum, axis=0))
    reduced = np.asarray(_sweep_numpy(reduced, 2 * max(size // 2, 1) + 1, minimum, axis=1))
    result = np.clip(reduced, 0, 255).astype("uint8")
    if gray.ndim == 2:
        return result
    return np.repeat(result[:, :, None], gray.shape[2], axis=2).astype("uint8")


def _sweep_numpy(values: Any, span: int, minimum: bool, axis: int) -> Any:
    """Running min/max along *axis* using a monotonic deque, edge-extended."""
    height, width = values.shape
    lines = values if axis == 1 else values.T
    result = np.empty_like(lines)
    for index in range(lines.shape[0]):
        result[index] = _sweep_line(lines[index], span, minimum)
    return result if axis == 1 else result.T


def _sweep_line(values: Any, span: int, minimum: bool) -> list[float]:
    """Running min/max over a window of *span*, edge-extended at both ends."""
    from collections import deque  # noqa: PLC0415 - only needed on this path

    length = len(values)
    radius = span // 2
    window: deque[int] = deque()
    out: list[float] = []
    for index in range(length + radius):
        if index < length:
            value = float(values[index])
            while window and (
                float(values[window[-1]]) >= value if minimum
                else float(values[window[-1]]) <= value
            ):
                window.pop()
            window.append(index)
        while window and window[0] < index - span + 1:
            window.popleft()
        out.append(float(values[window[0] if window[0] < length else min(index, length - 1)]))
    return out[:length]


def _morph_list(gray: Any, size: int, *, minimum: bool) -> Any:
    span = 2 * max(size // 2, 1) + 1
    rows = [_sweep_line(row, span, minimum) for row in gray]
    height, width = len(rows), len(rows[0]) if rows else 0
    columns = [_sweep_line([rows[row][column] for row in range(height)], span, minimum)
               for column in range(width)]
    return [
        [max(0, min(255, int(columns[column][row]))) for column in range(width)]
        for row in range(height)
    ]


def _convolve3(array: Any, kernel: Any) -> Any:
    """A 3x3 convolution with edge padding, matching OpenCV's ``filter2D``."""
    height, width = array.shape[:2]
    source = array if array.ndim == 2 else array[:, :, 0]
    padded = np.pad(source.astype("float32"), ((1, 1), (1, 1)), mode="edge")
    out = np.zeros((height, width), dtype="float32")
    for row in range(3):
        for column in range(3):
            weight = float(kernel[row, column])
            if weight:
                out += weight * padded[row : row + height, column : column + width]
    return out


def _image_to_path(image: Any) -> str:
    """Materialise an image as a temp PNG for the tesseract CLI."""
    module = require_cv2("OCR from an array")
    handle, path = tempfile.mkstemp(suffix=".png", prefix="ecc-ocr-")
    try:
        module.imwrite(path, _as_bgr(image))
    except Exception as exc:  # noqa: BLE001
        raise OCRError(f"Cannot write the image for OCR: {exc}", engine="ocr") from exc
    return path


def _cleanup(path: str) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:  # pragma: no cover - best effort
        pass


def draw_detections(frame: Any, detections: Iterable[Detection]) -> Any:
    """Draw a box and a label per detection onto a copy of *frame*.

    Used by the view (which has OpenCV-free paths of its own) and by anything
    that wants a rendered image straight from the pipeline.
    """
    detections = list(detections)
    if not detections:
        return frame
    if cv2 is not None:
        canvas = frame.copy()
        for item in detections:
            cv2.rectangle(
                canvas, (item.x, item.y), (item.x + item.width, item.y + item.height),
                (0, 255, 0), 2,
            )
            cv2.putText(
                canvas, f"{item.label} {item.confidence:.2f}", (item.x, max(item.y - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA,
            )
        return canvas
    if np is None:
        return frame
    canvas = np.array(frame, copy=True)
    for item in detections:
        x, y = int(item.x), int(item.y)
        x2, y2 = x + int(item.width), y + int(item.height)
        canvas[max(y - 1, 0) : y + 1, x:x2] = (0, 255, 0)
        canvas[max(y2 - 1, 0) : y2 + 1, x:x2] = (0, 255, 0)
        canvas[max(y, 0) : y2, x : x + 1] = (0, 255, 0)
        canvas[max(y, 0) : y2, max(x2 - 1, 0) : x2] = (0, 255, 0)
    return canvas


def format_fps(fps: float) -> str:
    """``12.4`` -> ``"12.4 fps"`` for the status bar."""
    return f"{max(float(fps or 0.0), 0.0):.1f} fps"


def estimate_frame_interval(fps: float) -> float:
    """Seconds between frames, floored at 30 fps so a bad value cannot spin a core."""
    return max(1.0 / max(float(fps or 0.0), 1e-6), 1.0 / 30.0)


__all__ = [
    "DETECTOR_TYPES",
    "HAVE_CV2",
    "HAVE_NUMPY",
    "STEP_TYPES",
    "BaseSource",
    "CameraSource",
    "ColorBlobDetector",
    "ContourDetector",
    "ContourStep",
    "CropRoiStep",
    "CVPipelineSpec",
    "CannyEdgeStep",
    "Detector",
    "EasyOCRBackend",
    "FlipRotateStep",
    "FrameResult",
    "GaussianBlurStep",
    "GrayscaleStep",
    "HOGPersonDetector",
    "HsvColorMaskStep",
    "HsvColorMaskStep",
    "ImageSource",
    "MorphStep",
    "OCRBackend",
    "OverlayTextStep",
    "SharpenStep",
    "Source",
    "Step",
    "SyntheticSource",
    "TesseractOCR",
    "ThresholdStep",
    "VideoSource",
    "apply_steps",
    "available_ocr_backends",
    "build_steps",
    "detect",
    "detector_from_dict",
    "draw_detections",
    "estimate_frame_interval",
    "format_fps",
    "have",
    "make_ocr",
    "make_source",
    "ocr_available",
    "ocr_install_hint",
    "require_cv2",
    "require_numpy",
    "run_forever",
    "run_once",
    "spec_from_row",
    "step_from_dict",
    "steps_to_dicts",
]