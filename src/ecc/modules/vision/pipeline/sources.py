"""Frame sources: synthetic scenes, still images, video files and cameras."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ecc.core.errors import VisionError
from ecc.core.logging_setup import get_logger

from ._deps import np, require_cv2, require_numpy
from .datatypes import Source
from .imaging import _gray_to_bgr

_log = get_logger(__name__)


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
