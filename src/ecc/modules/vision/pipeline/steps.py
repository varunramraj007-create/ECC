"""Processing steps applied to each frame, and their dict (de)serialisation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ecc.core.errors import VisionError

from ._deps import cv2, np, require_cv2, require_numpy
from .imaging import (
    _as_array,
    _as_bgr,
    _as_gray,
    _box_blur,
    _convolve3,
    _dilate,
    _erode,
    _is_binary,
    _luma,
    _mean,
    _otsu,
    _shape_of,
)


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
