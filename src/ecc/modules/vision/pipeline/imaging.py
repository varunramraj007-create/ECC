"""Image helpers that work with numpy arrays or plain nested lists, plus drawing."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ecc.core.errors import OCRError

from ._deps import cv2, np, require_cv2, require_numpy
from .datatypes import Detection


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
