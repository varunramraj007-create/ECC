"""Object detectors: colour blobs, contours and HOG people."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ecc.core.errors import VisionError

from ._deps import cv2, np, require_cv2, require_numpy
from .datatypes import Detection
from .imaging import _as_array, _as_gray, _is_binary, _luma_pixel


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
