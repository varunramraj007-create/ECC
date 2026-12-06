"""Core value types shared by sources, steps, detectors and the runner."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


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
