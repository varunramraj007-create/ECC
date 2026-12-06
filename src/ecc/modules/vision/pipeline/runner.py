"""Pipeline specs and the loop that runs source -> steps -> detector -> OCR."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from ecc.core.errors import VisionError
from ecc.core.logging_setup import get_logger

from ._deps import HAVE_CV2, HAVE_NUMPY, np
from .datatypes import Detection, FrameResult, Source
from .detectors import ColorBlobDetector, ContourDetector, Detector
from .sources import SyntheticSource, make_source
from .steps import Step, build_steps, step_from_dict, steps_to_dicts

_log = get_logger(__name__)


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
