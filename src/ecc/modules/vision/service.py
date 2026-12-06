"""Headless computer-vision service: pipelines, detection runs, OCR.

Registered as ``"vision"``.  **No Qt widgets** - pipelines run on plain
worker threads and every outcome is published on the event bus.

Responsibilities
----------------
* CRUD for ``CVPipeline`` rows, which are the persisted form of a
  :class:`~ecc.modules.vision.pipeline.CVPipelineSpec`.
* Running pipelines on a worker thread, publishing
  :data:`~ecc.core.events.Topic.CV_FRAME_CAPTURED`,
  :data:`~ecc.core.events.Topic.CV_DETECTIONS` and
  :data:`~ecc.core.events.Topic.CV_PIPELINE_ERROR`.
* Writing a ``CVRun`` per run plus its ``CVDetection`` rows, bounded by
  ``vision.detections_db_limit`` so an overnight capture cannot fill the disk.
* Still-frame capture, OCR and camera enumeration.

Graceful degradation is the design centre here.  Neither numpy nor OpenCV is
required to import this module or start the service; a missing dependency makes
a specific operation fail with an actionable message, not the whole feature.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecc.core.errors import OCRError, StorageError, VisionError
from ecc.core.events import EventBus, Topic
from ecc.core.logging_setup import get_logger
from ecc.data.models import CVDetection, CVPipeline, CVRun, OCRResult
from ecc.data.repositories.base import BaseRepository
from ecc.modules.vision.pipeline import (
    HAVE_CV2,
    HAVE_NUMPY,
    CVPipelineSpec,
    FrameResult,
    Source,
    available_ocr_backends,
    build_steps,
    make_ocr,
    make_source,
    ocr_available,
    run_forever,
    run_once,
    spec_from_row,
    steps_to_dicts,
)

_log = get_logger(__name__)

#: Frame results kept in memory for the view to poll, per pipeline.
FRAME_HISTORY = 8

#: How long :meth:`VisionService.stop` waits for a worker to notice its stop
#: event before giving up and reporting a leak.
STOP_JOIN_TIMEOUT = 5.0


@dataclass
class _Runner:
    """A pipeline running on its own thread."""

    pipeline_id: int
    name: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    frames: deque[FrameResult] = field(default_factory=lambda: deque(maxlen=FRAME_HISTORY))
    started_at: float = field(default_factory=time.time)
    frame_count: int = 0
    detection_count: int = 0
    error: str = ""
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    @property
    def uptime(self) -> float:
        return max(0.0, time.time() - self.started_at)


class VisionService:
    """Capture pipelines, detection history and OCR.  Registered as ``"vision"``."""

    name = "vision"

    def __init__(
        self,
        container: Any = None,
        events: EventBus | None = None,
        *,
        config: Any = None,
    ) -> None:
        from ecc.core.config import config_store

        self.container = container
        self.events = events or EventBus()
        self.config = config or config_store.load()
        self._vision = self.config.vision
        self._lock = threading.RLock()
        self._runners: dict[int, _Runner] = {}
        self._detection_limit = int(getattr(self._vision, "detections_db_limit", 500) or 500)
        self._started = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Mark every stored pipeline inactive - no pipeline auto-starts."""
        if self._started:
            return
        self._started = True
        try:
            self._deactivate_all()
        except StorageError as exc:
            _log.warning("vision.start_reset_failed error=%s", exc)
        _log.info(
            "vision.started numpy=%s cv2=%s ocr=%s",
            HAVE_NUMPY, HAVE_CV2, available_ocr_backends(self._tesseract_cmd()),
        )

    def stop(self) -> None:
        """Stop every running pipeline and release its camera/file handle."""
        with self._lock:
            runners = list(self._runners.values())
        for runner in runners:
            self.stop_pipeline(runner.pipeline_id)
        self._started = False

    # ------------------------------------------------------ pipeline CRUD
    def create_pipeline(
        self,
        name: str,
        source: str | Source | None = None,
        steps: Sequence[Any] | None = None,
        roi: Sequence[int] | None = None,
        description: str = "",
        project_id: int | None = None,
    ) -> CVPipeline:
        """Create and persist a pipeline row."""
        text = (name or "").strip() or "Untitled pipeline"
        spec_source = _source_text(source) if source is not None else "synthetic:shapes"
        payload = steps_to_dicts(build_steps(steps or ()))
        try:
            with self._db().session() as session:
                row = CVPipeline(
                    project_id=project_id if project_id is not None else self._project_id(),
                    name=text,
                    description=description,
                    source=spec_source,
                    steps=payload,
                    roi=[int(value) for value in (roi or ())],
                    is_active=False,
                )
                session.add(row)
                session.flush()
                row_id = row.id
        except StorageError as exc:
            raise VisionError(f"Cannot save pipeline {text!r}: {exc}", name=text) from exc
        return self.pipeline(row_id) or CVPipeline(name=text, source=spec_source)

    def update_pipeline(
        self,
        pipeline_id: int,
        *,
        name: str | None = None,
        source: Any = None,
        steps: Sequence[Any] | None = None,
        roi: Sequence[int] | None = None,
        description: str | None = None,
    ) -> CVPipeline | None:
        """Patch a stored pipeline; ``None`` fields are left alone."""
        with self._db().session() as session:
            row = BaseRepository(CVPipeline, session).get(pipeline_id)
            if row is None:
                return None
            if name is not None:
                row.name = name.strip() or row.name
            if source is not None:
                row.source = _source_text(source)
            if steps is not None:
                row.steps = steps_to_dicts(build_steps(steps))
            if roi is not None:
                row.roi = [int(value) for value in roi]
            if description is not None:
                row.description = description
            session.flush()
        return self.pipeline(pipeline_id)

    def delete_pipeline(self, pipeline_id: int) -> bool:
        """Stop the pipeline if it is running, then delete its row."""
        self.stop_pipeline(pipeline_id)
        try:
            with self._db().session() as session:
                row = BaseRepository(CVPipeline, session).get(pipeline_id)
                if row is None:
                    return False
                session.delete(row)
                session.flush()
        except StorageError as exc:
            _log.warning("vision.pipeline_delete_failed id=%s error=%s", pipeline_id, exc)
            return False
        return True

    def pipeline(self, pipeline_id: int) -> CVPipeline | None:
        try:
            with self._db().session() as session:
                return BaseRepository(CVPipeline, session).get(pipeline_id)
        except StorageError as exc:
            _log.warning("vision.pipeline_load_failed id=%s error=%s", pipeline_id, exc)
            return None

    def pipelines(self) -> list[CVPipeline]:
        """Every stored pipeline, newest name-ordered."""
        try:
            with self._db().session() as session:
                stmt = BaseRepository(CVPipeline, session).session.query(CVPipeline).order_by(
                    CVPipeline.name
                )
                return list(stmt.all())
        except StorageError as exc:
            _log.warning("vision.pipelines_failed error=%s", exc)
            return []

    def spec_for(self, pipeline_id: int) -> CVPipelineSpec:
        """Build a runnable spec from a stored pipeline.

        Raises :class:`~ecc.core.errors.VisionError` when the id is unknown, so a
        typo surfaces immediately instead of as a thread that never starts.
        """
        row = self.pipeline(pipeline_id)
        if row is None:
            raise VisionError(f"No such pipeline: {pipeline_id}", pipeline_id=pipeline_id)
        return spec_from_row(row)

    # --------------------------------------------------------------- running
    def start_pipeline(self, pipeline_id: int) -> bool:
        """Run a stored pipeline on a worker thread.

        Returns ``False`` when it was already running.  Events flow:
        ``CV_FRAME_CAPTURED`` per frame, then ``CV_DETECTIONS`` when the frame
        had any, and ``CV_PIPELINE_ERROR`` if it failed.

        Named ``start_pipeline``, not ``start``: the container calls ``start()``
        for the service lifecycle, and overloading that name for "start a run"
        would make one method mean two things.
        """
        with self._lock:
            existing = self._runners.get(pipeline_id)
            if existing is not None and existing.running:
                return False
        spec = self.spec_for(pipeline_id)
        runner = _Runner(pipeline_id=pipeline_id, name=spec.name)
        with self._lock:
            self._runners[pipeline_id] = runner
        self._set_active(pipeline_id, True)

        def loop() -> None:
            try:
                run_forever(spec, runner.stop_event, lambda result: self._on_frame(runner, result))
            except VisionError as exc:
                runner.error = str(exc)
                self._publish_error(runner, str(exc))
            except Exception as exc:  # noqa: BLE001 - a worker must never crash the app
                _log.exception("vision.pipeline_crashed id=%s", pipeline_id)
                runner.error = f"{type(exc).__name__}: {exc}"
                self._publish_error(runner, runner.error)
            finally:
                self._set_active(pipeline_id, False)

        runner.thread = threading.Thread(
            target=loop, name=f"ecc-vision-{pipeline_id}", daemon=True
        )
        runner.thread.start()
        self.events.publish(
            Topic.CV_PIPELINE_ERROR,
            source=self.name,
            pipeline_id=pipeline_id,
            name=spec.name,
            started=True,
            error="",
        )
        _log.info("vision.pipeline_started id=%s name=%s", pipeline_id, spec.name)
        return True

    #: Short alias - the view and the command palette both say "start".
    run_pipeline = start_pipeline

    def stop_pipeline(self, pipeline_id: int) -> bool:
        """Signal the worker and wait briefly for it to release the source."""
        with self._lock:
            runner = self._runners.pop(pipeline_id, None)
        if runner is None:
            return False
        runner.stop_event.set()
        thread = runner.thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=STOP_JOIN_TIMEOUT)
            if thread.is_alive():
                _log.warning("vision.pipeline_stuck id=%s", pipeline_id)
        self._set_active(pipeline_id, False)
        _log.info("vision.pipeline_stopped id=%s frames=%s", pipeline_id, runner.frame_count)
        return True

    halt_pipeline = stop_pipeline

    def stop_all(self) -> int:
        """Stop every running pipeline; returns how many were stopped."""
        with self._lock:
            ids = list(self._runners)
        return sum(1 for pipeline_id in ids if self.stop_pipeline(pipeline_id))

    def running_pipelines(self) -> list[int]:
        with self._lock:
            return [pid for pid, runner in self._runners.items() if runner.running]

    def is_running(self, pipeline_id: int) -> bool:
        with self._lock:
            runner = self._runners.get(pipeline_id)
        return bool(runner and runner.running)

    def latest_frame(self, pipeline_id: int) -> FrameResult | None:
        """The most recent :class:`FrameResult` for a running pipeline."""
        with self._lock:
            runner = self._runners.get(pipeline_id)
            if runner is None:
                return None
            with runner.lock:
                return runner.frames[-1] if runner.frames else None

    def runner_status(self) -> list[dict[str, Any]]:
        """Per-pipeline counters for the dashboard."""
        with self._lock:
            runners = list(self._runners.values())
        return [
            {
                "pipeline_id": runner.pipeline_id,
                "name": runner.name,
                "running": runner.running,
                "uptime": runner.uptime,
                "frames": runner.frame_count,
                "detections": runner.detection_count,
                "error": runner.error,
            }
            for runner in runners
        ]

    def _on_frame(self, runner: _Runner, result: FrameResult) -> None:
        """Called on the worker thread for every frame."""
        with runner.lock:
            runner.frames.append(result)
            if result.ok:
                runner.frame_count += 1
                runner.detection_count += len(result.detections)
            else:
                runner.error = result.error
        self.events.publish(
            Topic.CV_FRAME_CAPTURED,
            source=self.name,
            pipeline_id=runner.pipeline_id,
            name=runner.name,
            frame=result.frame,
            fps=result.fps,
            error=result.error,
            stats=result.stats,
            timestamp=result.timestamp,
        )
        if result.error:
            self._publish_error(runner, result.error)
            return
        if not result.detections:
            return
        run_row = self._persist_run(runner, result)
        self.events.publish(
            Topic.CV_DETECTIONS,
            source=self.name,
            pipeline_id=runner.pipeline_id,
            name=runner.name,
            run_id=run_row.id if run_row is not None else None,
            detections=[item.to_dict() for item in result.detections],
            count=len(result.detections),
            timestamp=result.timestamp,
        )

    def _publish_error(self, runner: _Runner, message: str) -> None:
        self.events.publish(
            Topic.CV_PIPELINE_ERROR,
            source=self.name,
            pipeline_id=runner.pipeline_id,
            name=runner.name,
            started=False,
            error=message,
        )

    # ------------------------------------------------------------ still frame
    def capture_once(
        self,
        source: Any = None,
        steps: Sequence[Any] | None = None,
        save: bool = False,
        *,
        pipeline_id: int | None = None,
        persist: bool = True,
    ) -> FrameResult:
        """Grab one frame, run *steps* over it, and return the result.

        Defaults to a :class:`SyntheticSource` so the Capture tab works with no
        camera attached.  Never raises for a runtime condition - a failure comes
        back in :attr:`FrameResult.error`, which the view shows.
        """
        spec = CVPipelineSpec(
            name=f"capture:{_source_text(source) if source is not None else 'synthetic'}",
            source=source if source is not None else make_source("synthetic:shapes"),
            steps=build_steps(steps or ()),
        )
        result = run_once(spec)
        self.events.publish(
            Topic.CV_FRAME_CAPTURED,
            source=self.name,
            pipeline_id=pipeline_id,
            name=spec.name,
            frame=result.frame,
            error=result.error,
            stats=result.stats,
            timestamp=result.timestamp,
        )
        if result.error:
            self.events.publish(
                Topic.CV_PIPELINE_ERROR,
                source=self.name,
                pipeline_id=pipeline_id,
                name=spec.name,
                started=False,
                error=result.error,
            )
            return result
        if result.detections:
            run_row = (
                self._persist_run(_Runner(pipeline_id=pipeline_id or 0, name=spec.name), result)
                if persist
                else None
            )
            self.events.publish(
                Topic.CV_DETECTIONS,
                source=self.name,
                pipeline_id=pipeline_id,
                name=spec.name,
                run_id=run_row.id if run_row is not None else None,
                detections=[item.to_dict() for item in result.detections],
                count=len(result.detections),
                timestamp=result.timestamp,
            )
        if save and result.frame is not None:
            result.stats["saved_to"] = str(self.save_frame(result.frame))
        return result

    def capture_detect(
        self,
        source: Any = None,
        detectors: Sequence[Any] | None = None,
    ) -> FrameResult:
        """One frame with explicit detectors and no steps."""
        spec = CVPipelineSpec(
            name="capture",
            source=source if source is not None else "synthetic:shapes",
            detectors=list(detectors or ()),
        )
        return run_once(spec)

    def save_frame(self, frame: Any, path: str | Path | None = None) -> Path:
        """Write a frame to ``vision.save_dir`` (or *path*); returns the file."""
        target = Path(path) if path else self._save_dir() / f"frame-{int(time.time() * 1000)}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        module = _require_cv2("saving frames")
        if not module.imwrite(str(target), frame):
            raise VisionError(f"Cannot write frame to {target}", path=str(target))
        _log.info("vision.frame_saved path=%s", target)
        return target

    # --------------------------------------------------------- camera devices
    def capture_devices(self, limit: int = 4) -> list[dict[str, Any]]:
        """Enumerate cameras by trying to open indices ``0..limit-1``.

        Probing rather than trusting a count, because the index space is sparse
        on most machines and enumerating is the only reliable answer.  Each
        probe is opened *and released*, so no device is left claimed.
        """
        if not HAVE_CV2:
            raise VisionError(
                "OpenCV is not installed, so cameras cannot be enumerated - "
                "install it with `pip install opencv-python`.",
                reason="cv2_missing",
            )
        import cv2  # noqa: PLC0415 - guarded by HAVE_CV2 above

        found: list[dict[str, Any]] = []
        for index in range(max(int(limit), 1)):
            capture = None
            try:
                capture = cv2.VideoCapture(index)
                if not capture.isOpened():
                    continue
                found.append(
                    {
                        "device": index,
                        "name": f"Camera {index}",
                        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                        "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - a bad index must not stop the sweep
                _log.debug("vision.camera_probe_failed index=%s error=%s", index, exc)
            finally:
                if capture is not None:
                    try:
                        capture.release()
                    except Exception:  # noqa: BLE001 - best effort
                        pass
        _log.info("vision.cameras_found count=%d", len(found))
        return found

    # --------------------------------------------------------------- history
    def recent_runs(self, limit: int = 20) -> list[CVRun]:
        """The most recent ``CVRun`` rows, newest first."""
        try:
            with self._db().session() as session:
                stmt = (
                    session.query(CVRun)
                    .order_by(CVRun.started_at.desc(), CVRun.id.desc())
                    .limit(max(int(limit), 1))
                )
                return list(stmt.all())
        except StorageError as exc:
            _log.warning("vision.recent_runs_failed error=%s", exc)
            return []

    def recent_detections(self, run_id: int | None = None, limit: int = 200) -> list[CVDetection]:
        """Detections for one run, or across all runs when *run_id* is ``None``."""
        try:
            with self._db().session() as session:
                stmt = session.query(CVDetection)
                if run_id is not None:
                    stmt = stmt.filter(CVDetection.run_id == run_id)
                return list(stmt.order_by(CVDetection.id.desc()).limit(max(int(limit), 1)))
        except StorageError as exc:
            _log.warning("vision.recent_detections_failed error=%s", exc)
            return []

    def detection_labels(self) -> list[str]:
        """Every distinct label seen, for the detection table's filter combo."""
        labels: set[str] = set()
        for detection in self.recent_detections(limit=1000):
            if detection.label:
                labels.add(detection.label)
        return sorted(labels)

    def _persist_run(self, runner: _Runner, result: FrameResult) -> CVRun | None:
        """Write a ``CVRun`` plus its ``CVDetection`` rows, then prune."""
        if not result.detections:
            return None
        try:
            with self._db().session() as session:
                row = CVRun(
                    pipeline_id=runner.pipeline_id or None,
                    project_id=self._project_id(),
                    started_at=result.timestamp,
                    duration_ms=float(result.stats.get("duration_ms", 0.0)),
                    fps=float(result.fps),
                    frame_count=1,
                    status="error" if result.error else "ok",
                    error=result.error[:4000],
                    stats=_jsonable(result.stats),
                )
                session.add(row)
                session.flush()
                for item in result.detections:
                    session.add(
                        CVDetection(
                            run_id=row.id,
                            label=item.label[:80],
                            confidence=float(item.confidence),
                            x=int(item.x),
                            y=int(item.y),
                            width=int(item.width),
                            height=int(item.height),
                            tracker_id=item.tracker_id,
                            meta=_jsonable(item.meta),
                        )
                    )
                session.flush()
                run_id = row.id
            self._prune_detections()
        except StorageError as exc:
            _log.warning("vision.persist_run_failed error=%s", exc)
            return None
        return self._run_by_id(run_id)

    def _run_by_id(self, run_id: int) -> CVRun | None:
        try:
            with self._db().session() as session:
                return session.get(CVRun, run_id)
        except StorageError:
            return None

    def _prune_detections(self) -> int:
        """Drop the oldest runs so the detection tables stay bounded.

        Bounded by ``vision.detections_db_limit`` (a row count, applied per run
        so a run's detections are not left orphaned) - a long capture session
        must not grow the database without limit.
        """
        try:
            with self._db().session() as session:
                rows = (
                    session.query(CVRun.id)
                    .order_by(CVRun.started_at.desc(), CVRun.id.desc())
                    .all()
                )
                # ``query(CVRun.id)`` yields Row tuples, not bare ids.
                run_ids = [int(row[0]) for row in rows]
                excess = run_ids[self._detection_limit :]
                if not excess:
                    return 0
                session.query(CVDetection).filter(CVDetection.run_id.in_(excess)).delete(
                    synchronize_session=False
                )
                session.query(CVRun).filter(CVRun.id.in_(excess)).delete(synchronize_session=False)
                session.flush()
        except StorageError as exc:
            _log.debug("vision.prune_failed error=%s", exc)
            return 0
        _log.debug("vision.pruned_runs count=%d", len(excess))
        return len(excess)

    # ------------------------------------------------------------------- OCR
    def run_ocr(
        self,
        image: str | Path | Any,
        language: str = "eng",
        *,
        pipeline_id: int | None = None,
        persist: bool = True,
    ) -> OCRResult | None:
        """Recognise text in an image path or array and persist the result.

        Returns an ``OCRResult`` row, or ``None`` when persistence is off.
        Raises :class:`~ecc.core.errors.OCRError` - with an install hint - when
        no engine is installed; that is the one failure the caller must handle,
        because there is nothing to show.
        """
        backend = make_ocr("tesseract", self._tesseract_cmd())
        payload = _load_image(image)
        started = time.perf_counter()
        text, boxes, confidence = backend.read(payload, language)
        duration_ms = (time.perf_counter() - started) * 1000
        words = [token for token in text.split() if token]
        run_id = None
        if persist:
            run_row = self._record_ocr_run(image, duration_ms)
            run_id = run_row.id if run_row is not None else None
        row = None
        if run_id is not None:
            try:
                with self._db().session() as session:
                    row = OCRResult(
                        run_id=run_id,
                        language=language,
                        engine=backend.name,
                        text=text[:20000],
                        confidence=float(confidence),
                        word_count=len(words),
                        duration_ms=duration_ms,
                        boxes=_jsonable(boxes)[:200],
                        meta={"source": str(image)[:400], "pipeline_id": pipeline_id},
                    )
                    session.add(row)
                    session.flush()
                    row_id = row.id
            except StorageError as exc:
                _log.warning("vision.ocr_persist_failed error=%s", exc)
                row = None
            else:
                # ``row`` was made inside a session that has since closed, so
                # re-read it: a detached instance would raise on lazy load.
                try:
                    with self._db().session() as session:
                        row = session.get(OCRResult, row_id)
                except StorageError:
                    pass
        self.events.publish(
            Topic.CV_OCR_RESULT,
            source=self.name,
            run_id=run_id,
            language=language,
            engine=backend.name,
            text=text,
            confidence=float(confidence),
            word_count=len(words),
            duration_ms=duration_ms,
            pipeline_id=pipeline_id,
        )
        return row

    def ocr_status(self) -> dict[str, Any]:
        """What OCR is available, for the panel's status line."""
        engines = available_ocr_backends(self._tesseract_cmd())
        return {
            "available": bool(engines),
            "engines": engines,
            "command": self._tesseract_cmd() or "tesseract",
        }

    def _record_ocr_run(self, image: Any, duration_ms: float) -> CVRun | None:
        try:
            with self._db().session() as session:
                row = CVRun(
                    project_id=self._project_id(),
                    started_at=time.time(),
                    duration_ms=duration_ms,
                    frame_count=1,
                    status="ok",
                    frame_path=str(image)[:1000] if isinstance(image, (str, Path)) else "",
                    stats={"kind": "ocr"},
                )
                session.add(row)
                session.flush()
                return row
        except StorageError as exc:
            _log.debug("vision.ocr_run_failed error=%s", exc)
            return None

    def ocr_history(self, limit: int = 20) -> list[OCRResult]:
        """Recent OCR results, newest first."""
        try:
            with self._db().session() as session:
                return list(
                    session.query(OCRResult)
                    .order_by(OCRResult.created_at.desc(), OCRResult.id.desc())
                    .limit(max(int(limit), 1))
                )
        except StorageError as exc:
            _log.warning("vision.ocr_history_failed error=%s", exc)
            return []

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        """Environment and counters for the dashboard header."""
        with self._lock:
            runners = list(self._runners.values())
        return {
            "numpy": HAVE_NUMPY,
            "cv2": HAVE_CV2,
            "ocr": available_ocr_backends(self._tesseract_cmd()),
            "running": sum(1 for runner in runners if runner.running),
            "frames": sum(runner.frame_count for runner in runners),
            "detections": sum(runner.detection_count for runner in runners),
            "pipelines": len(self.pipelines()),
            "detections_db_limit": self._detection_limit,
        }

    def capabilities(self) -> dict[str, bool]:
        """Feature flags the view uses to grey out what cannot work."""
        return {
            "numpy": HAVE_NUMPY,
            "cv2": HAVE_CV2,
            "ocr": ocr_available(self._tesseract_cmd()),
            "synthetic": True,  # always available - no hardware needed
        }

    # ------------------------------------------------------------- internals
    def _set_active(self, pipeline_id: int, active: bool) -> None:
        if not pipeline_id:
            return
        try:
            with self._db().session() as session:
                row = BaseRepository(CVPipeline, session).get(pipeline_id)
                if row is None:
                    return
                row.is_active = active
                if active:
                    row.last_run_at = time.time()
                    row.run_count = int(row.run_count or 0) + 1
                session.flush()
        except StorageError as exc:
            _log.debug("vision.set_active_failed id=%s error=%s", pipeline_id, exc)

    def _deactivate_all(self) -> None:
        try:
            with self._db().session() as session:
                session.query(CVPipeline).filter(CVPipeline.is_active.is_(True)).update(
                    {CVPipeline.is_active: False}, synchronize_session=False
                )
                session.flush()
        except StorageError:
            return

    def _save_dir(self) -> Path:
        configured = str(getattr(self._vision, "save_dir", "") or "")
        if configured:
            return Path(configured).expanduser()
        from ecc.core.paths import get_paths

        return get_paths().data_dir / "captures"

    def _tesseract_cmd(self) -> str:
        return str(getattr(self._vision, "tesseract_cmd", "") or "")

    def _project_id(self) -> int | None:
        """The active project's id, so runs are grouped per project."""
        if self.container is None or not hasattr(self.container, "get"):
            return None
        workspace = self.container.get("workspace")
        project = getattr(workspace, "current", None) or getattr(workspace, "project", None)
        value = getattr(project, "id", None)
        return int(value) if value else None

    def _db(self) -> Any:
        if self.container is not None and hasattr(self.container, "get"):
            database = self.container.get("database")
            if database is not None:
                return database
        from ecc.data.db import db as default_db

        return default_db


# ================================================================== helpers


def _source_text(source: Any) -> str:
    """The string form of a source, for storage in ``cv_pipeline.source``."""
    if source is None:
        return "synthetic:shapes"
    if isinstance(source, str):
        return source
    info = getattr(source, "info", None)
    if callable(info):
        try:
            data = dict(info())
        except Exception:  # noqa: BLE001 - a label only; fall back to the type name
            return type(source).__name__.lower()
        kind = str(data.get("kind", ""))
        argument = data.get("device") or data.get("path") or data.get("pattern") or ""
        return f"{kind}:{argument}" if argument else kind
    return str(source)


def _load_image(image: Any) -> Any:
    """Turn a path or an array into something an OCR backend can read."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise OCRError(f"No such image: {path}", path=str(path))
        module = _require_cv2("reading images for OCR")
        frame = module.imread(str(path), module.IMREAD_COLOR)
        if frame is None:
            raise OCRError(f"Cannot decode {path}", path=str(path))
        return frame
    if hasattr(image, "shape"):
        return image
    raise OCRError(
        "run_ocr needs an image path or a frame array, "
        f"not {type(image).__name__}."
    )


def _require_cv2(feature: str) -> Any:
    if not HAVE_CV2:
        raise VisionError(
            f"OpenCV is required for {feature} - install it with `pip install opencv-python`.",
            reason="cv2_missing",
        )
    import cv2  # noqa: PLC0415 - guarded by HAVE_CV2

    return cv2


def _jsonable(value: Any) -> Any:
    """Coerce numpy scalars/arrays into JSON-serialisable Python.

    ``stats`` and ``meta`` land in JSON columns, so a numpy ``float64`` or an
    ndarray would raise on commit - a crash during detection persistence,
    which is the last place a crash is acceptable.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item") and hasattr(value, "size"):
        try:
            return _jsonable(value.tolist()) if value.size > 1 else value.item()
        except Exception:  # noqa: BLE001 - serialising for display; fall back to str()
            return str(value)
    return str(value)


__all__ = ["VisionService"]