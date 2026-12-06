"""Computer-vision module: capture sources, pipelines, detections and OCR.

Three pieces, following the shape every ECC module has:

* :mod:`.pipeline` - frame sources, the built-in step registry, detectors, OCR
  backends and :func:`run_once` / :func:`run_forever`.  No Qt, no database.
* :mod:`.service` - :class:`~ecc.modules.vision.service.VisionService`, the
  headless backend: pipeline CRUD, worker-thread runs, ``CVRun``/``CVDetection``
  persistence, still capture, OCR and camera enumeration.  **No Qt widgets.**
* :mod:`.view` - :class:`~ecc.modules.vision.view.VisionWidget` and friends.

Optional dependencies are handled at *invocation* time, never at import time:
neither numpy, OpenCV nor Tesseract is needed to import this package, start the
service or open the tab.  A step that needs OpenCV raises
:class:`~ecc.core.errors.VisionError` with an install hint when it runs, and
:class:`~ecc.modules.vision.pipeline.SyntheticSource` keeps the demo working with
no hardware at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ecc.core.events import EventBus

from .pipeline import (
    DETECTOR_TYPES,
    HAVE_CV2,
    HAVE_NUMPY,
    STEP_TYPES,
    BaseSource,
    CameraSource,
    CannyEdgeStep,
    ColorBlobDetector,
    ContourDetector,
    ContourStep,
    CropRoiStep,
    CVPipelineSpec,
    Detection,
    Detector,
    EasyOCRBackend,
    FlipRotateStep,
    FrameResult,
    GaussianBlurStep,
    GrayscaleStep,
    HOGPersonDetector,
    HsvColorMaskStep,
    ImageSource,
    MorphStep,
    OCRBackend,
    OverlayTextStep,
    SharpenStep,
    Source,
    Step,
    SyntheticSource,
    TesseractOCR,
    ThresholdStep,
    VideoSource,
    available_ocr_backends,
    build_steps,
    detect,
    detector_from_dict,
    draw_detections,
    estimate_frame_interval,
    format_fps,
    have,
    make_ocr,
    make_source,
    ocr_available,
    ocr_install_hint,
    run_forever,
    run_once,
    spec_from_row,
    step_from_dict,
    steps_to_dicts,
)
from .service import VisionService

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .view import (
        CapturePanel,
        DetectionTable,
        FrameView,
        OCRPanel,
        PipelineEditor,
        StepRow,
        VisionWidget,
    )

MODULE_ID = "vision"
MODULE_TITLE = "Computer Vision"


def register(container: Any, events: EventBus) -> VisionService:
    """Create the service and register it under ``"vision"``."""
    service = VisionService(container, events)
    container.register(service, MODULE_ID, replace=True)
    return service


def create_view(container: Any, events: EventBus, parent: Any = None) -> VisionWidget:
    """Create the module's main widget (:class:`~.view.VisionWidget`)."""
    from .view import VisionWidget

    return VisionWidget(container, events, parent)


def __getattr__(name: str) -> Any:
    """Resolve the widget classes lazily (PEP 562).

    ``view`` imports PySide6, so importing ``ecc.modules.vision`` - and running a
    pipeline headlessly - must not require a Qt display.
    """
    widgets = {
        "CapturePanel",
        "DetectionTable",
        "FrameView",
        "OCRPanel",
        "PipelineEditor",
        "StepRow",
        "VisionWidget",
    }
    if name in widgets:
        from . import view

        return getattr(view, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DETECTOR_TYPES",
    "HAVE_CV2",
    "HAVE_NUMPY",
    "MODULE_ID",
    "MODULE_TITLE",
    "STEP_TYPES",
    "BaseSource",
    "CameraSource",
    "CapturePanel",
    "ColorBlobDetector",
    "ContourDetector",
    "ContourStep",
    "CropRoiStep",
    "CVPipelineSpec",
    "CannyEdgeStep",
    "Detector",
    "Detection",
    "DetectionTable",
    "EasyOCRBackend",
    "FlipRotateStep",
    "FrameResult",
    "FrameView",
    "GaussianBlurStep",
    "GrayscaleStep",
    "HOGPersonDetector",
    "HsvColorMaskStep",
    "ImageSource",
    "MorphStep",
    "OCRBackend",
    "OCRPanel",
    "OverlayTextStep",
    "PipelineEditor",
    "SharpenStep",
    "Source",
    "Step",
    "StepRow",
    "SyntheticSource",
    "TesseractOCR",
    "ThresholdStep",
    "VideoSource",
    "VisionService",
    "VisionWidget",
    "available_ocr_backends",
    "build_steps",
    "create_view",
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
    "register",
    "run_forever",
    "run_once",
    "spec_from_row",
    "step_from_dict",
    "steps_to_dicts",
]