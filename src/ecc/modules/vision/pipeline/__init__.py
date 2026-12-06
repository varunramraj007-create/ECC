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

Layout:

* :mod:`._deps`     - optional numpy / OpenCV imports and install hints
* :mod:`.datatypes` - ``Source``, ``Detection``, ``FrameResult``
* :mod:`.imaging`   - pure-Python/numpy image helpers and drawing
* :mod:`.sources`   - synthetic, image, video and camera sources
* :mod:`.steps`     - processing steps and their (de)serialisation
* :mod:`.detectors` - blob, contour and HOG person detectors
* :mod:`.ocr`       - Tesseract and EasyOCR backends
* :mod:`.runner`    - pipeline specs and the run loop
"""

from __future__ import annotations

from ._deps import HAVE_CV2, HAVE_NUMPY, have, require_cv2, require_numpy
from .datatypes import Detection, FrameResult, Source
from .detectors import (
    DETECTOR_TYPES,
    ColorBlobDetector,
    ContourDetector,
    Detector,
    HOGPersonDetector,
    detector_from_dict,
)
from .imaging import draw_detections, estimate_frame_interval, format_fps
from .ocr import (
    EasyOCRBackend,
    OCRBackend,
    TesseractOCR,
    available_ocr_backends,
    make_ocr,
    ocr_available,
    ocr_install_hint,
)
from .runner import CVPipelineSpec, apply_steps, detect, run_forever, run_once, spec_from_row
from .sources import (
    BaseSource,
    CameraSource,
    ImageSource,
    SyntheticSource,
    VideoSource,
    make_source,
)
from .steps import (
    STEP_TYPES,
    CannyEdgeStep,
    ContourStep,
    CropRoiStep,
    FlipRotateStep,
    GaussianBlurStep,
    GrayscaleStep,
    HsvColorMaskStep,
    MorphStep,
    OverlayTextStep,
    SharpenStep,
    Step,
    ThresholdStep,
    build_steps,
    step_from_dict,
    steps_to_dicts,
)

__all__ = [
    "Detection",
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
