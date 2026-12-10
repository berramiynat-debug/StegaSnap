"""Screen and paper-document detection interfaces for BLACKGLASS."""

from blackglass.detection.labels import load_yolo_boxes, validate_yolo_label_file
from blackglass.detection.types import CLASSES, CLASS_TO_ID, Detection
from blackglass.detection.yolo import YoloDetector, detect

__all__ = [
    "CLASSES",
    "CLASS_TO_ID",
    "Detection",
    "YoloDetector",
    "detect",
    "load_yolo_boxes",
    "validate_yolo_label_file",
]
