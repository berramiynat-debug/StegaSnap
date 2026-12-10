"""YOLO-format bounding-box label parsing and QA validation."""

from __future__ import annotations

import math
from pathlib import Path

from blackglass.detection.types import CLASSES, Detection


def validate_yolo_label_file(label_path: Path) -> list[str]:
    """Return a list of validation error messages for a YOLO .txt label file."""
    errors: list[str] = []
    if not label_path.exists():
        return [f"missing label file: {label_path}"]

    text = label_path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(
                f"{label_path}:{line_no}: expected 5 fields (class cx cy w h), got {len(parts)}"
            )
            continue
        try:
            class_id = int(parts[0])
        except ValueError:
            errors.append(f"{label_path}:{line_no}: invalid integer class_id {parts[0]!r}")
            continue
        if class_id not in range(len(CLASSES)):
            errors.append(
                f"{label_path}:{line_no}: class_id {class_id} out of range 0..{len(CLASSES) - 1}"
            )
        try:
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            errors.append(f"{label_path}:{line_no}: non-numeric box coordinates {parts[1:]!r}")
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            errors.append(f"{label_path}:{line_no}: non-finite coordinates")
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            errors.append(f"{label_path}:{line_no}: center ({cx}, {cy}) outside [0, 1]")
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"{label_path}:{line_no}: size ({w}, {h}) must be in (0, 1]")
    return errors


def load_yolo_boxes(label_path: Path, width: int, height: int) -> list[Detection]:
    """Load a YOLO .txt label file into pixel-space Detection objects."""
    errors = validate_yolo_label_file(label_path)
    if errors:
        raise ValueError("; ".join(errors))
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height})")

    boxes: list[Detection] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        class_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        x1 = max(0.0, (cx - w / 2.0) * width)
        y1 = max(0.0, (cy - h / 2.0) * height)
        x2 = min(float(width), (cx + w / 2.0) * width)
        y2 = min(float(height), (cy + h / 2.0) * height)
        boxes.append(
            Detection(
                bbox=(x1, y1, x2, y2),
                class_name=CLASSES[class_id],
                class_id=class_id,
                confidence=1.0,
            )
        )
    return boxes
