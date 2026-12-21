"""Shared canonical detection types and box geometry for BLACKGLASS (BG-C1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

CLASSES: tuple[str, ...] = ("screen", "paper_document")
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
CONTRACT_VERSION = "BG-C1"

Box = tuple[int, int, int, int]


def canonicalize_box(
    coords: tuple[float, float, float, float],
    width: int,
    height: int,
) -> Box | None:
    """Convert float xyxy coordinates to canonical half-open integer Box.

    BG-C1 §3 rules:
    - Floor lower edges (x1, y1), ceil upper edges (x2, y2).
    - Clip once to [0, W] x [0, H].
    - Reject non-finite, degenerate (x1 >= x2 or y1 >= y2), or fully out-of-bounds boxes.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive (W, H), got ({width}, {height})")
    x1_f, y1_f, x2_f, y2_f = coords
    if not all(math.isfinite(v) for v in (x1_f, y1_f, x2_f, y2_f)):
        raise ValueError(f"Non-finite box coordinates: {coords}")
    if x2_f <= x1_f or y2_f <= y1_f:
        return None
    x1 = max(0, min(width, math.floor(x1_f)))
    y1 = max(0, min(height, math.floor(y1_f)))
    x2 = max(0, min(width, math.ceil(x2_f)))
    y2 = max(0, min(height, math.ceil(y2_f)))
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)


def validate_canonical_box(box: Box, width: int, height: int) -> None:
    """Raise ValueError if box violates BG-C1 canonical half-open bounds."""
    if len(box) != 4:
        raise ValueError(f"Box must have 4 elements (x1, y1, x2, y2), got {box!r}")
    x1, y1, x2, y2 = box
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in box):
        raise ValueError(f"Canonical box coordinates must be integers, got {box!r}")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(
            f"Canonical box {box} out of half-open bounds for image (W={width}, H={height})"
        )


@dataclass(frozen=True)
class Region:
    """BG-C1 canonical detected region in EXIF-oriented original-image pixels."""

    id: str
    box: Box
    label: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError(f"Region id must be a non-empty string, got {self.id!r}")
        if self.label not in CLASS_TO_ID:
            raise ValueError(
                f"Unknown label {self.label!r}; expected one of {CLASSES}"
            )
        if len(self.box) != 4:
            raise ValueError(f"Box must have 4 coordinates, got {self.box!r}")
        x1, y1, x2, y2 = self.box
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in self.box):
            raise ValueError(f"Box coordinates must be ints, got {self.box!r}")
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid canonical box {self.box}: require 0 <= x1 < x2 and 0 <= y1 < y2")
        if self.confidence is not None:
            if not isinstance(self.confidence, (int, float)) or isinstance(self.confidence, bool):
                raise ValueError(f"Confidence must be float or None, got {self.confidence!r}")
            conf_f = float(self.confidence)
            if not math.isfinite(conf_f) or not (0.0 <= conf_f <= 1.0):
                raise ValueError(f"Confidence must be finite in [0.0, 1.0], got {self.confidence!r}")

    @property
    def class_id(self) -> int:
        return CLASS_TO_ID[self.label]

    @property
    def class_name(self) -> str:
        """Backward-compatible alias for label."""
        return self.label

    @property
    def bbox(self) -> Box:
        """Backward-compatible alias for box."""
        return self.box


# Backward-compatible alias during transition to BG-C1 Region
Detection = Region


def make_region(
    *,
    region_id: str,
    box: Box,
    label: str,
    confidence: float | None = None,
) -> Region:
    return Region(id=region_id, box=box, label=label, confidence=confidence)
