"""Shared detection types and class definitions for BLACKGLASS."""

from __future__ import annotations

from dataclasses import dataclass

CLASSES: tuple[str, ...] = ("screen", "paper_document")
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class Detection:
    """Axis-aligned bounding box in pixel coordinates [x1, y1, x2, y2]."""

    bbox: tuple[float, float, float, float]
    class_name: str
    class_id: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.class_id not in range(len(CLASSES)):
            raise ValueError(f"Unknown class_id {self.class_id}; expected 0..{len(CLASSES) - 1}")
        if self.class_name != CLASSES[self.class_id]:
            raise ValueError(
                f"class_name {self.class_name!r} does not match class_id {self.class_id} "
                f"({CLASSES[self.class_id]!r})"
            )
        x1, y1, x2, y2 = self.bbox
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bbox {self.bbox}: expected x2 >= x1 and y2 >= y1")
