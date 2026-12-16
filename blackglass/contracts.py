"""BG-C1 shared typed records and public interface signatures.

This module is the single shared model module required by BG-C1 §3. It holds **types and
signatures only**; every algorithm lives in its owner's module.

Canonical geometry (``Box``, ``Region``, ``canonicalize_box``, the class map) is implemented by
Cemre in ``blackglass/detection/types.py`` (branch ``feature/cemre-yolo-e1``). It is not redefined
here, to avoid two lookalike types. ``Box`` below is the identical type alias
(``tuple[int, int, int, int]``, half-open xyxy, canonical EXIF-oriented original-image pixels);
after integration this module re-exports ``Region`` from ``blackglass.detection.types``
(see docs/decisions.md D-G0-4).

Contract text: docs/contracts/BG-C1.md (SHA-256 below). Freeze status: proposed, pending
sign-off by all five members (docs/decisions.md).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

CONTRACT_ID = "BG-C1"
CONTRACT_REVISION = 1
CONTRACT_VERSION = f"{CONTRACT_ID}/{CONTRACT_REVISION}"
CONTRACT_SHA256 = "ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5"
CONTRACT_PATH = "docs/contracts/BG-C1.md"

# Proposed class map (BG-C1 §3); identical to blackglass.detection.types.CLASSES (Cemre).
CLASS_NAMES: tuple[str, ...] = ("screen", "paper_document")

RGBImage = NDArray[np.uint8]  # H x W x 3, uint8, RGB, canonical EXIF-oriented pixels
Box = tuple[int, int, int, int]  # x1, y1, x2, y2; half-open; 0 <= x1 < x2 <= W, 0 <= y1 < y2 <= H


class OCRStatus(str, Enum):
    OK = "ok"
    ERROR = "error"


class ScoreStatus(str, Enum):
    OK = "ok"
    UNSUPPORTED = "unsupported"
    NOT_CALIBRATED = "not_calibrated"
    ERROR = "error"


SelectionKind = Literal["region", "line", "manual"]
OCRMode = Literal["raw", "gray_scale2x", "clahe", "adaptive"]  # cumulative, in this order
OCR_MODES: tuple[str, ...] = ("raw", "gray_scale2x", "clahe", "adaptive")
SPLITS: tuple[str, ...] = ("train", "val", "test")
KINDS: tuple[str, ...] = ("photo", "screenshot")


@dataclass(frozen=True)
class ImageInfo:
    image_id: str | None
    width: int
    height: int
    format: str  # "PNG" | "JPEG"
    exif_orientation: int | None


@dataclass(frozen=True)
class Word:
    id: str
    region_id: str
    box: Box
    text: str
    confidence: float  # Tesseract word confidence 0..100; negative (non-word) entries excluded


@dataclass(frozen=True)
class TextLine:
    id: str
    region_id: str
    box: Box
    text: str
    word_ids: tuple[str, ...]


@dataclass(frozen=True)
class OCRResult:
    status: OCRStatus
    words: tuple[Word, ...] = ()
    lines: tuple[TextLine, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Selection:
    kind: SelectionKind
    id: str
    box: Box


@dataclass(frozen=True)
class RedactionResult:
    image_rgb: RGBImage
    mask: NDArray[np.bool_]
    expanded_boxes: tuple[Box, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScoreResult:
    """Result of ``score_png``. Only ``status == ok`` carries a usable score.

    ``flagged`` is True/False only when a threshold is applied (status ok); it is None otherwise.
    ``not_calibrated`` may still carry a score (no threshold available). Errors are never a
    negative ("clean") result.
    """

    status: ScoreStatus
    score: float | None = None
    threshold: float | None = None
    flagged: bool | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        status = ScoreStatus(self.status)
        object.__setattr__(self, "status", status)
        if self.score is not None and not (isinstance(self.score, (int, float)) and math.isfinite(self.score)):
            raise ValueError(f"score must be finite or None, got {self.score!r}")
        if status is ScoreStatus.OK:
            if self.score is None:
                raise ValueError("status ok requires a score")
            if self.threshold is not None and self.flagged is None:
                raise ValueError("status ok with a threshold requires flagged")
        elif self.flagged is not None:
            raise ValueError(f"flagged must be None when status is {status.value}")
        if status in (ScoreStatus.UNSUPPORTED, ScoreStatus.ERROR) and not self.reason:
            raise ValueError(f"status {status.value} requires a reason")


@dataclass(frozen=True)
class VerificationResult:
    status: Literal["ok", "partial", "error"]
    per_target: tuple[Mapping[str, Any], ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


# --- Public interfaces (owner in brackets). Signatures only; see BG-C1 §3. ---------------------

class LoadVisible(Protocol):  # shared canonical decoder [owner: to confirm at G0]
    def __call__(self, raw_bytes: bytes) -> tuple[RGBImage, ImageInfo]: ...


class Detect(Protocol):  # [Cemre: yolo, Deniz: classical]
    def __call__(self, image_rgb: RGBImage, *, backend: str, config: Mapping[str, Any] | None) -> list[Any]: ...


class Ocr(Protocol):  # [Caglar]
    def __call__(
        self, image_rgb: RGBImage, regions: Sequence[Any], *, preprocessing: OCRMode,
        config: Mapping[str, Any] | None,
    ) -> OCRResult: ...


class Redact(Protocol):  # [Berra]
    def __call__(
        self, image_rgb: RGBImage, selections: Sequence[Selection], *, margin_px: int,
        color_rgb: tuple[int, int, int],
    ) -> RedactionResult: ...


class ExportPng(Protocol):  # [Berra]
    def __call__(self, redacted_rgb: RGBImage) -> bytes: ...


class VerifyRedaction(Protocol):  # [Berra]
    def __call__(
        self, original_rgb: RGBImage, exported_png: bytes, targets: Sequence[Any], *,
        config: Mapping[str, Any] | None,
    ) -> VerificationResult: ...


class ScorePng(Protocol):  # [Caglar]
    def __call__(self, raw_bytes: bytes, *, threshold: float | None = None) -> ScoreResult: ...


def is_flagged(score: float, threshold: float) -> bool:
    """E4 decision rule proposed at G0 (Caglar A4): low scores are flagged, equality flags."""
    return score <= threshold
