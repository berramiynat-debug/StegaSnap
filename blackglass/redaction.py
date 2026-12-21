"""BG-C1 pixel replacement, pixel-only PNG export and runtime OCR evidence."""

from __future__ import annotations

import math
import struct
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from blackglass import ocr as engine
from blackglass.contracts import (
    Box, OCRResult, OCRStatus, RGBImage, RedactionResult, Selection, VerificationResult, Word,
)
from blackglass.text_metrics import cer, normalize_text, tokens

MODES = ("raw", "adaptive")


def _size(image: RGBImage) -> tuple[int, int]:
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or
            image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("expected a non-empty H x W x 3 uint8 RGB image")
    return image.shape[1], image.shape[0]


def map_box(coords, size, *, scale=(1, 1), padding=(0, 0), offset=(0, 0)) -> Box:
    """Invert display = (canonical - crop_offset) * scale + padding.

    For normalized input, use scale=(1/width, 1/height). OCR lines are already canonical.
    """
    width, height = size
    if any(type(v) is not int or v <= 0 for v in size):
        raise ValueError("positive integer dimensions required")
    for values, length in ((coords, 4), (scale, 2), (padding, 2), (offset, 2)):
        if (not isinstance(values, (list, tuple)) or len(values) != length or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError("invalid coordinates or transform")
    if min(scale) <= 0 or coords[2] <= coords[0] or coords[3] <= coords[1]:
        raise ValueError("invalid box or scale")
    mapped = [(value - padding[i % 2]) / scale[i % 2] + offset[i % 2]
              for i, value in enumerate(coords)]
    if not all(math.isfinite(v) for v in mapped):
        raise ValueError("non-finite mapped coordinates")
    x1, y1 = max(0, math.floor(mapped[0])), max(0, math.floor(mapped[1]))
    x2, y2 = min(width, math.ceil(mapped[2])), min(height, math.ceil(mapped[3]))
    if x1 >= x2 or y1 >= y2:
        raise ValueError("box outside image")
    return x1, y1, x2, y2


def resolve_selections(selections: Sequence[Selection], *, run_id: str, current_run_id: str,
                       regions, lines, size: tuple[int, int]) -> tuple[Selection, ...]:
    """Bind UI choices to one current upload/config run before calling redact."""
    if not isinstance(run_id, str) or not run_id.strip() or run_id != current_run_id:
        raise ValueError("stale selection run")
    known = {}
    for kind, records in (("region", regions), ("line", lines)):
        for record in records:
            key = (kind, record.id)
            if key in known:
                raise ValueError("ambiguous selection ID")
            known[key] = tuple(record.box)
    resolved = []
    for choice in selections:
        _validate_choice(choice)
        if choice.kind != "manual" and known.get((choice.kind, choice.id)) != tuple(choice.box):
            raise ValueError("unknown or stale selection")
        resolved.append(Selection(choice.kind, choice.id, map_box(choice.box, size)))
    return tuple(resolved)


def _validate_choice(choice):
    if (not isinstance(choice, Selection) or choice.kind not in ("line", "region", "manual")
            or not isinstance(choice.id, str) or not choice.id.strip()
            or not isinstance(choice.box, (tuple, list)) or len(choice.box) != 4
            or any(type(n) is not int for n in choice.box)):
        raise ValueError("expected a named selection with integer canonical coordinates")


def expand_box(box: Box, size: tuple[int, int], margin: int) -> Box:
    if type(margin) is not int or margin < 0:
        raise ValueError("margin must be a nonnegative integer")
    x1, y1, x2, y2 = map_box(box, size)
    return max(0, x1 - margin), max(0, y1 - margin), min(size[0], x2 + margin), min(size[1], y2 + margin)


def union_mask(size: tuple[int, int], boxes: Sequence[Box]) -> np.ndarray:
    """Union of already clipped, canonical rectangles."""
    mask = np.zeros((size[1], size[0]), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = True
    return mask


def redact(image_rgb: RGBImage, selections: Sequence[Selection], *, margin_px: int,
           color_rgb: tuple[int, int, int] = (0, 0, 0)) -> RedactionResult:
    """Mask the union of once-expanded half-open boxes from resolved selections."""
    size = _size(image_rgb)
    if type(margin_px) is not int or margin_px < 0:
        raise ValueError("margin must be a nonnegative integer")
    if (not isinstance(color_rgb, (tuple, list)) or len(color_rgb) != 3 or
            any(type(v) is not int or not 0 <= v <= 255 for v in color_rgb)):
        raise ValueError("expected three opaque RGB bytes")
    boxes, seen = [], set()
    for choice in selections:
        _validate_choice(choice)
        key = choice.kind, choice.id
        if key in seen:
            raise ValueError("duplicate selection ID")
        seen.add(key)
        box = expand_box(choice.box, size, margin_px)
        boxes.append(box)
    mask = union_mask(size, boxes)
    output = image_rgb.copy()
    output[mask] = color_rgb
    return RedactionResult(output, mask, tuple(boxes), () if boxes else ("no_selection",))


def decode_export(data: bytes) -> RGBImage:
    """Accept only the static, non-interlaced RGB8 subset emitted by export_png."""
    if not isinstance(data, bytes) or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG signature")
    pos = 8
    header = has_data = False
    while pos + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 8 + length
        if end + 4 > len(data) or length > 0x7fffffff:
            raise ValueError("truncated PNG chunk")
        if zlib.crc32(data[pos + 4:end]) != struct.unpack_from(">I", data, end)[0]:
            raise ValueError("PNG CRC mismatch")
        if kind == b"IHDR" and not header:
            if length != 13 or data[pos + 16:end] != b"\x08\x02\x00\x00\x00":
                raise ValueError("expected RGB8 IHDR")
            header = True
        elif kind == b"IDAT" and header:
            has_data = True
        elif kind == b"IEND" and has_data and not length and end + 4 == len(data):
            with Image.open(BytesIO(data)) as image:
                image.load()
                return np.asarray(image).copy()
        else:
            raise ValueError("unexpected PNG chunk, order or trailing bytes")
        pos = end + 4
    raise ValueError("missing PNG end")


def export_png(redacted_rgb: RGBImage) -> bytes:
    _size(redacted_rgb)
    buffer = BytesIO()
    Image.fromarray(redacted_rgb).save(buffer, "PNG")
    data = buffer.getvalue()
    if not np.array_equal(decode_export(data), redacted_rgb):
        raise ValueError("PNG pixel mismatch")
    return data


def read_area(image, mode, config, *, line=False) -> OCRResult:
    params = {**(config or {}), "psm": engine.LINE_PSM} if line else config
    return engine.ocr(image, [engine.full_image_region(image)], preprocessing=mode, config=params)


def text_of(result: OCRResult) -> str | None:
    if result.status != OCRStatus.OK:
        return None
    return normalize_text(" ".join(line.text for line in result.lines))


def evidence(reference: str, crop: str | None, full: str | None, *,
             words: Sequence[Word] = (), box: Box | None = None) -> dict:
    """Proposal V6 uses full text. Word locations are independent B-1 diagnostics."""
    if not normalize_text(reference):
        raise ValueError("empty reference")
    score = cer(reference, crop)[0] if crop is not None else None
    counts = Counter(tokens(full)) if full is not None else Counter()
    matches = sorted(set(tokens(reference)).intersection(counts))
    readable = None
    if score is not None and full is not None:
        readable = score <= 0.2 or bool(matches)
    inside, outside = Counter(), Counter()
    if box is not None and matches:
        left, top, right, bottom = box
        for word in words:
            if (not isinstance(word.box, (tuple, list)) or len(word.box) != 4
                    or not all(type(n) is int for n in word.box)):
                continue
            x1, y1, x2, y2 = word.box
            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                continue
            overlap = max(left, x1) < min(right, x2) and max(top, y1) < min(bottom, y2)
            bucket = inside if overlap else outside
            bucket.update(t for t in tokens(word.text) if t in matches)

    # Missing/partial word geometry must never turn a line-level match into a local negative.
    located = full is not None and all(inside[t] + outside[t] == counts[t] for t in matches)
    regional_readable = None
    if readable is not None and located:
        regional_readable = score <= 0.2 or bool(inside)
    return {"cer": score, "matched_tokens": matches, "readable": readable,
            "full_match": bool(matches) if full is not None else None,
            "regional_tokens": sorted(inside), "outside_tokens": sorted(outside),
            "regional_match": bool(inside) if located else None,
            "outside_match": bool(outside) if located else None,
            "outside_only": (bool(outside) and not inside) if located else None,
            "mixed_match": bool(inside and outside) if located else None,
            "regional_readable": regional_readable,
            "repeated": any(counts[token] > 1 for token in matches),
            "crop_ok": crop is not None, "full_ok": full is not None}


def verify_redaction(original_rgb: RGBImage, exported_png: bytes, targets: Sequence[Any], *,
                     config: Mapping[str, Any] | None = None) -> VerificationResult:
    """Use selected TextLine.text or original region/manual OCR as a runtime proxy."""
    size = _size(original_rgb)
    try:
        decoded = decode_export(exported_png)
    except (OSError, ValueError, Image.DecompressionBombError):
        return VerificationResult("error", warnings=("invalid_export",))
    if decoded.shape != original_rgb.shape:
        return VerificationResult("error", warnings=("size_mismatch",))
    if not targets:
        return VerificationResult("partial", warnings=("no_selection",))
    rows, warnings = [], set()
    for mode in MODES:
        page = read_area(decoded, mode, config)
        full = text_of(page)
        for target in targets:
            x1, y1, x2, y2 = map_box(target.box, size)
            is_line = getattr(target, "kind", "line") == "line"
            baseline = normalize_text(getattr(target, "text", ""))
            if not baseline:
                original = original_rgb[y1:y2, x1:x2]
                baseline = text_of(read_area(original, mode, config, line=is_line))
            crop = text_of(read_area(decoded[y1:y2, x1:x2], mode, config, line=is_line))
            row = {"id": target.id, "mode": mode, "reference_source": "original_ocr",
                   "readable": None, "regional_readable": None, "full_match": None,
                   "regional_match": None, "outside_match": None, "outside_only": None,
                   "mixed_match": None}
            if baseline is None or crop is None or full is None:
                warnings.add("ocr_error")
                row["reason"] = "ocr_error"
            elif not baseline:
                warnings.add("missing_baseline")
                row["reason"] = "missing_baseline"
            else:
                row.update(evidence(baseline, crop, full, words=page.words, box=(x1, y1, x2, y2)))
            rows.append(row)
    status = "ok"
    if warnings:
        status = "error" if all(r.get("reason") == "ocr_error" for r in rows) else "partial"
    return VerificationResult(status, tuple(rows), tuple(sorted(warnings)))
