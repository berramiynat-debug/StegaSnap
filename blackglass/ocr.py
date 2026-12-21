"""Tesseract OCR wrapper with switchable cumulative preprocessing (BG-C1 §3, owner: Çağlar).

Public interface::

    ocr(image_rgb, regions, *, preprocessing="raw", config=None) -> OCRResult

* ``image_rgb``: H x W x 3 uint8 RGB in canonical EXIF-oriented pixels (never mutated).
* ``regions``: objects with ``id: str`` and ``box: (x1, y1, x2, y2)`` (half-open, canonical
  pixels), e.g. ``blackglass.detection.types.Region``. A full-image region (screenshots, full-image
  re-OCR in E3) comes from :func:`full_image_region`.
* ``preprocessing``: one of ``OCR_MODES`` and **cumulative**: ``raw`` -> ``gray_scale2x`` (grayscale
  + bicubic upscale) -> ``clahe`` (+ CLAHE) -> ``adaptive`` (+ adaptive Gaussian threshold).
* Every returned ``Word``/``TextLine`` box is mapped back to canonical original-image pixels
  (crop offset and upscale inverted, floor/ceil, clipped to the region).
* ``Word.confidence`` is Tesseract's word confidence on its native 0..100 scale; entries with a
  negative confidence (Tesseract's non-word layout rows) or empty text are excluded.
* Lines are grouped by Tesseract ``(block_num, par_num, line_num)`` inside a region.
* Every region is attempted. If Tesseract fails on any region (binary missing, timeout, crash) the
  result is ``status=error``; words/lines of the regions that succeeded are still returned (partial
  result) and ``warnings`` names each failed region (``ocr_failed:<region_id>: <reason>``). An
  ``ok`` result with no words is a valid empty reading, never a failure. Programming errors (bad
  mode, bad image, unknown config key, invalid box) raise ``ValueError``.
* No OCR text is logged; warnings carry region ids and error reasons only.
* Tiny-crop policy: the adaptive block is reduced to the largest odd value <= the shorter side of
  the (upscaled) crop, never below 3; crops whose shorter upscaled side is < 3 px skip the adaptive
  step (identity). Actual per-axis scale factors (output size / input size) are tracked so boxes
  map back exactly even when the resize rounds.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from blackglass.contracts import OCR_MODES, Box, OCRResult, OCRStatus, RGBImage, TextLine, Word

OCR_VERSION = "1.1.0"
MIN_TESSERACT_MAJOR = 5
LINE_PSM = 7  # Treat each E2/E3 line crop as one text line.
SELECTED_CONFIG_PATH = Path("configs/validation-selected/ocr_preprocessing.json")

# Defaults before validation tuning. E2 `--tune` on the val split writes the frozen values to
# SELECTED_CONFIG_PATH; `load_config` merges them over these defaults.
DEFAULT_CONFIG: dict[str, Any] = {
    "lang": "tur+eng",       # templates contain Turkish characters (ç, ğ, ı, İ, ö, ş, ü)
    "oem": 1,                # LSTM engine only
    "psm": 3,                # fully automatic page segmentation (regions); E2 line crops use 7
    "scale": 2.0,            # gray_scale2x upscale factor (bicubic)
    "clahe_clip": 2.0,       # CLAHE clip limit
    "clahe_tile": 8,         # CLAHE tile grid (tile x tile)
    "adaptive_block": 31,    # adaptive Gaussian threshold neighbourhood (odd, >= 3)
    "adaptive_c": 10,        # constant subtracted from the Gaussian-weighted mean
    "timeout_s": 60,         # per Tesseract call; 0 = no timeout
    "tesseract_cmd": None,   # explicit binary path; else $TESSERACT_CMD, PATH, Windows default
}
CONFIG_KEYS = frozenset(DEFAULT_CONFIG)
_WINDOWS_DEFAULT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


class RegionLike(Protocol):
    id: str
    box: Box


@dataclass(frozen=True)
class FullImageRegion:
    """Minimal stand-in used only if ``blackglass.detection.types`` (Cemre) is not importable."""

    id: str
    box: Box
    label: str = "screen"
    confidence: float | None = None


def full_image_region(image_rgb: RGBImage, region_id: str = "full") -> RegionLike:
    """Region covering the whole image (screenshot bypass, full-image verification)."""
    height, width = _check_image(image_rgb)
    box = (0, 0, width, height)
    try:
        from blackglass.detection.types import Region
    except ImportError:
        return FullImageRegion(region_id, box)
    return Region(id=region_id, box=box, label="screen", confidence=None)


# --- configuration -------------------------------------------------------------------------------

def resolve_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``config`` over defaults and validate every key and value."""
    merged = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown OCR config keys: {', '.join(sorted(unknown))}")
        merged.update(config)
    if not isinstance(merged["lang"], str) or not merged["lang"]:
        raise ValueError("lang must be a non-empty string")
    for key in ("oem", "psm", "clahe_tile", "adaptive_block", "timeout_s"):
        if not isinstance(merged[key], int) or isinstance(merged[key], bool):
            raise ValueError(f"{key} must be an integer")
    if merged["psm"] not in range(0, 14) or merged["oem"] not in range(0, 4):
        raise ValueError("psm must be 0..13 and oem 0..3")
    if not (isinstance(merged["scale"], (int, float)) and 1.0 <= float(merged["scale"]) <= 8.0):
        raise ValueError("scale must be a number in [1, 8]")
    if not (isinstance(merged["clahe_clip"], (int, float)) and float(merged["clahe_clip"]) > 0):
        raise ValueError("clahe_clip must be > 0")
    if merged["clahe_tile"] < 1:
        raise ValueError("clahe_tile must be >= 1")
    if merged["adaptive_block"] < 3 or merged["adaptive_block"] % 2 == 0:
        raise ValueError("adaptive_block must be an odd integer >= 3")
    if not isinstance(merged["adaptive_c"], (int, float)):
        raise ValueError("adaptive_c must be a number")
    if merged["timeout_s"] < 0:
        raise ValueError("timeout_s must be >= 0")
    return merged


def load_config(path: Path = SELECTED_CONFIG_PATH) -> dict[str, Any]:
    """Read the validation-selected preprocessing file (``{"params": {...}, ...}``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("params"), dict):
        raise ValueError(f"{path}: expected an object with a 'params' object")
    return resolve_config(data["params"])


def tesseract_cmd(config: Mapping[str, Any] | None = None) -> str | None:
    """Locate the Tesseract binary (explicit config, $TESSERACT_CMD, PATH, Windows default)."""
    explicit = (config or {}).get("tesseract_cmd") or os.environ.get("TESSERACT_CMD")
    if explicit:
        return str(explicit)
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt" and _WINDOWS_DEFAULT.is_file():
        return str(_WINDOWS_DEFAULT)
    return None


# --- preprocessing -------------------------------------------------------------------------------

def _check_image(image: NDArray[np.uint8]) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must be an H x W x 3 uint8 RGB array")
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("image_rgb must be non-empty")
    return height, width


def _check_mode(mode: str) -> int:
    if mode not in OCR_MODES:
        raise ValueError(f"preprocessing must be one of {OCR_MODES}, got {mode!r}")
    return OCR_MODES.index(mode)


def effective_block(block: int, height: int, width: int) -> int | None:
    """Tiny-crop policy for the adaptive threshold block (see module docstring)."""
    side = min(height, width)
    if side < 3:
        return None
    limit = side if side % 2 else side - 1
    return max(3, min(block, limit))


def preprocess(
    crop_rgb: RGBImage, mode: str, config: Mapping[str, Any] | None = None,
) -> tuple[NDArray[np.uint8], tuple[float, float]]:
    """Apply the cumulative preprocessing chain up to ``mode``.

    Returns ``(image, (scale_x, scale_y))`` with the *actual* per-axis scale (output/input size).
    ``raw`` returns an RGB copy with scale (1, 1); later modes return single-channel uint8
    (explicit ``COLOR_RGB2GRAY``). The input array is never modified.
    """
    level = _check_mode(mode)
    height, width = _check_image(crop_rgb)
    cfg = resolve_config(config)
    if level == 0:
        return crop_rgb.copy(), (1.0, 1.0)
    factor = float(cfg["scale"])
    image = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
    if factor != 1.0:
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    scale = (image.shape[1] / width, image.shape[0] / height)
    if level >= 2:
        tile = int(cfg["clahe_tile"])
        clahe = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(tile, tile))
        image = clahe.apply(image)
    if level >= 3:
        block = effective_block(int(cfg["adaptive_block"]), *image.shape[:2])
        if block is not None:
            image = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, float(cfg["adaptive_c"]),
            )
    return image, scale


# --- OCR -----------------------------------------------------------------------------------------

def _validate_box(box: Any, width: int, height: int) -> Box:
    if len(box) != 4 or not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in box):
        raise ValueError(f"region box must be 4 integers, got {box!r}")
    x1, y1, x2, y2 = (int(v) for v in box)
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"region box {box} outside half-open image bounds (W={width}, H={height})")
    return x1, y1, x2, y2


def _map_box(left: float, top: float, w: float, h: float, scale: tuple[float, float], region: Box) -> Box | None:
    """Map a box from preprocessed-crop pixels to canonical original pixels (floor/ceil, clip once)."""
    rx1, ry1, rx2, ry2 = region
    sx, sy = scale
    coords = (left / sx + rx1, top / sy + ry1, (left + w) / sx + rx1, (top + h) / sy + ry1)
    if not all(math.isfinite(c) for c in coords):
        return None
    x1 = max(rx1, min(rx2, math.floor(coords[0])))
    y1 = max(ry1, min(ry2, math.floor(coords[1])))
    x2 = max(rx1, min(rx2, math.ceil(coords[2])))
    y2 = max(ry1, min(ry2, math.ceil(coords[3])))
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def _union(boxes: Sequence[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _parse_data(data: Mapping[str, Sequence[Any]], region_id: str, region_box: Box, scale: tuple[float, float]) -> tuple[list[Word], list[TextLine]]:
    """Turn ``pytesseract.image_to_data(..., output_type=DICT)`` into Words and TextLines.

    Raises ``ValueError`` on malformed output (missing keys, ragged columns, non-numeric geometry).
    """
    required = ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num", "word_num")
    if not isinstance(data, Mapping) or any(k not in data for k in required):
        raise ValueError("malformed Tesseract output: missing columns")
    if len({len(data[k]) for k in required}) != 1:
        raise ValueError("malformed Tesseract output: ragged columns")
    entries = []
    for i, raw_text in enumerate(data["text"]):
        text = "" if raw_text is None else str(raw_text).strip()
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if not text or confidence < 0 or not math.isfinite(confidence):
            continue
        key = tuple(int(data[k][i]) for k in ("block_num", "par_num", "line_num", "word_num"))
        box = _map_box(float(data["left"][i]), float(data["top"][i]), float(data["width"][i]),
                       float(data["height"][i]), scale, region_box)
        if box is None:
            continue
        entries.append((key, text, confidence, box))
    entries.sort(key=lambda e: e[0])

    words: list[Word] = []
    lines: list[TextLine] = []
    grouped: dict[tuple[int, int, int], list[Word]] = {}
    for index, (key, text, confidence, box) in enumerate(entries):
        word = Word(id=f"{region_id}/w{index:04d}", region_id=region_id, box=box, text=text,
                    confidence=round(confidence, 4))
        words.append(word)
        grouped.setdefault(key[:3], []).append(word)
    for index, (_, members) in enumerate(sorted(grouped.items())):
        lines.append(TextLine(
            id=f"{region_id}/l{index:03d}", region_id=region_id, box=_union([w.box for w in members]),
            text=" ".join(w.text for w in members), word_ids=tuple(w.id for w in members),
        ))
    return words, lines


def _overlap_warnings(regions: Sequence[tuple[str, Box]]) -> list[str]:
    warnings = []
    for i, (id_a, a) in enumerate(regions):
        for id_b, b in regions[i + 1:]:
            if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
                warnings.append(f"regions {id_a} and {id_b} overlap; lines in the overlap may be reported twice")
    return warnings


def _run_tesseract(image: NDArray[np.uint8], cfg: Mapping[str, Any]) -> dict[str, list[Any]]:
    import pytesseract

    cmd = tesseract_cmd(cfg)
    if cmd is None:
        raise pytesseract.TesseractNotFoundError()
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract.image_to_data(
        image, lang=cfg["lang"], config=f"--oem {cfg['oem']} --psm {cfg['psm']}",
        output_type=pytesseract.Output.DICT, timeout=cfg["timeout_s"],
    )


def ocr(
    image_rgb: RGBImage, regions: Sequence[RegionLike], *, preprocessing: str = "raw",
    config: Mapping[str, Any] | None = None,
) -> OCRResult:
    """Run Tesseract on each region; see the module docstring for the full contract."""
    height, width = _check_image(image_rgb)
    _check_mode(preprocessing)
    cfg = resolve_config(config)
    checked = sorted(((str(r.id), _validate_box(r.box, width, height)) for r in regions), key=lambda r: r[0])
    ids = [rid for rid, _ in checked]
    if len(set(ids)) != len(ids) or any(not rid for rid in ids):
        raise ValueError("region ids must be unique non-empty strings")

    words: list[Word] = []
    lines: list[TextLine] = []
    warnings = _overlap_warnings(checked)
    failed = 0
    for region_id, box in checked:
        x1, y1, x2, y2 = box
        prepared, scale = preprocess(image_rgb[y1:y2, x1:x2], preprocessing, cfg)
        try:
            region_words, region_lines = _parse_data(_run_tesseract(prepared, cfg), region_id, box, scale)
        except Exception as exc:  # binary missing, timeout, crash, malformed output: never empty ok
            failed += 1
            reason = f"{type(exc).__name__}: {exc}".strip().rstrip(":")
            warnings.append(f"ocr_failed:{region_id}: {reason}")
            continue
        words.extend(region_words)
        lines.extend(region_lines)
    if failed:
        warnings.append(f"partial: {failed}/{len(checked)} regions failed")
    status = OCRStatus.ERROR if failed else OCRStatus.OK
    return OCRResult(status, words=tuple(words), lines=tuple(lines), warnings=tuple(warnings))


def tesseract_info(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Version and installed languages, for run manifests and readiness checks."""
    import pytesseract

    cmd = tesseract_cmd(config)
    if cmd is None:
        return {"available": False, "cmd": None, "version": None, "languages": []}
    pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        version = pytesseract.get_tesseract_version()
        languages = sorted(pytesseract.get_languages(config=""))
    except Exception as exc:
        return {"available": False, "cmd": cmd, "version": None, "languages": [], "error": str(exc)}
    major = getattr(version, "major", None)
    if major is None or major < MIN_TESSERACT_MAJOR:
        return {"available": False, "cmd": cmd, "version": str(version), "languages": languages,
                "error": f"Tesseract {MIN_TESSERACT_MAJOR}.x required, found {version}"}
    return {"available": True, "cmd": cmd, "version": str(version), "languages": languages}


def readiness(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Tesseract + language readiness for the configured ``lang`` (used by E2, UI and handoff)."""
    cfg = resolve_config(config)
    info = tesseract_info(cfg)
    missing = [lang for lang in cfg["lang"].split("+") if lang not in info["languages"]]
    ready = bool(info["available"]) and not missing
    return {**info, "lang": cfg["lang"], "missing_languages": missing, "ready": ready,
            "options": f"--oem {cfg['oem']} --psm {cfg['psm']}",
            "confidence_policy": "Tesseract word conf 0..100; conf < 0 and empty text excluded"}
