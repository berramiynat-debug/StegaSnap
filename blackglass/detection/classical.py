"""Classical DIP screen/paper-document detector (Proposal V6 §3.2, BG-C1 §3, owner: Deniz).

Pipeline (deterministic, CPU only, no learned model)::

    canonical RGB -> explicit RGB2GRAY -> GaussianBlur -> Canny -> morphological close
    -> external contours -> approxPolyDP convex quadrilaterals above min area
    -> canonical half-open boxes -> deterministic dedup -> HSV statistics inside box
    -> screen / paper_document rule -> stable deterministic IDs + order

Public interface::

    detect(image_rgb, *, backend="classical", config=None) -> list[Region]

``image_rgb`` is a canonical H x W x 3 uint8 RGB array (EXIF-oriented original pixels).
For compatibility with E1's path-based detector callable, a ``str | Path`` is decoded once
through the shared :mod:`blackglass.imaging` loader; arrays remain the primary contract.
``Region.confidence`` is always ``None`` for classical detections (no invented probability).

HSV class rule (OpenCV uint8 scales, explicit ``cv2.COLOR_RGB2HSV``):
    H: 0..179, S: 0..255, V: 0..255.
Features inside each canonical box:
    dark_fraction    = share of pixels with V <= dark_v_max
    mean_saturation  = mean S
    colored_fraction = share of pixels with S >= colored_sat_min
Decision (deterministic, first match wins):
    screen          if dark_fraction >= dark_fraction_threshold
                    or mean_saturation >= mean_sat_threshold
                    or colored_fraction >= colored_fraction_threshold
    paper_document  otherwise
The default values are untuned development defaults; validation tuning writes
``configs/validation-selected/classical_detection.json`` (see ``python -m
blackglass.detection.classical tune``). Test-split tuning is refused.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.contracts import RGBImage
from blackglass.detection.types import CLASSES, Box, Region, canonicalize_box
from blackglass.imaging import load_visible_file

CONFIG_SCHEMA = "bg-c1-classical/1"
CONFIG_RECORD_SCHEMA = "bg-c1-classical-config/1"
DEFAULT_CONFIG_PATH = Path("configs/validation-selected/classical_detection.json")
DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
DEFAULT_LABELS_DIR = Path("data/labels")
DEFAULT_SPLIT_FILE = Path("manifests/split_v1.json")
HSV_SCALES = "OpenCV uint8 HSV: H 0..179, S 0..255, V 0..255 (cv2.COLOR_RGB2HSV)"
TIE_RULE = "max macro_f1, then max mean_iou (None=-1), then min predicted boxes, then lexicographic params JSON"

# Untuned development defaults. They must be replaced on validation before a test run.
DEFAULT_CONFIG: dict[str, Any] = {
    "gaussian_ksize": 5,
    "gaussian_sigma": 1.2,
    "canny_low": 50.0,
    "canny_high": 150.0,
    "close_ksize": 5,
    "close_iterations": 1,
    "approx_epsilon_ratio": 0.02,
    "min_area_fraction": 0.01,
    "min_area_px": 0,
    "dedup_iou": 0.5,
    "dark_v_max": 80,
    "colored_sat_min": 40,
    "dark_fraction_threshold": 0.25,
    "mean_sat_threshold": 40.0,
    "colored_fraction_threshold": 0.02,
}
CONFIG_KEYS = frozenset(DEFAULT_CONFIG)
_META_KEYS = frozenset({
    "schema_version", "params", "selected_on", "objective", "tie_rule", "metrics",
    "manifest_sha256", "labels_sha256", "split_file_sha256", "counts", "created_utc",
    "code_revision", "config_sha256", "trials", "command",
})


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(float(value))


def resolve_config(config: Mapping[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """Validate a params mapping (or a frozen config record/path) and return a fresh dict."""
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    raw: Mapping[str, Any]
    if config is None:
        raw = {}
    elif isinstance(config, Mapping):
        if "params" in config and (
            "schema_version" in config or set(config).issubset(CONFIG_KEYS | _META_KEYS)
        ):
            unknown_record = set(config) - (CONFIG_KEYS | _META_KEYS)
            if unknown_record:
                raise ValueError(f"unknown classical config record keys: {', '.join(sorted(unknown_record))}")
            params = config["params"]
            if not isinstance(params, Mapping):
                raise ValueError("classical config record 'params' must be an object")
            raw = params
        else:
            raw = config
    else:
        raise ValueError("classical config must be a mapping, path or None")

    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown classical config keys: {', '.join(sorted(unknown))}")
    merged = dict(DEFAULT_CONFIG)
    merged.update(raw)
    # Coerce numpy scalars into builtin types for JSON serialization.
    for key, value in list(merged.items()):
        if isinstance(value, np.integer):
            merged[key] = int(value)
        elif isinstance(value, np.floating):
            merged[key] = float(value)
        elif isinstance(value, np.bool_):
            merged[key] = bool(value)

    for key in ("gaussian_ksize", "close_ksize"):
        if not _is_int(merged[key]) or merged[key] < 1 or merged[key] % 2 == 0:
            raise ValueError(f"{key} must be an odd integer >= 1")
    if not _is_number(merged["gaussian_sigma"]) or float(merged["gaussian_sigma"]) < 0:
        raise ValueError("gaussian_sigma must be a finite number >= 0")
    for key in ("canny_low", "canny_high"):
        if not _is_number(merged[key]) or not (0 <= float(merged[key]) <= 255):
            raise ValueError(f"{key} must be a number in [0, 255]")
    if float(merged["canny_low"]) > float(merged["canny_high"]):
        raise ValueError("canny_low must be <= canny_high")
    if not _is_int(merged["close_iterations"]) or merged["close_iterations"] < 0:
        raise ValueError("close_iterations must be an integer >= 0")
    if not _is_number(merged["approx_epsilon_ratio"]) or not (0 < float(merged["approx_epsilon_ratio"]) <= 0.5):
        raise ValueError("approx_epsilon_ratio must be in (0, 0.5]")
    if not _is_number(merged["min_area_fraction"]) or not (0 < float(merged["min_area_fraction"]) <= 1):
        raise ValueError("min_area_fraction must be in (0, 1]")
    if not _is_int(merged["min_area_px"]) or merged["min_area_px"] < 0:
        raise ValueError("min_area_px must be an integer >= 0")
    if not _is_number(merged["dedup_iou"]) or not (0 < float(merged["dedup_iou"]) <= 1):
        raise ValueError("dedup_iou must be in (0, 1]")
    if not _is_int(merged["dark_v_max"]) or not (0 <= merged["dark_v_max"] <= 255):
        raise ValueError("dark_v_max must be an integer in [0, 255]")
    if not _is_int(merged["colored_sat_min"]) or not (0 <= merged["colored_sat_min"] <= 255):
        raise ValueError("colored_sat_min must be an integer in [0, 255]")
    if not _is_number(merged["dark_fraction_threshold"]) or not (0 <= float(merged["dark_fraction_threshold"]) <= 1):
        raise ValueError("dark_fraction_threshold must be in [0, 1]")
    if not _is_number(merged["mean_sat_threshold"]) or float(merged["mean_sat_threshold"]) < 0:
        raise ValueError("mean_sat_threshold must be >= 0")
    if not _is_number(merged["colored_fraction_threshold"]) or not (0 <= float(merged["colored_fraction_threshold"]) <= 1):
        raise ValueError("colored_fraction_threshold must be in [0, 1]")

    out: dict[str, Any] = {}
    for key in DEFAULT_CONFIG:
        value = merged[key]
        if key in ("gaussian_ksize", "close_ksize", "close_iterations", "min_area_px",
                   "dark_v_max", "colored_sat_min"):
            out[key] = int(value)
        else:
            out[key] = float(value)
    return out


def config_sha256(config: Mapping[str, Any] | None = None) -> str:
    """Stable SHA-256 of the resolved config parameters (canonical JSON)."""
    params = resolve_config(config)
    payload = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_rgb(image_rgb: Any) -> tuple[RGBImage, int, int]:
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("classical detect expects a canonical H x W x 3 uint8 RGB numpy array")
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"expected H x W x 3 uint8 RGB array, got shape {getattr(image_rgb, 'shape', None)} "
            f"dtype {getattr(image_rgb, 'dtype', None)}"
        )
    height, width = image_rgb.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("image must be non-empty")
    return image_rgb, width, height


def _as_canonical_rgb(image: Any) -> RGBImage:
    if isinstance(image, np.ndarray):
        rgb, _, _ = _validate_rgb(image)
        return rgb
    if isinstance(image, (str, Path)):
        rgb, _ = load_visible_file(image, allow_heif=True)
        return rgb
    if isinstance(image, Image.Image):
        # No silent permissive conversion: go through the same canonical policy via PNG bytes
        # is unnecessary; explicitly validate mode here without modifying the caller's image.
        if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
            raise ValueError("alpha/palette PIL images must be converted through blackglass.imaging.load_visible")
        from PIL import ImageOps

        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"), dtype=np.uint8).copy()
        return rgb
    raise TypeError(
        "classical detect expects a canonical H x W x 3 uint8 RGB array (or a local image path)"
    )


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def deduplicate_candidates(
    candidates: Sequence[Mapping[str, Any]], dedup_iou: float = 0.5
) -> list[dict[str, Any]]:
    """Deterministic duplicate policy: keep larger-area boxes; suppress IoU >= threshold."""
    if not _is_number(dedup_iou) or not (0 < float(dedup_iou) <= 1):
        raise ValueError("dedup_iou must be in (0, 1]")
    items = [dict(candidate) for candidate in candidates]
    items.sort(key=lambda item: (-float(item.get("area", 0.0)), tuple(item["box"])))
    kept: list[dict[str, Any]] = []
    for candidate in items:
        if all(_iou(tuple(candidate["box"]), tuple(other["box"])) < float(dedup_iou) for other in kept):
            kept.append(candidate)
    return kept


def hsv_features(crop_rgb: RGBImage, config: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Deterministic HSV statistics for a canonical RGB crop (OpenCV uint8 scales)."""
    rgb, width, height = _validate_rgb(crop_rgb)
    cfg = resolve_config(config)
    if width <= 0 or height <= 0:
        raise ValueError("empty crop")
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    n = float(saturation.size)
    return {
        "mean_v": float(value.mean()),
        "std_v": float(value.std()),
        "mean_s": float(saturation.mean()),
        "std_s": float(saturation.std()),
        "dark_fraction": float(np.count_nonzero(value <= int(cfg["dark_v_max"])) / n),
        "colored_fraction": float(np.count_nonzero(saturation >= int(cfg["colored_sat_min"])) / n),
    }


def classify_hsv(features: Mapping[str, float], config: Mapping[str, Any] | None = None) -> str:
    """Deterministic class rule from HSV box statistics (see module docstring)."""
    cfg = resolve_config(config)
    if (
        features["dark_fraction"] >= float(cfg["dark_fraction_threshold"])
        or features["mean_s"] >= float(cfg["mean_sat_threshold"])
        or features["colored_fraction"] >= float(cfg["colored_fraction_threshold"])
    ):
        return "screen"
    return "paper_document"


def _pipeline(
    image_rgb: RGBImage, cfg: Mapping[str, Any]
) -> tuple[list[Region], dict[str, NDArray[np.uint8]], list[dict[str, Any]]]:
    rgb, width, height = _validate_rgb(image_rgb)
    source = np.ascontiguousarray(rgb)
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    smoothed = cv2.GaussianBlur(
        gray,
        (int(cfg["gaussian_ksize"]), int(cfg["gaussian_ksize"])),
        float(cfg["gaussian_sigma"]),
    )
    edges = cv2.Canny(smoothed, float(cfg["canny_low"]), float(cfg["canny_high"]))
    if int(cfg["close_iterations"]) > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (int(cfg["close_ksize"]), int(cfg["close_ksize"]))
        )
        closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, kernel, iterations=int(cfg["close_iterations"])
        )
    else:
        closed = edges.copy()

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=lambda c: (float(cv2.contourArea(c)), len(c), tuple(c.reshape(-1, 2)[0]) ))

    min_area = max(float(cfg["min_area_fraction"]) * width * height, float(cfg["min_area_px"]))
    candidates: list[dict[str, Any]] = []
    for contour in contours:
        if contour is None or len(contour) < 3:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(contour, float(cfg["approx_epsilon_ratio"]) * perimeter, True)
        if len(approx) != 4:
            continue
        if not cv2.isContourConvex(approx):
            continue
        quad_area = float(cv2.contourArea(approx))
        if quad_area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(approx.reshape(-1, 2))
        box = canonicalize_box((float(x), float(y), float(x + w), float(y + h)), width, height)
        if box is None:
            continue
        candidates.append({"box": box, "area": quad_area})

    # Deterministic dedup: descending quadrilateral area, then canonical box; suppress when
    # IoU >= dedup_iou against an already kept candidate.
    kept = deduplicate_candidates(candidates, float(cfg["dedup_iou"]))

    classified: list[dict[str, Any]] = []
    for candidate in kept:
        x1, y1, x2, y2 = candidate["box"]
        features = hsv_features(rgb[y1:y2, x1:x2], cfg)
        label = classify_hsv(features, cfg)
        classified.append({**candidate, "label": label, "features": features})

    # Stable order: top-to-bottom, then left-to-right, then bottom, right, label.
    classified.sort(
        key=lambda item: (
            item["box"][1], item["box"][0], item["box"][3], item["box"][2], item["label"]
        )
    )
    regions = [
        Region(id=f"classical_{index:03d}", box=item["box"], label=item["label"], confidence=None)
        for index, item in enumerate(classified)
    ]

    contours_overlay = rgb.copy()
    cv2.drawContours(contours_overlay, [c.reshape(-1, 1, 2) for c in contours], -1, (0, 190, 0), 2)
    candidates_overlay = rgb.copy()
    palette = {"screen": (30, 120, 255), "paper_document": (30, 170, 30)}
    for item in classified:
        box = item["box"]
        x1, y1, x2, y2 = box
        cv2.rectangle(candidates_overlay, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)),
                      palette[item["label"]], 2)
    stages: dict[str, NDArray[np.uint8]] = {
        "gray": gray,
        "smoothed": smoothed,
        "edges": edges,
        "closed": closed,
        "contours": contours_overlay,
        "candidates": candidates_overlay,
    }
    return regions, stages, classified


def detect(
    image_rgb: RGBImage | str | Path | Image.Image,
    *,
    backend: str = "classical",
    config: Mapping[str, Any] | str | Path | None = None,
) -> list[Region]:
    """Run the classical DIP detector and return canonical BG-C1 Regions (confidence None)."""
    if backend != "classical":
        raise ValueError(
            f"Unsupported backend {backend!r} in blackglass.detection.classical:detect; expected 'classical'."
        )
    cfg = resolve_config(config)
    rgb = _as_canonical_rgb(image_rgb)
    regions, _, _ = _pipeline(rgb, cfg)
    return regions


def detect_with_intermediates(
    image_rgb: RGBImage | str | Path | Image.Image,
    *,
    config: Mapping[str, Any] | str | Path | None = None,
) -> tuple[list[Region], dict[str, NDArray[np.uint8]], list[dict[str, Any]]]:
    """Same detector plus intermediate stages and candidate features for report/debugging.

    Returns ``(regions, stages, candidates)`` where stages maps names to uint8 arrays
    (gray/smoothed/edges/closed single-channel; contours/candidates RGB copies) and
    candidates carry boxes, quad areas, labels and HSV features. The input is never modified.
    """
    cfg = resolve_config(config)
    rgb = _as_canonical_rgb(image_rgb)
    return _pipeline(rgb, cfg)


# --- validation-only tuning CLI -------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def candidate_grid(preset: str = "compact") -> list[dict[str, Any]]:
    """Small deterministic candidate grids for validation-only tuning."""
    if preset not in ("compact", "extended"):
        raise ValueError("preset must be 'compact' or 'extended'")
    geometry = [
        {"gaussian_ksize": 5, "gaussian_sigma": 1.2, "canny_low": 50.0, "canny_high": 150.0,
         "close_ksize": 5, "close_iterations": 1, "approx_epsilon_ratio": 0.02,
         "min_area_fraction": 0.01},
        {"gaussian_ksize": 3, "gaussian_sigma": 1.0, "canny_low": 30.0, "canny_high": 100.0,
         "close_ksize": 3, "close_iterations": 1, "approx_epsilon_ratio": 0.02,
         "min_area_fraction": 0.01},
        {"gaussian_ksize": 5, "gaussian_sigma": 1.2, "canny_low": 80.0, "canny_high": 200.0,
         "close_ksize": 5, "close_iterations": 2, "approx_epsilon_ratio": 0.01,
         "min_area_fraction": 0.005},
        {"gaussian_ksize": 7, "gaussian_sigma": 1.5, "canny_low": 50.0, "canny_high": 150.0,
         "close_ksize": 7, "close_iterations": 1, "approx_epsilon_ratio": 0.03,
         "min_area_fraction": 0.02},
        {"gaussian_ksize": 5, "gaussian_sigma": 1.2, "canny_low": 40.0, "canny_high": 120.0,
         "close_ksize": 5, "close_iterations": 1, "approx_epsilon_ratio": 0.02,
         "min_area_fraction": 0.01},
    ]
    hsv_rules = [
        {"dark_v_max": 80, "colored_sat_min": 40, "dark_fraction_threshold": 0.25,
         "mean_sat_threshold": 40.0, "colored_fraction_threshold": 0.02},
        {"dark_v_max": 80, "colored_sat_min": 40, "dark_fraction_threshold": 0.15,
         "mean_sat_threshold": 55.0, "colored_fraction_threshold": 0.01},
        {"dark_v_max": 96, "colored_sat_min": 50, "dark_fraction_threshold": 0.35,
         "mean_sat_threshold": 30.0, "colored_fraction_threshold": 0.04},
    ]
    if preset == "extended":
        extra_geom = [
            {"gaussian_ksize": 3, "gaussian_sigma": 0.8, "canny_low": 20.0, "canny_high": 80.0,
             "close_ksize": 5, "close_iterations": 1, "approx_epsilon_ratio": 0.02,
             "min_area_fraction": 0.01},
            {"gaussian_ksize": 7, "gaussian_sigma": 1.5, "canny_low": 70.0, "canny_high": 180.0,
             "close_ksize": 5, "close_iterations": 2, "approx_epsilon_ratio": 0.04,
             "min_area_fraction": 0.02},
        ]
        geometry.extend(extra_geom)
        hsv_rules.append(
            {"dark_v_max": 64, "colored_sat_min": 32, "dark_fraction_threshold": 0.2,
             "mean_sat_threshold": 45.0, "colored_fraction_threshold": 0.015}
        )
    base = {
        "min_area_px": 0,
        "dedup_iou": 0.5,
    }
    grid = []
    for geom in geometry:
        for hsv_rule in hsv_rules:
            candidate = {**DEFAULT_CONFIG, **base, **geom, **hsv_rule}
            grid.append(resolve_config(candidate))
    return grid


def _macro_f1(records: Sequence[dict[str, Any]], predictions: Sequence[Sequence[Region]]) -> tuple[float, float | None, int]:
    """Compute macro F1 and mean IoU using Cemre's E1 matching rule."""
    from blackglass.eval.e1 import match_detections

    tp = {cls: 0 for cls in CLASSES}
    fp = {cls: 0 for cls in CLASSES}
    fn = {cls: 0 for cls in CLASSES}
    ious: list[float] = []
    n_pred = 0
    for record, preds in zip(records, predictions):
        matches, pred_fp, pred_fn = match_detections(preds, record["gt"], iou_threshold=0.5)
        n_pred += len(preds)
        for pred, _gt, iou in matches:
            tp[pred.label] += 1
            ious.append(iou)
        for item in pred_fp:
            fp[item.label] += 1
        for item in pred_fn:
            fn[item.label] += 1
    f1_values: list[float] = []
    for cls in CLASSES:
        denom = 2 * tp[cls] + fp[cls] + fn[cls]
        if denom == 0:
            continue  # class absent from both GT and predictions on this split
        f1_values.append(2.0 * tp[cls] / denom)
    macro = sum(f1_values) / len(f1_values) if f1_values else 0.0
    mean_iou = sum(ious) / len(ious) if ious else None
    return macro, mean_iou, n_pred


def _load_val_records(
    manifest_path: Path, labels_dir: Path, split_file: Path, root: Path, split_name: str,
) -> tuple[list[dict[str, Any]], str, str]:
    from blackglass.data.manifest import read_manifest
    from blackglass.detection.labels import load_yolo_boxes

    if split_name != "val":
        raise ValueError("classical tuning is validation-only; test-split tuning is refused")
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest {manifest_path}")
    if not split_file.is_file():
        raise ValueError(f"missing frozen split file {split_file}")
    if not labels_dir.is_dir():
        raise ValueError(f"missing labels directory {labels_dir}")
    frozen = json.loads(split_file.read_text(encoding="utf-8"))
    groups = frozen.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError(f"{split_file}: missing frozen groups")
    rows = read_manifest(manifest_path)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    label_hash = hashlib.sha256()
    for row in rows:
        if row.get("split") != split_name:
            continue
        if row.get("kind") != "photo":
            continue
        if groups.get(row["capture_group"]) != split_name:
            raise ValueError(f"{row['image_id']}: capture group disagrees with frozen split")
        if row["image_id"] in seen_ids:
            raise ValueError(f"duplicate image_id {row['image_id']}")
        seen_ids.add(row["image_id"])
        rel = row.get("relative_path") or row.get("path")
        image_path = (root / rel).resolve()
        if not image_path.is_file():
            raise ValueError(f"missing validation image {rel}")
        if row.get("sha256"):
            if _sha256_file(image_path) != row["sha256"]:
                raise ValueError(f"sha256 mismatch for {rel}")
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"missing label file {label_path}")
        rgb, info = load_visible_file(image_path, allow_heif=True)
        width, height = int(row["width"]), int(row["height"])
        if (info.width, info.height) != (width, height):
            raise ValueError(f"{rel}: decoded dimensions {info.width}x{info.height} disagree with manifest")
        gt = load_yolo_boxes(label_path, width, height)
        label_hash.update(f"{label_path.name}:{_sha256_file(label_path)}\n".encode("utf-8"))
        records.append({"image_id": row["image_id"], "rgb": rgb, "gt": gt, "path": rel})
    if not records:
        raise ValueError("no validation photo records found for tuning")
    records.sort(key=lambda item: item["image_id"])
    return records, _sha256_file(manifest_path), label_hash.hexdigest()


def tune_classical(
    *,
    root: Path = Path("."),
    manifest: Path = DEFAULT_MANIFEST,
    split_file: Path = DEFAULT_SPLIT_FILE,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    out: Path = DEFAULT_CONFIG_PATH,
    preset: str = "compact",
    candidates: Sequence[Mapping[str, Any]] | None = None,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Search configs on val only, pick by fixed rule, and write the frozen config record."""
    root = Path(root)
    out_path = out if out.is_absolute() else root / out
    if out_path.exists():
        raise ValueError(f"frozen classical config already exists at {out_path}; refusing to overwrite")
    manifest_path = manifest if manifest.is_absolute() else root / manifest
    split_path = split_file if split_file.is_absolute() else root / split_file
    labels_path = labels_dir if labels_dir.is_absolute() else root / labels_dir
    records, manifest_sha, labels_sha = _load_val_records(
        manifest_path, labels_path, split_path, root, "val"
    )
    if candidates is None:
        grid = candidate_grid(preset)
    else:
        grid = [resolve_config(candidate) for candidate in candidates]
    if not grid:
        raise ValueError("empty candidate grid")

    trials: list[dict[str, Any]] = []
    for candidate in grid:
        predictions = [detect(record["rgb"], backend="classical", config=candidate) for record in records]
        macro_f1, mean_iou, n_pred = _macro_f1(records, predictions)
        params_json = json.dumps(candidate, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        trials.append({
            "macro_f1": macro_f1,
            "mean_iou": mean_iou,
            "predicted_boxes": n_pred,
            "config_sha256": config_sha256(candidate),
            "params": candidate,
            "_tie": params_json,
        })
    best = min(
        trials,
        key=lambda t: (
            -t["macro_f1"],
            -(t["mean_iou"] if t["mean_iou"] is not None else -1.0),
            t["predicted_boxes"],
            t["_tie"],
        ),
    )
    for trial in trials:
        trial.pop("_tie", None)
    record = {
        "schema_version": CONFIG_RECORD_SCHEMA,
        "params": best["params"],
        "config_sha256": best["config_sha256"],
        "selected_on": "val",
        "objective": "macro_f1",
        "tie_rule": TIE_RULE,
        "metrics": {
            "macro_f1": best["macro_f1"],
            "mean_iou": best["mean_iou"],
            "predicted_boxes": best["predicted_boxes"],
        },
        "counts": {"validation_photos": len(records), "candidates": len(trials)},
        "trials": [
            {k: t[k] for k in ("macro_f1", "mean_iou", "predicted_boxes", "config_sha256")}
            for t in trials
        ],
        "manifest_sha256": manifest_sha,
        "labels_sha256": labels_sha,
        "split_file_sha256": _sha256_file(split_path),
        "command": list(command) if command is not None else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=False)
        stream.write("\n")
    return record


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.detection.classical")
    sub = parser.add_subparsers(dest="command", required=True)
    p_tune = sub.add_parser("tune", help="validation-only configuration selection")
    p_tune.add_argument("--root", type=Path, default=Path("."))
    p_tune.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p_tune.add_argument("--split", default="val", choices=("val",))
    p_tune.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    p_tune.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    p_tune.add_argument("--out", type=Path, default=DEFAULT_CONFIG_PATH)
    p_tune.add_argument("--preset", choices=("compact", "extended"), default="compact")
    args = parser.parse_args(argv)
    try:
        if args.split != "val":
            raise ValueError("classical tuning is validation-only")
        record = tune_classical(
            root=args.root, manifest=args.manifest, split_file=args.split_file,
            labels_dir=args.labels_dir, out=args.out, preset=args.preset,
            command=["python", "-m", "blackglass.detection.classical", *(argv or sys.argv[1:])],
        )
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    print(
        f"classical val tuning: macro_f1={record['metrics']['macro_f1']:.4f} "
        f"mean_iou={record['metrics']['mean_iou']} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
