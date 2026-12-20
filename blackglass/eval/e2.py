"""E2 - OCR preprocessing: character error rate per cumulative mode (owner: Çağlar).

Proposal V6 §5 E2: the same annotated target lines are OCR'd raw and with each preprocessing step
added cumulatively (raw -> gray_scale2x -> clahe -> adaptive). CER = (S + D + I) / reference chars.
Mean and median CER are reported per mode, plus before/after crops and lines where preprocessing
raised CER.

    python -m blackglass.eval e2 --split val --tune     # select CLAHE/threshold params on val, freeze
    python -m blackglass.eval e2 --split val            # evaluate with current (frozen or default) params
    python -m blackglass.eval e2 --split test           # requires the frozen validation config

Inputs: dataset manifest (including template_id, capture_group and gt_path) and
target-line ground truth JSONL (``schemas/target_line.schema.json``, default
``data/annotations/targets_<split>.jsonl``). Only ``status == verified`` lines are scored;
``illegible`` lines are counted and excluded.

Cohort: each photo and screenshot needs one annotation per template line with nonempty targets.
``target_id`` must be canonical ``<template_id>/L<line_id:02d>`` with the original template line_id
(``blackglass.eval.target_ids``, D-G2-2 proposed); legacy ``tNN`` files are converted explicitly with
``python -m blackglass.eval.target_ids convert``. Template text is never used as an OCR reference.
Missing images and lines are reported in ``metrics.json``. Both ``--tune`` and ``--split test``
refuse an incomplete cohort.

Crop padding: ``--tune`` records ``crop_pad_px`` in the frozen config; every later run uses that
value and refuses a different ``--pad``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from blackglass import ocr as ocr_mod
from blackglass.contracts import OCR_MODES, OCRStatus
from blackglass.data.manifest import atomic_text_writer, read_csv
from blackglass.eval import _common
from blackglass.eval.target_ids import canonical_id, parse_canonical
from blackglass.text_metrics import NORMALIZATION_POLICY, cer, edit_distance, normalize_text

DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
FROZEN_SPLIT = Path("manifests/split_v1.json")
DEFAULT_CONFIG = ocr_mod.SELECTED_CONFIG_PATH
DEFAULT_OUT = Path("outputs/e2")
TARGET_SCHEMA = "bg-c1-target-line/1"
TARGET_STATUSES = ("verified", "illegible")
COHORT_KINDS = ("photo", "screenshot")  # BG-C1 §4: designated screenshot subset is eligible for E2/E3
MANIFEST_FIELDS = ("image_id", "relative_path", "split", "kind", "width", "height", "sha256",
                   "template_id", "gt_path", "capture_group")
LINE_PSM = 7          # Tesseract: treat the crop as a single text line
DEFAULT_CROP_PAD = 4  # px of context around the annotated line box (canonical pixels)
TUNE_GRID: dict[str, tuple[Any, ...]] = {
    "clahe_clip": (1.0, 2.0, 3.0, 4.0),
    "clahe_tile": (4, 8, 16),
    "adaptive_block": (15, 21, 31, 41, 51),
    "adaptive_c": (2, 5, 10, 15),
}
PER_SAMPLE_COLUMNS = (
    "image_id", "target_id", "kind", "mode", "status", "reference", "hypothesis", "ref_chars", "edits", "cer",
    "delta_vs_raw", "mean_word_conf", "reason",
)


@dataclass(frozen=True)
class Target:
    image_id: str
    target_id: str
    box: tuple[int, int, int, int]
    reference: str
    status: str
    kind: str = ""


# --- metrics ------------------------------------------------------------------------------------
# CER and normalisation live in blackglass.text_metrics (shared with Berra's E3).
normalize = normalize_text

# --- inputs -------------------------------------------------------------------------------------

def _valid_box(box: Any) -> bool:
    return (isinstance(box, list) and len(box) == 4 and all(type(v) is int and v >= 0 for v in box)
            and box[0] < box[2] and box[1] < box[3])


def read_targets(path: Path) -> list[Target]:
    """Read and validate target-line JSONL (D-G0-8; one rule set shared by E2 and E3)."""
    targets, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            where = f"{path}:{number}"
            if not isinstance(obj, dict):
                raise ValueError(f"{where}: target record must be a JSON object")
            if obj.get("schema_version") != TARGET_SCHEMA:
                raise ValueError(f"{where}: schema_version must be {TARGET_SCHEMA}")
            for field in ("image_id", "target_id"):
                if not isinstance(obj.get(field), str) or not obj[field].strip():
                    raise ValueError(f"{where}: {field} must be a non-empty string")
            if not isinstance(obj.get("reference_text"), str):
                raise ValueError(f"{where}: reference_text must be a string")
            if "region_id" not in obj or not isinstance(obj["region_id"], (str, type(None))):
                raise ValueError(f"{where}: region_id must be present (string or null)")
            box = obj.get("box_xyxy")
            if not _valid_box(box):
                raise ValueError(f"{where}: invalid box_xyxy {box!r} (four non-negative integers, x1<x2, y1<y2)")
            status = obj.get("status")
            if status not in TARGET_STATUSES:
                raise ValueError(f"{where}: invalid status {status!r}")
            if status == "verified" and not normalize(obj["reference_text"]):
                raise ValueError(f"{where}: verified line has empty reference_text")
            if status == "illegible" and obj["reference_text"] != "":
                raise ValueError(f"{where}: illegible line must have empty reference_text")
            key = (obj["image_id"], obj["target_id"])
            if key in seen:
                raise ValueError(f"{where}: duplicate target {key}")
            seen.add(key)
            targets.append(Target(obj["image_id"], obj["target_id"], tuple(box), obj["reference_text"], status))
    return sorted(targets, key=lambda t: (t.image_id, t.target_id))


def read_images(manifest_path: Path) -> dict[str, dict[str, str]]:
    """Manifest rows by image_id, with the columns the cohort check needs."""
    images: dict[str, dict[str, str]] = {}
    for row in read_csv(manifest_path, MANIFEST_FIELDS):
        if row["image_id"] in images:
            raise ValueError(f"duplicate image_id {row['image_id']!r} in {manifest_path}")
        images[row["image_id"]] = row
    return images


def _template_boxes(root: Path, row: Mapping[str, str]) -> dict[str, list[int]]:
    """Index line identities once per template, even if a line contains several fields."""
    path = (root / row["gt_path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{path}: template path leaves the dataset root")
    data = json.loads(path.read_text(encoding="utf-8"))
    template = row["template_id"]
    if not template or not isinstance(data, dict) or data.get("template_id") != template:
        raise ValueError(f"{path}: template_id mismatch for {template!r}")
    if row["kind"] == "screenshot" and (data.get("width"), data.get("height")) != (
            int(row["width"]), int(row["height"])):
        raise ValueError(f"{path}: screenshot dimensions differ from the template")
    if not isinstance(data.get("lines"), list):
        raise ValueError(f"{path}: missing template lines")
    boxes = {}
    seen = set()
    for line in data["lines"]:
        if not isinstance(line, dict) or not isinstance(line.get("targets"), list):
            raise ValueError(f"{path}: invalid template line")
        number = line.get("line_id")
        if type(number) is not int or number < 0 or number in seen:
            raise ValueError(f"{path}: invalid or duplicate line_id {number!r}")
        seen.add(number)
        if line["targets"]:
            if not _valid_box(line.get("bbox")):
                raise ValueError(f"{path}: invalid bbox for line {number}")
            boxes[canonical_id(template, number)] = line["bbox"]
    if not boxes:
        raise ValueError(f"{path}: no target lines")
    return boxes


def check_cohort(targets: Sequence[Target], images: Mapping[str, Mapping[str, str]], split: str,
                 root: Path | None = None) -> dict[str, Any]:
    """Validate targets against the manifest and report the split cohort (shared E2/E3 rule).

    Raises ``ValueError`` for a record that cannot be trusted: unknown image, wrong split, kind
    outside ``photo``/``screenshot``, box outside the canonical (EXIF-oriented) image, malformed
    manifest SHA-256, or (when ``root`` is given) an image file whose SHA-256 differs from the
    manifest. Missing lines and images are returned so callers can decide.
    """
    required = sorted(k for k, r in images.items() if r["split"] == split and r["kind"] in COHORT_KINDS)
    expected = {k: _template_boxes(root or Path.cwd(), images[k]) for k in required}
    remaining = {k: set(expected[k]) for k in required}
    seen_boxes = set()
    for t in targets:
        row = images.get(t.image_id)
        if row is None:
            raise ValueError(f"target {t.target_id}: image {t.image_id} not in manifest")
        if row["split"] != split:
            raise ValueError(f"target {t.target_id}: image {t.image_id} is in split {row['split']!r}, not {split!r}")
        if row["kind"] not in COHORT_KINDS:
            raise ValueError(f"target {t.target_id}: image {t.image_id} has kind {row['kind']!r}")
        width, height = int(row["width"]), int(row["height"])
        if not _valid_box(list(t.box)) or t.box[2] > width or t.box[3] > height:
            raise ValueError(f"target {t.target_id}: box {t.box} is outside image {t.image_id} ({width}x{height})")
        template = row["template_id"]
        try:
            parse_canonical(t.target_id, template)
        except ValueError as exc:
            raise ValueError(f"{t.image_id}: {exc}") from None
        key = t.target_id
        if key not in expected[t.image_id]:
            raise ValueError(f"{t.image_id}: unexpected target {t.target_id!r} for {template}")
        if key not in remaining[t.image_id]:
            raise ValueError(f"{t.image_id}: duplicate target {key}")
        remaining[t.image_id].remove(key)
        if (t.image_id, t.box) in seen_boxes:
            raise ValueError(f"{t.image_id}: duplicate box for target {key}")
        seen_boxes.add((t.image_id, t.box))
        # Only original template screenshots share coordinates with template ground truth.
        if row["kind"] == "screenshot":
            x1, y1, x2, y2 = expected[t.image_id][key]
            if t.box[0] >= x2 or x1 >= t.box[2] or t.box[1] >= y2 or y1 >= t.box[3]:
                raise ValueError(f"{t.image_id}: box misses screenshot line {key}")
    missing_targets = {k: sorted(ids) for k, ids in remaining.items() if ids}
    covered = {t.image_id for t in targets}
    missing = [k for k in required if k not in covered]
    used = sorted(covered)
    for image_id in used:
        sha = images[image_id]["sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"image {image_id}: manifest sha256 is not 64 lowercase hex digits")
        if root is not None:
            path = (root / images[image_id]["relative_path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError(f"image {image_id}: path leaves the dataset root")
            if _common.file_sha256(path) != sha:
                raise ValueError(f"image {image_id}: file SHA-256 differs from the manifest")
    return {
        "required_images": len(required), "covered_images": len(set(required) & covered),
        "missing_images": missing, "complete": bool(required) and not missing_targets,
        "required_targets": sum(map(len, expected.values())), "covered_targets": len(targets),
        "missing_targets": missing_targets,
        "required_by_kind": {k: sum(images[i]["kind"] == k for i in required) for k in COHORT_KINDS},
        "missing_by_kind": {k: sum(images[i]["kind"] == k for i in missing) for k in COHORT_KINDS},
    }


def load_canonical_rgb(path: Path) -> np.ndarray:
    """Decode once with EXIF orientation applied (manifest policy ``exif_transpose_once``)."""
    try:
        import pillow_heif  # optional HEIC support, as in the manifest tool

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))  # fixed white composite
            image = Image.alpha_composite(background, image.convert("RGBA"))
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def crop_line(image: np.ndarray, box: Sequence[int], pad: int) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(width, x2 + pad), min(height, y2 + pad)
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"line box {tuple(box)} is outside the image ({width}x{height})")
    return np.ascontiguousarray(image[y1:y2, x1:x2])


# --- running ------------------------------------------------------------------------------------

def ocr_line(crop: np.ndarray, mode: str, params: Mapping[str, Any]) -> tuple[str, str, float | None, str]:
    """OCR one line crop; returns (status, text, mean word confidence, reason)."""
    result = ocr_mod.ocr(crop, [ocr_mod.full_image_region(crop, "line")], preprocessing=mode,
                         config={**params, "psm": LINE_PSM})
    if result.status is not OCRStatus.OK:
        return "error", "", None, "; ".join(result.warnings)
    text = " ".join(line.text for line in result.lines)
    confidence = mean(w.confidence for w in result.words) if result.words else None
    return "ok", text, confidence, ""


def evaluate_lines(
    crops: Mapping[tuple[str, str], np.ndarray], targets: Iterable[Target], modes: Sequence[str],
    params: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for target in targets:
        crop = crops[(target.image_id, target.target_id)]
        for mode in modes:
            status, text, confidence, reason = ocr_line(crop, mode, params)
            row = {"image_id": target.image_id, "target_id": target.target_id, "kind": target.kind,
                   "mode": mode, "status": status,
                   "reference": target.reference, "hypothesis": text, "ref_chars": None, "edits": None,
                   "cer": None, "mean_word_conf": confidence, "reason": reason}
            if status == "ok":
                row["cer"], row["edits"], row["ref_chars"] = cer(target.reference, text)
            rows.append(row)
    return rows


def _stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [r["cer"] for r in rows if r["cer"] is not None]
    edits = sum(r["edits"] for r in rows if r["edits"] is not None)
    chars = sum(r["ref_chars"] for r in rows if r["ref_chars"])
    return {
        "n": len(values), "sum_cer": sum(values),
        "mean_cer": mean(values) if values else None, "median_cer": median(values) if values else None,
        "exact_match_rate": (sum(v == 0 for v in values) / len(values)) if values else None,
        "char_weighted_cer": (edits / chars) if chars else None, "edits": edits, "ref_chars": chars,
    }


def paired_cohort(rows: Sequence[Mapping[str, Any]], modes: Sequence[str]) -> set[tuple[str, str]]:
    """Lines with a successful OCR result in every mode (the comparable cohort)."""
    ok: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        if r["cer"] is not None:
            ok.setdefault((r["image_id"], r["target_id"]), set()).add(r["mode"])
    return {key for key, got in ok.items() if set(modes) <= got}


def summarize(rows: Sequence[Mapping[str, Any]], modes: Sequence[str]) -> dict[str, Any]:
    """Per mode: all successful lines, plus the paired cohort (ok in all modes) used for comparison."""
    cohort = paired_cohort(rows, modes)
    summary: dict[str, Any] = {}
    for mode in modes:
        mine = [r for r in rows if r["mode"] == mode]
        attempted = len(mine)
        unavailable = sum(1 for r in mine if r["status"] != "ok")
        summary[mode] = {
            "attempted": attempted, "unavailable": unavailable,
            "coverage": (attempted - unavailable) / attempted if attempted else None,
            "all_ok": _stats(mine),
            "paired_cohort": _stats([r for r in mine if (r["image_id"], r["target_id"]) in cohort]),
            "by_kind": {kind: _stats([r for r in mine if r.get("kind") == kind and (r["image_id"], r["target_id"]) in cohort])
                        for kind in sorted({r.get("kind", "") for r in mine})},
        }
        # convenience top-level numbers = paired cohort (the comparison the report uses)
        summary[mode].update({k: summary[mode]["paired_cohort"][k] for k in ("n", "mean_cer", "median_cer")})
    return summary


def add_deltas(rows: list[dict[str, Any]]) -> None:
    """Per-line paired change vs raw (``cer - raw_cer``); None when either side is unavailable."""
    raw = {(r["image_id"], r["target_id"]): r["cer"] for r in rows if r["mode"] == "raw"}
    for r in rows:
        base = raw.get((r["image_id"], r["target_id"]))
        r["delta_vs_raw"] = None if base is None or r["cer"] is None else r["cer"] - base


def regressions(rows: Sequence[Mapping[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Lines where ``mode`` has a higher CER than raw (Proposal E2 qualitative evidence)."""
    raw = {(r["image_id"], r["target_id"]): r["cer"] for r in rows if r["mode"] == "raw" and r["cer"] is not None}
    out = []
    for r in rows:
        key = (r["image_id"], r["target_id"])
        if r["mode"] == mode and r["cer"] is not None and key in raw and r["cer"] > raw[key]:
            out.append({"image_id": key[0], "target_id": key[1], "raw_cer": raw[key], "cer": r["cer"]})
    return sorted(out, key=lambda x: (x["raw_cer"] - x["cer"], x["image_id"], x["target_id"]))


def tune(crops: Mapping[tuple[str, str], np.ndarray], targets: Sequence[Target], base: Mapping[str, Any]) -> dict[str, Any]:
    """Two-stage grid search on val: CLAHE params by mean CER of ``clahe``, then threshold params
    by mean CER of ``adaptive`` with CLAHE fixed. Objective: lowest mean CER, tie-break lowest median
    CER, then first grid entry (grid order = simplest/mildest setting first)."""
    def score(params: Mapping[str, Any], mode: str) -> tuple[float, float]:
        rows = evaluate_lines(crops, targets, (mode,), params)
        values = [r["cer"] for r in rows if r["cer"] is not None]
        if len(values) != len(rows):
            raise RuntimeError("OCR errors during tuning; fix Tesseract before selecting parameters")
        return mean(values), median(values)

    trials: list[dict[str, Any]] = []
    params = dict(base)
    best = None
    for clip, tile in itertools.product(TUNE_GRID["clahe_clip"], TUNE_GRID["clahe_tile"]):
        candidate = {**params, "clahe_clip": clip, "clahe_tile": tile}
        value = score(candidate, "clahe")
        trials.append({"stage": "clahe", "clahe_clip": clip, "clahe_tile": tile, "mean_cer": value[0], "median_cer": value[1]})
        if best is None or value < best[0]:
            best = (value, clip, tile)
    params.update(clahe_clip=best[1], clahe_tile=best[2])
    best = None
    for block, c in itertools.product(TUNE_GRID["adaptive_block"], TUNE_GRID["adaptive_c"]):
        candidate = {**params, "adaptive_block": block, "adaptive_c": c}
        value = score(candidate, "adaptive")
        trials.append({"stage": "adaptive", "adaptive_block": block, "adaptive_c": c, "mean_cer": value[0], "median_cer": value[1]})
        if best is None or value < best[0]:
            best = (value, block, c)
    params.update(adaptive_block=best[1], adaptive_c=best[2])
    return {"params": params, "trials": trials}


# --- figures ------------------------------------------------------------------------------------

def write_figures(directory: Path, rows: Sequence[Mapping[str, Any]], crops: Mapping[tuple[str, str], np.ndarray],
                  params: Mapping[str, Any], split: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    written = []
    data = [[r["cer"] for r in rows if r["mode"] == m and r["cer"] is not None] for m in OCR_MODES]
    fig, ax = plt.subplots(figsize=(7, 4))
    if any(data):
        ax.boxplot([d or [np.nan] for d in data], tick_labels=list(OCR_MODES), showmeans=True)
    ax.set_ylabel("CER per line")
    ax.set_title(f"E2 CER by cumulative preprocessing ({split})")
    fig.tight_layout()
    fig.savefig(directory / "cer_by_mode.png", dpi=150)
    plt.close(fig)
    written.append("cer_by_mode.png")

    # Before/after examples: largest improvement and largest regression of `adaptive` vs `raw`.
    by_key = {(r["image_id"], r["target_id"], r["mode"]): r for r in rows}
    deltas = []
    for (image_id, target_id), _ in crops.items():
        raw, final = by_key.get((image_id, target_id, "raw")), by_key.get((image_id, target_id, "adaptive"))
        if raw and final and raw["cer"] is not None and final["cer"] is not None:
            deltas.append((final["cer"] - raw["cer"], image_id, target_id))
    deltas.sort()
    picks = list(dict.fromkeys([*deltas[:2], *deltas[-2:]]))
    if picks:
        fig, axes = plt.subplots(len(picks), len(OCR_MODES), figsize=(4 * len(OCR_MODES), 1.6 * len(picks)), squeeze=False)
        for row_axes, (delta, image_id, target_id) in zip(axes, picks):
            crop = crops[(image_id, target_id)]
            for ax, mode in zip(row_axes, OCR_MODES):
                shown, _ = ocr_mod.preprocess(crop, mode, params)
                ax.imshow(shown, cmap="gray" if shown.ndim == 2 else None)
                r = by_key[(image_id, target_id, mode)]
                cer_text = "error" if r["cer"] is None else f"CER {r['cer']:.2f}"
                ax.set_title(f"{mode}: {cer_text}\n{r['hypothesis'][:40]!r}", fontsize=7)
                ax.axis("off")
            row_axes[0].text(0, -0.35, f"{target_id} (delta {delta:+.2f})", transform=row_axes[0].transAxes, fontsize=7)
        fig.tight_layout()
        fig.savefig(directory / "examples_before_after.png", dpi=150)
        plt.close(fig)
        written.append("examples_before_after.png")
    return written


# --- CLI ----------------------------------------------------------------------------------------

def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with atomic_text_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=PER_SAMPLE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in PER_SAMPLE_COLUMNS})


def _digest(record: Mapping[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _selection_inputs(root: Path, manifest: Path, images: Mapping[str, Mapping[str, str]],
                      validation: Path, info: Mapping[str, Any]) -> dict[str, Any]:
    """Bind a selection to its validation data, frozen group assignment and OCR runtime."""
    split_path = root / FROZEN_SPLIT
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(split, dict) or not isinstance(split.get("groups"), dict):
        raise ValueError(f"{split_path}: missing frozen groups")
    groups = split["groups"]
    if set(groups) != {row["capture_group"] for row in images.values()} or any(
            groups[row["capture_group"]] != row["split"] for row in images.values()):
        raise ValueError(f"{manifest}: group assignments differ from {split_path}")
    templates = {row["gt_path"] for row in images.values()
                 if row["split"] == "val" and row["kind"] in COHORT_KINDS}
    template_hashes = {}
    for name in sorted(templates):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{path}: template path leaves the dataset root")
        template_hashes[name] = _common.file_sha256(path)
    return {
        "dataset_manifest_sha256": _common.file_sha256(manifest),
        "split_sha256": _common.file_sha256(split_path),
        "validation_targets_sha256": _common.file_sha256(validation),
        "validation_templates_sha256": _digest(template_hashes),
        "ocr_version": ocr_mod.OCR_VERSION, "tesseract": info["version"],
        "ocr_packages": _common.package_versions(("numpy", "pillow", "pillow-heif", "opencv-python-headless",
                                                 "opencv-python", "pytesseract")),
    }


def _read_frozen(path: Path) -> dict[str, Any]:
    """Read and check the complete E2 selection record."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("selected_on") != "val":
        raise ValueError(f"{path} must have selected_on == 'val'")
    pad = data.get("crop_pad_px")
    if type(pad) is not int or pad < 0:
        raise ValueError(f"{path} must record a non-negative integer crop_pad_px")
    if data.get("line_psm") != LINE_PSM:
        raise ValueError(f"{path} must record line_psm == {LINE_PSM}")
    checksum = data.pop("record_sha256", None)
    if checksum != _digest(data):
        raise ValueError(f"{path}: missing or changed E2 configuration checksum")
    if not isinstance(data.get("params"), dict) or set(data["params"]) != ocr_mod.CONFIG_KEYS - {"tesseract_cmd"}:
        raise ValueError(f"{path}: expected a full set of frozen OCR parameters")
    return data


def _check_selection(data: Mapping[str, Any], root: Path, manifest: Path, images: Mapping[str, Mapping[str, str]],
                     info: Mapping[str, Any], validation: Path | None) -> None:
    if validation is None:
        name = data.get("validation_targets")
        if not isinstance(name, str) or not (root / name).resolve().is_relative_to(root):
            raise ValueError("invalid validation_targets path in frozen config")
        validation = root / name
    for key, value in _selection_inputs(root, manifest, images, validation, info).items():
        if data.get(key) != value:
            raise ValueError(f"{key} differs from validation")


def _read_selected(path: Path) -> dict[str, Any]:
    """OCR params of the frozen validation config (E3 and the UI only need the params).

    E2 itself reads the config with ``_read_frozen``, which also requires the crop padding.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("selected_on") != "val":
        raise ValueError(f"{path} must have selected_on == 'val'")
    return ocr_mod.resolve_config(data["params"])


def run(args: argparse.Namespace, argv: Sequence[str]) -> int:
    root = args.root.resolve()
    info = ocr_mod.readiness()
    if not info["available"]:
        detail = info.get("error") or "not installed or not found (set TESSERACT_CMD)"
        print(f"BLOCKED: Tesseract 5 unavailable: {detail}", file=sys.stderr)
        return 1
    if info["missing_languages"]:
        print(f"BLOCKED: Tesseract language data missing: {', '.join(info['missing_languages'])}", file=sys.stderr)
        return 1

    targets_path = root / (args.targets or Path(f"data/annotations/targets_{args.split}.jsonl"))
    if not targets_path.is_file():
        print(f"BLOCKED: no verified target-line ground truth at {targets_path}", file=sys.stderr)
        return 1
    manifest_path = root / args.manifest
    images = read_images(manifest_path)
    targets = [Target(t.image_id, t.target_id, t.box, t.reference, t.status, images.get(t.image_id, {}).get("kind", ""))
               for t in read_targets(targets_path)]
    cohort = check_cohort(targets, images, args.split, root)
    verified = [t for t in targets if t.status == "verified"]
    illegible = len(targets) - len(verified)
    if not verified:
        print("BLOCKED: no verified target lines", file=sys.stderr)
        return 1
    if not cohort["complete"]:
        shown = ", ".join(list(cohort["missing_targets"])[:10])
        message = (f"{cohort['covered_targets']}/{cohort['required_targets']} {args.split} target lines covered; "
                   f"images with missing lines: {shown}")
        if args.tune or args.split == "test":
            print(f"BLOCKED: incomplete cohort; {message}", file=sys.stderr)
            return 1
        print(f"warning: incomplete cohort (development run, never complete); {message}", file=sys.stderr)

    if args.pad is not None and args.pad < 0:
        raise ValueError("--pad must be non-negative")
    config_path = root / args.config
    if args.tune:
        if args.split != "val":
            raise ValueError("--tune is only allowed on the val split")
        if config_path.exists() and not args.force:
            raise ValueError(f"{config_path} exists (frozen); pass --force only with a recorded team decision")
        validation_name = targets_path.resolve().relative_to(root).as_posix()
        selection = _selection_inputs(root, manifest_path, images, targets_path, info)
        base = ocr_mod.resolve_config({})
        pad = DEFAULT_CROP_PAD if args.pad is None else args.pad
    elif config_path.is_file():
        frozen = _read_frozen(config_path)
        _check_selection(frozen, root, manifest_path, images, info, targets_path if args.split == "val" else None)
        base, pad = ocr_mod.resolve_config(frozen["params"]), frozen["crop_pad_px"]
        if args.pad is not None and args.pad != pad:
            raise ValueError(f"--pad {args.pad} differs from the frozen crop_pad_px {pad} in {config_path}")
    elif args.split == "test":
        raise ValueError(f"--split test requires the validation-selected config {config_path}")
    else:
        base = ocr_mod.resolve_config({})
        pad = DEFAULT_CROP_PAD if args.pad is None else args.pad
        print(f"warning: {config_path} not found; using untuned defaults", file=sys.stderr)

    crops = {}
    for image_id, lines in itertools.groupby(targets, key=lambda t: t.image_id):
        row = images[image_id]
        image = load_canonical_rgb(root / row["relative_path"])
        if image.shape[:2] != (int(row["height"]), int(row["width"])):
            raise ValueError(f"{image_id}: decoded canonical dimensions differ from manifest")
        for t in lines:
            if t.status == "verified":
                crops[(image_id, t.target_id)] = crop_line(image, t.box, pad)
        del image

    tuning = None
    if args.tune:
        tuning = tune(crops, verified, base)
        base = tuning["params"]

    rows = evaluate_lines(crops, verified, OCR_MODES, base)
    add_deltas(rows)
    directory = _common.unique_run_dir(root / args.out, args.split)
    summary = summarize(rows, OCR_MODES)
    regress = {mode: regressions(rows, mode) for mode in OCR_MODES[1:]}
    figures = write_figures(directory / "figures", rows, crops, base, args.split)
    metrics = {
        "experiment": "e2", "split": args.split, "metric": "CER = (S + D + I) / reference characters (NFC, whitespace collapsed)",
        "normalization": NORMALIZATION_POLICY, "modes": list(OCR_MODES), "cumulative": True,
        "complete": cohort["complete"] and len(paired_cohort(rows, OCR_MODES)) == len(verified),
        "cohort": cohort,
        "comparison_basis": "paired cohort: lines with successful OCR in all four modes; all_ok kept separately",
        "per_mode": summary,
        "counts": {"targets": len(targets), "verified": len(verified), "illegible_excluded": illegible,
                   "images": len({t.image_id for t in verified}),
                   "paired_cohort": len(paired_cohort(rows, OCR_MODES)),
                   "verified_by_kind": {k: sum(t.kind == k for t in verified) for k in sorted({t.kind for t in verified})}},
        "preprocessing_raised_cer": {m: len(v) for m, v in regress.items()}, "regression_examples": regress,
        "params": {k: v for k, v in base.items() if k != "tesseract_cmd"}, "line_psm": LINE_PSM, "crop_pad_px": pad,
        "tuning_trials": tuning["trials"] if tuning else None, "figures": figures,
    }
    _write_csv(directory / "per_sample.csv", rows)
    with atomic_text_writer(directory / "metrics.json") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    _common.write_run_manifest(
        directory, experiment="e2", split=args.split, argv=argv, seed=None,
        inputs={"manifest": manifest_path, "targets": targets_path,
                "split": root / FROZEN_SPLIT if (root / FROZEN_SPLIT).is_file() else None,
                "ocr_config": config_path if not args.tune and config_path.is_file() else None},
        config={"params": metrics["params"], "line_psm": LINE_PSM, "crop_pad_px": pad, "tuned_now": bool(args.tune)},
        extra={"tesseract_cmd": info["cmd"], "tesseract_version": info["version"], "tesseract_options": info["options"],
               "lang": info["lang"], "confidence_policy": info["confidence_policy"], "normalization": NORMALIZATION_POLICY,
               "ocr_version": ocr_mod.OCR_VERSION, "complete": metrics["complete"]},
    )
    for mode, s in summary.items():
        mean_text = "n/a" if s["mean_cer"] is None else f"{s['mean_cer']:.4f}"
        median_text = "n/a" if s["median_cer"] is None else f"{s['median_cer']:.4f}"
        print(f"{mode:13s} paired n={s['n']:4d} unavailable={s['unavailable']:3d} mean CER={mean_text} median={median_text}")
    if not metrics["complete"]:
        print("WARNING: incomplete run (missing target records or OCR unavailable); see cohort and coverage in "
              "metrics.json", file=sys.stderr)
    print(f"-> {directory}")
    if not metrics["complete"] and (args.tune or args.split == "test"):
        return 1
    if args.tune:
        # Publish only after all four modes and the run artifacts have succeeded, including --force.
        if selection != _selection_inputs(root, manifest_path, images, targets_path, info):
            raise ValueError("validation inputs changed during tuning")
        record = {
            **selection, "validation_targets": validation_name,
            "selected_on": "val", "criterion": "mean CER (clahe stage, then adaptive stage)",
            "params": metrics["params"], "line_psm": LINE_PSM, "crop_pad_px": pad,
            "grid": {k: list(v) for k, v in TUNE_GRID.items()}, "n_lines": len(verified),
            "cohort": cohort, "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        record["record_sha256"] = _digest(record)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text_writer(config_path) as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"frozen preprocessing params -> {config_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_standard_options(parser, default_manifest=DEFAULT_MANIFEST, default_config=DEFAULT_CONFIG, default_out=DEFAULT_OUT)
    parser.add_argument("--targets", type=Path, help="target-line JSONL (default data/annotations/targets_<split>.jsonl)")
    parser.add_argument("--pad", type=int, default=None,
                        help=f"crop padding around each line box in px (default {DEFAULT_CROP_PAD} when tuning; "
                             "otherwise taken from the frozen config, and a different value is refused)")
    parser.add_argument("--tune", action="store_true", help="grid-search preprocessing params on val and freeze them")
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen config (needs a team decision)")
    args = parser.parse_args(argv)
    try:
        return run(args, argv)
    except (OSError, ValueError, KeyError, RuntimeError, csv.Error, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
