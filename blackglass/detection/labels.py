"""YOLO-format bounding-box label parsing, round-trip conversion, and QA validation (C1)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from blackglass.data.manifest import read_manifest
from blackglass.detection.types import CLASSES, Box, Region, canonicalize_box, validate_canonical_box
from blackglass.detection.yolo import HEIF_SUFFIXES, load_canonical_rgb


def yolo_to_canonical_box(
    cx: float,
    cy: float,
    w: float,
    h: float,
    width: int,
    height: int,
) -> Box | None:
    """Convert normalized YOLO (cx, cy, w, h) to canonical half-open integer Box."""
    x1 = (cx - w / 2.0) * width
    y1 = (cy - h / 2.0) * height
    x2 = (cx + w / 2.0) * width
    y2 = (cy + h / 2.0) * height
    return canonicalize_box((x1, y1, x2, y2), width=width, height=height)


def canonical_box_to_yolo(box: Box, width: int, height: int) -> tuple[float, float, float, float]:
    """Convert canonical half-open integer Box to normalized YOLO (cx, cy, w, h)."""
    validate_canonical_box(box, width=width, height=height)
    x1, y1, x2, y2 = box
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    cx = (x1 + x2) / (2.0 * width)
    cy = (y1 + y2) / (2.0 * height)
    return (cx, cy, w, h)


def validate_yolo_label_file(label_path: Path) -> list[str]:
    """Return a list of validation error messages for a YOLO .txt label file."""
    errors: list[str] = []
    if not label_path.exists():
        return [f"missing label file: {label_path}"]

    seen_lines: set[tuple[int, float, float, float, float]] = set()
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
        if (cx - w / 2.0) < -1e-6 or (cx + w / 2.0) > 1.0 + 1e-6 or (cy - h / 2.0) < -1e-6 or (cy + h / 2.0) > 1.0 + 1e-6:
            errors.append(
                f"{label_path}:{line_no}: box extends outside normalized image bounds [0, 1]"
            )
        key = (class_id, round(cx, 6), round(cy, 6), round(w, 6), round(h, 6))
        if key in seen_lines:
            errors.append(f"{label_path}:{line_no}: duplicate annotation box")
        seen_lines.add(key)
    return errors


def load_yolo_boxes(label_path: Path, width: int, height: int) -> list[Region]:
    """Load a YOLO .txt label file into canonical pixel-space Region objects."""
    errors = validate_yolo_label_file(label_path)
    if errors:
        raise ValueError("; ".join(errors))
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive (W, H), got ({width}, {height})")

    stem = label_path.stem
    raw_items: list[tuple[Box, str]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        class_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        box = yolo_to_canonical_box(cx, cy, w, h, width=width, height=height)
        if box is None:
            raise ValueError(f"{label_path}: degenerate box after canonical conversion: {parts!r}")
        raw_items.append((box, CLASSES[class_id]))

    raw_items.sort(key=lambda item: (item[1], item[0]))
    return [
        Region(id=f"gt_{stem}_{idx:03d}", box=box, label=label, confidence=None)
        for idx, (box, label) in enumerate(raw_items)
    ]


def qa_annotations(
    labels_dir: Path,
    *,
    photos_dir: Path | None = None,
    manifest_path: Path | None = None,
    member: str | None = None,
) -> dict[str, Any]:
    """Check photo coverage by stem. Manifest integrity is always checked globally."""
    errors: list[str] = []
    warnings: list[str] = []
    n_empty = 0
    class_counts: dict[str, int] = {cls: 0 for cls in CLASSES}

    expected: set[str] = set()
    excluded: set[str] = set()
    if manifest_path is not None:
        try:
            rows = read_manifest(manifest_path)
        except (OSError, ValueError, csv.Error) as exc:
            rows = []
            errors.append(f"Cannot read manifest {manifest_path}: {exc}")
        group_splits: dict[str, set[str]] = defaultdict(set)
        seen_hashes: dict[str, str] = {}
        seen_stems: set[str] = set()
        for row in rows:
            stem = Path(row["path"]).stem
            if row["kind"] == "photo":
                if not stem or stem in seen_stems:
                    errors.append(f"empty or duplicate photo stem in manifest: {row['path']}")
                seen_stems.add(stem)
                if member is None or row["member"] == member:
                    expected.add(stem)
            else:
                excluded.add(stem)
            sha = row["sha256"]
            if sha:
                if sha in seen_hashes:
                    errors.append(
                        f"duplicate sha256 in manifest: {row['path']} matches {seen_hashes[sha]}"
                    )
                seen_hashes[sha] = row["path"]
            split, group = row["split"], row["capture_group"]
            if split and group:
                group_splits[group].add(split)
        for group, splits in sorted(group_splits.items()):
            if len(splits) > 1:
                errors.append(f"capture_group leakage: {group!r} appears in splits {sorted(splits)}")
        if member is not None and not expected:
            errors.append(f"No manifest photos for member {member!r}")
    elif member is not None:
        errors.append("Member QA requires a manifest")

    if not labels_dir.is_dir():
        errors.append(f"labels directory not found: {labels_dir}")
    txt_files = sorted(p for p in labels_dir.glob("*.txt") if p.is_file())
    if member is not None:
        txt_files = [p for p in txt_files if p.stem in expected]
    label_stems = {p.stem for p in txt_files}
    if photos_dir is not None:
        if not photos_dir.is_dir():
            errors.append(f"photos directory not found: {photos_dir}")
        else:
            photo_exts = {".jpg", ".jpeg", ".png"} | HEIF_SUFFIXES
            on_disk = {
                p.stem for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in photo_exts
            } - (excluded - expected)
            if manifest_path is None:
                expected = on_disk
            else:
                for stem in sorted(expected - on_disk):
                    errors.append(f"manifest photo missing on disk: {stem}")
                if member is None:
                    for stem in sorted(on_disk - expected - label_stems):
                        errors.append(f"missing label for photo stem: {stem} (outside manifest)")

    missing = sorted(expected - label_stems)
    orphans = sorted(label_stems - expected) if manifest_path or photos_dir else []
    errors.extend(f"missing label for photo stem: {stem}" for stem in missing)
    errors.extend(f"orphan label without matching photo: {stem}.txt" for stem in orphans)

    for path in txt_files:
        try:
            errors.extend(validate_yolo_label_file(path))
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except (OSError, UnicodeError) as exc:
            errors.append(f"Cannot read label {path}: {exc}")
            continue
        if not lines:
            n_empty += 1
            warnings.append(f"{path}: empty annotation file (verify intentional)")
            continue
        for ln in lines:
            parts = ln.split()
            if len(parts) == 5:
                try:
                    cid = int(parts[0])
                except ValueError:
                    continue
                if cid in range(len(CLASSES)):
                    class_counts[CLASSES[cid]] += 1

    return {
        "status": "passed" if not errors else "failed",
        "scope": "member" if member is not None else (
            "manifest" if manifest_path else "photos" if photos_dir else "syntax"
        ),
        "member": member,
        "n_expected": len(expected),
        "n_label_files": len(txt_files),
        "n_missing": len(missing),
        "missing_stems": missing,
        "n_orphan": len(orphans),
        "orphan_stems": orphans,
        "n_empty": n_empty,
        "class_counts": class_counts,
        "errors": errors,
        "warnings": warnings,
    }


def render_label_overlay(image_path: Path, regions: Sequence[Region], out_path: Path) -> None:
    """Render GT regions onto an EXIF-oriented copy for visual QA review."""
    canvas = Image.fromarray(load_canonical_rgb(image_path))
    draw = ImageDraw.Draw(canvas)
    for reg in regions:
        color = (46, 204, 113) if reg.label == "screen" else (52, 152, 219)
        x1, y1, x2, y2 = reg.box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1 + 4, max(0, y1 + 4)), f"{reg.label} ({reg.id})", fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.detection.labels")
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--photos-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=Path("manifests/dataset_manifest.csv"))
    parser.add_argument("--member", help="Restrict label coverage to this manifest member")
    args = parser.parse_args(argv)

    report = qa_annotations(
        args.labels_dir,
        photos_dir=args.photos_dir,
        manifest_path=args.manifest,
        member=args.member,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
