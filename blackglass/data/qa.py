"""Check the raw photo collection and write a read-only QA report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from struct import error as StructError
from typing import BinaryIO

from PIL import ExifTags, Image, ImageOps

from blackglass.data.manifest import (
    GPS_LATITUDE, GPS_LONGITUDE, MEMBERS, PHOTO_SUFFIXES, atomic_text_writer,
    parse_photo_name, read_csv,
)

TOOL_VERSION = "bg-photo-qa/1"
NOMINAL_PHOTOS = 192
# 01 straight/close, 02 angled, 03 distant, 04 difficult lighting.
SEQUENCES = ("01", "02", "03", "04")
# Advisory threshold for the Hamming distance between two 64-bit dHashes.
NEAR_DUPLICATE_DISTANCE = 6
EXTENSION_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".heic": "HEIC"}
HEIC_BRANDS = frozenset({b"heic", b"heix", b"mif1"})
REPORT_COLUMNS = (
    "file", "owner", "template_id", "sequence", "format_magic", "extension_ok",
    "decodable", "width", "height", "exif_orientation", "gps_present", "sha256",
    "duplicate_of", "near_duplicates", "manual_confirmation_required", "severity", "reasons",
)
MISSING_COLUMNS = ("owner", "template_id", "sequence")
IMAGE_ERRORS = (
    OSError, ValueError, SyntaxError, RuntimeError, EOFError, Image.DecompressionBombError,
    TypeError, IndexError, OverflowError, StructError,
)
Slot = tuple[str, str, str]


@dataclass
class PhotoCheck:
    file: str
    owner: str = ""
    template_id: str = ""
    sequence: str = ""
    format_magic: str = ""
    extension_ok: bool | None = None
    decodable: bool | None = None
    width: int | None = None
    height: int | None = None
    exif_orientation: int | None = None
    gps_present: bool | None = None
    sha256: str = ""
    duplicate_of: str = ""
    dhash: int | None = None
    near_matches: list[str] = field(default_factory=list)
    issues: list[tuple[str, str]] = field(default_factory=list)

    @property
    def severity(self) -> str:
        levels = {level for _, level in self.issues}
        if "error" in levels:
            return "error"
        if "warning" in levels:
            return "warning"
        return "ok"

    def report_row(self) -> tuple[object, ...]:
        row = {
            column: getattr(self, column)
            for column in REPORT_COLUMNS
            if column not in {"near_duplicates", "manual_confirmation_required", "reasons"}
        }
        row.update(
            near_duplicates=";".join(self.near_matches),
            manual_confirmation_required=bool(self.near_matches),
            reasons=";".join(reason for reason, _ in self.issues),
        )
        return tuple(row[column] for column in REPORT_COLUMNS)


def _assignments(path: Path) -> tuple[dict[str, str], set[Slot]]:
    owners: dict[str, str] = {}
    expected: set[Slot] = set()
    for row in read_csv(path, ("template_id", "owner", "expected_photos")):
        template, owner = row["template_id"], row["owner"]
        if not template.strip() or owner not in MEMBERS:
            raise ValueError("assignments require a template ID and a known owner")
        if template in owners:
            raise ValueError(f"duplicate assignment for {template!r}")
        count = int(row["expected_photos"])
        if not 1 <= count <= len(SEQUENCES):
            raise ValueError("expected_photos must be between 1 and 4")
        owners[template] = owner
        expected.update((owner, template, sequence) for sequence in SEQUENCES[:count])
    return owners, expected


def _check_name(path: Path, owners: dict[str, str], check: PhotoCheck) -> None:
    try:
        check.template_id, check.owner, check.sequence = parse_photo_name(path)
    except ValueError as exc:
        if str(exc).startswith("unknown member "):
            check.template_id, check.owner, check.sequence = path.stem.split("__")
            check.issues.append(("unknown_member", "error"))
        else:
            check.issues.append(("bad_filename", "error"))
            return

    assigned_owner = owners.get(check.template_id)
    if assigned_owner is None:
        check.issues.append(("unknown_template", "error"))
    elif check.owner in MEMBERS and check.owner != assigned_owner:
        check.issues.append(("wrong_owner", "error"))
    if check.sequence not in SEQUENCES:
        check.issues.append(("extra_sequence", "warning"))


def _magic_format(stream: BinaryIO) -> str:
    header = stream.read(16)
    if header.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(header) < 16 or header[4:8] != b"ftyp":
        return "unknown"

    # An ISO BMFF ftyp box contains the major brand, minor version, then compatible brands.
    size = int.from_bytes(header[:4], "big")
    offset = 8
    if size == 1:
        size = int.from_bytes(header[8:16], "big")
        offset = 16
        header = stream.read(8)
    else:
        header = header[8:]
    if len(header) < 8 or (size and size < offset + 8):
        return "unknown"
    if header[:4] in HEIC_BRANDS:
        return "HEIC"
    remaining = size - offset - 8 if size else -1
    while remaining < 0 or remaining >= 4:
        brand = stream.read(4)
        if len(brand) < 4:
            break
        if brand in HEIC_BRANDS:
            return "HEIC"
        if remaining >= 0:
            remaining -= 4
    return "unknown"


def _open_image(stream: BinaryIO, format_magic: str) -> Image.Image:
    if format_magic == "HEIC":
        from pillow_heif import open_heif

        heif = open_heif(stream)
        image = heif.to_pillow()
        # pillow-heif normalizes the orientation tag on conversion. Use the source EXIF.
        image.info["exif"] = heif.info.get("exif")
        return image
    return Image.open(stream, formats=("JPEG", "PNG"))


def _dhash(image: Image.Image) -> int:
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data()
    digest = 0
    for row in range(0, 72, 9):
        for column in range(row, row + 8):
            digest = (digest << 1) | (pixels[column] > pixels[column + 1])
    return digest


def _decode(stream: BinaryIO, check: PhotoCheck) -> None:
    # Third-party metadata warnings and exceptions can contain raw EXIF values.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with _open_image(stream, check.format_magic) as image:
                try:
                    image.load()
                except IMAGE_ERRORS:
                    check.decodable = False
                else:
                    check.decodable = True
                exif = image.getexif()
                orientation = exif.get(ExifTags.Base.Orientation)
                if type(orientation) is int and 1 <= orientation <= 8:
                    check.exif_orientation = orientation
                gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
                check.gps_present = GPS_LATITUDE in gps or GPS_LONGITUDE in gps
                if check.gps_present:
                    check.issues.append(("gps_present", "warning"))
                if check.decodable:
                    ImageOps.exif_transpose(image, in_place=True)
                    check.width, check.height = image.size
                    check.dhash = _dhash(image)
        except ImportError:
            if check.format_magic == "HEIC":
                check.issues.append(("heic_unsupported", "warning"))
            else:
                check.decodable = False
        except IMAGE_ERRORS:
            if check.decodable is None:
                check.decodable = False
            else:
                check.issues.append(("image_metadata_unreadable", "error"))
        if check.decodable is False:
            check.issues.append(("not_decodable", "error"))


def _check_entry(path: Path, folder: Path, owners: dict[str, str]) -> PhotoCheck:
    check = PhotoCheck(path.name)
    try:
        resolved = path.resolve()
        if not resolved.is_relative_to(folder):
            check.issues.append(("path_outside_photos", "error"))
            return check
        if resolved.is_dir():
            check.issues.append(("subdirectory", "error"))
            return check
        if not resolved.is_file():
            check.issues.append(("not_regular_file", "error"))
            return check
        _check_name(path, owners, check)
        suffix = path.suffix.lower()
        with resolved.open("rb") as stream:
            check.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            check.format_magic = _magic_format(stream)
            check.extension_ok = EXTENSION_FORMAT.get(suffix) == check.format_magic
            if not check.extension_ok and (suffix in PHOTO_SUFFIXES or check.format_magic != "unknown"):
                check.issues.append(("extension_mismatch", "error"))
            stream.seek(0)
            _decode(stream, check)
        if check.format_magic == "unknown" and not check.decodable:
            check.issues.append(("non_image_file", "error"))
    except (OSError, ValueError, RuntimeError):
        check.issues.append(("unreadable_file", "error"))
    return check


def _check_duplicates(checks: Sequence[PhotoCheck]) -> None:
    seen: dict[str, str] = {}
    for check in checks:
        if check.sha256:
            first = seen.setdefault(check.sha256, check.file)
            if first != check.file:
                check.duplicate_of = first
                check.issues.append(("exact_duplicate", "error"))

    hashed = [(check, check.dhash) for check in checks if check.dhash is not None]
    for (left, left_hash), (right, right_hash) in combinations(hashed, 2):
        if (left_hash ^ right_hash).bit_count() <= NEAR_DUPLICATE_DISTANCE:
            left.near_matches.append(right.file)
            right.near_matches.append(left.file)
    for check in checks:
        if check.near_matches:
            check.issues.append(("near_duplicate_candidate", "advisory"))


def _coverage(
    checks: Sequence[PhotoCheck], expected: set[Slot],
) -> tuple[list[Slot], dict[str, dict[str, int]], dict[str, int]]:
    # Every distinct, correctly named slot counts as present. Image quality is reported separately.
    uploads = Counter(
        (check.owner, check.template_id, check.sequence)
        for check in checks
        if check.owner in MEMBERS
    )
    present = expected.intersection(uploads)
    missing = sorted(expected - present)
    extra = uploads.copy()
    extra.subtract(present)
    expected_counts = Counter(owner for owner, _, _ in expected)
    present_counts = Counter(owner for owner, _, _ in present)
    extra_counts: Counter[str] = Counter()
    for (owner, _, _), count in extra.items():
        extra_counts[owner] += count
    per_owner = {
        owner: {
            "expected": expected_counts[owner],
            "present": present_counts[owner],
            "missing": expected_counts[owner] - present_counts[owner],
            "extra": extra_counts[owner],
        }
        for owner in sorted(expected_counts.keys() | extra_counts.keys())
    }
    totals = {
        "expected": len(expected),
        "present": len(present),
        "missing": len(missing),
        "extra": sum(extra_counts.values()),
    }
    return missing, per_owner, totals


def _run_directory(output: Path, created: datetime) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    stamp = created.strftime("%Y%m%dT%H%M%SZ")
    run = output / stamp
    suffix = 2
    while True:
        try:
            run.mkdir()
            return run
        except FileExistsError:
            run = output / f"{stamp}_{suffix}"
            suffix += 1


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[Iterable[object]]) -> None:
    with atomic_text_writer(path) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def run_qa(photos: Path, assignments: Path, output: Path, *, strict: bool, require_complete: bool) -> int:
    photos = photos.resolve()
    output = output.resolve()
    if output.is_relative_to(photos):
        raise ValueError("QA output must be outside the photos folder")

    owners, expected = _assignments(assignments)
    with assignments.open("rb") as stream:
        assignments_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    checks = [_check_entry(path, photos, owners) for path in sorted(photos.iterdir(), key=lambda p: p.name)]
    _check_duplicates(checks)
    missing, per_owner, totals = _coverage(checks, expected)
    severities = Counter(check.severity for check in checks)
    errors, warning_count = severities["error"], severities["warning"]
    effective_errors = errors + (warning_count if strict else 0) + (len(missing) if require_complete else 0)
    quarantine = [check.file for check in checks if check.gps_present]
    created = datetime.now(timezone.utc).replace(microsecond=0)
    run = _run_directory(output, created)

    _write_csv(run / "qa_report.csv", REPORT_COLUMNS, (check.report_row() for check in checks))
    _write_csv(run / "qa_missing.csv", MISSING_COLUMNS, missing)
    with atomic_text_writer(run / "qa_summary.json") as stream:
        json.dump({
            "per_owner": per_owner,
            "totals": totals,
            "nominal": NOMINAL_PHOTOS,
            "error_count": errors,
            "warning_count": warning_count,
            "effective_error_count": effective_errors,
            "gps_quarantine": quarantine,
            "tool_version": TOOL_VERSION,
            "assignments_sha256": assignments_sha256,
            "created_utc": created.isoformat().replace("+00:00", "Z"),
        }, stream, indent=2)
        stream.write("\n")
    with atomic_text_writer(run / "gps_quarantine.txt") as stream:
        stream.writelines(f"{filename}\n" for filename in quarantine)

    print(f"{'Owner':<12}{'Expected':>9}{'Present':>9}{'Missing':>9}{'Extra':>7}")
    for owner, counts in [*per_owner.items(), ("Total", totals)]:
        print(
            f"{owner:<12}{counts['expected']:>9}{counts['present']:>9}"
            f"{counts['missing']:>9}{counts['extra']:>7}"
        )
    print(f"Nominal photos: {NOMINAL_PHOTOS} | Errors: {errors} | Warnings: {warning_count} | GPS: {len(quarantine)}")
    if effective_errors != errors:
        print(f"Errors with selected options: {effective_errors}")
    print(f"QA reports: {run}")
    return int(effective_errors > 0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--photos", type=Path, default=Path("data/raw/photos"))
    parser.add_argument("--assignments", type=Path, default=Path("data/assignments.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/qa"))
    parser.add_argument("--strict", action="store_true", help="fail on warnings")
    parser.add_argument("--require-complete", action="store_true", help="fail if any expected photo is missing")
    args = parser.parse_args(argv)
    try:
        return run_qa(
            args.root / args.photos, args.root / args.assignments, args.root / args.out,
            strict=args.strict, require_complete=args.require_complete,
        )
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
