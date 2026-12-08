"""Build the dataset manifest from template screens and photos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

from PIL import ExifTags, Image

MANIFEST_PATH = Path("manifests/dataset_manifest.csv")
COLUMNS = (
    "image_id", "path", "kind", "template_id", "template_type", "capture_group",
    "member", "source", "licence", "width", "height", "sha256", "gt_path", "split",
)
MEMBERS = frozenset({"berra", "cemre", "caglar", "deniz", "oguz"})
PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".heic"})
SUPPLEMENTARY_COLUMNS = ("file", "capture_group", "source_url", "licence", "member")
Row = dict[str, str]


@dataclass(frozen=True)
class Issue:
    path: str
    message: str
    severity: str = "error"


def parse_photo_name(filename: str | Path) -> tuple[str, str, str]:
    """Return the template ID, member, and two-digit sequence as strings."""
    path = Path(filename)
    parts = path.stem.split("__")
    if (
        path.suffix.lower() not in PHOTO_SUFFIXES
        or len(parts) != 3
        or not all(parts[:2])
        or not re.fullmatch(r"[0-9]{2}", parts[2])
    ):
        raise ValueError("bad photo filename (expected <template_id>__<member>__<NN>.<ext>)")
    template_id, member, sequence = parts
    if member not in MEMBERS:
        raise ValueError(f"unknown member {member!r}")
    return template_id, member, sequence


def read_csv(path: Path, required: Sequence[str]) -> list[Row]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headers = reader.fieldnames or []
        missing = set(required).difference(headers)
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        if len(set(headers)) != len(headers):
            raise ValueError("duplicate CSV column names")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"malformed CSV row at line {reader.line_num}")
            rows.append({column: row[column] for column in required})
        return rows


@contextmanager
def atomic_text_writer(path: Path) -> Iterator[TextIO]:
    """Publish complete files and close the temporary file before replacement on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_manifest(path: Path, rows: Sequence[Row]) -> None:
    with atomic_text_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _template_types(root: Path, issues: list[Issue]) -> dict[str, str]:
    path = Path("data/templates/templates_manifest.csv")
    templates: dict[str, str] = {}
    try:
        for row in read_csv(root / path, ("template_id", "template_type")):
            template_id = row["template_id"]
            if not template_id.strip() or not row["template_type"].strip():
                raise ValueError("template_id and template_type are required")
            if template_id in templates:
                raise ValueError(f"duplicate template ID {template_id!r}")
            templates[template_id] = row["template_type"]
    except (OSError, ValueError, csv.Error) as exc:
        issues.append(Issue(path.as_posix(), str(exc)))
    return templates


def _supplementary_rows(root: Path, issues: list[Issue]) -> Iterator[Row]:
    raw = root / "data/raw"
    path = raw / "supplementary.csv"
    if not path.exists():
        return
    try:
        entries = read_csv(path, SUPPLEMENTARY_COLUMNS)
    except (OSError, ValueError, csv.Error) as exc:
        issues.append(Issue(path.relative_to(root).as_posix(), str(exc)))
        return

    for entry in entries:
        supplied = Path(entry["file"])
        label = f"data/raw/supplementary.csv ({entry['file']!r})"
        if any(not value.strip() for value in entry.values()):
            issues.append(Issue(label, "all supplementary fields are required"))
            continue
        if entry["member"] not in MEMBERS:
            issues.append(Issue(label, f"unknown member {entry['member']!r}"))
            continue
        if supplied.anchor:
            issues.append(Issue(label, "file must be relative to and inside data/raw"))
            continue
        try:
            resolved = (raw / supplied).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            issues.append(Issue(label, f"invalid file path: {exc}"))
            continue
        if not resolved.is_relative_to(raw):
            issues.append(Issue(label, "file must be relative to and inside data/raw"))
            continue
        yield {
            "path": resolved.relative_to(root).as_posix(),
            "kind": "photo",
            "template_id": "",
            "template_type": "supplementary",
            "capture_group": entry["capture_group"],
            "member": entry["member"],
            "source": "supplementary",
            "licence": entry["licence"],
            "gt_path": "",
        }


def _template_rows(
    root: Path, templates: dict[str, str], supplementary_paths: set[Path], issues: list[Issue],
) -> Iterator[Row]:
    scans = (
        ("data/templates/screens", "screenshot", {".png"}, "generated"),
        ("data/raw/photos", "photo", PHOTO_SUFFIXES, "team-own"),
    )
    for folder, kind, suffixes, source in scans:
        for path in sorted((root / folder).glob("*")):
            if not path.is_file():
                continue
            relative_path = path.relative_to(root)
            if relative_path in supplementary_paths:
                continue
            relative = relative_path.as_posix()
            if path.suffix.lower() not in suffixes:
                issues.append(Issue(relative, "ignored file with unsupported extension", "warning"))
                continue
            try:
                if kind == "photo":
                    template_id, member, _ = parse_photo_name(path)
                else:
                    template_id, member = path.stem, "generator"
                if template_id not in templates:
                    raise ValueError(f"unknown template ID {template_id!r}")
            except ValueError as exc:
                issues.append(Issue(relative, str(exc)))
                continue
            gt_path = Path("data/templates/ground_truth") / f"{template_id}.json"
            yield {
                "path": relative,
                "kind": kind,
                "template_id": template_id,
                "template_type": templates[template_id],
                "capture_group": template_id,
                "member": member,
                "source": source,
                "licence": source,
                "gt_path": gt_path.as_posix() if (root / gt_path).is_file() else "",
            }


GPS_LATITUDE, GPS_LONGITUDE = 2, 4


def _image_metadata(path: Path) -> tuple[int, int, str, bool]:
    """Return EXIF-oriented size, sha256, and whether EXIF still holds GPS coordinates."""
    if path.suffix.lower() == ".heic":
        from pillow_heif import register_heif_opener

        register_heif_opener()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with Image.open(stream) as image:
            image.load()
            width, height = image.size
            exif = image.getexif()
            if exif.get(ExifTags.Base.Orientation) in (5, 6, 7, 8):
                width, height = height, width
            gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
            has_gps = GPS_LATITUDE in gps or GPS_LONGITUDE in gps
    return width, height, digest, has_gps


def build_manifest(root: Path, strict: bool = False) -> tuple[list[Row], list[Issue]]:
    """Return validated image rows and issues without writing any files."""
    root = Path(root).resolve()
    issues: list[Issue] = []
    templates = _template_types(root, issues)
    candidates = list(_supplementary_rows(root, issues))
    supplementary_paths = {Path(row["path"]) for row in candidates}
    candidates.extend(_template_rows(root, templates, supplementary_paths, issues))
    rows = []
    seen: dict[str, str] = {}
    for row in sorted(candidates, key=lambda candidate: candidate["path"]):
        relative = row["path"]
        try:
            width, height, digest, has_gps = _image_metadata(root / relative)
        except ImportError:
            issues.append(Issue(relative, "unsupported HEIC image (pillow-heif unavailable)", "warning"))
            continue
        except (OSError, ValueError, SyntaxError, RuntimeError, EOFError, Image.DecompressionBombError) as exc:
            issues.append(Issue(relative, f"unreadable image: {exc}"))
            continue
        if has_gps:
            issues.append(Issue(
                relative,
                "EXIF contains GPS location; remove it before sharing (turn off camera location)",
                "warning",
            ))
        if digest in seen:
            issues.append(Issue(relative, f"duplicate SHA256 (matches {seen[digest]})"))
        else:
            seen[digest] = relative
        row.update(
            image_id=f"{row['kind']}_{digest[:12]}",
            width=str(width), height=str(height), sha256=digest, split="",
        )
        rows.append(row)
    if strict:
        issues = [Issue(issue.path, issue.message) for issue in issues]
    return rows, issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="scan images and write the manifest")
    build.add_argument("--root", type=Path, default=Path("."))
    build.add_argument("--strict", action="store_true")
    build.add_argument("--out", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)

    try:
        rows, issues = build_manifest(args.root, args.strict)
        for issue in issues:
            print(f"{issue.severity}: {issue.path}: {issue.message}", file=sys.stderr)
        if any(issue.severity == "error" for issue in issues):
            return 1
        output = args.root / args.out
        write_manifest(output, rows)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    counts = Counter((row["member"], row["template_type"], row["kind"]) for row in rows)
    print("Member       Template type       Kind        Count")
    for (member, template_type, kind), count in sorted(counts.items()):
        print(f"{member:<13}{template_type:<20}{kind:<12}{count:>5}")
    screenshots = sum(row["kind"] == "screenshot" for row in rows)
    print(f"Wrote {len(rows)} rows ({screenshots} screenshots, {len(rows) - screenshots} photos) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
