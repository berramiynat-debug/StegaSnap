"""Canonical target-line identities for E2/E3 ground truth, and explicit conversion of legacy files (owner: Çağlar).

Canonical form (D-G2-2, proposed): ``<template_id>/L<line_id:02d>``, where ``line_id`` is the original
``line_id`` of a template line that has at least one target (``data/templates/ground_truth/<id>.json``).
E2 accepts nothing else, so a file written with another convention fails loudly instead of being bound
to the wrong line.

Two legacy conventions use the same ``<template_id>/tNN`` spelling with different meanings:

* ``ordinal``: NN is the 1-based position among the template's target lines in ascending ``line_id``
  order (Cemre's 16 Dec files, e.g. ``employee_badge_008/t02`` means line 4).
* ``line_id``: NN is the original ``line_id`` (Codex drafts of 18 Dec, e.g. ``invoice_002/t08``).

The string alone cannot tell them apart (``hr_table_001/t08`` is line 8 or line 14), so conversion
never guesses: the caller names the scheme, every image in the file must list each of its target lines
exactly once, and the source file is never modified. A mapping CSV records every conversion.

The consistency report lists verified lines whose reference text differs from the template line.
It is a review aid only: template text is never written into ``reference_text``.

    python -m blackglass.eval.target_ids convert --scheme ordinal \\
        --input data/annotations/cemre/targets_val.jsonl --output <new file> [--mapping <csv>]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from blackglass.data.manifest import atomic_text_writer, read_csv
from blackglass.text_metrics import normalize_text

SCHEMES = ("ordinal", "line_id")
DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
_LEGACY_HINT = ("legacy 'tNN' ids are ambiguous; convert them with "
                "`python -m blackglass.eval.target_ids convert --scheme {ordinal,line_id}`")


def canonical_id(template_id: str, line_id: int) -> str:
    if not template_id or type(line_id) is not int or line_id < 0:
        raise ValueError(f"invalid template/line identity {template_id!r}/{line_id!r}")
    return f"{template_id}/L{line_id:02d}"


def parse_canonical(target_id: str, template_id: str) -> int:
    """Return the line_id of a canonical target_id for ``template_id``; raise on any other spelling."""
    match = re.fullmatch(r"(.+)/L([0-9]+)", target_id)
    if match is None or match[1] != template_id or canonical_id(template_id, int(match[2])) != target_id:
        hint = f"; {_LEGACY_HINT}" if re.search(r"(^|/)t[0-9]+$", target_id) else ""
        raise ValueError(f"target_id {target_id!r} is not canonical {template_id}/L<line_id:02d>{hint}")
    return int(match[2])


def target_lines(template: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Template lines that carry at least one target, in ascending line_id order."""
    lines = template.get("lines")
    if not isinstance(lines, list):
        raise ValueError(f"template {template.get('template_id')!r} has no line list")
    ids = [line.get("line_id") for line in lines if isinstance(line, dict)]
    if len(ids) != len(lines) or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"template {template.get('template_id')!r} has invalid or duplicate line_id values")
    return sorted((line for line in lines if line.get("targets")), key=lambda line: line["line_id"])


def _load_template(root: Path, row: Mapping[str, str]) -> dict[str, Any]:
    path = (root / row["gt_path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{path}: template path leaves the dataset root")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("template_id") != row["template_id"]:
        raise ValueError(f"{path}: template_id mismatch for {row['template_id']!r}")
    return data


def _matches_template(reference: str, line: Mapping[str, Any]) -> bool:
    texts = [line.get("text", "")] + [t.get("text", "") for t in line.get("targets", []) if isinstance(t, dict)]
    ref = normalize_text(reference)
    return any(isinstance(text, str) and ref == normalize_text(text) for text in texts)


def convert(records: Sequence[Mapping[str, Any]], images: Mapping[str, Mapping[str, str]], root: Path,
            scheme: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Convert legacy ``<template>/tNN`` records to canonical ids.

    Returns (converted records in input order, mapping rows, consistency findings). Raises
    ``ValueError`` before anything is returned if any record is ambiguous, duplicated, out of range,
    already canonical, or if an image in the file does not list every one of its target lines.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose one of {', '.join(SCHEMES)}")
    templates: dict[str, list[dict[str, Any]]] = {}
    converted: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    findings: list[dict[str, str]] = []
    seen: dict[str, set[int]] = {}
    for number, record in enumerate(records, 1):
        image_id, source = record.get("image_id"), record.get("target_id")
        row = images.get(image_id) if isinstance(image_id, str) else None
        if row is None:
            raise ValueError(f"record {number}: image {image_id!r} is not in the dataset manifest")
        template_id = row["template_id"]
        if template_id not in templates:
            templates[template_id] = target_lines(_load_template(root, row))
        lines = templates[template_id]
        if not isinstance(source, str):
            raise ValueError(f"record {number}: target_id must be a string")
        match = re.fullmatch(rf"{re.escape(template_id)}/t([0-9]{{2}})", source)
        if match is None:
            raise ValueError(f"record {number} ({image_id}): {source!r} is not "
                             f"'{template_id}/tNN' with a two-digit NN; refusing to guess")
        value = int(match[1])
        if scheme == "ordinal":
            if not 1 <= value <= len(lines):
                raise ValueError(f"record {number} ({image_id}): ordinal {value} outside 1..{len(lines)}")
            line = lines[value - 1]
        else:
            line = next((item for item in lines if item["line_id"] == value), None)
            if line is None:
                raise ValueError(f"record {number} ({image_id}): line_id {value} is not a target line "
                                 f"of {template_id}")
        line_id = line["line_id"]
        if line_id in seen.setdefault(image_id, set()):
            raise ValueError(f"record {number} ({image_id}): duplicate target for line {line_id}")
        seen[image_id].add(line_id)
        target_id = canonical_id(template_id, line_id)
        converted.append({**record, "target_id": target_id})
        mapping.append({"image_id": image_id, "source_target_id": source, "scheme": scheme,
                        "target_id": target_id, "line_id": line_id})
        reference = record.get("reference_text")
        if record.get("status") == "verified" and isinstance(reference, str) and not _matches_template(reference, line):
            findings.append({"image_id": image_id, "target_id": target_id,
                             "issue": "verified reference_text differs from the template line; review the photo"})
    for image_id, done in seen.items():
        expected = {line["line_id"] for line in templates[images[image_id]["template_id"]]}
        if done != expected:
            missing = ", ".join(canonical_id(images[image_id]["template_id"], i) for i in sorted(expected - done))
            raise ValueError(f"{image_id}: incomplete image in the source file, missing {missing}")
    return converted, mapping, findings


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                records.append(obj)
    return records


def _images(path: Path) -> dict[str, dict[str, str]]:
    images: dict[str, dict[str, str]] = {}
    for row in read_csv(path, ("image_id", "template_id", "gt_path")):
        if row["image_id"] in images:
            raise ValueError(f"duplicate image_id {row['image_id']!r} in {path}")
        images[row["image_id"]] = row
    return images


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.eval.target_ids", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    conv = sub.add_parser("convert", help="write a canonical copy of a legacy target-line file")
    conv.add_argument("--scheme", required=True, choices=SCHEMES)
    conv.add_argument("--input", required=True, type=Path)
    conv.add_argument("--output", required=True, type=Path)
    conv.add_argument("--mapping", type=Path, help="mapping CSV (default: <output>.mapping.csv)")
    conv.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    conv.add_argument("--root", type=Path, default=Path("."))
    conv.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        source = args.input.resolve()
        output = args.output.resolve()
        mapping_path = (args.mapping or args.output.with_name(args.output.name + ".mapping.csv")).resolve()
        if output in (source, mapping_path) or mapping_path == source:
            raise ValueError("input, output and mapping must be three different files")
        for path in (output, mapping_path):
            if path.exists() and not args.force:
                raise ValueError(f"{path} exists; pass --force to replace it")
        manifest = args.manifest if args.manifest.is_absolute() else root / args.manifest
        converted, mapping, findings = convert(_read_jsonl(source), _images(manifest), root, args.scheme)
        source_sha = _sha256(source)
        with atomic_text_writer(output) as stream:
            for record in converted:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        with atomic_text_writer(mapping_path) as stream:
            writer = csv.DictWriter(stream, fieldnames=("source_file", "source_sha256", "image_id",
                                                        "source_target_id", "scheme", "target_id", "line_id"))
            writer.writeheader()
            for row in mapping:
                writer.writerow({"source_file": args.input.as_posix(), "source_sha256": source_sha, **row})
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    print(f"converted {len(converted)} records ({args.scheme}) -> {output}")
    print(f"mapping -> {mapping_path}")
    for finding in findings:
        print(f"review: {finding['image_id']} {finding['target_id']}: {finding['issue']}", file=sys.stderr)
    print(f"{len(findings)} verified line(s) differ from the template text (review aid, nothing changed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
