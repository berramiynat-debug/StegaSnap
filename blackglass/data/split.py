"""Freeze, apply, and check capture-group dataset splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from blackglass.data.manifest import (
    COLUMNS, MANIFEST_PATH, Row, atomic_text_writer, read_csv, read_manifest, write_manifest,
)

SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = (0.7, 0.15, 0.15)
Ratios = tuple[float, float, float]


@dataclass(frozen=True)
class FrozenSplit:
    version: str
    seed: int
    created_utc: str
    ratios: Ratios
    groups: dict[str, str]


def _validate_ratios(values: Sequence[float]) -> Ratios:
    if (
        len(values) != len(SPLITS)
        or not all(0 <= value <= 1 for value in values)
        or not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("ratios must be three nonnegative values (train,val,test) summing to 1")
    return values[0], values[1], values[2]


def _parse_ratios(raw: str) -> Ratios:
    try:
        return _validate_ratios([float(value) for value in raw.split(",")])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected three nonnegative numbers (train,val,test) summing to 1"
        ) from exc


def _split_sizes(total: int, ratios: Ratios) -> list[int]:
    targets = [total * ratio for ratio in ratios]
    sizes = [math.floor(target) for target in targets]
    remainders = sorted(range(len(SPLITS)), key=lambda i: targets[i] - sizes[i], reverse=True)
    for index in remainders[:total - sum(sizes)]:
        sizes[index] += 1

    if total >= 3:
        minimums = (0, 1, 1)
        for index, minimum in enumerate(minimums):
            if sizes[index] < minimum:
                donors = (i for i, size in enumerate(sizes) if size > minimums[i])
                donor = max(donors, key=lambda i: sizes[i] - targets[i])
                sizes[donor] -= 1
                sizes[index] += 1
    return sizes


def assign_groups(rows: Sequence[Row], seed: int, ratios: Ratios = DEFAULT_RATIOS) -> dict[str, str]:
    """Stratify unique capture groups independently of manifest row order."""
    ratios = _validate_ratios(ratios)
    group_types: dict[str, str] = {}
    for row in rows:
        group, template_type = row["capture_group"], row["template_type"]
        if not group.strip() or not template_type.strip():
            raise ValueError(f"{row['path']}: capture_group and template_type are required")
        if group_types.setdefault(group, template_type) != template_type:
            raise ValueError(f"capture group {group!r} has multiple template types")

    strata: dict[str, list[str]] = defaultdict(list)
    for group, template_type in sorted(group_types.items()):
        strata[template_type].append(group)

    rng = random.Random(seed)
    assignments: dict[str, str] = {}
    for template_type in sorted(strata):
        groups = strata[template_type]
        rng.shuffle(groups)
        start = 0
        for split, size in zip(SPLITS, _split_sizes(len(groups), ratios)):
            assignments.update((group, split) for group in groups[start:start + size])
            start += size
    return assignments


def _hash_split(group: str, seed: int, ratios: Ratios) -> str:
    digest = hashlib.sha256(f"{group}:{seed}".encode("utf-8")).digest()
    position = int.from_bytes(digest, "big") / (1 << 256)
    if position < ratios[0]:
        return "train"
    if position < ratios[0] + ratios[1]:
        return "val"
    return "test"


def check_leakage(rows: Sequence[Row]) -> list[str]:
    """List split, capture group, and exact duplicate problems."""
    problems = []
    group_splits: dict[str, set[str]] = defaultdict(set)
    hashes: dict[str, str] = {}
    for index, row in enumerate(rows, start=1):
        label = row.get("path") or row.get("image_id") or f"row {index}"
        group, split, digest = (row.get(column, "") for column in ("capture_group", "split", "sha256"))
        if not split.strip():
            problems.append(f"{label}: missing split")
        else:
            if split not in SPLITS:
                problems.append(f"{label}: invalid split {split!r}")
            group_splits[group].add(split)
        if not group.strip():
            problems.append(f"{label}: missing capture group")
        if not digest.strip():
            problems.append(f"{label}: missing SHA256")
        elif digest in hashes:
            problems.append(f"{label}: duplicate SHA256 (matches {hashes[digest]})")
        else:
            hashes[digest] = label
    for group, splits in sorted(group_splits.items()):
        if len(splits) > 1:
            problems.append(f"capture group {group!r} spans multiple splits: {', '.join(sorted(splits))}")
    return problems


def _apply_groups(rows: Sequence[Row], frozen: FrozenSplit, assign_new: bool) -> list[str]:
    if any(not row["capture_group"].strip() for row in rows):
        raise ValueError("manifest contains rows with a missing capture group")
    missing = sorted({row["capture_group"] for row in rows}.difference(frozen.groups))
    if missing and not assign_new:
        raise ValueError(
            f"groups missing from split {frozen.version!r}: {', '.join(missing)}. "
            "Use apply --assign-new to add them."
        )
    for group in missing:
        frozen.groups[group] = _hash_split(group, frozen.seed, frozen.ratios)
    for row in rows:
        row["split"] = frozen.groups[row["capture_group"]]
    return missing


def _read_frozen(path: Path, version: str) -> FrozenSplit:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != version:
            raise ValueError(f"expected split version {version!r}")
        seed, created, ratios, groups = (data[key] for key in ("seed", "created_utc", "ratios", "groups"))
        if type(seed) is not int or not isinstance(created, str) or not created.strip():
            raise ValueError("invalid seed or created_utc")
        if not isinstance(ratios, list) or not all(type(value) in (int, float) for value in ratios):
            raise ValueError("invalid ratios")
        if not isinstance(groups, dict) or any(
            not group.strip() or split not in SPLITS for group, split in groups.items()
        ):
            raise ValueError("invalid group assignments")
        return FrozenSplit(version, seed, created, _validate_ratios(ratios), groups)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid frozen split {path}: {exc}") from exc


def _write_frozen(path: Path, frozen: FrozenSplit, *, new: bool) -> None:
    content = json.dumps(asdict(frozen), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if new:
        try:
            stream = path.open("x", encoding="utf-8", newline="")
        except FileExistsError as exc:
            raise ValueError(f"frozen split already exists: {path}. Specify a new --version.") from exc
        try:
            with stream:
                stream.write(content)
        except OSError:
            path.unlink(missing_ok=True)
            raise
    else:
        with atomic_text_writer(path) as stream:
            stream.write(content)


def _print_summary(rows: Sequence[Row]) -> None:
    counts = Counter((row["split"], row["kind"], row["template_type"]) for row in rows)
    totals = Counter(row["split"] for row in rows)
    print("Split   Kind        Template type       Count")
    for (split, kind, template_type), count in sorted(counts.items()):
        print(f"{split:<8}{kind:<12}{template_type:<20}{count:>5}")
    total = len(rows)
    ratios = ", ".join(
        f"{split} {totals[split]}/{total} ({totals[split] / (total or 1):.1%})" for split in SPLITS
    )
    print(f"Image-level ratios: {ratios}")


SCREEN_TYPES = frozenset({"email_view", "hr_table", "profile_settings"})
PAPER_TYPES = frozenset({"student_form", "invoice", "employee_badge"})
SUMMARY_PATH = Path("manifests/split_summary.json")
ASSIGNMENTS_PATH = Path("manifests/transcription_assignments.csv")
ASSIGNMENT_COLUMNS = (
    "image_id", "relative_path", "owner", "template_id", "capture_group", "kind", "split", "gt_path",
)


def detection_class(template_type: str) -> str:
    """Class of the template's region (BG-C1 class map); 'unknown' for supplementary images."""
    if template_type in SCREEN_TYPES:
        return "screen"
    if template_type in PAPER_TYPES:
        return "paper_document"
    return "unknown"


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_summary(rows: Sequence[Row]) -> dict[str, object]:
    """Actual counts by split x kind x class / owner / template type, plus group counts."""
    def table(*keys: str) -> list[dict[str, object]]:
        counts = Counter(tuple(row[key] or "(none)" for key in keys) for row in rows)
        return [dict(zip(keys, key), count=count) for key, count in sorted(counts.items())]

    enriched = [dict(row, **{"class": detection_class(row["template_type"])}) for row in rows]
    groups: dict[str, set[str]] = {}
    for row in rows:
        groups.setdefault(row["split"] or "(none)", set()).add(row["capture_group"])
    total = len(rows)
    by_split = Counter(row["split"] or "(none)" for row in rows)
    return {
        "n_images": total,
        "n_groups": len({row["capture_group"] for row in rows}),
        "images_by_split": dict(sorted(by_split.items())),
        "image_ratio_by_split": {key: value / total for key, value in sorted(by_split.items())} if total else {},
        "groups_by_split": {key: len(value) for key, value in sorted(groups.items())},
        "by_split_kind_class": [
            dict(zip(("split", "kind", "class"), key), count=count)
            for key, count in sorted(Counter(
                (row["split"] or "(none)", row["kind"], row["class"]) for row in enriched
            ).items())
        ],
        "by_split_kind_template_type": table("split", "kind", "template_type"),
        "by_split_owner": table("split", "owner"),
        "by_split_capture_group": table("split", "capture_group"),
    }


def _write_summary(root: Path, rows: Sequence[Row], version: str | None) -> Path:
    manifest = root / MANIFEST_PATH
    split_file = manifest.with_name(f"split_{version}.json") if version else None
    summary = {
        "manifest_sha256": _sha256(manifest),
        "split_version": version,
        "split_file_sha256": _sha256(split_file) if split_file else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **split_summary(rows),
    }
    path = root / SUMMARY_PATH
    with atomic_text_writer(path) as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return path


def _export_assignments(root: Path, rows: Sequence[Row], splits: Sequence[str]) -> Path:
    if any(not row["split"] for row in rows):
        raise ValueError("manifest has rows without a split; apply the frozen split first")
    selected = sorted(
        (row for row in rows if row["split"] in splits),
        key=lambda row: (row["owner"], row["split"], row["relative_path"]),
    )
    path = root / ASSIGNMENTS_PATH
    with atomic_text_writer(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=ASSIGNMENT_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row[column] for column in ASSIGNMENT_COLUMNS} for row in selected)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary", help="write manifests/split_summary.json (actual counts)")
    summary.add_argument("--version", help="frozen split version whose file hash is recorded")
    summary.add_argument("--root", type=Path, default=Path("."))
    export = commands.add_parser(
        "export-assignments", help="list val/test images each member must transcribe",
    )
    export.add_argument("--splits", default="val,test")
    export.add_argument("--root", type=Path, default=Path("."))
    freeze = commands.add_parser("freeze", help="create a new version and apply it")
    freeze.add_argument("--seed", type=int, required=True)
    freeze.add_argument("--ratios", type=_parse_ratios, default=DEFAULT_RATIOS)
    apply = commands.add_parser("apply", help="apply an existing frozen version")
    apply.add_argument("--assign-new", action="store_true")
    check = commands.add_parser("check", help="check the manifest for split leakage")
    for command in (freeze, apply):
        command.add_argument("--version", required=True)
    for command in (freeze, apply, check):
        command.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    manifest_path = args.root / MANIFEST_PATH

    if args.command in ("summary", "export-assignments"):
        try:
            rows = read_manifest(manifest_path)
            if args.command == "summary":
                path = _write_summary(args.root, rows, args.version)
            else:
                splits = tuple(value.strip() for value in args.splits.split(","))
                if not splits or any(value not in SPLITS for value in splits):
                    raise ValueError("--splits expects a comma-separated list of train, val, test")
                path = _export_assignments(args.root, rows, splits)
        except (OSError, ValueError, csv.Error) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        _print_summary(rows)
        print(f"Wrote {path}")
        return 0

    try:
        if args.command != "check":
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.version):
                raise ValueError("invalid split version: use only letters, digits, dots, underscores or hyphens")
            split_path = manifest_path.with_name(f"split_{args.version}.json")
            if args.command == "freeze" and split_path.exists():
                raise ValueError(f"frozen split already exists: {split_path}. Specify a new --version.")
        rows = read_manifest(manifest_path)
        if args.command == "check":
            problems = check_leakage(rows)
        else:
            if args.command == "freeze":
                frozen = FrozenSplit(
                    args.version, args.seed, datetime.now(timezone.utc).isoformat(),
                    args.ratios, assign_groups(rows, args.seed, args.ratios),
                )
            else:
                frozen = _read_frozen(split_path, args.version)
            new_groups = _apply_groups(rows, frozen, getattr(args, "assign_new", False))
            problems = check_leakage(rows)
            if not problems:
                if args.command == "freeze" or new_groups:
                    _write_frozen(split_path, frozen, new=args.command == "freeze")
                write_manifest(manifest_path, rows)
                print(f"Wrote {_write_summary(args.root, rows, args.version)}")
    except (OSError, ValueError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    if args.command == "check":
        print(f"No split leakage found in {len(rows)} rows.")
    _print_summary(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
