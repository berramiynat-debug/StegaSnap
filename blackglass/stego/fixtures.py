"""Build and verify synthetic RGB PNG fixtures for the E4 experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, Row, atomic_text_writer, read_csv

FIXTURE_MANIFEST = Path("manifests/e4_fixtures.csv")
FIXTURE_DIR = Path("data/fixtures/e4")
FIXTURE_COLUMNS = (
    "fixture_id", "image_id", "capture_group", "template_type", "split", "condition", "rate",
    "seed", "base_seed", "width", "height", "resized", "max_side", "n_values", "n_selected",
    "n_changed", "observed_change_fraction", "verified", "verify_error", "sha256", "path",
    "dry_run",
)
CONDITIONS = {"clean": 0.0, "lsb010": 0.10, "lsb050": 0.50}
SPLITS = ("val", "test")
KINDS = ("photo", "screenshot")
IMAGE_ERRORS = (OSError, ValueError, SyntaxError, RuntimeError, EOFError, Image.DecompressionBombError)

Pixels = NDArray[np.uint8]
Positions = NDArray[np.intp]
Stats = dict[str, int | float]
FixtureRow = dict[str, str | int | float | bool]
Failure = tuple[str, str]


def prepare_cover(path: Path, max_side: int) -> tuple[Pixels, bool]:
    """Decode an EXIF-oriented, optionally resized 8-bit RGB cover."""
    if max_side < 1:
        raise ValueError("max-side must be positive")
    if path.suffix.lower() == ".heic":
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise ValueError("unsupported HEIC image (pillow-heif unavailable)") from exc
        register_heif_opener()

    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb.size
        longest = max(width, height)
        resized = longest > max_side
        if resized:
            size = (
                max(1, round(width * max_side / longest)),
                max(1, round(height * max_side / longest)),
            )
            rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        return np.array(rgb, dtype=np.uint8), resized


def fixture_seed(base_seed: int, image_id: str, condition: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{image_id}:{condition}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _payload(n_values: int, rate: float, seed: int) -> tuple[Positions, Pixels]:
    if not 0 <= rate <= 1:
        raise ValueError("embedding rate must be between 0 and 1")
    k = round(rate * n_values)
    rng = np.random.default_rng(seed)
    positions = rng.choice(n_values, size=k, replace=False)
    bits = rng.integers(0, 2, size=k, dtype=np.uint8)
    return positions, bits


def embed(cover: Pixels, rate: float, seed: int) -> tuple[Pixels, Positions, Pixels]:
    """Return a copy with the selected channel values' LSBs replaced."""
    stego = cover.copy(order="C")
    flat = stego.reshape(-1)
    positions, bits = _payload(flat.size, rate, seed)
    flat[positions] = (flat[positions] & 0xFE) | bits
    return stego, positions, bits


def verify_array(decoded: Pixels, cover: Pixels, rate: float, seed: int) -> tuple[bool, str, Stats]:
    """Verify the payload and untouched channel values against the prepared cover."""
    positions, bits = _payload(cover.size, rate, seed)
    stats: Stats = {"n_values": cover.size, "n_selected": positions.size}
    if decoded.shape != cover.shape or decoded.dtype != np.uint8:
        return False, "decoded shape or dtype differs from the RGB cover", stats

    flat = decoded.ravel(order="C")
    original = cover.ravel(order="C")
    n_changed = np.count_nonzero((flat ^ original) & 1)
    stats.update(n_changed=n_changed, observed_change_fraction=n_changed / cover.size)
    if not np.array_equal(flat[positions] & 1, bits):
        return False, "selected LSBs do not match the payload", stats
    outside = np.ones(cover.size, dtype=bool)
    outside[positions] = False
    if np.any((flat != original) & outside):
        return False, "non-selected values differ from the cover", stats
    return True, "", stats


def _fixture_path(split: str, image_id: str, condition: str) -> Path:
    if split not in SPLITS or condition not in CONDITIONS:
        raise ValueError(f"invalid fixture split or condition: {split!r}, {condition!r}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", image_id):
        raise ValueError(f"invalid image_id: {image_id!r}")
    return FIXTURE_DIR / split / f"{image_id}__{condition}.png"


def _local_output(root: Path, relative: Path) -> Path:
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"fixture output must not be redirected: {relative.as_posix()}")
    return path


def _recorded_path(row: Row) -> Path:
    relative = _fixture_path(row["split"], row["image_id"], row["condition"])
    if row["path"] != relative.as_posix():
        raise ValueError(f"invalid path for fixture {relative.stem}: {row['path']!r}")
    return relative


def _check_outputs(
    root: Path, dataset: Sequence[Row], manifest: Path, overwrite: bool,
) -> None:
    # Dataset-derived names also catch PNGs left by a build interrupted before publishing its CSV.
    paths = {
        _fixture_path(row["split"], row["image_id"], condition)
        for row in dataset if row["kind"] in KINDS and row["split"] in SPLITS
        for condition in CONDITIONS
    }
    if manifest.exists():
        if not overwrite:
            raise ValueError(f"{FIXTURE_MANIFEST.as_posix()} already exists. Use --overwrite to rebuild.")
        for row in read_csv(manifest, ("split", "image_id", "condition", "path")):
            paths.add(_recorded_path(row))

    existing = []
    for relative in sorted(paths):
        path = _local_output(root, relative)
        if path.is_file():
            existing.append(path)
    if existing:
        if not overwrite:
            raise ValueError(f"fixture PNG already exists: {existing[0]}. Use --overwrite to rebuild.")
        covers = {(root / row["path"]).resolve() for row in dataset}
        if covers.intersection(existing):
            raise ValueError("a dataset cover overlaps a fixture PNG")
        for path in existing:
            path.unlink()


def _inspect_png(
    path: Path, cover: Pixels, rate: float, seed: int, expected_sha: str | None = None,
) -> tuple[str, bool, str, Stats]:
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected_sha is not None and sha256 != expected_sha:
            return sha256, False, "PNG SHA256 mismatch", {}
        stream.seek(0)
        try:
            with Image.open(stream) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    return sha256, False, "fixture must be an 8-bit RGB PNG", {}
                decoded = np.array(image)
            ok, error, stats = verify_array(decoded, cover, rate, seed)
        except IMAGE_ERRORS as exc:
            return sha256, False, str(exc), {}
    return sha256, ok, error, stats


def _build_rows(
    root: Path, covers: Sequence[Row], base_seed: int, max_side: int, dry_run: bool,
) -> list[FixtureRow]:
    rows: list[FixtureRow] = []
    for source in covers:
        cover = None
        cover_error = ""
        try:
            cover, resized = prepare_cover(root / source["path"], max_side)
        except IMAGE_ERRORS as exc:
            cover_error = f"{source['path']}: {exc}"

        for condition, rate in CONDITIONS.items():
            relative = _fixture_path(source["split"], source["image_id"], condition)
            seed = fixture_seed(base_seed, source["image_id"], condition)
            row: FixtureRow = {
                key: source[key] for key in ("image_id", "capture_group", "template_type", "split")
            }
            row.update(
                fixture_id=relative.stem, condition=condition, rate=rate, seed=seed,
                base_seed=base_seed, max_side=max_side, path=relative.as_posix(), dry_run=dry_run,
                verified=False, verify_error=cover_error,
            )
            rows.append(row)
            if cover is None:
                continue
            height, width, _ = cover.shape
            row.update(
                width=width, height=height, resized=resized, n_values=cover.size,
                n_selected=round(rate * cover.size),
            )
            try:
                path = _local_output(root, relative)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    Image.fromarray(embed(cover, rate, seed)[0], "RGB").save(
                        stream, "PNG", compress_level=6,
                    )
                sha256, ok, error, stats = _inspect_png(path, cover, rate, seed)
                row.update(sha256=sha256, verified=ok, verify_error=error)
                row.update(stats)
            except IMAGE_ERRORS as exc:
                row["verify_error"] = str(exc)
    return rows


def _report_failures(failures: Sequence[Failure]) -> int:
    if failures:
        width = max(len("Fixture ID"), max(len(fixture_id) for fixture_id, _ in failures))
        print(f"{'Fixture ID':<{width}}  Error", file=sys.stderr)
        for fixture_id, error in failures:
            print(f"{fixture_id:<{width}}  {error}", file=sys.stderr)
    return int(bool(failures))


def _print_summary(rows: Sequence[FixtureRow], splits: Sequence[str]) -> None:
    counts = Counter((row["split"], row["condition"]) for row in rows)
    print(f"{'Split':<8}{'Condition':<12}{'Count':>5}")
    for split in splits:
        for condition in CONDITIONS:
            print(f"{split:<8}{condition:<12}{counts[split, condition]:>5}")
    print(f"Verified {sum(row['verified'] is True for row in rows)}/{len(rows)} fixtures")
    print("Mean observed change fraction (verified fixtures):")
    for condition, rate in CONDITIONS.items():
        fractions = [
            float(row["observed_change_fraction"])
            for row in rows if row["condition"] == condition and row["verified"]
        ]
        observed = f"{mean(fractions):.6f}" if fractions else "n/a"
        print(f"  {condition:<8} {observed} (expected {rate / 2:.6f})")


def _build(
    root: Path, splits: Sequence[str], kinds: Sequence[str], base_seed: int,
    max_side: int, limit: int | None, overwrite: bool,
) -> int:
    dry_run = any(kind != "photo" for kind in kinds) or limit is not None
    if dry_run:
        print("DRY-RUN (not reportable)")
    dataset = read_csv(root / MANIFEST_PATH, COLUMNS)
    candidates = [row for row in dataset if row["kind"] in kinds]
    if any(not row["split"].strip() for row in candidates):
        raise ValueError("dataset manifest has a missing split; freeze or apply the split first")
    covers = sorted(
        (row for row in candidates if row["split"] in splits), key=lambda row: row["image_id"],
    )[:limit]
    if len({row["image_id"].casefold() for row in covers}) != len(covers):
        raise ValueError("selected covers contain duplicate image IDs")

    manifest = _local_output(root, FIXTURE_MANIFEST)
    _check_outputs(root, dataset, manifest, overwrite)
    rows = _build_rows(root, covers, base_seed, max_side, dry_run)
    with atomic_text_writer(manifest) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    _print_summary(rows, splits)
    return _report_failures([
        (str(row["fixture_id"]), str(row["verify_error"])) for row in rows if not row["verified"]
    ])


def _verify(root: Path) -> int:
    rows = read_csv(root / FIXTURE_MANIFEST, FIXTURE_COLUMNS)
    covers = {row["image_id"]: row["path"] for row in read_csv(root / MANIFEST_PATH, COLUMNS)}
    prepare = lru_cache(maxsize=1)(prepare_cover)
    failures: list[Failure] = []
    if any(row["dry_run"] == "True" for row in rows):
        print("DRY-RUN (not reportable)")
    for row in rows:
        try:
            source = covers.get(row["image_id"])
            if source is None:
                raise ValueError(f"cover {row['image_id']!r} is missing from the dataset manifest")
            cover, _ = prepare(root / source, int(row["max_side"]))
            path = _local_output(root, _recorded_path(row))
            rate = float(row["rate"])
            if rate != CONDITIONS[row["condition"]]:
                raise ValueError("fixture rate does not match its condition")
            _, ok, error, _ = _inspect_png(
                path, cover, rate, int(row["seed"]), row["sha256"],
            )
        except IMAGE_ERRORS as exc:
            ok, error = False, str(exc)
        if not ok:
            failures.append((row["fixture_id"], error))
    print(f"Verified {len(rows) - len(failures)}/{len(rows)} fixtures")
    return _report_failures(failures)


def _parse_choices(raw: str, allowed: Sequence[str], name: str) -> tuple[str, ...]:
    choices = tuple(dict.fromkeys(value.strip() for value in raw.split(",")))
    if any(value not in allowed for value in choices):
        raise ValueError(f"{name} expects a comma-separated list from {', '.join(allowed)}")
    return choices


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write and verify new fixtures")
    build.add_argument("--splits", required=True, help="comma-separated val and/or test")
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--max-side", type=int, default=2048)
    build.add_argument("--kinds", default="photo", help="comma-separated photo and/or screenshot")
    build.add_argument("--limit", type=int, help="dry-run cover limit, ordered by image ID")
    build.add_argument("--overwrite", action="store_true")
    verify = commands.add_parser("verify", help="re-verify existing fixtures from disk")
    for command in (build, verify):
        command.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    try:
        root = args.root.resolve()
        if args.command == "verify":
            return _verify(root)
        splits = _parse_choices(args.splits, SPLITS, "--splits")
        kinds = _parse_choices(args.kinds, KINDS, "--kinds")
        if args.max_side < 1:
            raise ValueError("--max-side must be positive")
        if args.limit is not None and args.limit < 0:
            raise ValueError("--limit must be nonnegative")
        return _build(root, splits, kinds, args.seed, args.max_side, args.limit, args.overwrite)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
