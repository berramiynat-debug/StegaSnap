"""Build and verify synthetic RGB PNG fixtures for the E4 experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np
import PIL
from numpy.typing import NDArray
from PIL import Image, ImageOps

from blackglass.contracts import CONTRACT_VERSION
from blackglass.data.manifest import MANIFEST_PATH, Row, atomic_text_writer, read_csv, read_manifest

FIXTURE_MANIFEST = Path("manifests/e4_fixtures.csv")
FIXTURE_DIR = Path("data/fixtures/e4")
RECIPE_PATH = Path("configs/validation-selected/e4_fixture_recipe.json")
DEFAULT_MAX_SIDE = 2048
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_CHUNKS = {b"IHDR", b"IDAT", b"IEND"}
ENCODER = "Pillow PNG (compress_level=6)"
FIXTURE_COLUMNS = (
    "fixture_id", "image_id", "capture_group", "template_type", "split", "condition", "rate",
    "seed", "base_seed", "width", "height", "resized", "max_side", "n_values", "n_selected",
    "n_changed", "observed_change_fraction", "verified", "verify_error", "sha256", "path",
    "dry_run", "cover_id", "cover_sha256", "expected_rate", "selected_fraction",
    "changed_fraction", "encoder", "recipe_sha256",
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
    if path.suffix.lower().startswith((".heic", ".heif")):  # Drive can rename to ".HEIC_"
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


def _prepare_source(path: Path, max_side: int, expected_sha: str) -> tuple[Pixels, bool]:
    cover, resized = prepare_cover(path, max_side)
    if expected_sha:
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha256 != expected_sha:
            raise ValueError("cover SHA256 mismatch")
    return cover, resized


def fixture_seed(base_seed: int, image_id: str, condition: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{image_id}:{condition}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _selected_count(n_values: int, rate: float) -> int:
    if not 0 <= rate <= 1:
        raise ValueError("embedding rate must be between 0 and 1")
    return math.floor(Fraction(str(rate)) * n_values)


def _payload(n_values: int, rate: float, seed: int) -> tuple[Positions, Pixels]:
    k = _selected_count(n_values, rate)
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
    stats: Stats = {
        "n_values": cover.size, "n_selected": positions.size,
        "selected_fraction": positions.size / cover.size,
    }
    if decoded.shape != cover.shape or decoded.dtype != np.uint8:
        return False, "decoded shape or dtype differs from the RGB cover", stats

    flat = decoded.ravel(order="C")
    original = cover.ravel(order="C")
    n_changed = np.count_nonzero(flat != original)
    fraction = n_changed / cover.size
    stats.update(n_changed=n_changed, observed_change_fraction=fraction, changed_fraction=fraction)
    if np.any((flat ^ original) & 0xFE):
        return False, "higher bits differ from the cover", stats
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
        covers = {(root / row["relative_path"]).resolve() for row in dataset}
        if covers.intersection(existing):
            raise ValueError("a dataset cover overlaps a fixture PNG")
        for path in existing:
            path.unlink()


def _png_structure(raw: bytes) -> tuple[int, int, set[bytes]]:
    """Read stored bit depth, color type, and chunk types before Pillow decoding."""
    if not raw.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    if len(raw) < 33 or raw[8:16] != b"\x00\x00\x00\rIHDR":
        raise ValueError("missing or malformed PNG IHDR")
    chunks = {b"IHDR"}
    offset = 33
    while offset + 12 <= len(raw):
        length = int.from_bytes(raw[offset:offset + 4], "big")
        kind = raw[offset + 4:offset + 8]
        offset += length + 12
        if offset > len(raw) or kind == b"IHDR":
            raise ValueError("malformed PNG chunk")
        chunks.add(kind)
        if kind == b"IEND":
            if length or offset != len(raw) or b"IDAT" not in chunks:
                raise ValueError("invalid PNG end or missing IDAT")
            return raw[24], raw[25], chunks
    raise ValueError("missing or truncated PNG IEND")


def _inspect_png(
    path: Path, cover: Pixels, rate: float, seed: int, expected_sha: str,
) -> tuple[bool, str, Stats]:
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != expected_sha:
        return False, "PNG SHA256 mismatch", {}
    try:
        depth, color, chunks = _png_structure(raw)
        if (depth, color) != (8, 2):
            return False, "fixture must be an 8-bit RGB PNG", {}
        if chunks - PNG_CHUNKS:
            names = ", ".join(repr(kind) for kind in sorted(chunks - PNG_CHUNKS))
            return False, f"unexpected PNG chunks: {names}", {}
        with Image.open(io.BytesIO(raw)) as image:
            image.verify()
        with Image.open(io.BytesIO(raw)) as image:
            decoded = np.array(image)
        return verify_array(decoded, cover, rate, seed)
    except IMAGE_ERRORS as exc:
        return False, str(exc), {}


def _publish_new(path: Path, content: bytes) -> None:
    """Atomically publish a new file without replacing an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def _recipe_method() -> dict[str, object]:
    return {
        "recipe_version": 1, "contract_version": CONTRACT_VERSION, "rates": CONDITIONS,
        "rounding": "floor",
        "sampling": "C-order flatten of H*W*3 RGB values; rng.choice(N, size=k, replace=False)",
        "bit_source": "seeded pseudo-random bits (numpy PCG64 default_rng)",
        "bit_sampling": "rng.integers(0, 2, size=k, dtype=np.uint8) after sampling positions",
        "seed_derivation": 'int(sha256(f"{base_seed}:{image_id}:{condition}")[:16], 16)',
        "cover_preparation": ["EXIF transpose", "convert to RGB", "LANCZOS downscale to max_side if larger"],
        "encoder": {"library": "Pillow", "format": "PNG", "compress_level": 6,
                    "pnginfo": None, "exif": None, "icc_profile": None},
    }


def _freeze_recipe(root: Path, base_seed: int, max_side: int) -> int:
    if max_side < 1:
        raise ValueError("--max-side must be positive")
    path = _local_output(root, RECIPE_PATH)
    recipe = _recipe_method() | {
        "base_seed": base_seed, "max_side": max_side,
        "numpy_version": np.__version__, "pillow_version": PIL.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _publish_new(path, (json.dumps(recipe, indent=2) + "\n").encode("utf-8"))
    except FileExistsError as exc:
        raise ValueError(f"frozen recipe already exists: {path}") from exc
    print(f"Froze fixture recipe at {path}")
    return 0


def _build_settings(
    root: Path, splits: Sequence[str], base_seed: int | None, max_side: int | None,
) -> tuple[int, int, str]:
    path = _local_output(root, RECIPE_PATH)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if "test" in splits:
            raise ValueError("test fixtures need a frozen recipe") from None
        if base_seed is None:
            raise ValueError("--seed is required when building without a frozen recipe") from None
        return base_seed, DEFAULT_MAX_SIDE if max_side is None else max_side, ""

    recipe = json.loads(raw)
    if not isinstance(recipe, dict):
        raise ValueError(f"frozen recipe must contain a JSON object: {path}")
    seed, size = recipe.get("base_seed"), recipe.get("max_side")
    if type(seed) is not int or type(size) is not int or size < 1:
        raise ValueError(f"invalid base_seed or max_side in frozen recipe: {path}")
    if base_seed is not None and base_seed != seed:
        raise ValueError("--seed does not match the frozen recipe")
    if max_side is not None and max_side != size:
        raise ValueError("--max-side does not match the frozen recipe")
    return seed, size, hashlib.sha256(raw).hexdigest()


def _build_rows(
    root: Path, covers: Sequence[Row], base_seed: int, max_side: int, dry_run: bool, recipe_sha: str,
) -> list[FixtureRow]:
    rows: list[FixtureRow] = []
    for source in covers:
        cover = None
        cover_error = ""
        try:
            cover, resized = _prepare_source(root / source["relative_path"], max_side, source["sha256"])
        except IMAGE_ERRORS as exc:
            cover_error = f"{source['relative_path']}: {exc}"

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
                cover_id=source["image_id"], cover_sha256=source["sha256"], expected_rate=rate,
                encoder=ENCODER, recipe_sha256=recipe_sha,
            )
            rows.append(row)
            if cover is None:
                continue
            height, width, _ = cover.shape
            selected = _selected_count(cover.size, rate)
            row.update(
                width=width, height=height, resized=resized, n_values=cover.size,
                n_selected=selected, selected_fraction=selected / cover.size,
            )
            try:
                path = _local_output(root, relative)
                stream = io.BytesIO()
                Image.fromarray(embed(cover, rate, seed)[0]).save(stream, "PNG", compress_level=6)
                content = stream.getvalue()
                expected_sha = hashlib.sha256(content).hexdigest()
                _publish_new(path, content)
                row["sha256"] = expected_sha
                ok, error, stats = _inspect_png(path, cover, rate, seed, expected_sha)
                row.update(verified=ok, verify_error=error)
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
    max_side: int, limit: int | None, overwrite: bool, recipe_sha: str,
) -> int:
    dry_run = any(kind != "photo" for kind in kinds) or limit is not None
    if dry_run:
        print("DRY-RUN (not reportable)")
    dataset = read_manifest(root / MANIFEST_PATH)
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
    rows = _build_rows(root, covers, base_seed, max_side, dry_run, recipe_sha)
    _write_manifest(manifest, rows)

    _print_summary(rows, splits)
    return _report_failures([
        (str(row["fixture_id"]), str(row["verify_error"])) for row in rows if not row["verified"]
    ])


def _write_manifest(manifest: Path, rows: Sequence[Row | FixtureRow]) -> None:
    with atomic_text_writer(manifest) as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _verify(root: Path, *, write: bool = False) -> int:
    """Re-check every fixture; the (frozen) manifest is only rewritten when ``write`` is set."""
    manifest = _local_output(root, FIXTURE_MANIFEST)
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    covers = {row["image_id"]: row for row in read_manifest(root / MANIFEST_PATH)}
    prepare = lru_cache(maxsize=1)(_prepare_source)
    failures: list[Failure] = []
    if any(row["dry_run"] == "True" for row in rows):
        print("DRY-RUN (not reportable)")
    for row in rows:
        try:
            source = covers.get(row["image_id"])
            if source is None:
                raise ValueError(f"cover {row['image_id']!r} is missing from the dataset manifest")
            if row["cover_id"] != source["image_id"] or any(
                row[column] != source[column] for column in ("split", "capture_group")
            ) or row["cover_sha256"] != source["sha256"]:
                raise ValueError("fixture cover identity, SHA256, split or capture group differs from the manifest")
            cover, _ = prepare(root / source["relative_path"], int(row["max_side"]), source["sha256"])
            path = _local_output(root, _recorded_path(row))
            if row["condition"] not in CONDITIONS:
                raise ValueError(f"unknown fixture condition {row['condition']!r}")
            rate = float(row["rate"])
            if rate != CONDITIONS[row["condition"]] or rate != float(row["expected_rate"]):
                raise ValueError("fixture rate does not match its condition")
            seed = int(row["seed"])
            if seed != fixture_seed(int(row["base_seed"]), row["cover_id"], row["condition"]):
                raise ValueError("fixture seed does not match its cover and condition")
            ok, error, _ = _inspect_png(path, cover, rate, seed, row["sha256"])
        except (*IMAGE_ERRORS, KeyError, TypeError) as exc:
            ok, error = False, str(exc)
        row.update(verified=str(ok), verify_error=error)
        if not ok:
            failures.append((row["fixture_id"], error))
    if write:
        _write_manifest(manifest, rows)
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
    build.add_argument("--seed", type=int)
    build.add_argument("--max-side", type=int)
    build.add_argument("--kinds", default="photo", help="comma-separated photo and/or screenshot")
    build.add_argument("--limit", type=int, help="dry-run cover limit, ordered by image ID")
    build.add_argument("--overwrite", action="store_true")
    verify = commands.add_parser("verify", help="re-verify existing fixtures from disk (read-only)")
    verify.add_argument("--write", action="store_true",
                        help="also record the results in the fixture manifest (changes its hash)")
    freeze = commands.add_parser("freeze-recipe", help="freeze the fixture generation settings")
    freeze.add_argument("--seed", type=int, required=True)
    freeze.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    for command in (build, verify, freeze):
        command.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    try:
        root = args.root.resolve()
        if args.command == "verify":
            return _verify(root, write=args.write)
        if args.command == "freeze-recipe":
            return _freeze_recipe(root, args.seed, args.max_side)
        splits = _parse_choices(args.splits, SPLITS, "--splits")
        kinds = _parse_choices(args.kinds, KINDS, "--kinds")
        if args.max_side is not None and args.max_side < 1:
            raise ValueError("--max-side must be positive")
        if args.limit is not None and args.limit < 0:
            raise ValueError("--limit must be nonnegative")
        seed, max_side, recipe_sha = _build_settings(root, splits, args.seed, args.max_side)
        return _build(root, splits, kinds, seed, max_side, args.limit, args.overwrite, recipe_sha)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
