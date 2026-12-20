"""Even/odd histogram-pair LSB screening score and validation threshold selection (owner: Çağlar).

Proposal V6 §3.6, BG-C1 §3, decisions D-G0-10:

* For each RGB channel build a 256-bin histogram, pair neighbouring even/odd values
  (0/1, 2/3, ..., 254/255), sum ``|h[2k] - h[2k+1]|`` over the 128 pairs and divide by the number
  of values in the channel; the score is the mean over R, G, B. LSB replacement tends to equalise
  each pair, so a **lower** score is the tested signal.
* ``score_png`` reads only decoded pixels of the original stored PNG: 8-bit truecolor RGB
  (IHDR colour type 2), no ``tRNS``, no animation (``acTL``). No EXIF transpose, compositing,
  resizing or colour conversion. Anything else is ``unsupported`` (never "clean").
* Decision: flagged when ``score <= threshold`` (``blackglass.contracts.is_flagged``).
* Threshold: chosen on validation fixtures by maximum balanced accuracy over every unique
  validation score plus one below-minimum endpoint; ties go to the lowest threshold.
* Fixture checks before selection use Oğuz's rules (``blackglass.stego.fixtures``): each val
  cover has exactly one ``clean``, ``lsb010`` and ``lsb050`` row; rate, seed and path follow the
  recipe; file and cover SHA-256, split and capture group match the dataset manifest. Rows of
  other splits are never opened.
* ``load_threshold`` uses the same reader as E4 (``blackglass.eval.e4.ThresholdConfig``), so the
  UI and E4 accept and refuse exactly the same files.

CLI::

    python -m blackglass.steganalysis score FILE.png [--threshold-file PATH]
    python -m blackglass.steganalysis select [--fixtures manifests/e4_fixtures.csv] [--root .]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import zlib
from collections.abc import Sequence
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.contracts import ScoreResult, ScoreStatus, is_flagged

SCORER = "blackglass.steganalysis:score_png"
SCORER_VERSION = "1.1.0"
SCORE_DEFINITION = (
    "mean over R,G,B of sum_{k=0..127} |h[2k] - h[2k+1]| / (H*W), h = 256-bin int64 histogram of the "
    "decoded original 8-bit RGB PNG samples; range [0, 1]; lower = LSB-replacement signal"
)
LABEL_FLAGGED = "LSB signal flagged"
LABEL_NOT_FLAGGED = "No LSB signal flagged"
DECISION_RULE = "score <= threshold"
TIE_RULE = "lowest threshold among tied balanced accuracy"
THRESHOLD_PATH = Path("configs/validation-selected/e4_threshold.json")
FIXTURE_MANIFEST = Path("manifests/e4_fixtures.csv")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EMBEDDED_CONDITIONS = ("lsb010", "lsb050")
DATASET_MANIFEST = Path("manifests/dataset_manifest.csv")
FIXTURE_FIELDS = (
    "fixture_id", "image_id", "cover_id", "cover_sha256", "capture_group", "split", "condition", "rate",
    "expected_rate", "seed", "base_seed", "verified", "dry_run", "path", "sha256",
)


class UnsupportedPng(ValueError):
    """The input is not a PNG this protocol scores (reported as status ``unsupported``)."""


def score_array(rgb: NDArray[np.uint8]) -> float:
    """Mean normalised even/odd histogram-pair imbalance over the R, G, B channels."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("expected a non-empty H x W x 3 uint8 RGB array")
    per_channel = []
    for channel in range(3):
        values = rgb[:, :, channel].ravel()
        histogram = np.bincount(values, minlength=256).astype(np.int64)  # signed, wide: no uint wrap
        if histogram.shape != (256,) or int(histogram.sum()) != values.size:
            raise ValueError("histogram count does not match the number of channel values")
        per_channel.append(int(np.abs(histogram[0::2] - histogram[1::2]).sum()) / values.size)
    return float(sum(per_channel) / 3.0)


def ui_label(result: ScoreResult) -> str:
    """Exact UI wording (Proposal §3.6). Only a calibrated ``ok`` result gets a flag label."""
    if result.status is ScoreStatus.OK:
        return LABEL_FLAGGED if result.flagged else LABEL_NOT_FLAGGED
    if result.status is ScoreStatus.NOT_CALIBRATED:
        return "LSB check not calibrated (no validation threshold)"
    if result.status is ScoreStatus.UNSUPPORTED:
        return f"LSB check unavailable: {result.reason}"
    return f"LSB check error: {result.reason}"


def check_png_header(raw: bytes) -> None:
    """Walk the PNG chunks; raise ``UnsupportedPng`` unless 8-bit RGB without tRNS/acTL."""
    if not raw.startswith(PNG_SIGNATURE):
        raise UnsupportedPng("not a PNG file")
    offset, chunks, ihdr = len(PNG_SIGNATURE), set(), None
    while offset + 12 <= len(raw):
        length, kind = struct.unpack(">I4s", raw[offset:offset + 8])
        data_end = offset + 8 + length
        if data_end + 4 > len(raw):
            raise UnsupportedPng("truncated PNG chunk")
        (crc,) = struct.unpack(">I", raw[data_end:data_end + 4])
        if zlib.crc32(raw[offset + 4:data_end]) & 0xFFFFFFFF != crc:
            raise UnsupportedPng(f"CRC mismatch in {kind.decode('latin-1')} chunk")
        if ihdr is None:
            if kind != b"IHDR" or length != 13:
                raise UnsupportedPng("first chunk is not a valid IHDR")
            ihdr = raw[offset + 8:data_end]
        chunks.add(kind)
        offset = data_end + 4
        if kind == b"IEND":
            break
    if ihdr is None or b"IEND" not in chunks:
        raise UnsupportedPng("PNG has no IHDR/IEND")
    bit_depth, color_type = ihdr[8], ihdr[9]
    if (bit_depth, color_type) != (8, 2):
        raise UnsupportedPng(f"expected 8-bit truecolor RGB (depth 8, colour type 2), got depth {bit_depth}, colour type {color_type}")
    if b"tRNS" in chunks:
        raise UnsupportedPng("PNG has a tRNS transparency chunk")
    if b"acTL" in chunks:
        raise UnsupportedPng("animated PNG (acTL) is not supported")


def decode_png_rgb(raw: bytes) -> NDArray[np.uint8]:
    """Decode the stored RGB samples of a supported PNG, untransformed."""
    check_png_header(raw)
    with Image.open(BytesIO(raw)) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise UnsupportedPng(f"decoded image is {image.format}/{image.mode}, expected PNG/RGB")
        image.load()
        return np.asarray(image, dtype=np.uint8).copy()


def score_png(raw_bytes: bytes, *, threshold: float | None = None) -> ScoreResult:
    """BG-C1 ``score_png``: score the original PNG bytes; never a false negative on error."""
    if threshold is not None and not (isinstance(threshold, (int, float)) and math.isfinite(threshold)):
        return ScoreResult(ScoreStatus.ERROR, reason=f"invalid threshold {threshold!r}")
    try:
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            raise UnsupportedPng("expected raw file bytes")
        score = score_array(decode_png_rgb(bytes(raw_bytes)))
    except UnsupportedPng as exc:
        return ScoreResult(ScoreStatus.UNSUPPORTED, threshold=threshold, reason=str(exc))
    except Exception as exc:  # corrupt data, decoder failure
        return ScoreResult(ScoreStatus.ERROR, threshold=threshold, reason=f"{type(exc).__name__}: {exc}")
    if threshold is None:
        return ScoreResult(ScoreStatus.NOT_CALIBRATED, score=score, reason="no validation threshold loaded")
    return ScoreResult(ScoreStatus.OK, score=score, threshold=float(threshold), flagged=is_flagged(score, threshold))


# --- threshold ----------------------------------------------------------------------------------

def _ba_numerator(clean: Sequence[float], embedded: Sequence[float], threshold: float) -> int:
    """Common denominator is 2 * n_clean * n_embedded for every candidate."""
    tn = sum(1 for s in clean if not is_flagged(s, threshold))
    tp = sum(1 for s in embedded if is_flagged(s, threshold))
    return tn * len(embedded) + tp * len(clean)


def balanced_accuracy(clean: Sequence[float], embedded: Sequence[float], threshold: float) -> float:
    return _ba_numerator(clean, embedded, threshold) / (2 * len(clean) * len(embedded))


def select_threshold(clean: Sequence[float], embedded: Sequence[float]) -> tuple[float, float]:
    """Return ``(threshold, balanced_accuracy)`` per D-G0-10 (ties -> lowest threshold)."""
    if not clean or not embedded:
        raise ValueError("threshold selection needs at least one clean and one embedded score")
    values = [*clean, *embedded]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("scores must be finite")
    candidates = sorted({*values, math.nextafter(min(values), -math.inf)})
    # Compare integer numerators. max keeps the first (lowest) threshold on an exact tie.
    best_t = max(candidates, key=lambda t: _ba_numerator(clean, embedded, t))
    return best_t, balanced_accuracy(clean, embedded, best_t)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git_revision() -> str | None:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"true", "1"}


def _val_fixture_rows(manifest: Path, dataset: Path) -> list[dict[str, str]]:
    """Validated val fixture rows, one clean/lsb010/lsb050 triple per cover (Oğuz's fixture rules)."""
    import csv

    from blackglass.data.manifest import read_manifest
    from blackglass.stego.fixtures import CONDITIONS, _recorded_path, fixture_seed

    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        absent = [c for c in FIXTURE_FIELDS if c not in (reader.fieldnames or ())]
        if absent:
            raise ValueError(f"{manifest} is missing columns: {', '.join(absent)}")
        all_rows = list(reader)
    ids = [r["fixture_id"] for r in all_rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{manifest} has duplicate fixture_id values")
    rows = [row for row in all_rows if row["split"] == "val"]  # other splits: never opened
    if not rows:
        raise ValueError(f"{manifest} has no val fixtures")
    dry = [r["fixture_id"] for r in rows if (r["dry_run"] or "").strip().lower() not in {"false", "0"}]
    if dry:
        raise ValueError(f"{len(dry)} val fixtures have dry_run other than false; refusing to freeze a threshold")
    unverified = [r["fixture_id"] for r in rows if not _truthy(r["verified"])]
    if unverified:
        raise ValueError(f"unverified val fixtures: {', '.join(unverified[:5])}")
    if not dataset.is_file():
        raise ValueError(f"dataset manifest {dataset} is required to check fixture covers")
    sources = read_manifest(dataset)
    image_ids = [row["image_id"] for row in sources]
    if len(image_ids) != len(set(image_ids)) or any(not key.strip() for key in image_ids):
        raise ValueError(f"{dataset} has empty or duplicate image_id values")
    covers = {row["image_id"]: row for row in sources if row["split"] == "val" and row["kind"] == "photo"}

    by_cover: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        fid, condition = row["fixture_id"], row["condition"]
        if condition not in CONDITIONS:
            raise ValueError(f"{fid}: unknown condition {condition!r}")
        rate = float(row["rate"])
        if rate != CONDITIONS[condition] or rate != float(row["expected_rate"]):
            raise ValueError(f"{fid}: rate does not match condition {condition!r}")
        if row["image_id"] != row["cover_id"]:
            raise ValueError(f"{fid}: image_id and cover_id differ")
        source = covers.get(row["cover_id"])
        if source is None:
            raise ValueError(f"{fid}: cover {row['cover_id']!r} is not a validation photo in the dataset manifest")
        if (row["cover_sha256"] != source["sha256"] or row["split"] != source["split"]
                or row["capture_group"] != source["capture_group"]):
            raise ValueError(f"{fid}: cover SHA-256, split or capture group differs from the dataset manifest")
        if int(row["seed"]) != fixture_seed(int(row["base_seed"]), row["cover_id"], condition):
            raise ValueError(f"{fid}: seed does not match its cover and condition")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"{fid}: sha256 must be 64 lowercase hex digits")
        _recorded_path(row)  # path must be data/fixtures/e4/val/<cover>__<condition>.png
        conditions = by_cover.setdefault(row["cover_id"], {})
        if condition in conditions:
            raise ValueError(f"cover {row['cover_id']}: duplicate {condition!r} fixture")
        conditions[condition] = row
    # Start from the independent dataset so an absent triple cannot disappear from the denominator.
    incomplete = {cover: sorted(missing) for cover in covers
                  if (missing := set(CONDITIONS).difference(by_cover.get(cover, {})))}
    if incomplete:
        cover, absent_conditions = next(iter(sorted(incomplete.items())))
        raise ValueError(f"{len(incomplete)} val covers lack a condition (e.g. {cover}: {', '.join(absent_conditions)})")
    return rows


def select_from_manifest(manifest: Path, root: Path, dataset: Path | None = None) -> dict[str, Any]:
    """Score every validated ``val`` fixture and build the frozen threshold record."""
    dataset = root / DATASET_MANIFEST if dataset is None else dataset
    rows = _val_fixture_rows(manifest, dataset)
    scores: dict[str, list[float]] = {"clean": [], **{c: [] for c in EMBEDDED_CONDITIONS}}
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"{row['fixture_id']}: fixture path leaves the root")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"sha256 mismatch for {row['fixture_id']}")
        result = score_png(raw)
        if result.status is not ScoreStatus.NOT_CALIBRATED or result.score is None:
            raise ValueError(f"{row['fixture_id']} could not be scored: {result.status.value} {result.reason}")
        scores[row["condition"]].append(result.score)

    missing = [c for c, v in scores.items() if not v]
    if missing:
        raise ValueError(f"no valid val samples for condition(s): {', '.join(missing)}")
    embedded = [s for c in EMBEDDED_CONDITIONS for s in scores[c]]
    threshold, ba = select_threshold(scores["clean"], embedded)
    return {
        "threshold": threshold,
        "selected_on": "val",
        "decision_rule": DECISION_RULE,
        "criterion": "balanced_accuracy",
        "tie_rule": TIE_RULE,
        "scorer": SCORER,
        "scorer_version": SCORER_VERSION,
        "score_definition": SCORE_DEFINITION,
        "candidate_method": "unique validation scores plus nextafter(min, -inf) (no-flag endpoint)",
        "pooling": "clean once vs lsb010 + lsb050",
        "validation_fixture_manifest_sha256": _sha256(manifest),
        "dataset_manifest_sha256": _sha256(dataset),
        "validation_counts": {k: len(v) for k, v in scores.items()},
        "validation_covers": len({row["cover_id"] for row in rows}),
        "validation_balanced_accuracy": ba,
        "validation_per_rate_balanced_accuracy": {
            c: balanced_accuracy(scores["clean"], scores[c], threshold) for c in EMBEDDED_CONDITIONS if scores[c]
        },
        "code_revision": _git_revision() or "unknown",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def load_threshold(path: Path = THRESHOLD_PATH) -> float:
    """Frozen threshold, validated by E4's own reader so UI and E4 never disagree.

    Rejects booleans and non-finite numbers, and requires ``selected_on == "val"``, the decision
    rule, ``criterion == "balanced_accuracy"`` and a non-empty ``scorer``.
    """
    from blackglass.eval.e4 import ThresholdConfig  # lazy: e4 imports this module's scorer by name

    return ThresholdConfig.read(Path(path)).value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.steganalysis")
    sub = parser.add_subparsers(dest="command", required=True)
    p_score = sub.add_parser("score", help="score one PNG file")
    p_score.add_argument("png", type=Path)
    p_score.add_argument("--threshold-file", type=Path)
    p_select = sub.add_parser("select", help="select and freeze the threshold on val fixtures")
    p_select.add_argument("--fixtures", type=Path, default=FIXTURE_MANIFEST)
    p_select.add_argument("--root", type=Path, default=Path("."))
    p_select.add_argument("--out", type=Path, default=THRESHOLD_PATH)
    p_select.add_argument("--force", action="store_true", help="overwrite an existing threshold file")
    args = parser.parse_args(argv)

    if args.command == "score":
        threshold = load_threshold(args.threshold_file) if args.threshold_file else None
        result = score_png(args.png.read_bytes(), threshold=threshold)
        print(json.dumps({"status": result.status.value, "score": result.score, "threshold": result.threshold,
                          "flagged": result.flagged, "reason": result.reason}, indent=2))
        return 0 if result.status in (ScoreStatus.OK, ScoreStatus.NOT_CALIBRATED) else 1

    root = args.root
    out = root / args.out
    try:
        record = select_from_manifest(root / args.fixtures, root)
    except (OSError, ValueError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1
    if out.exists() and not args.force:
        print(f"{out} exists (frozen); pass --force only with a recorded team decision", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"threshold {record['threshold']:.6g} (val BA {record['validation_balanced_accuracy']:.4f}, "
          f"counts {record['validation_counts']}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
