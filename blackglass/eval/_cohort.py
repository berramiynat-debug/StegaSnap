"""One validated set of input lines for E2 and E3, before experiment-specific OCR exclusions."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from blackglass.data import manifest, split
from blackglass.eval import _common
from blackglass.eval.target_ids import canonical_id, parse_canonical
from blackglass.text_metrics import normalize_text

TARGET_SCHEMA = "bg-c1-target-line/1"
COHORT_KINDS = ("photo", "screenshot")


@dataclass(frozen=True)
class Target:
    image_id: str
    target_id: str
    box: tuple[int, int, int, int]
    reference: str
    status: str
    kind: str = ""
    region_id: str | None = None


def _valid_box(box: Any) -> bool:
    return (isinstance(box, list) and len(box) == 4 and all(type(v) is int and v >= 0 for v in box)
            and box[0] < box[2] and box[1] < box[3])


def read_targets(path: Path, *, draft: bool = False) -> list[Target]:
    """Draft mode is for box QA only. Evaluation always requires reviewed rows."""
    targets, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or obj.get("schema_version") != TARGET_SCHEMA:
                raise ValueError(f"{path}:{number}: schema_version must be {TARGET_SCHEMA}")
            if (not all(isinstance(obj.get(k), str) and obj[k].strip() for k in ("image_id", "target_id"))
                    or not isinstance(obj.get("reference_text"), str) or "region_id" not in obj
                    or not isinstance(obj["region_id"], (str, type(None)))
                    or any(k in obj and not isinstance(obj[k], str) for k in ("annotator", "verified_by"))):
                raise ValueError(f"{path}:{number}: invalid target-line record")
            box = obj.get("box_xyxy")
            if not _valid_box(box):
                raise ValueError(f"{path}:{number}: invalid box_xyxy {box}")
            status = obj.get("status")
            if status not in (("pending_review",) if draft else ("verified", "illegible")):
                raise ValueError(f"{path}:{number}: invalid status {status!r}")
            if not draft and not obj.get("verified_by", "").strip():
                raise ValueError(f"{path}:{number}: missing verified_by")
            if status != "illegible" and not normalize_text(obj["reference_text"]):
                raise ValueError(f"{path}:{number}: verified line has empty reference_text")
            if status == "illegible" and obj["reference_text"] != "":
                raise ValueError(f"{path}:{number}: illegible reference must be empty")
            key = (obj["image_id"], obj["target_id"])
            if key in seen:
                raise ValueError(f"{path}:{number}: duplicate target {key}")
            seen.add(key)
            targets.append(Target(obj["image_id"], obj["target_id"], tuple(box), obj["reference_text"], status,
                                  region_id=obj["region_id"]))
    return sorted(targets, key=lambda t: (t.image_id, t.target_id))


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


def load_canonical_rgb(path: Path, *, expected_sha256: str | None = None) -> np.ndarray:
    """Decode once with EXIF orientation applied (manifest policy ``exif_transpose_once``)."""
    try:
        import pillow_heif  # optional HEIC support, as in the manifest tool

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    raw = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("image SHA-256 mismatch")
    with Image.open(BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))  # fixed white composite
            image = Image.alpha_composite(background, image.convert("RGBA"))
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def cohort_sha256(stage: str, images: Mapping[str, Mapping[str, str]], targets: Sequence[Target]) -> str:
    """Identity of the ``read_targets`` records of one split, shared by E2 and E3."""
    identity = {"split": stage, "images": {t.image_id: images[t.image_id]["sha256"] for t in targets},
                "targets": [asdict(t) for t in targets]}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Cohort:
    images: dict[str, manifest.Row]
    by_image: dict[str, list[Target]]
    excluded: list[dict[str, str]]
    seed: int
    sha256: str
    coverage: dict[str, Any]

    def pixels(self, root: Path, key: str) -> np.ndarray:
        row = self.images[key]
        rgb = load_canonical_rgb(root / row["relative_path"], expected_sha256=row["sha256"])
        if rgb.shape[:2] != (int(row["height"]), int(row["width"])):
            raise ValueError("decoded dimensions disagree with manifest")
        return rgb


def load_cohort(root: Path, paths: dict[str, Path], stage: str, *,
                checker: Callable[..., dict[str, Any]] = check_cohort) -> Cohort:
    frozen = split._read_frozen(paths["split"], "v1")
    rows = manifest.read_csv(paths["manifest"], manifest.MANIFEST_COLUMNS)
    issues = split.check_leakage(rows)
    if issues:
        raise ValueError(issues[0])
    images = {}
    for row in rows:
        key = row["image_id"]
        if key in images or row["schema_version"] != manifest.SCHEMA_VERSION:
            raise ValueError("duplicate image ID or incompatible manifest")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]) or key != f"{row['kind']}_{row['sha256'][:12]}":
            raise ValueError("invalid content-derived image ID")
        if (not row["licence"].strip() or row["source"] not in ("team-own", "generated", "supplementary")
                or row["format"] not in ("JPEG", "PNG", "HEIF") or row["path"] != row["relative_path"]
                or row["member"] != row["owner"] or Path(row["relative_path"]).is_absolute()
                or ".." in Path(row["relative_path"]).parts):
            raise ValueError("invalid provenance, format or manifest aliases")
        if frozen.groups.get(row["capture_group"]) != row["split"]:
            raise ValueError("manifest disagrees with frozen split")
        if row["template_id"] and row["capture_group"] != row["template_id"]:
            raise ValueError("template and capture group disagree")
        if row["orientation_policy"] != manifest.ORIENTATION_POLICY or row["kind"] not in COHORT_KINDS:
            raise ValueError("unsupported image policy")
        if min(int(row["width"]), int(row["height"])) <= 0:
            raise ValueError("invalid manifest dimensions")
        images[key] = row

    targets = read_targets(paths["targets"])
    coverage = checker(targets, images, stage, root)
    if not coverage["complete"]:
        missing = coverage["missing_targets"]
        if not missing:
            raise ValueError(f"no eligible images for {stage}")
        key = next(iter(missing))
        raise ValueError(f"missing target records for {len(missing)} {stage} image(s), "
                         f"including {key} ({images[key]['kind']}): {', '.join(missing[key])}")
    by_image = defaultdict(list)
    excluded = []
    for target in targets:
        row = images[target.image_id]
        if target.status == "illegible":
            excluded.append({"image_id": target.image_id, "target_id": target.target_id,
                             "reason": "illegible"})
        else:
            by_image[target.image_id].append(replace(target, kind=row["kind"]))
    if not by_image:
        raise ValueError("no verified target lines")

    # Include illegible records and geometry, independent of JSONL order and reviewer metadata.
    digest = cohort_sha256(stage, images, targets)
    return Cohort(images, dict(by_image), excluded, frozen.seed, digest, coverage)
