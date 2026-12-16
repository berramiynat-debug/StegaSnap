"""Prepare Ultralytics YOLO directory layout from dataset_manifest.csv and labels."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image

from blackglass.data.manifest import COLUMNS, atomic_text_writer, read_csv
from blackglass.detection.labels import validate_yolo_label_file
from blackglass.detection.types import CLASSES
from blackglass.detection.yolo import HEIF_SUFFIXES, compute_sha256, load_canonical_rgb

SPLITS = ("train", "val", "test")


def prepare_yolo_dataset(
    *,
    root: Path = Path("."),
    manifest_path: Path | None = None,
    labels_dir: Path | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Copy/link split photos and validated YOLO labels into data/yolo_dataset/.

    Only rows with kind == 'photo' and split in {'train', 'val', 'test'} are included
    (screenshots are excluded from detection training/evaluation per Proposal §5 E1).
    """
    manifest = manifest_path or (root / "manifests" / "dataset_manifest.csv")
    labels = labels_dir or (root / "data" / "labels")
    dest = out_dir or (root / "data" / "yolo_dataset")

    if dest.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {dest}. Pass --overwrite to rebuild.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(dir=dest.parent))
    prepared = staging / "dataset"
    backup = staging / "previous"
    installed = False
    try:
        counts = _prepare_dataset(root, manifest, labels, prepared)
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"Output directory already exists: {dest}.")
            dest.rename(backup)
        try:
            prepared.rename(dest)
        except OSError:
            if backup.exists():
                backup.rename(dest)
            raise
        installed = True
    finally:
        if installed or not backup.exists():
            shutil.rmtree(staging)
    return counts


def _prepare_dataset(root: Path, manifest: Path, labels: Path, dest: Path) -> dict[str, int]:
    for split in SPLITS:
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)

    rows = read_csv(manifest, COLUMNS)
    counts = {split: 0 for split in SPLITS}
    missing: list[str] = []
    label_errors: list[str] = []
    derived_images = []
    stems: set[tuple[str, str]] = set()

    for row in rows:
        if row.get("kind") != "photo":
            continue
        split = row.get("split", "")
        if split not in SPLITS:
            continue

        img_src = root / row["path"]
        stem = Path(row["path"]).stem
        lbl_src = labels / f"{stem}.txt"

        if not img_src.exists():
            missing.append(f"missing photo: {img_src}")
            continue
        if not lbl_src.exists():
            missing.append(f"missing label: {lbl_src}")
            continue

        errs = validate_yolo_label_file(lbl_src)
        if errs:
            label_errors.extend(errs)
            continue

        img_dst = dest / "images" / split / img_src.name
        lbl_dst = dest / "labels" / split / lbl_src.name
        key = split, stem.casefold()
        if key in stems:
            raise ValueError(f"Duplicate photo stem in {split}: {stem}")
        stems.add(key)
        if img_src.suffix.lower() in HEIF_SUFFIXES:
            img_dst = img_dst.with_suffix(".png")
            Image.fromarray(load_canonical_rgb(img_src)).save(img_dst)
            derived_images.append({
                "source_path": row["path"],
                "source_sha256": compute_sha256(img_src),
                "derived_path": img_dst.relative_to(dest).as_posix(),
                "derived_sha256": compute_sha256(img_dst),
            })
        else:
            shutil.copy2(img_src, img_dst)
        shutil.copy2(lbl_src, lbl_dst)
        counts[split] += 1

    if missing or label_errors:
        details = "\n".join(missing + label_errors)
        raise ValueError(f"Dataset preparation failed:\n{details}")

    info = {
        "manifest_path": str(manifest),
        "manifest_sha256": compute_sha256(manifest),
        "classes": {str(idx): name for idx, name in enumerate(CLASSES)},
        "counts": counts,
        "derived_images": derived_images,
    }
    with atomic_text_writer(dest / "dataset_info.json") as stream:
        json.dump(info, stream, indent=2)
        stream.write("\n")

    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.detection.dataset")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        counts = prepare_yolo_dataset(
            root=args.root,
            manifest_path=args.manifest,
            labels_dir=args.labels_dir,
            out_dir=args.out,
            overwrite=args.overwrite,
        )
    except (OSError, ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Prepared YOLO dataset: train={counts['train']}, val={counts['val']}, test={counts['test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
