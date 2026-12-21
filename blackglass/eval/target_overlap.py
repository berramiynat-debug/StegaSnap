"""Offline annotation QA. No images, OCR, margin selection or evaluation results."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from blackglass.eval._cohort import read_targets


def overlap_rows(targets):
    """Count each box once if any other box in the same image shares pixels."""
    images = defaultdict(dict)
    for target in targets:
        group = images[target.image_id]
        if target.target_id in group:
            raise ValueError(f"duplicate target in {target.image_id}: {target.target_id}")
        group[target.target_id] = target.box
    for image_id, group in sorted(images.items()):
        for key, (left, top, right, bottom) in sorted(group.items()):
            others = sorted(k for k, (l, t, r, b) in group.items()
                            if k != key and left < r and l < right and top < b and t < bottom)
            yield {"image_id": image_id, "target_id": key, "overlaps": len(others),
                   "other_target_ids": " ".join(others)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--draft", action="store_true", help="inspect pending_review rows only")
    mode.add_argument("--include-illegible", action="store_true", help="include boxes excluded by E3")
    args = parser.parse_args()
    rows = list(overlap_rows(t for path in args.files for t in read_targets(path, draft=args.draft)
                             if args.include_illegible or t.status != "illegible"))
    if not rows:
        parser.error("no applicable targets")
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['overlaps'] > 0 for r in rows)}/{len(rows)} boxes intersect another target box")


if __name__ == "__main__":
    main()
