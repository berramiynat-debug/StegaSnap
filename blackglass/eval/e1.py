"""E1 evaluation: Classical DIP vs fine-tuned YOLO11n screen/paper detection."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from blackglass.data.manifest import COLUMNS, atomic_text_writer, read_csv
from blackglass.detection.labels import load_yolo_boxes, validate_yolo_label_file
from blackglass.detection.types import CLASSES, Detection
from blackglass.detection.yolo import DEFAULT_CONF, DEFAULT_WEIGHTS, YoloDetector

IOU_THRESHOLD = 0.5
DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
DEFAULT_LABELS_DIR = Path("data/labels")
DEFAULT_CLASSICAL_SPEC = "blackglass.detection.classical:detect"

DetectorFn = Callable[[Path], list[Detection]]


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union (IoU) for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def match_detections(
    predictions: Sequence[Detection],
    ground_truth: Sequence[Detection],
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[list[tuple[Detection, Detection, float]], list[Detection], list[Detection]]:
    """One-to-one greedy matching by descending confidence, same class, IoU >= threshold.

    Returns (matched_pairs_with_iou, false_positives, false_negatives).
    """
    sorted_preds = sorted(predictions, key=lambda d: d.confidence, reverse=True)
    matched_gt_indices: set[int] = set()
    matches: list[tuple[Detection, Detection, float]] = []
    false_positives: list[Detection] = []

    for pred in sorted_preds:
        best_idx = -1
        best_iou = -1.0
        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gt_indices or gt.class_name != pred.class_name:
                continue
            iou = compute_iou(pred.bbox, gt.bbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_idx = gt_idx
        if best_idx >= 0:
            matched_gt_indices.add(best_idx)
            matches.append((pred, ground_truth[best_idx], best_iou))
        else:
            false_positives.append(pred)

    false_negatives = [gt for idx, gt in enumerate(ground_truth) if idx not in matched_gt_indices]
    return matches, false_positives, false_negatives


def _prf_and_iou(tp: int, fp: int, fn: int, ious: Sequence[float]) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    mean_iou = mean(ious) if ious else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
    }


def evaluate_detector(
    image_records: Sequence[dict[str, Any]],
    detector: DetectorFn,
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a detector across annotated photos and return (summary_metrics, per_image_rows)."""
    per_class_counts: dict[str, dict[str, Any]] = {
        cls: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for cls in CLASSES
    }
    per_image_rows: list[dict[str, Any]] = []

    for rec in image_records:
        img_path: Path = rec["image_path"]
        gt_boxes: list[Detection] = rec["gt_boxes"]
        preds = detector(img_path)
        matches, fps, fns = match_detections(preds, gt_boxes, iou_threshold=iou_threshold)

        for pred, _gt, iou in matches:
            per_class_counts[pred.class_name]["tp"] += 1
            per_class_counts[pred.class_name]["ious"].append(iou)
        for fp_box in fps:
            if fp_box.class_name in per_class_counts:
                per_class_counts[fp_box.class_name]["fp"] += 1
        for fn_box in fns:
            if fn_box.class_name in per_class_counts:
                per_class_counts[fn_box.class_name]["fn"] += 1

        img_ious = [iou for _, _, iou in matches]
        per_image_rows.append(
            {
                "image_id": rec["image_id"],
                "path": rec["rel_path"],
                "n_gt": len(gt_boxes),
                "n_pred": len(preds),
                "tp": len(matches),
                "fp": len(fps),
                "fn": len(fns),
                "mean_iou": round(mean(img_ious), 4) if img_ious else "",
                "has_failure": len(fps) > 0 or len(fns) > 0,
                "_preds": preds,
                "_fps": fps,
                "_fns": fns,
            }
        )

    by_class = {
        cls: _prf_and_iou(c["tp"], c["fp"], c["fn"], c["ious"])
        for cls, c in per_class_counts.items()
    }
    all_ious = [iou for c in per_class_counts.values() for iou in c["ious"]]
    overall = _prf_and_iou(
        sum(c["tp"] for c in per_class_counts.values()),
        sum(c["fp"] for c in per_class_counts.values()),
        sum(c["fn"] for c in per_class_counts.values()),
        all_ious,
    )
    return {"overall": overall, "by_class": by_class}, per_image_rows


def render_overlay(
    image_path: Path,
    gt_boxes: Sequence[Detection],
    classical_preds: Sequence[Detection],
    yolo_preds: Sequence[Detection],
    out_path: Path,
) -> None:
    """Save a qualitative overlay comparing GT (green), Classical (orange), and YOLO (blue)."""
    with Image.open(image_path) as img:
        canvas = ImageOps.exif_transpose(img).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    def _draw_boxes(boxes: Sequence[Detection], color: tuple[int, int, int], tag: str) -> None:
        for det in boxes:
            x1, y1, x2, y2 = det.bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{tag}:{det.class_name}"
            if tag != "GT":
                label += f" {det.confidence:.2f}"
            draw.text((x1 + 4, max(0.0, y1 + 4)), label, fill=color)

    _draw_boxes(gt_boxes, (46, 204, 113), "GT")
    _draw_boxes(classical_preds, (230, 126, 34), "CL")
    _draw_boxes(yolo_preds, (52, 152, 219), "YOLO")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _plot_comparison(summary: dict[str, Any], out_path: Path) -> None:
    """Plot Precision, Recall, and mean IoU comparison across detectors."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    detectors = [name for name in ("classical", "yolo") if name in summary["detectors"]]
    if not detectors:
        return

    metrics_keys = ("precision", "recall", "mean_iou")
    fig, ax = plt.subplots(figsize=(7, 4))
    x = list(range(len(metrics_keys)))
    width = 0.35 if len(detectors) == 2 else 0.5

    for idx, det_name in enumerate(detectors):
        overall = summary["detectors"][det_name]["overall"]
        vals = [overall[k] if overall[k] is not None else 0.0 for k in metrics_keys]
        offset = (idx - (len(detectors) - 1) / 2) * width
        ax.bar([xi + offset for xi in x], vals, width=width, label=det_name.upper())

    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "Mean IoU"])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"E1 Detection Comparison ({summary['split']} split, IoU >= {IOU_THRESHOLD})")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _load_callable(spec: str) -> DetectorFn:
    if ":" not in spec:
        raise ValueError(f"Detector spec must be 'module:func', got {spec!r}")
    mod_name, func_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name, None)
    if fn is None:
        raise AttributeError(f"{mod_name!r} has no attribute {func_name!r}")
    return fn


def _load_records(
    root: Path,
    manifest_path: Path,
    labels_dir: Path,
    split: str,
) -> list[dict[str, Any]]:
    rows = read_csv(manifest_path, COLUMNS)
    records: list[dict[str, Any]] = []
    for row in rows:
        # Proposal §5 E1: Screenshots skip detection in the app and are outside E1.
        if row.get("kind") != "photo":
            continue
        if split != "all" and row.get("split") != split:
            continue
        img_path = root / row["path"]
        label_path = labels_dir / f"{Path(row['path']).stem}.txt"
        if not img_path.exists():
            raise FileNotFoundError(f"Photo missing on disk: {img_path}")
        if not label_path.exists():
            raise FileNotFoundError(
                f"YOLO label missing for {row['path']}: expected {label_path}"
            )
        with Image.open(img_path) as img:
            transposed = ImageOps.exif_transpose(img)
            w, h = transposed.size
        gt_boxes = load_yolo_boxes(label_path, w, h)
        records.append(
            {
                "image_id": row["image_id"],
                "rel_path": row["path"],
                "image_path": img_path,
                "gt_boxes": gt_boxes,
            }
        )
    return records


def check_labels(labels_dir: Path) -> int:
    """Validate all YOLO .txt files in labels_dir and print a QA summary."""
    if not labels_dir.exists():
        print(f"Labels directory not found: {labels_dir}", file=sys.stderr)
        return 2
    txt_files = sorted(labels_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt label files found in {labels_dir}", file=sys.stderr)
        return 2
    all_errors: list[str] = []
    for path in txt_files:
        all_errors.extend(validate_yolo_label_file(path))
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        print(f"QA FAILED: {len(all_errors)} error(s) across {len(txt_files)} files.", file=sys.stderr)
        return 1
    print(f"QA PASSED: {len(txt_files)} YOLO label file(s) valid in {labels_dir}.")
    return 0


def run_e1(
    *,
    root: Path = Path("."),
    split: str = "test",
    manifest_path: Path | None = None,
    labels_dir: Path | None = None,
    weights_path: Path | None = None,
    conf: float = DEFAULT_CONF,
    classical_spec: str | None = DEFAULT_CLASSICAL_SPEC,
    classical_fn: DetectorFn | None = None,
    yolo_fn: DetectorFn | None = None,
    detector_mode: str = "both",
    max_overlays: int = 8,
) -> dict[str, Any]:
    """Execute E1 evaluation and write metrics, CSV, and figures under results/e1/<split>/."""
    manifest = manifest_path or (root / DEFAULT_MANIFEST)
    labels = labels_dir or (root / DEFAULT_LABELS_DIR)
    weights = weights_path or (root / DEFAULT_WEIGHTS)

    records = _load_records(root, manifest, labels, split)
    if not records:
        raise ValueError(f"No annotated photos found for split={split!r} in {manifest}")

    detectors: dict[str, DetectorFn] = {}
    if detector_mode in ("both", "classical"):
        if classical_fn is not None:
            detectors["classical"] = classical_fn
        elif classical_spec:
            detectors["classical"] = _load_callable(classical_spec)
    if detector_mode in ("both", "yolo"):
        detectors["yolo"] = yolo_fn if yolo_fn is not None else YoloDetector(weights, conf=conf).predict

    summary: dict[str, Any] = {
        "experiment": "e1",
        "split": split,
        "iou_threshold": IOU_THRESHOLD,
        "n_photos": len(records),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "detectors": {},
    }
    per_image_by_det: dict[str, list[dict[str, Any]]] = {}

    for det_name, det_fn in detectors.items():
        det_summary, det_rows = evaluate_detector(records, det_fn, iou_threshold=IOU_THRESHOLD)
        summary["detectors"][det_name] = det_summary
        per_image_by_det[det_name] = det_rows

    out_dir = root / "results" / "e1" / split
    out_dir.mkdir(parents=True, exist_ok=True)

    with atomic_text_writer(out_dir / "metrics.json") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    csv_fields = ["detector", "image_id", "path", "n_gt", "n_pred", "tp", "fp", "fn", "mean_iou", "has_failure"]
    with atomic_text_writer(out_dir / "per_image_metrics.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for det_name, rows in per_image_by_det.items():
            for r in rows:
                writer.writerow({"detector": det_name, **{k: r[k] for k in csv_fields if k != "detector"}})

    fig_dir = out_dir / "figures"
    _plot_comparison(summary, fig_dir / "detector_comparison.png")

    # Save qualitative overlays (prioritize failure cases: miss or false alarm)
    overlays_dir = fig_dir / "overlays"
    cl_rows = {r["image_id"]: r for r in per_image_by_det.get("classical", [])}
    yo_rows = {r["image_id"]: r for r in per_image_by_det.get("yolo", [])}

    ordered_records = sorted(
        records,
        key=lambda rec: (
            not (
                cl_rows.get(rec["image_id"], {}).get("has_failure", False)
                or yo_rows.get(rec["image_id"], {}).get("has_failure", False)
            ),
            rec["image_id"],
        ),
    )
    for rec in ordered_records[:max_overlays]:
        img_id = rec["image_id"]
        cl_preds = cl_rows[img_id]["_preds"] if img_id in cl_rows else []
        yo_preds = yo_rows[img_id]["_preds"] if img_id in yo_rows else []
        render_overlay(
            rec["image_path"],
            rec["gt_boxes"],
            cl_preds,
            yo_preds,
            overlays_dir / f"{img_id}.png",
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.eval e1")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--split", default="test", choices=("train", "val", "test", "all"))
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--classical", default=DEFAULT_CLASSICAL_SPEC, help="module:func for classical detector")
    parser.add_argument("--detector", default="both", choices=("both", "yolo", "classical"))
    parser.add_argument("--check-labels", action="store_true", help="Validate YOLO label files and exit")
    args = parser.parse_args(argv)

    if args.check_labels:
        return check_labels(args.labels_dir or (args.root / DEFAULT_LABELS_DIR))

    try:
        summary = run_e1(
            root=args.root,
            split=args.split,
            labels_dir=args.labels_dir,
            weights_path=args.weights,
            conf=args.conf,
            classical_spec=args.classical,
            detector_mode=args.detector,
        )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"E1 error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0
