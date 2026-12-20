"""E1 evaluation: Classical DIP vs fine-tuned YOLO11n screen/paper detection (BG-C1 / C3)."""

from __future__ import annotations

import argparse
import csv
import json
import importlib
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from blackglass.data.manifest import COLUMNS, atomic_text_writer, read_csv
from blackglass.detection.labels import load_yolo_boxes, qa_annotations
from blackglass.detection.types import CLASSES, CONTRACT_VERSION, Box, Region
from blackglass.detection.yolo import DEFAULT_CONF, DEFAULT_WEIGHTS, YoloDetector, compute_sha256
from blackglass.eval._detectors import CONFIGS, check_e3_freeze, selected_detector

IOU_THRESHOLD = 0.5
MATCHING_RULE = "highest_iou_greedy_tie_by_pred_id_gt_id"
OVERLAY_SELECTION_RULE = "failure_cases_first_then_image_id_asc"
DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
DEFAULT_LABELS_DIR = Path("data/labels")
DEFAULT_CLASSICAL_SPEC = "blackglass.detection.classical:detect"
TRACKED_PACKAGES = ("numpy", "pillow", "matplotlib", "ultralytics")

DetectorFn = Callable[[Path], list[Region]]


def compute_iou(box_a: Box | tuple[float, float, float, float], box_b: Box | tuple[float, float, float, float]) -> float:
    """Compute IoU for half-open [x1, y1, x2, y2] boxes."""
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
    predictions: Sequence[Region],
    ground_truth: Sequence[Region],
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[list[tuple[Region, Region, float]], list[Region], list[Region]]:
    """Deterministic one-to-one matching (C3): highest IoU greedy, tie by (pred.id, gt.id).

    Same class required; IoU must be >= iou_threshold. Each prediction and GT matches at most once.
    """
    candidates: list[tuple[float, str, str, int, int]] = []
    for p_idx, pred in enumerate(predictions):
        for g_idx, gt in enumerate(ground_truth):
            if pred.label != gt.label:
                continue
            iou = compute_iou(pred.box, gt.box)
            if iou >= iou_threshold:
                candidates.append((iou, pred.id, gt.id, p_idx, g_idx))

    # Highest IoU first, then ascending stable IDs for deterministic tie-breaking
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    used_preds: set[int] = set()
    used_gts: set[int] = set()
    matches: list[tuple[Region, Region, float]] = []

    for iou, _pid, _gid, p_idx, g_idx in candidates:
        if p_idx in used_preds or g_idx in used_gts:
            continue
        used_preds.add(p_idx)
        used_gts.add(g_idx)
        matches.append((predictions[p_idx], ground_truth[g_idx], iou))

    false_positives = [pred for idx, pred in enumerate(predictions) if idx not in used_preds]
    false_negatives = [gt for idx, gt in enumerate(ground_truth) if idx not in used_gts]
    return matches, false_positives, false_negatives


def _f1(tp: int, fp: int, fn: int) -> float | None:
    """Only a class absent from both GT and predictions has undefined F1."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def _prf_and_iou(tp: int, fp: int, fn: int, ious: Sequence[float]) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = _f1(tp, fp, fn)
    mean_iou = mean(ious) if ious else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1_supplementary": round(f1, 4) if f1 is not None else None,
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
    }


def evaluate_detector(
    image_records: Sequence[dict[str, Any]],
    detector: DetectorFn,
    *,
    detector_name: str = "unknown",
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate a detector across annotated photos without silently dropping errors.

    Returns (summary_metrics, per_sample_rows, match_rows).
    """
    per_class_counts: dict[str, dict[str, Any]] = {
        cls: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for cls in CLASSES
    }
    per_sample_rows: list[dict[str, Any]] = []
    match_rows: list[dict[str, Any]] = []
    n_errors = 0

    for rec in image_records:
        img_id = rec["image_id"]
        img_path: Path = rec["image_path"]
        gt_boxes: list[Region] = rec["gt_boxes"]

        try:
            preds = detector(img_path)
        except Exception as exc:
            n_errors += 1
            per_sample_rows.append(
                {
                    "detector": detector_name,
                    "image_id": img_id,
                    "path": rec["rel_path"],
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "n_gt": len(gt_boxes),
                    "n_pred": "",
                    "tp": "",
                    "fp": "",
                    "fn": "",
                    "mean_iou": "",
                    "has_failure": True,
                    "_preds": [],
                }
            )
            continue

        matches, fps, fns = match_detections(preds, gt_boxes, iou_threshold=iou_threshold)

        for pred, gt, iou in matches:
            per_class_counts[pred.label]["tp"] += 1
            per_class_counts[pred.label]["ious"].append(iou)
            match_rows.append(
                {
                    "detector": detector_name,
                    "image_id": img_id,
                    "outcome": "TP",
                    "label": pred.label,
                    "pred_id": pred.id,
                    "gt_id": gt.id,
                    "confidence": pred.confidence if pred.confidence is not None else "",
                    "iou": round(iou, 4),
                }
            )
        for fp_box in fps:
            per_class_counts[fp_box.label]["fp"] += 1
            match_rows.append(
                {
                    "detector": detector_name,
                    "image_id": img_id,
                    "outcome": "FP",
                    "label": fp_box.label,
                    "pred_id": fp_box.id,
                    "gt_id": "",
                    "confidence": fp_box.confidence if fp_box.confidence is not None else "",
                    "iou": "",
                }
            )
        for fn_box in fns:
            per_class_counts[fn_box.label]["fn"] += 1
            match_rows.append(
                {
                    "detector": detector_name,
                    "image_id": img_id,
                    "outcome": "FN",
                    "label": fn_box.label,
                    "pred_id": "",
                    "gt_id": fn_box.id,
                    "confidence": "",
                    "iou": "",
                }
            )

        img_ious = [iou for _, _, iou in matches]
        per_sample_rows.append(
            {
                "detector": detector_name,
                "image_id": img_id,
                "path": rec["rel_path"],
                "status": "ok",
                "error": "",
                "n_gt": len(gt_boxes),
                "n_pred": len(preds),
                "tp": len(matches),
                "fp": len(fps),
                "fn": len(fns),
                "mean_iou": round(mean(img_ious), 4) if img_ious else "",
                "has_failure": len(fps) > 0 or len(fns) > 0,
                "_preds": preds,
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
    n_total = len(image_records)
    summary = {
        "overall": overall,
        "by_class": by_class,
        "n_total": n_total,
        "n_evaluated": n_total - n_errors,
        "n_errors": n_errors,
        "coverage": round((n_total - n_errors) / n_total, 4) if n_total > 0 else None,
        "incomplete": n_errors > 0,
    }
    return summary, per_sample_rows, match_rows


def render_overlay(
    image_path: Path,
    gt_boxes: Sequence[Region],
    classical_preds: Sequence[Region],
    yolo_preds: Sequence[Region],
    out_path: Path,
) -> None:
    """Save qualitative overlay comparing GT (green), Classical (orange), and YOLO (blue)."""
    with Image.open(image_path) as img:
        canvas = ImageOps.exif_transpose(img).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    def _draw_boxes(boxes: Sequence[Region], color: tuple[int, int, int], tag: str) -> None:
        for det in boxes:
            x1, y1, x2, y2 = det.box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{tag}:{det.label}"
            if tag != "GT" and det.confidence is not None:
                label += f" {det.confidence:.2f}"
            draw.text((x1 + 4, max(0, y1 + 4)), label, fill=color)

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
    records.sort(key=lambda r: r["image_id"])
    return records


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def _resolve_output_dir(base_dir: Path, allow_overwrite: bool) -> Path:
    if allow_overwrite or not base_dir.exists():
        return base_dir
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidate = base_dir.parent / f"{base_dir.name}_{stamp}"
    idx = 1
    while candidate.exists():
        candidate = base_dir.parent / f"{base_dir.name}_{stamp}_{idx}"
        idx += 1
    return candidate


def _collect_run_manifest(
    *,
    split: str,
    manifest_path: Path,
    weights_path: Path | None,
    conf: float,
    detector_mode: str,
    incomplete: bool,
    config_path: Path | None,
    command: list[str] | None,
) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "contract_version": CONTRACT_VERSION,
        "experiment": "e1",
        "split": split,
        "matching_rule": MATCHING_RULE,
        "iou_threshold": IOU_THRESHOLD,
        "overlay_selection_rule": OVERLAY_SELECTION_RULE,
        "detector_mode": detector_mode,
        "yolo_conf": conf,
        "config_path": str(config_path) if config_path else None,
        "manifest_path": str(manifest_path),
        "manifest_sha256": compute_sha256(manifest_path) if manifest_path.exists() else None,
        "weights_path": str(weights_path) if weights_path else None,
        "weights_sha256": compute_sha256(weights_path) if weights_path and weights_path.exists() else None,
        "incomplete": incomplete,
        "git": _git_info(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": command if command is not None else sys.argv,
    }


def check_labels(labels_dir: Path, photos_dir: Path | None = None, manifest_path: Path | None = None) -> int:
    """Validate YOLO .txt files using C1 QA checks."""
    report = qa_annotations(labels_dir, photos_dir=photos_dir, manifest_path=manifest_path)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


def run_e1(
    *,
    root: Path = Path("."),
    split: str = "test",
    manifest_path: Path | None = None,
    labels_dir: Path | None = None,
    weights_path: Path | None = None,
    config_path: Path | None = None,
    out_dir: Path | None = None,
    conf: float | None = None,
    classical_spec: str | None = DEFAULT_CLASSICAL_SPEC,
    classical_fn: DetectorFn | None = None,
    yolo_fn: DetectorFn | None = None,
    detector_mode: str = "both",
    max_overlays: int = 8,
    allow_overwrite: bool = False,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Execute E1 evaluation and write reproducible BG-C1/C3 artifacts."""
    manifest = root / (manifest_path or DEFAULT_MANIFEST)
    labels = root / (labels_dir or DEFAULT_LABELS_DIR)
    weights = root / (weights_path or DEFAULT_WEIGHTS)
    selected = {}
    if split != "train":
        if config_path is not None:
            name = "classical" if detector_mode == "classical" else "yolo"
            if (root / config_path).resolve() != (root / CONFIGS[name]).resolve():
                raise ValueError(f"expected validation-selected {CONFIGS[name]}")
        if detector_mode in ("both", "classical") and classical_fn is None:
            if classical_spec != DEFAULT_CLASSICAL_SPEC:
                raise ValueError("classical override unavailable for evaluation")
            selected["classical"] = selected_detector(root, manifest, "classical")
            classical_fn = selected["classical"].predictor()
        if detector_mode in ("both", "yolo") and yolo_fn is None:
            selected["yolo"] = selected_detector(
                root, manifest, "yolo", weights=weights,
                requested={"conf": conf} if conf is not None else None)
            conf = selected["yolo"].params["conf"]
            yolo_fn = selected["yolo"].predictor()
            config_path = selected["yolo"].paths["detector_config"]
        elif "classical" in selected:
            config_path = selected["classical"].paths["detector_config"]
        if split in ("test", "all") and selected:
            check_e3_freeze(root, selected)
    elif config_path is not None:
        cfg_data = json.loads(config_path.read_text(encoding="utf-8-sig"))
        conf = float(cfg_data.get("conf", DEFAULT_CONF))
    if conf is None:
        conf = DEFAULT_CONF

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
        "contract_version": CONTRACT_VERSION,
        "experiment": "e1",
        "split": split,
        "iou_threshold": IOU_THRESHOLD,
        "matching_rule": MATCHING_RULE,
        "n_photos": len(records),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "detectors": {},
    }
    per_sample_by_det: dict[str, list[dict[str, Any]]] = {}
    all_matches: list[dict[str, Any]] = []
    any_incomplete = False

    for det_name, det_fn in detectors.items():
        det_summary, det_rows, det_matches = evaluate_detector(
            records, det_fn, detector_name=det_name, iou_threshold=IOU_THRESHOLD
        )
        summary["detectors"][det_name] = det_summary
        per_sample_by_det[det_name] = det_rows
        all_matches.extend(det_matches)
        if det_summary["incomplete"]:
            any_incomplete = True

    for settings in selected.values():
        settings.check_unchanged()
    summary["incomplete"] = any_incomplete

    base_out = out_dir or (root / "results" / "e1" / split)
    final_out = _resolve_output_dir(base_out, allow_overwrite=allow_overwrite)
    final_out.mkdir(parents=True, exist_ok=True)
    summary["output_dir"] = str(final_out)

    with atomic_text_writer(final_out / "metrics.json") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    sample_fields = [
        "detector", "image_id", "path", "status", "error",
        "n_gt", "n_pred", "tp", "fp", "fn", "mean_iou", "has_failure",
    ]
    with atomic_text_writer(final_out / "per_sample.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=sample_fields)
        writer.writeheader()
        for det_name in detectors:
            for r in per_sample_by_det[det_name]:
                writer.writerow({k: r[k] for k in sample_fields})

    class_fields = ["detector", "label", "tp", "fp", "fn", "precision", "recall", "f1_supplementary", "mean_iou"]
    with atomic_text_writer(final_out / "per_class.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=class_fields)
        writer.writeheader()
        for det_name in detectors:
            for cls in CLASSES:
                c = summary["detectors"][det_name]["by_class"][cls]
                writer.writerow({"detector": det_name, "label": cls, **c})

    match_fields = ["detector", "image_id", "outcome", "label", "pred_id", "gt_id", "confidence", "iou"]
    with atomic_text_writer(final_out / "matches.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=match_fields)
        writer.writeheader()
        for row in all_matches:
            writer.writerow(row)

    run_manifest = _collect_run_manifest(
        split=split,
        manifest_path=manifest,
        weights_path=weights if "yolo" in detectors else None,
        conf=conf,
        detector_mode=detector_mode,
        incomplete=any_incomplete,
        config_path=config_path,
        command=command,
    )
    run_manifest["validation_selected"] = {
        name: {"params": settings.params, "frozen_inputs": settings.hashes,
               "config_path": str(settings.paths["detector_config"])}
        for name, settings in selected.items()
    }
    with atomic_text_writer(final_out / "run_manifest.json") as stream:
        json.dump(run_manifest, stream, indent=2)
        stream.write("\n")

    fig_dir = final_out / "figures"
    _plot_comparison(summary, fig_dir / "detector_comparison.png")

    overlays_dir = fig_dir / "overlays"
    cl_rows = {r["image_id"]: r for r in per_sample_by_det.get("classical", [])}
    yo_rows = {r["image_id"]: r for r in per_sample_by_det.get("yolo", [])}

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
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--split", default="test", choices=("train", "val", "test", "all"))
    parser.add_argument("--config", type=Path, default=None, help="Validation-frozen JSON threshold config")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (creates unique dir if exists)")
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, help="Must match the selected threshold on val/test")
    parser.add_argument("--classical", default=DEFAULT_CLASSICAL_SPEC, help="module:func for classical detector")
    parser.add_argument("--detector", default="both", choices=("both", "yolo", "classical"))
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--check-labels", action="store_true", help="Validate YOLO label files and exit")
    args = parser.parse_args(argv)

    if args.check_labels:
        return check_labels(
            args.labels_dir or (args.root / DEFAULT_LABELS_DIR),
            manifest_path=args.manifest,
        )

    try:
        summary = run_e1(
            root=args.root,
            split=args.split,
            manifest_path=args.manifest,
            labels_dir=args.labels_dir,
            weights_path=args.weights,
            config_path=args.config,
            out_dir=args.out,
            conf=args.conf,
            classical_spec=args.classical,
            detector_mode=args.detector,
            allow_overwrite=args.allow_overwrite,
            command=["python", "-m", "blackglass.eval", "e1", *(argv if argv is not None else sys.argv[1:])],
        )
    except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    if summary["incomplete"]:
        print("BLOCKED: incomplete E1 detector results", file=sys.stderr)
        return 1
    return 0
