"""E1 evaluation: Classical DIP vs fine-tuned YOLO11n screen/paper detection (BG-C1 / C3)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw

from blackglass.contracts import CONTRACT_VERSION, RGBImage
from blackglass.data.manifest import atomic_text_writer, read_manifest
from blackglass.detection.labels import load_yolo_boxes, qa_annotations
from blackglass.detection.types import CLASSES, Box, Region
from blackglass.detection.yolo import DEFAULT_CONF, DEFAULT_WEIGHTS, YoloDetector, compute_sha256, load_canonical_rgb
from blackglass.eval import _common

IOU_THRESHOLD = 0.5
MATCHING_RULE = "highest_iou_greedy_tie_by_pred_id_gt_id"
OVERLAY_SELECTION_RULE = "failure_cases_first_then_image_id_asc"
DEFAULT_MANIFEST = Path("manifests/dataset_manifest.csv")
DEFAULT_LABELS_DIR = Path("data/labels")
DEFAULT_OUT = Path("outputs/e1")
DEFAULT_YOLO_CONFIG = Path("configs/validation-selected/yolo_threshold.json")
DEFAULT_CLASSICAL_CONFIG = Path("configs/validation-selected/classical_detection.json")
DEFAULT_CLASSICAL_SPEC = "blackglass.detection.classical:detect"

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
    # Pool raw counts and matched IoUs, never averages of rounded image metrics.
    owner_counts: dict[str, dict[str, Any]] = {}
    n_errors = 0

    for rec in image_records:
        owner = rec.get("owner") or rec.get("member") or "unknown"
        group = owner_counts.setdefault(owner, {
            "n_total": 0, "n_errors": 0, "tp": 0, "fp": 0, "fn": 0, "ious": [],
        })
        group["n_total"] += 1
        img_id = rec["image_id"]
        img_path: Path = rec["image_path"]
        gt_boxes: list[Region] = rec["gt_boxes"]

        try:
            preds = detector(img_path)
        except Exception as exc:
            n_errors += 1
            group["n_errors"] += 1
            per_sample_rows.append(
                {
                    "detector": detector_name,
                    "owner": owner,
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
        group["tp"] += len(matches)
        group["fp"] += len(fps)
        group["fn"] += len(fns)
        group["ious"].extend(img_ious)
        per_sample_rows.append(
            {
                "detector": detector_name,
                "owner": owner,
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
    by_owner = {}
    for owner, group in sorted(owner_counts.items()):
        total, errors = group["n_total"], group["n_errors"]
        by_owner[owner] = {
            "n_total": total, "n_evaluated": total - errors, "n_errors": errors,
            "coverage": round((total - errors) / total, 4), "incomplete": errors > 0,
            **_prf_and_iou(group["tp"], group["fp"], group["fn"], group["ious"]),
        }
    n_total = len(image_records)
    summary = {
        "overall": overall,
        "by_class": by_class,
        "by_owner": by_owner,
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
    canvas = Image.fromarray(load_canonical_rgb(image_path))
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


def _load_callable(spec: str) -> Callable[..., list[Region]]:
    if ":" not in spec:
        raise ValueError(f"Detector spec must be 'module:func', got {spec!r}")
    mod_name, func_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        raise ValueError(f"{spec!r} is not a callable detector")
    return fn


def _load_records(
    root: Path,
    manifest_path: Path,
    labels_dir: Path,
    split: str,
    *,
    load_labels: bool = True,
) -> list[dict[str, Any]]:
    rows = read_manifest(manifest_path)
    if split == "all" and any(row["kind"] == "photo" and row["split"] == "test" for row in rows):
        raise ValueError("--split all includes test photos. Run --split test separately with frozen configs.")
    records: list[dict[str, Any]] = []
    for row in rows:
        # Proposal §5 E1: Screenshots skip detection in the app and are outside E1.
        if row.get("kind") != "photo":
            continue
        if split != "all" and row.get("split") != split:
            continue
        img_path = root / row["path"]
        label_path = labels_dir / f"{Path(row['path']).stem}.txt"
        if not img_path.is_file():
            raise FileNotFoundError(f"Photo missing on disk: {img_path}")
        if not label_path.is_file():
            raise FileNotFoundError(
                f"YOLO label missing for {row['path']}: expected {label_path}"
            )
        record: dict[str, Any] = {
            "image_id": row["image_id"], "rel_path": row["path"],
            "owner": row["owner"],
            "image_path": img_path, "label_path": label_path,
        }
        if load_labels:
            h, w = load_canonical_rgb(img_path).shape[:2]
            record["gt_boxes"] = load_yolo_boxes(label_path, w, h)
        records.append(record)
    records.sort(key=lambda r: r["image_id"])
    return records


def _read_config(
    path: Path | None, default: Path, split: str, manifest: Path,
) -> tuple[Path | None, dict[str, Any]]:
    if path is None and (split == "test" or default.is_file()):
        path = default
    if path is None:
        return None, {}
    if not path.is_file():
        raise ValueError(f"Missing detector config: {path}. Select settings on val before test.")
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError(f"Detector config must be a JSON object: {path}")
    if split == "test" and config.get("selected_on") != "val":
        raise ValueError(f"Test requires a detector config with selected_on='val': {path}")
    if split == "test" or "manifest_sha256" in config:
        _check_config_hash(config, "manifest_sha256", manifest)
    return path, config


def _check_config_hash(config: dict[str, Any], key: str, path: Path) -> None:
    if not config.get(key):
        raise ValueError(f"Missing validation config {key}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty input for {key}: {path}")
    if compute_sha256(path) != config[key]:
        raise ValueError(f"Validation config {key} disagrees with {path}")


def _check_classical_record(record: dict[str, Any], root: Path, manifest: Path, labels: Path) -> None:
    params = record.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError("Invalid classical config: expected a non-empty params object")
    # Deniz's tuner stores all resolved params in canonical JSON order.
    payload = json.dumps(params, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if record.get("config_sha256") != hashlib.sha256(payload.encode("utf-8")).hexdigest():
        raise ValueError("Missing or mismatched classical config_sha256 for params")
    if "split_file_sha256" in record:
        _check_config_hash(record, "split_file_sha256", root / "manifests/split_v1.json")
    if "labels_sha256" in record:
        # Match the tuner's manifest order, before it sorts records by image_id.
        digest = hashlib.sha256()
        for row in read_manifest(manifest):
            if row["kind"] == "photo" and row["split"] == "val":
                label = labels / f"{Path(row['path']).stem}.txt"
                digest.update(f"{label.name}:{compute_sha256(label)}\n".encode("utf-8"))
        if record["labels_sha256"] != digest.hexdigest():
            raise ValueError("Classical labels_sha256 disagrees with validation labels")


def _check_e3_freeze(root: Path, manifest: Path, backend: str, config: Path,
                     params: dict[str, Any], weights: Path | None = None) -> None:
    """E1 can run before E3. Once frozen, both must use identical detector inputs."""
    path = root / "configs/validation-selected/e3.json"
    if not path.exists():
        return
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict) or record.get("backend") not in ("classical", "yolo"):
        raise ValueError("Invalid E3 backend")
    if record["backend"] != backend:
        return
    hashes = record.get("frozen_inputs")
    detector = record.get("detector")
    # E3 also records the local weights path. Compare the file digest across machines.
    if backend == "yolo" and isinstance(detector, dict):
        detector = {k: v for k, v in detector.items() if k != "weights"}
    if record.get("selected_on") != "val" or detector != params or not isinstance(hashes, dict):
        raise ValueError("E1 settings disagree with E3 freeze")
    inputs = {"manifest": manifest, "split": root / "manifests/split_v1.json", "detector_config": config}
    if weights is not None:
        inputs["weights"] = weights
    for key, source in inputs.items():
        _check_config_hash(hashes, key, source)


def check_labels(
    labels_dir: Path, photos_dir: Path | None = None, manifest_path: Path | None = None,
    *, member: str | None = None,
) -> int:
    """Validate YOLO .txt files using C1 QA checks."""
    report = qa_annotations(labels_dir, photos_dir=photos_dir, manifest_path=manifest_path, member=member)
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
    classical_config_path: Path | None = None,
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
    manifest = manifest_path or (root / DEFAULT_MANIFEST)
    labels = labels_dir or (root / DEFAULT_LABELS_DIR)
    weights = weights_path or (root / DEFAULT_WEIGHTS)

    if detector_mode not in ("both", "classical", "yolo"):
        raise ValueError(f"Unknown detector mode: {detector_mode}")
    if split not in ("train", "val", "test", "all"):
        raise ValueError(f"Unknown split: {split}")
    if split == "test" and conf is not None:
        raise ValueError("--conf is for development runs. Use a val-selected config for test.")
    records = _load_records(root, manifest, labels, split, load_labels=False)
    if not records:
        raise ValueError(f"No annotated photos found for split={split!r} in {manifest}")

    detectors: dict[str, Callable[[Path, RGBImage], list[Region]]] = {}
    classical_config = None
    yolo_conf = None
    if detector_mode in ("both", "classical"):
        classical_config_path, classical_record = _read_config(
            classical_config_path, root / DEFAULT_CLASSICAL_CONFIG, split, manifest
        )
        if split == "test":
            _check_classical_record(classical_record, root, manifest, labels)
        classical_config = classical_record.get("params", classical_record)
        if not isinstance(classical_config, dict):
            raise ValueError("Invalid classical config: expected a params object")
        if split == "test" and classical_config_path is not None:
            _check_e3_freeze(root, manifest, "classical", classical_config_path, classical_config)
        if classical_fn is not None:
            detectors["classical"] = lambda path, rgb: classical_fn(path)
        elif classical_spec:
            detect = _load_callable(classical_spec)
            if split == "test" and classical_spec == DEFAULT_CLASSICAL_SPEC:
                from blackglass.detection.classical import resolve_config

                if resolve_config(classical_config) != classical_config:
                    raise ValueError("Classical params must contain the full resolved validation config")
            detectors["classical"] = lambda path, rgb: detect(rgb, backend="classical", config=classical_config)
        else:
            raise ValueError("Missing classical detector")

    if detector_mode in ("both", "yolo"):
        config_path, yolo_record = _read_config(config_path, root / DEFAULT_YOLO_CONFIG, split, manifest)
        if "split_file_sha256" in yolo_record:
            _check_config_hash(yolo_record, "split_file_sha256", root / "manifests/split_v1.json")
        yolo_conf = yolo_record.get("conf") if config_path else DEFAULT_CONF
        if conf is not None:
            yolo_conf = conf
        if type(yolo_conf) not in (int, float) or not 0 <= yolo_conf <= 1:
            raise ValueError("Expected a YOLO confidence threshold between 0 and 1")
        if split == "test" or "weights_sha256" in yolo_record:
            _check_config_hash(yolo_record, "weights_sha256", weights)
        if split == "test":
            if config_path is not None:
                _check_e3_freeze(root, manifest, "yolo", config_path,
                                 {"conf": yolo_conf, "iou": 0.5, "device": "cpu"}, weights)
            if yolo_record.get("iou_threshold", IOU_THRESHOLD) != IOU_THRESHOLD:
                raise ValueError("YOLO validation iou_threshold disagrees with E1")
            if "val_metrics" in yolo_record:
                metrics = yolo_record["val_metrics"]
                if not isinstance(metrics, dict) or metrics.get("conf") != yolo_conf:
                    raise ValueError("YOLO conf disagrees with val_metrics")
        if yolo_fn is not None:
            detectors["yolo"] = lambda path, rgb: yolo_fn(path)
        else:
            if not weights.is_file():
                raise FileNotFoundError(f"Missing YOLO weights: {weights}")
            yolo = YoloDetector(weights, conf=yolo_conf)
            if split == "test":
                # A broken checkpoint invalidates the entire run, not just one sample.
                yolo._load()
            detectors["yolo"] = lambda path, rgb: yolo.predict_regions(rgb)

    predictions: dict[str, dict[Path, list[Region] | Exception]] = {name: {} for name in detectors}
    for record in records:
        path = record["image_path"]
        rgb = load_canonical_rgb(path)
        h, w = rgb.shape[:2]
        record["gt_boxes"] = load_yolo_boxes(record["label_path"], w, h)
        for name, detector in detectors.items():
            try:
                predictions[name][path] = detector(path, rgb)
            except Exception as exc:
                predictions[name][path] = exc.with_traceback(None)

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

    for det_name, results in predictions.items():
        def get_predictions(path: Path) -> list[Region]:
            result = results[path]
            if isinstance(result, Exception):
                raise result
            return result

        det_summary, det_rows, det_matches = evaluate_detector(
            records, get_predictions, detector_name=det_name, iou_threshold=IOU_THRESHOLD
        )
        summary["detectors"][det_name] = det_summary
        per_sample_by_det[det_name] = det_rows
        all_matches.extend(det_matches)
        if det_summary["incomplete"]:
            any_incomplete = True

    summary["incomplete"] = any_incomplete

    base_out = out_dir or (root / DEFAULT_OUT)
    if allow_overwrite:
        final_out = out_dir or (base_out / split)
        final_out.mkdir(parents=True, exist_ok=True)
    else:
        final_out = _common.unique_run_dir(base_out, split)
    summary["output_dir"] = str(final_out)

    with atomic_text_writer(final_out / "metrics.json") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    sample_fields = [
        "detector", "image_id", "owner", "path", "status", "error",
        "n_gt", "n_pred", "tp", "fp", "fn", "mean_iou", "has_failure",
    ]
    with atomic_text_writer(final_out / "per_sample.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=sample_fields)
        writer.writeheader()
        for det_name in detectors:
            for r in per_sample_by_det[det_name]:
                writer.writerow({k: r[k] for k in sample_fields})

    owner_fields = [
        "detector", "owner", "n_total", "n_evaluated", "n_errors", "coverage", "incomplete",
        "tp", "fp", "fn", "precision", "recall", "f1_supplementary", "mean_iou",
    ]
    with atomic_text_writer(final_out / "per_owner.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=owner_fields)
        writer.writeheader()
        for det_name, metrics in summary["detectors"].items():
            for owner, scores in metrics["by_owner"].items():
                writer.writerow({"detector": det_name, "owner": owner, **scores})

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

    split_file = root / "manifests/split_v1.json"
    _common.write_run_manifest(
        final_out, experiment="e1", split=split, argv=command[4:] if command else (), seed=None,
        inputs={
            "manifest": manifest,
            "split": split_file if split_file.is_file() else None,
            "weights": weights if "yolo" in detectors and weights.is_file() else None,
            "yolo_config": config_path if "yolo" in detectors else None,
            "classical_config": classical_config_path if "classical" in detectors else None,
            **{f"label/{record['image_id']}": record["label_path"] for record in records},
        },
        config={"detector_mode": detector_mode, "yolo_conf": yolo_conf,
                "classical_spec": classical_spec, "classical_params": classical_config,
                "iou_threshold": IOU_THRESHOLD, "max_overlays": max_overlays},
        extra={"incomplete": any_incomplete, "matching_rule": MATCHING_RULE,
               "overlay_selection_rule": OVERLAY_SELECTION_RULE,
               "packages": _common.package_versions(["ultralytics-opencv-headless", "pillow-heif"])},
    )

    fig_dir = final_out / "figures"
    fig_dir.mkdir(exist_ok=True)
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
    parser.add_argument("--classical-config", type=Path, help="Validation-frozen classical detector config")
    parser.add_argument("--out", type=Path, help="Base output directory for split-specific runs")
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, help="YOLO confidence override for development runs")
    parser.add_argument("--classical", default=DEFAULT_CLASSICAL_SPEC, help="module:func for classical detector")
    parser.add_argument("--detector", default="both", choices=("both", "yolo", "classical"))
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--check-labels", action="store_true", help="Validate YOLO label files and exit")
    parser.add_argument("--member", help="Limit --check-labels to one manifest member")
    args = parser.parse_args(argv)

    if args.check_labels:
        return check_labels(
            args.labels_dir or (args.root / DEFAULT_LABELS_DIR),
            manifest_path=args.manifest or (args.root / DEFAULT_MANIFEST),
            member=args.member,
        )
    if args.member is not None:
        parser.error("--member requires --check-labels")

    try:
        summary = run_e1(
            root=args.root,
            split=args.split,
            manifest_path=args.manifest,
            labels_dir=args.labels_dir,
            weights_path=args.weights,
            config_path=args.config,
            classical_config_path=args.classical_config,
            out_dir=args.out,
            conf=args.conf,
            classical_spec=args.classical,
            detector_mode=args.detector,
            allow_overwrite=args.allow_overwrite,
            command=["python", "-m", "blackglass.eval", "e1", *(argv if argv is not None else sys.argv[1:])],
        )
    except (OSError, ImportError, ValueError, RuntimeError, csv.Error) as exc:
        print(f"E1 BLOCKED: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0
