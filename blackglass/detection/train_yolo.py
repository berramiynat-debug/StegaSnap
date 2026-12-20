"""Train YOLO11n on BLACKGLASS dataset and select confidence threshold on validation (C2)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from blackglass.data.manifest import atomic_text_writer
from blackglass.detection.types import CLASSES, Region
from blackglass.detection.yolo import YoloDetector, _import_ultralytics, compute_sha256
from blackglass.eval.e1 import IOU_THRESHOLD, _load_records, evaluate_detector
from blackglass.eval._detectors import YOLO_CONFIG

DEFAULT_TRAIN_CFG = Path("configs/yolo_train.yaml")
DEFAULT_THRESHOLD_OUT = YOLO_CONFIG
CANDIDATE_CONFS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TRACKED_PACKAGES = ("numpy", "pillow", "ultralytics", "torch", "pyyaml")


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if (precision + recall) == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _git_revision() -> dict[str, Any]:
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


def collect_run_metadata(
    *,
    command: list[str] | None = None,
    manifest_path: Path | None = None,
    weights_path: Path | None = None,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Collect reproducibility metadata per BG-C1 §4 & C2."""
    versions: dict[str, str | None] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git": _git_revision(),
        "seed": seed,
        "packages": versions,
        "manifest_sha256": compute_sha256(manifest_path) if manifest_path and manifest_path.exists() else None,
        "weights_sha256": compute_sha256(weights_path) if weights_path and weights_path.exists() else None,
        "command": command if command is not None else sys.argv,
    }


def select_confidence_threshold(
    val_records: list[dict[str, Any]],
    predict_low_conf: Any,
    candidates: tuple[float, ...] = CANDIDATE_CONFS,
    iou_threshold: float = IOU_THRESHOLD,
) -> dict[str, Any]:
    """Sweep confidence thresholds on validation predictions and maximize macro F1 (C2).

    Deterministic tie-breaking rule:
    1. Highest macro F1 across classes with defined F1 (0.0 if none defined).
    2. Highest overall precision (0.0 if undefined).
    3. Highest confidence threshold (more conservative).
    """
    cached_preds: dict[str, list[Region]] = {
        rec["image_id"]: predict_low_conf(rec["image_path"]) for rec in val_records
    }
    path_to_id = {rec["image_path"]: rec["image_id"] for rec in val_records}

    best: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None
    sweep: list[dict[str, Any]] = []

    for conf in candidates:
        def _filtered(path: Path, *, _conf: float = conf) -> list[Region]:
            img_id = path_to_id.get(path)
            if img_id is None:
                return []
            return [
                d for d in cached_preds[img_id]
                if d.confidence is not None and d.confidence >= _conf
            ]

        summary, _rows, _matches = evaluate_detector(
            val_records, _filtered, detector_name="yolo", iou_threshold=iou_threshold
        )
        overall = summary["overall"]
        per_class_f1: dict[str, float | None] = {}
        defined_f1s: list[float] = []
        for cls in CLASSES:
            c = summary["by_class"][cls]
            cf1 = _f1(c["precision"], c["recall"])
            per_class_f1[cls] = round(cf1, 4) if cf1 is not None else None
            if cf1 is not None:
                defined_f1s.append(cf1)

        macro_f1 = (sum(defined_f1s) / len(defined_f1s)) if defined_f1s else 0.0
        overall_f1 = _f1(overall["precision"], overall["recall"])
        entry = {
            "conf": conf,
            "macro_f1": round(macro_f1, 4),
            "overall_f1": round(overall_f1, 4) if overall_f1 is not None else None,
            "per_class_f1": per_class_f1,
            "precision": overall["precision"],
            "recall": overall["recall"],
            "mean_iou": overall["mean_iou"],
        }
        sweep.append(entry)
        sort_key = (
            entry["macro_f1"],
            overall["precision"] if overall["precision"] is not None else 0.0,
            conf,
        )
        if best_key is None or sort_key > best_key:
            best_key = sort_key
            best = entry

    assert best is not None
    return {
        "conf": best["conf"],
        "selected_on": "val",
        "criterion": "macro_f1",
        "tie_break": "higher_overall_precision_then_higher_conf",
        "iou_threshold": iou_threshold,
        "val_metrics": best,
        "sweep": sweep,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def train_yolo(
    *,
    config_path: Path = DEFAULT_TRAIN_CFG,
    device: str | None = None,
    project: str = "runs/detect",
    name: str = "blackglass_yolo11n",
) -> Path:
    """Fine-tune YOLO11n using Ultralytics and save reproducibility metadata."""
    import yaml  # type: ignore[import-untyped]

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    YOLO = _import_ultralytics()
    model = YOLO(cfg["model"])

    train_kwargs: dict[str, Any] = {
        "data": cfg["data"],
        "imgsz": cfg.get("imgsz", 640),
        "epochs": cfg.get("epochs", 100),
        "patience": cfg.get("patience", 20),
        "batch": cfg.get("batch", 16),
        "seed": cfg.get("seed", 42),
        "deterministic": cfg.get("deterministic", True),
        "box": cfg.get("box", 7.5),
        "cls": cfg.get("cls", 0.5),
        "dfl": cfg.get("dfl", 1.5),
        "project": project,
        "name": name,
    }
    if device is not None:
        train_kwargs["device"] = device

    results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", Path(project) / name))
    best_pt = save_dir / "weights" / "best.pt"

    meta = collect_run_metadata(
        manifest_path=Path("manifests/dataset_manifest.csv"),
        weights_path=best_pt,
        seed=cfg.get("seed", 42),
    )
    meta["train_config"] = cfg
    meta["device"] = device
    with atomic_text_writer(save_dir / "run_metadata.json") as stream:
        json.dump(meta, stream, indent=2)
        stream.write("\n")

    return best_pt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m blackglass.detection.train_yolo")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Fine-tune YOLO11n (run on Colab GPU)")
    p_train.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CFG)
    p_train.add_argument("--device", default=None, help="e.g. '0' for GPU or 'cpu'")
    p_train.add_argument("--project", default="runs/detect")
    p_train.add_argument("--name", default="blackglass_yolo11n")

    p_thresh = sub.add_parser("select-threshold", help="Select confidence threshold on val split")
    p_thresh.add_argument("--root", type=Path, default=Path("."))
    p_thresh.add_argument("--weights", type=Path, default=Path("weights/yolo11n_blackglass.pt"))
    p_thresh.add_argument("--labels-dir", type=Path, default=None)
    p_thresh.add_argument("--out", type=Path, default=DEFAULT_THRESHOLD_OUT)

    args = parser.parse_args(argv)

    if args.command == "train":
        best_pt = train_yolo(
            config_path=args.config,
            device=args.device,
            project=args.project,
            name=args.name,
        )
        print(f"Training complete. Best weights: {best_pt}")
        return 0

    if args.command == "select-threshold":
        manifest = args.root / "manifests" / "dataset_manifest.csv"
        split_file = args.root / "manifests" / "split_v1.json"
        out_path = args.root / args.out
        if out_path.exists() or not split_file.is_file():
            print("BLOCKED: existing threshold record or missing frozen split", file=sys.stderr)
            return 1
        weights = args.root / args.weights
        labels_dir = args.labels_dir or (args.root / "data" / "labels")
        records = _load_records(args.root, manifest, labels_dir, split="val")
        if not records:
            print("No validation photos found in manifest.", file=sys.stderr)
            return 2
        detector = YoloDetector(weights, conf=min(CANDIDATE_CONFS), device="cpu")
        result = select_confidence_threshold(records, detector.predict)
        result["weights_sha256"] = compute_sha256(weights)
        result["manifest_sha256"] = compute_sha256(manifest)
        result["split_file_sha256"] = compute_sha256(split_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(f"Selected conf={result['conf']} (macro_f1={result['val_metrics']['macro_f1']}) on val -> {out_path}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
