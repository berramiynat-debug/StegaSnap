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
from blackglass.detection.types import Region
from blackglass.detection.yolo import YoloDetector, _import_ultralytics, compute_sha256
from blackglass.eval.e1 import DEFAULT_YOLO_CONFIG, IOU_THRESHOLD, _f1, _load_records, evaluate_detector

DEFAULT_TRAIN_CFG = Path("configs/yolo_train.yaml")
DEFAULT_THRESHOLD_OUT = DEFAULT_YOLO_CONFIG
CANDIDATE_CONFS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TRACKED_PACKAGES = ("numpy", "pillow", "ultralytics", "ultralytics-opencv-headless", "torch", "pyyaml")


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
        per_class_f1 = {
            cls: _f1(c["tp"], c["fp"], c["fn"]) for cls, c in summary["by_class"].items()
        }
        defined_f1s = [v for v in per_class_f1.values() if v is not None]
        macro_f1 = sum(defined_f1s) / len(defined_f1s) if defined_f1s else 0.0
        tp, fp, fn = overall["tp"], overall["fp"], overall["fn"]
        # E1 reports rounded precision, so derive both selection keys from counts.
        sort_key = (macro_f1, tp / (tp + fp) if tp + fp else 0.0, conf)
        entry = {
            "conf": conf,
            "macro_f1": macro_f1,
            "overall_f1": _f1(tp, fp, fn),
            "per_class_f1": per_class_f1,
            "precision": overall["precision"],
            "recall": overall["recall"],
            "mean_iou": overall["mean_iou"],
        }
        sweep.append(entry)
        if best_key is None or sort_key > best_key:
            best_key = sort_key
            best = entry

    if best is None:
        raise ValueError("At least one confidence threshold is required")
    for entry in sweep:
        entry["macro_f1"] = round(entry["macro_f1"], 4)
        if entry["overall_f1"] is not None:
            entry["overall_f1"] = round(entry["overall_f1"], 4)
        entry["per_class_f1"] = {
            cls: round(v, 4) if v is not None else None for cls, v in entry["per_class_f1"].items()
        }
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
        split_file = args.root / "manifests/split_v1.json"
        weights = args.root / args.weights
        out_path = args.root / args.out
        if out_path.exists():
            print(f"BLOCKED: threshold already exists: {out_path}", file=sys.stderr)
            return 1
        for path in (manifest, split_file, weights):
            if not path.is_file() or not path.stat().st_size:
                print(f"BLOCKED: missing or empty input: {path}", file=sys.stderr)
                return 1
        labels_dir = args.root / (args.labels_dir or Path("data/labels"))
        inputs = {"weights_sha256": weights, "manifest_sha256": manifest, "split_file_sha256": split_file}
        hashes = {key: compute_sha256(path) for key, path in inputs.items()}
        records = _load_records(args.root, manifest, labels_dir, split="val")
        if not records:
            print("No validation photos found in manifest.", file=sys.stderr)
            return 2
        detector = YoloDetector(weights, conf=min(CANDIDATE_CONFS), device="cpu")
        result = select_confidence_threshold(records, detector.predict)
        if any(not path.is_file() or compute_sha256(path) != hashes[key] for key, path in inputs.items()):
            print("BLOCKED: input changed during threshold selection", file=sys.stderr)
            return 1
        result.update(hashes)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with out_path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(result, indent=2) + "\n")
        except FileExistsError:
            print(f"BLOCKED: threshold already exists: {out_path}", file=sys.stderr)
            return 1
        print(f"Selected conf={result['conf']} (macro_f1={result['val_metrics']['macro_f1']}) on val -> {out_path}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
