"""Shared E1/E3 detector selection. Only the owning validation records supply settings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from blackglass.detection import classical, yolo
from blackglass.eval._common import file_sha256

YOLO_CONFIG = Path("configs/validation-selected/yolo_threshold.json")
SOLO_CONFIG = Path("configs/validation-selected/yolo_solo_v2.json")
E3_CONFIG = Path("configs/validation-selected/e3.json")
CONFIGS = {"yolo": YOLO_CONFIG, "classical": classical.DEFAULT_CONFIG_PATH}


@dataclass(frozen=True)
class SelectedDetector:
    backend: str
    params: dict
    paths: dict[str, Path]
    hashes: dict[str, str]

    def check_unchanged(self):
        for key, path in self.paths.items():
            if file_sha256(path) != self.hashes[key]:
                raise ValueError(f"{key} changed during evaluation")

    def predictor(self):
        if self.backend == "classical":
            return partial(classical.detect, backend="classical", config=self.params.copy())
        return yolo.YoloDetector(weights_path=self.paths["weights"], conf=self.params["conf"],
                                 iou=self.params["iou"], device=self.params["device"]).predict


def _probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _yolo_params(record, hashes):
    sweep = record.get("sweep")
    if (record.get("weights_sha256") != hashes["weights"] or record.get("iou_threshold") != 0.5
            or record.get("criterion") != "macro_f1" or not _probability(record.get("conf"))
            or not isinstance(sweep, list) or not sweep):
        raise ValueError("invalid YOLO validation evidence or weights SHA-256")
    for trial in sweep:
        if (not isinstance(trial, dict) or not _probability(trial.get("conf"))
                or not _probability(trial.get("macro_f1"))
                or "precision" not in trial
                or (trial["precision"] is not None and not _probability(trial["precision"]))):
            raise ValueError("invalid YOLO validation sweep")
    best = max(sweep, key=lambda t: (t["macro_f1"], t["precision"] or 0, t["conf"]))
    if record.get("val_metrics") != best or record["conf"] != best["conf"]:
        raise ValueError("YOLO confidence disagrees with validation sweep")
    # Cemre's threshold sweep uses YoloDetector's CPU / NMS defaults. The matching
    # IoU threshold in the record is an evaluation parameter, separate from NMS.
    params = {"conf": record["conf"], "iou": 0.5, "device": "cpu"}
    if any(record.get(k, v) != v for k, v in params.items()):
        raise ValueError("YOLO inference settings disagree with validation")
    return params


def _classical_params(record, hashes):
    if (record.get("schema_version") != classical.CONFIG_RECORD_SCHEMA
            or record.get("split_file_sha256") != hashes["split"]
            or record.get("objective") != "macro_f1" or not isinstance(record.get("params"), dict)
            or set(record["params"]) != classical.CONFIG_KEYS):
        raise ValueError("incomplete classical validation record or wrong split")
    params = classical.resolve_config(record)
    digest = classical.config_sha256(params)
    trials, metrics = record.get("trials"), record.get("metrics")
    if (digest != record.get("config_sha256") or not isinstance(trials, list)
            or not isinstance(metrics, dict) or not _probability(metrics.get("macro_f1"))
            or {**metrics, "config_sha256": digest} not in trials):
        raise ValueError("classical params disagree with validation evidence")

    def rank(trial):
        f1, iou, boxes = trial["macro_f1"], trial["mean_iou"], trial["predicted_boxes"]
        if (not _probability(f1) or (iou is not None and not _probability(iou))
                or type(boxes) is not int or boxes < 0):
            raise ValueError("invalid classical validation trial")
        return f1, iou if iou is not None else -1, -boxes

    # Deniz's record retains only the digest for each losing candidate. The final
    # lexicographic tie-break cannot be replayed without those parameter mappings.
    if rank(metrics) != max(map(rank, trials)):
        raise ValueError("classical settings lost the recorded validation comparison")
    return params


def check_e3_freeze(root: Path, selected: dict[str, SelectedDetector]):
    """E1 can run independently. If E3 is frozen, enforce identical shared inputs."""
    path = root / E3_CONFIG
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
        detector = selected.get(config["backend"])
        if detector is None:
            return
        if (config["selected_on"] != "val"
                or any(config["frozen_inputs"][k] != v for k, v in detector.hashes.items())
                or any(config["detector"][k] != v for k, v in detector.params.items())):
            raise ValueError("E1 detector settings or hashes differ from the E3 freeze")


def selected_detector(root: Path, manifest: Path, backend: str, *, weights: Path | None = None,
                      requested: dict | None = None, solo_v2: bool = False) -> SelectedDetector:
    """Validate the original record, including provenance, before constructing a detector."""
    paths = {"manifest": manifest, "split": root / "manifests/split_v1.json",
             "detector_config": root / (SOLO_CONFIG if solo_v2 else CONFIGS[backend])}
    if solo_v2 and (backend != "yolo" or weights != (root / "weights/yolo11n_solo_v2.pt").resolve()):
        raise ValueError("E3 v2 requires the separately validated solo checkpoint")
    if backend == "yolo":
        paths["weights"] = (weights or root / yolo.DEFAULT_WEIGHTS).resolve()
        if not paths["weights"].is_file() or not paths["weights"].stat().st_size:
            raise ValueError(f"missing or empty YOLO weights: {paths['weights']}")
    hashes = {k: file_sha256(p) for k, p in paths.items()}
    record = json.loads(paths["detector_config"].read_text(encoding="utf-8-sig"))
    if (not isinstance(record, dict) or record.get("selected_on") != "val"
            or record.get("manifest_sha256") != hashes["manifest"]
            or record.get("split_file_sha256", hashes["split"]) != hashes["split"]):
        raise ValueError(f"{backend} requires a validation record for this manifest and split")
    if backend == "yolo":
        params = _yolo_params(record, hashes)
    else:
        params = _classical_params(record, hashes)
    # Optional policy fields are assertions only. Never merge an override over validation.
    for key, value in (requested or {}).items():
        if key not in params or isinstance(value, bool) or value != params[key]:
            raise ValueError(f"{backend} detector setting {key} disagrees with validation")
    return SelectedDetector(backend, params, paths, hashes)
