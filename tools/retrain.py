"""Rebuild a distinct candidate on the frozen train/val split. No test inference."""
from pathlib import Path
import argparse
import csv
import json
import os
import time

import yaml

from blackglass.detection.train_yolo import collect_run_metadata
from blackglass.detection.yolo import compute_sha256

BASE = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
MANIFEST = Path("manifests/dataset_manifest.csv")
DATA = Path("data/yolo_dataset")


def check_data():
    info = json.loads((DATA / "dataset_info.json").read_text(encoding="utf-8"))
    frozen = json.loads(Path("configs/validation-selected/yolo_threshold.json").read_text())
    if not (compute_sha256(MANIFEST) == info["manifest_sha256"] == frozen["manifest_sha256"]
            and compute_sha256(Path("manifests/split_v1.json")) == frozen["split_file_sha256"]):
        raise ValueError("The prepared dataset does not match split v1.")
    derived = {item["source_path"]: item for item in info["derived_images"]}
    with MANIFEST.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for split, count in [("train", 124), ("val", 24)]:
        expected = set()
        for row in rows:
            if row["kind"] != "photo" or row["split"] != split:
                continue
            image = DATA / "images" / split / Path(row["path"]).name
            digest = row["sha256"]
            if row["path"] in derived:
                item = derived[row["path"]]
                if item["source_sha256"] != digest:
                    raise ValueError(row["path"])
                image, digest = image.with_suffix(".png"), item["derived_sha256"]
            expected.add(image)
            label = image.with_suffix(".txt").name
            if (compute_sha256(image) != digest or (DATA / "labels" / split / label).read_bytes()
                    != (Path("data/labels") / label).read_bytes()):
                raise ValueError(f"Changed input for {image}")
        if len(expected) != count or set((DATA / "images" / split).iterdir()) != expected:
            raise ValueError(f"Unexpected image list in {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-budget", action="store_true",
                        help="Train the second candidate for all 100 epochs without early stopping")
    args = parser.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_CONFIG_DIR"] = str(Path(".cache/ultralytics").resolve())
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training environment required")
    base = Path("weights/yolo11n.pt")
    if compute_sha256(base) != BASE:
        raise ValueError("Unexpected YOLO11n initialization")
    check_data()
    cfg = yaml.safe_load(Path("configs/yolo_train.yaml").read_text())
    data = yaml.safe_load(Path(cfg.pop("data")).read_text())
    data["path"] = DATA.resolve().as_posix()
    data.pop("test")
    dataset = DATA / "train_val.yaml"
    dataset.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    cfg.pop("model")
    cfg.pop("inference")
    cfg.update(data=dataset.resolve().as_posix(), device=0, workers=0, cache="ram",
               amp=False, project=Path("runs/detect").resolve().as_posix(), name="solo_v1")
    if args.full_budget:
        cfg.update(name="solo_v2", patience=0)
    meta = collect_run_metadata(manifest_path=MANIFEST, seed=cfg["seed"],
                                command=["python", "-m", "tools.retrain"]
                                + (["--full-budget"] if args.full_budget else []))
    meta.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                initialization_sha256=BASE, split_sha256=compute_sha256(Path("manifests/split_v1.json")),
                training={k: v for k, v in cfg.items() if k not in ("project", "data")},
                trainer_sha256=compute_sha256(Path(__file__)))
    print(meta, flush=True)
    model = YOLO(str(base))
    start = time.perf_counter()
    result = model.train(**cfg)
    out = Path(result.save_dir)
    best = out / "weights/best.pt"
    meta.update(elapsed_s=time.perf_counter() - start, weights_sha256=compute_sha256(best))
    with (out / "solo_metadata.json").open("x", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Candidate: {best}, SHA-256 {meta['weights_sha256']}")


if __name__ == "__main__":
    main()
