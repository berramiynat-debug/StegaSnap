"""CPU smoke tests for Cemre's detection package and E1 evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from blackglass.data.manifest import COLUMNS
from blackglass.detection.dataset import prepare_yolo_dataset
from blackglass.detection.labels import load_yolo_boxes, validate_yolo_label_file
from blackglass.detection.train_yolo import select_confidence_threshold
from blackglass.detection.types import Detection
from blackglass.detection.yolo import YoloDetector
from blackglass.eval import e1


def test_iou_and_one_to_one_matching() -> None:
    gt = [
        Detection(bbox=(10.0, 10.0, 110.0, 110.0), class_name="screen", class_id=0, confidence=1.0),
        Detection(bbox=(200.0, 200.0, 300.0, 300.0), class_name="paper_document", class_id=1, confidence=1.0),
    ]
    preds = [
        # High-conf match for screen
        Detection(bbox=(10.0, 10.0, 110.0, 110.0), class_name="screen", class_id=0, confidence=0.95),
        # Duplicate box for same screen -> must be FP under one-to-one matching
        Detection(bbox=(12.0, 12.0, 108.0, 108.0), class_name="screen", class_id=0, confidence=0.80),
        # Wrong class on paper_document -> must be FP and leave paper_document as FN
        Detection(bbox=(200.0, 200.0, 300.0, 300.0), class_name="screen", class_id=0, confidence=0.90),
    ]
    matches, fps, fns = e1.match_detections(preds, gt, iou_threshold=0.5)
    assert len(matches) == 1
    assert matches[0][2] == pytest.approx(1.0)
    assert len(fps) == 2
    assert len(fns) == 1
    assert fns[0].class_name == "paper_document"


def test_yolo_label_validation_and_loading(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    good.write_text("0 0.5 0.5 0.4 0.2\n1 0.25 0.25 0.1 0.1\n", encoding="utf-8")
    assert validate_yolo_label_file(good) == []
    boxes = load_yolo_boxes(good, width=1000, height=500)
    assert len(boxes) == 2
    assert boxes[0].class_name == "screen"
    assert boxes[0].bbox == pytest.approx((300.0, 200.0, 700.0, 300.0))
    assert boxes[1].class_name == "paper_document"

    bad = tmp_path / "bad.txt"
    bad.write_text("9 1.5 0.5 0.0 0.2\n", encoding="utf-8")
    errs = validate_yolo_label_file(bad)
    assert len(errs) >= 2


def test_yolo_detector_missing_weights_raises(tmp_path: Path) -> None:
    det = YoloDetector(weights_path=tmp_path / "nonexistent.pt")
    with pytest.raises(FileNotFoundError):
        det.predict(tmp_path / "img.jpg")


def test_e1_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    # Create synthetic photo and screenshot; E1 must only evaluate the photo.
    photos_dir = tmp_path / "data" / "raw" / "photos"
    screens_dir = tmp_path / "data" / "templates" / "screens"
    labels_dir = tmp_path / "data" / "labels"
    manifests_dir = tmp_path / "manifests"
    photos_dir.mkdir(parents=True)
    screens_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    manifests_dir.mkdir(parents=True)

    photo_path = photos_dir / "invoice_001__cemre__01.jpg"
    screen_path = screens_dir / "email_view_003.png"
    Image.new("RGB", (400, 300), color=(200, 200, 200)).save(photo_path)
    Image.new("RGB", (400, 300), color=(240, 240, 240)).save(screen_path)

    # GT: paper_document centered at (0.5, 0.5), size (0.5, 0.5) -> [100, 75, 300, 225]
    (labels_dir / "invoice_001__cemre__01.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    manifest_path = manifests_dir / "dataset_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "image_id": "photo_111111111111",
                "path": "data/raw/photos/invoice_001__cemre__01.jpg",
                "kind": "photo",
                "template_id": "invoice_001",
                "template_type": "invoice",
                "capture_group": "invoice_001",
                "member": "cemre",
                "source": "team-own",
                "licence": "team-own",
                "width": "400",
                "height": "300",
                "sha256": "a" * 64,
                "gt_path": "",
                "split": "test",
            }
        )
        writer.writerow(
            {
                "image_id": "screenshot_222222222222",
                "path": "data/templates/screens/email_view_003.png",
                "kind": "screenshot",
                "template_id": "email_view_003",
                "template_type": "email_view",
                "capture_group": "email_view_003",
                "member": "generator",
                "source": "generated",
                "licence": "generated",
                "width": "400",
                "height": "300",
                "sha256": "b" * 64,
                "gt_path": "",
                "split": "test",
            }
        )

    def mock_classical(_path: Path) -> list[Detection]:
        return [Detection(bbox=(100.0, 75.0, 300.0, 225.0), class_name="paper_document", class_id=1, confidence=1.0)]

    def mock_yolo(_path: Path) -> list[Detection]:
        # Slightly shifted box (IoU > 0.5) + 1 false positive
        return [
            Detection(bbox=(110.0, 75.0, 310.0, 225.0), class_name="paper_document", class_id=1, confidence=0.9),
            Detection(bbox=(10.0, 10.0, 50.0, 50.0), class_name="screen", class_id=0, confidence=0.6),
        ]

    summary = e1.run_e1(
        root=tmp_path,
        split="test",
        classical_fn=mock_classical,
        yolo_fn=mock_yolo,
    )
    assert summary["n_photos"] == 1
    assert summary["detectors"]["classical"]["overall"]["precision"] == 1.0
    assert summary["detectors"]["classical"]["overall"]["recall"] == 1.0
    assert summary["detectors"]["yolo"]["overall"]["precision"] == 0.5
    assert summary["detectors"]["yolo"]["overall"]["recall"] == 1.0

    metrics_file = tmp_path / "results" / "e1" / "test" / "metrics.json"
    csv_file = tmp_path / "results" / "e1" / "test" / "per_image_metrics.csv"
    overlay_file = tmp_path / "results" / "e1" / "test" / "figures" / "overlays" / "photo_111111111111.png"
    assert metrics_file.exists()
    assert csv_file.exists()
    assert overlay_file.exists()
    loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded["split"] == "test"

    assert e1.main(["--check-labels", "--labels-dir", str(labels_dir)]) == 0


def test_prepare_yolo_dataset_excludes_screenshots(tmp_path: Path) -> None:
    photos_dir = tmp_path / "data" / "raw" / "photos"
    screens_dir = tmp_path / "data" / "templates" / "screens"
    labels_dir = tmp_path / "data" / "labels"
    manifests_dir = tmp_path / "manifests"
    photos_dir.mkdir(parents=True)
    screens_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)
    manifests_dir.mkdir(parents=True)

    Image.new("RGB", (200, 200)).save(photos_dir / "invoice_001__cemre__01.jpg")
    Image.new("RGB", (200, 200)).save(screens_dir / "email_view_003.png")
    (labels_dir / "invoice_001__cemre__01.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    with (manifests_dir / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerow({
            "image_id": "photo_1", "path": "data/raw/photos/invoice_001__cemre__01.jpg",
            "kind": "photo", "template_id": "invoice_001", "template_type": "invoice",
            "capture_group": "invoice_001", "member": "cemre", "source": "team-own",
            "licence": "team-own", "width": "200", "height": "200",
            "sha256": "a" * 64, "gt_path": "", "split": "train",
        })
        writer.writerow({
            "image_id": "screen_1", "path": "data/templates/screens/email_view_003.png",
            "kind": "screenshot", "template_id": "email_view_003", "template_type": "email_view",
            "capture_group": "email_view_003", "member": "generator", "source": "generated",
            "licence": "generated", "width": "200", "height": "200",
            "sha256": "b" * 64, "gt_path": "", "split": "train",
        })

    counts = prepare_yolo_dataset(root=tmp_path)
    assert counts == {"train": 1, "val": 0, "test": 0}
    assert (tmp_path / "data" / "yolo_dataset" / "images" / "train" / "invoice_001__cemre__01.jpg").exists()
    assert (tmp_path / "data" / "yolo_dataset" / "labels" / "train" / "invoice_001__cemre__01.txt").exists()


def test_select_confidence_threshold(tmp_path: Path) -> None:
    img = tmp_path / "val.jpg"
    Image.new("RGB", (200, 200)).save(img)
    records = [{
        "image_id": "photo_val",
        "rel_path": "val.jpg",
        "image_path": img,
        "gt_boxes": [Detection(bbox=(20.0, 20.0, 120.0, 120.0), class_name="screen", class_id=0, confidence=1.0)],
    }]

    def mock_predict(_path: Path) -> list[Detection]:
        return [
            Detection(bbox=(20.0, 20.0, 120.0, 120.0), class_name="screen", class_id=0, confidence=0.65),
            Detection(bbox=(150.0, 150.0, 190.0, 190.0), class_name="paper_document", class_id=1, confidence=0.20),
        ]

    res = select_confidence_threshold(records, mock_predict, candidates=(0.15, 0.40, 0.60))
    assert res["conf"] in (0.40, 0.60)
    assert res["val_metrics"]["f1"] == pytest.approx(1.0)

