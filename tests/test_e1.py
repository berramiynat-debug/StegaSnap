"""Comprehensive CPU tests for Cemre's work package (BG-C1 / C1 / C2 / C3)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from blackglass.data.manifest import COLUMNS, write_manifest
from blackglass.detection import train_yolo
from blackglass.detection.dataset import prepare_yolo_dataset
from blackglass.detection.labels import (
    canonical_box_to_yolo,
    load_yolo_boxes,
    qa_annotations,
    render_label_overlay,
    validate_yolo_label_file,
    yolo_to_canonical_box,
)
from blackglass.detection.train_yolo import select_confidence_threshold
from blackglass.detection.types import Region, canonicalize_box, validate_canonical_box
from blackglass.detection.yolo import YoloDetector, compute_sha256, detect, load_canonical_rgb, parse_ultralytics_results
from blackglass.eval import e1


def test_canonical_box_floor_ceil_clip_and_invalid() -> None:
    assert canonicalize_box((1.9, 2.8, 10.1, 20.2), width=100, height=50) == (1, 2, 11, 21)
    assert canonicalize_box((-5.0, -3.0, 120.0, 60.0), width=100, height=50) == (0, 0, 100, 50)
    # Degenerate or fully out-of-bounds
    assert canonicalize_box((10.0, 10.0, 10.0, 20.0), width=100, height=50) is None
    assert canonicalize_box((150.0, 10.0, 200.0, 20.0), width=100, height=50) is None
    with pytest.raises(ValueError):
        canonicalize_box((float("nan"), 0.0, 10.0, 10.0), width=100, height=50)
    with pytest.raises(ValueError):
        validate_canonical_box((0, 0, 101, 50), width=100, height=50)


def test_load_canonical_rgb_rejects_alpha_and_bad_dtype() -> None:
    rgba = Image.new("RGBA", (20, 10), (255, 0, 0, 128))
    with pytest.raises(ValueError, match="alpha"):
        load_canonical_rgb(rgba)
    bad_arr = np.zeros((10, 20, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="uint8"):
        load_canonical_rgb(bad_arr)
    good_arr = np.zeros((10, 20, 3), dtype=np.uint8)
    assert load_canonical_rgb(good_arr).shape == (10, 20, 3)


def test_mocked_ultralytics_parsing_nonsquare_and_deterministic_ids() -> None:
    class _FakeTensor:
        def __init__(self, data: list[list[float]] | list[float]) -> None:
            self._data = data

        def tolist(self) -> list[list[float]] | list[float]:
            return self._data

    boxes = SimpleNamespace(
        xyxy=_FakeTensor([[10.2, 5.8, 100.1, 80.3], [200.0, 20.0, 399.9, 199.4]]),
        cls=_FakeTensor([1.0, 0.0]),
        conf=_FakeTensor([0.55, 0.90]),
    )
    fake_results = [SimpleNamespace(boxes=boxes)]
    regions = parse_ultralytics_results(fake_results, width=400, height=200)
    assert len(regions) == 2
    assert regions[0].id == "yolo_000"
    assert regions[0].label == "screen"
    assert regions[0].confidence == pytest.approx(0.90)
    assert regions[0].box == (200, 20, 400, 200)
    assert regions[1].id == "yolo_001"
    assert regions[1].label == "paper_document"
    assert regions[1].box == (10, 5, 101, 81)
    assert parse_ultralytics_results([SimpleNamespace(boxes=None)], width=400, height=200) == []


def test_yolo_detector_errors_and_backend_validation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        YoloDetector(weights_path=tmp_path / "missing.pt").predict(np.zeros((20, 20, 3), dtype=np.uint8))

    empty_pt = tmp_path / "empty.pt"
    empty_pt.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        YoloDetector(weights_path=empty_pt).predict(np.zeros((20, 20, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="Unsupported backend"):
        detect(np.zeros((20, 20, 3), dtype=np.uint8), backend="classical")


def test_round_trip_yolo_and_canonical_box() -> None:
    box = (100, 50, 300, 250)
    cx, cy, w, h = canonical_box_to_yolo(box, width=800, height=400)
    recovered = yolo_to_canonical_box(cx, cy, w, h, width=800, height=400)
    assert recovered == box


def test_matching_exact_threshold_wrong_class_duplicates_and_ties() -> None:
    # Exact IoU = 0.5: GT [0,0,100,100] (area 10000), pred [50,0,150,100] (inter 5000, union 15000 -> 0.333)
    # Better: GT [0,0,100,100], pred [0,0,50,100] (inter 5000, union 10000 -> exact IoU = 0.5)
    gt = [
        Region(id="gt_0", box=(0, 0, 100, 100), label="screen", confidence=None),
        Region(id="gt_1", box=(200, 0, 300, 100), label="paper_document", confidence=None),
    ]
    preds = [
        Region(id="p_b", box=(0, 0, 50, 100), label="screen", confidence=0.8),
        Region(id="p_a", box=(0, 0, 50, 100), label="screen", confidence=0.6),  # tie IoU=0.5 -> p_a wins by ID
        Region(id="p_wrong_cls", box=(200, 0, 300, 100), label="screen", confidence=0.99),
    ]
    matches, fps, fns = e1.match_detections(preds, gt, iou_threshold=0.5)
    assert len(matches) == 1
    assert matches[0][0].id == "p_a"
    assert matches[0][2] == pytest.approx(0.5)
    assert {fp.id for fp in fps} == {"p_b", "p_wrong_cls"}
    assert {fn.id for fn in fns} == {"gt_1"}

    # Empty GT and empty preds
    m2, fp2, fn2 = e1.match_detections([], [])
    assert m2 == [] and fp2 == [] and fn2 == []


def test_label_qa_checks_all_c1_rules(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    photos_dir = tmp_path / "photos"
    labels_dir.mkdir()
    photos_dir.mkdir()

    (labels_dir / "dup.txt").write_text("0 0.5 0.5 0.4 0.4\n0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    (labels_dir / "bad.txt").write_text("9 1.5 0.5 0.0 0.2\n", encoding="utf-8")
    (labels_dir / "good.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    Image.new("RGB", (50, 50)).save(photos_dir / "good.jpg")
    Image.new("RGB", (50, 50)).save(photos_dir / "missing_lbl.jpg")

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        for idx, split in enumerate(("train", "test")):
            writer.writerow({
                "image_id": f"p_{idx}", "path": f"photos/p_{idx}.jpg", "kind": "photo",
                "template_id": "t1", "template_type": "invoice", "capture_group": "leak_group",
                "member": "cemre", "source": "team-own", "licence": "team-own",
                "width": "50", "height": "50", "sha256": "a" * 64, "gt_path": "", "split": split,
            })

    report = qa_annotations(labels_dir, photos_dir=photos_dir, manifest_path=manifest_path)
    assert report["status"] == "failed"
    joined = "\n".join(report["errors"])
    assert "duplicate annotation box" in joined
    assert "class_id 9 out of range" in joined
    assert "outside [0, 1]" in joined
    assert "missing label for photo stem: missing_lbl" in joined
    assert "capture_group leakage" in joined
    assert "duplicate sha256" in joined


def test_manifest_qa_counts_photos_without_raw_files_and_scopes_member(tmp_path, capsys):
    labels = tmp_path / e1.DEFAULT_LABELS_DIR
    labels.mkdir(parents=True)
    rows = [
        {"path": f"photos/p{i}.HEIC", "kind": "photo", "member": "caglar" if i < 36 else "cemre"}
        for i in range(172)
    ]
    rows.append({"path": "screens/template.png", "kind": "screenshot", "member": "cemre"})
    write_manifest(tmp_path / e1.DEFAULT_MANIFEST, rows)
    for i in range(36):
        (labels / f"p{i}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    args = ["--root", str(tmp_path), "--check-labels"]
    assert e1.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed" and report["scope"] == "manifest"
    assert (report["n_expected"], report["n_label_files"], report["n_missing"]) == (172, 36, 136)
    assert set(report["missing_stems"]) == {f"p{i}" for i in range(36, 172)}
    assert len(report["errors"]) == 136

    (labels / "p36.txt").write_text("0 nan 0.5 0.1 0.1\n")
    (labels / "orphan.txt").write_text("1 0.5 0.5 0.1 0.1\n")
    assert e1.main(args + ["--member", "caglar"]) == 0
    partial = json.loads(capsys.readouterr().out)
    assert (partial["scope"], partial["member"], partial["n_expected"]) == ("member", "caglar", 36)
    assert partial["n_missing"] == 0 and partial["n_label_files"] == 36
    assert e1.main(args + ["--member", "unknown"]) == 1
    capsys.readouterr()
    assert e1.main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["orphan_stems"] == ["orphan"]
    assert "non-finite coordinates" in str(report["errors"])


def test_manifest_qa_rejects_missing_manifest_and_ambiguous_stems(tmp_path):
    manifest = tmp_path / "missing.csv"
    assert qa_annotations(tmp_path, manifest_path=manifest)["status"] == "failed"
    write_manifest(manifest, [{"path": name, "kind": "photo"} for name in ("x.jpg", "x.HEIC")])
    (tmp_path / "x.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    report = qa_annotations(tmp_path, manifest_path=manifest)
    assert report["status"] == "failed" and "duplicate photo stem" in str(report["errors"])


def _frozen_configs(root: Path) -> None:
    common = {"selected_on": "val", "manifest_sha256": compute_sha256(root / e1.DEFAULT_MANIFEST)}
    weights = root / e1.DEFAULT_WEIGHTS
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"mocked predictor")
    yolo_path = root / e1.DEFAULT_YOLO_CONFIG
    yolo_path.parent.mkdir(parents=True)
    yolo_path.write_text(json.dumps({**common, "conf": 0.3, "weights_sha256": compute_sha256(weights)}))
    (root / e1.DEFAULT_CLASSICAL_CONFIG).write_text(json.dumps({
        **common, "params": {"marker": "frozen"},
        "config_sha256": hashlib.sha256(b'{"marker":"frozen"}').hexdigest(),
    }))


@pytest.fixture
def frozen_root(tmp_path):
    labels = tmp_path / e1.DEFAULT_LABELS_DIR
    labels.mkdir(parents=True)
    for split in ("train", "val", "test"):
        Image.new("RGB", (16, 16)).save(tmp_path / f"{split}.png")
        (labels / f"{split}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    write_manifest(tmp_path / e1.DEFAULT_MANIFEST, [
        {"image_id": split, "path": f"{split}.png", "kind": "photo", "split": split}
        for split in ("train", "val", "test")
    ])
    _frozen_configs(tmp_path)
    return tmp_path


def test_threshold_cli_freezes_root_inputs_once(frozen_root, monkeypatch):
    target = frozen_root / "candidate.json"
    split = frozen_root / "manifests/split_v1.json"
    args = ["select-threshold", "--root", str(frozen_root), "--out", target.name,
            "--labels-dir", "data/labels"]
    assert train_yolo.main(args) == 1
    split.write_text("{}")

    def predict(self, path):
        assert self.weights_path == frozen_root / e1.DEFAULT_WEIGHTS
        assert path.name == "val.png"
        return []

    monkeypatch.setattr(YoloDetector, "predict", predict)
    assert train_yolo.main(args) == 0
    saved = target.read_bytes()
    record = json.loads(saved)
    assert record["split_file_sha256"] == compute_sha256(split)
    assert record["weights_sha256"] == compute_sha256(frozen_root / e1.DEFAULT_WEIGHTS)
    assert train_yolo.main(args) == 1
    assert target.read_bytes() == saved


def test_threshold_blocks_changed_inputs(frozen_root, monkeypatch):
    split = frozen_root / "manifests/split_v1.json"
    split.write_text("{}")

    def predict(self, path):
        split.write_text("{}\n")
        return []

    monkeypatch.setattr(YoloDetector, "predict", predict)
    assert train_yolo.main(["select-threshold", "--root", str(frozen_root), "--out", "new.json"]) == 1
    assert not (frozen_root / "new.json").exists()


@pytest.mark.parametrize(("detector", "field", "value"), [
    ("yolo", "split_file_sha256", "d" * 64),
    ("classical", "selected_on", "test"),
    ("classical", "manifest_sha256", None),
    ("classical", "manifest_sha256", "a" * 64),
    ("classical", "params", {}),
    ("classical", "config_sha256", None),
    ("classical", "config_sha256", "b" * 64),
    ("classical", "labels_sha256", "c" * 64),
    ("classical", "split_file_sha256", "d" * 64),
    ("yolo", "selected_on", None),
    ("yolo", "manifest_sha256", None),
    ("yolo", "manifest_sha256", "e" * 64),
    ("yolo", "weights_sha256", None),
    ("yolo", "weights_sha256", "f" * 64),
    ("yolo", "conf", True),
    ("yolo", "conf", 1.1),
    ("yolo", "conf", None),
    ("yolo", "val_metrics", {"conf": 0.9}),
    ("yolo", "iou_threshold", 0.4),
])
def test_invalid_freeze_blocks_before_inference(frozen_root, capsys, detector, field, value):
    path = frozen_root / (e1.DEFAULT_YOLO_CONFIG if detector == "yolo" else e1.DEFAULT_CLASSICAL_CONFIG)
    config = json.loads(path.read_text())
    if value is None:
        del config[field]
    else:
        config[field] = value
    path.write_text(json.dumps(config))
    assert e1.main(["--root", str(frozen_root), "--detector", detector, "--split", "test"]) == 2
    error = capsys.readouterr().err
    assert "E1 BLOCKED" in error and field in error
    assert not (frozen_root / e1.DEFAULT_OUT).exists()


@pytest.mark.parametrize("backend", ["classical", "yolo"])
def test_shared_e3_freeze_requires_identical_settings_and_files(frozen_root, backend):
    manifest = frozen_root / e1.DEFAULT_MANIFEST
    split = frozen_root / "manifests/split_v1.json"
    split.write_text("{}")
    cfg = frozen_root / (e1.DEFAULT_YOLO_CONFIG if backend == "yolo" else e1.DEFAULT_CLASSICAL_CONFIG)
    weights = frozen_root / e1.DEFAULT_WEIGHTS if backend == "yolo" else None
    params = {"conf": 0.3, "iou": 0.5, "device": "cpu"} if weights else {"marker": "frozen"}
    hashes = {"manifest": compute_sha256(manifest), "split": compute_sha256(split),
              "detector_config": compute_sha256(cfg)}
    if weights:
        hashes["weights"] = compute_sha256(weights)
    cfg.with_name("e3.json").write_text(json.dumps({
        "backend": backend, "selected_on": "val", "frozen_inputs": hashes,
        "detector": {**params, "weights": "weights/model.pt"} if weights else params,
    }))
    e1._check_e3_freeze(frozen_root, manifest, backend, cfg, params, weights)
    with pytest.raises(ValueError, match="E3 freeze"):
        e1._check_e3_freeze(frozen_root, manifest, backend, cfg, {}, weights)
    cfg.write_bytes(cfg.read_bytes() + b" ")
    with pytest.raises(ValueError, match="detector_config"):
        e1._check_e3_freeze(frozen_root, manifest, backend, cfg, params, weights)


def test_all_cannot_mix_test_or_override_its_confidence(frozen_root, capsys):
    args = ["--root", str(frozen_root), "--detector", "yolo"]
    assert e1.main(args + ["--split", "all"]) == 2
    assert "E1 BLOCKED: --split all includes test" in capsys.readouterr().err
    assert e1.main(args + ["--split", "test", "--conf", "0.9"]) == 2
    assert "E1 BLOCKED: --conf" in capsys.readouterr().err
    assert not (frozen_root / e1.DEFAULT_OUT).exists()
    for split in ("train", "val", "test"):
        records = e1._load_records(frozen_root, frozen_root / e1.DEFAULT_MANIFEST,
                                   frozen_root / e1.DEFAULT_LABELS_DIR, split)
        assert [r["image_id"] for r in records] == [split]


def test_e1_end_to_end_outputs_and_error_coverage(tmp_path: Path, monkeypatch) -> None:
    photos_dir = tmp_path / "data" / "raw" / "photos"
    screens_dir = tmp_path / "data" / "templates" / "screens"
    labels_dir = tmp_path / "data" / "labels"
    manifests_dir = tmp_path / "manifests"
    for d in (photos_dir, screens_dir, labels_dir, manifests_dir):
        d.mkdir(parents=True)

    Image.new("RGB", (400, 300), color=(200, 200, 200)).save(photos_dir / "invoice_001__cemre__01.jpg")
    Image.new("RGB", (400, 300), color=(240, 240, 240)).save(screens_dir / "email_view_003.png")
    (labels_dir / "invoice_001__cemre__01.txt").write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")

    with (manifests_dir / "dataset_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerow({
            "image_id": "photo_111111111111", "path": "data/raw/photos/invoice_001__cemre__01.jpg",
            "kind": "photo", "template_id": "invoice_001", "template_type": "invoice",
            "capture_group": "invoice_001", "member": "cemre", "source": "team-own",
            "licence": "team-own", "width": "400", "height": "300",
            "sha256": "a" * 64, "gt_path": "", "split": "test",
        })
        writer.writerow({
            "image_id": "screenshot_222222222222", "path": "data/templates/screens/email_view_003.png",
            "kind": "screenshot", "template_id": "email_view_003", "template_type": "email_view",
            "capture_group": "email_view_003", "member": "generator", "source": "generated",
            "licence": "generated", "width": "400", "height": "300",
            "sha256": "b" * 64, "gt_path": "", "split": "test",
        })

    detector_inputs = []

    def mock_classical(rgb: np.ndarray, *, backend: str, config: dict) -> list[Region]:
        assert rgb.shape == (300, 400, 3) and rgb.dtype == np.uint8
        assert backend == "classical" and config == {"marker": "frozen"}
        detector_inputs.append(rgb)
        raise RuntimeError("simulated detector failure")

    def mock_yolo(detector: YoloDetector, rgb: np.ndarray) -> list[Region]:
        assert detector.conf == 0.3
        detector_inputs.append(rgb)
        return [
            Region(id="yolo_000", box=(100, 75, 300, 225), label="paper_document", confidence=0.92),
        ]

    monkeypatch.setitem(sys.modules, "blackglass.detection.classical",
                        SimpleNamespace(detect=mock_classical, resolve_config=lambda params: params))
    monkeypatch.setattr(YoloDetector, "_load", lambda self: None)
    monkeypatch.setattr(YoloDetector, "predict_regions", mock_yolo)
    assert e1.DEFAULT_YOLO_CONFIG == Path("configs/validation-selected/yolo_threshold.json")
    assert train_yolo.DEFAULT_THRESHOLD_OUT == e1.DEFAULT_YOLO_CONFIG
    yolo_config = tmp_path / e1.DEFAULT_YOLO_CONFIG
    classical_config = tmp_path / e1.DEFAULT_CLASSICAL_CONFIG
    with pytest.raises(ValueError, match="Missing detector config"):
        e1.run_e1(root=tmp_path, split="test")
    _frozen_configs(tmp_path)
    valid_config = yolo_config.read_text()
    yolo_config.write_text(json.dumps({"selected_on": "test", "conf": 0.3}))
    with pytest.raises(ValueError, match="selected_on='val'"):
        e1.run_e1(root=tmp_path, split="test")
    yolo_config.write_text(valid_config)
    summary = e1.run_e1(root=tmp_path, split="test")
    assert len(detector_inputs) == 2 and detector_inputs[0] is detector_inputs[1]
    assert summary["n_photos"] == 1
    assert summary["incomplete"] is True
    assert summary["detectors"]["classical"]["n_errors"] == 1
    assert summary["detectors"]["classical"]["coverage"] == 0.0
    assert summary["detectors"]["classical"]["overall"]["precision"] is None
    assert summary["detectors"]["yolo"]["overall"]["precision"] == 1.0
    assert summary["detectors"]["yolo"]["overall"]["recall"] == 1.0

    out_dir = Path(summary["output_dir"])
    with (out_dir / "per_owner.csv").open(encoding="utf-8") as stream:
        owners = list(csv.DictReader(stream))
    assert [(r["detector"], r["owner"], r["n_errors"]) for r in owners] == [
        ("classical", "cemre", "1"), ("yolo", "cemre", "0"),
    ]
    assert owners[0]["precision"] == "" and owners[1]["precision"] == "1.0"
    metrics = json.loads((out_dir / "metrics.json").read_text())
    assert metrics["detectors"]["yolo"]["by_owner"]["cemre"]["tp"] == 1
    assert metrics["detectors"]["classical"]["by_owner"]["cemre"]["incomplete"]
    with (out_dir / "per_sample.csv").open(encoding="utf-8") as stream:
        assert [r["owner"] for r in csv.DictReader(stream)] == ["cemre", "cemre"]
    assert out_dir.parent == tmp_path / "outputs" / "e1" / "test"
    for fname in ("metrics.json", "per_sample.csv", "per_class.csv", "matches.csv", "run_manifest.json"):
        assert (out_dir / fname).exists()
    manifest_json = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["contract_version"] == "BG-C1/1"
    assert manifest_json["extra"]["incomplete"] is True
    assert manifest_json["inputs"]["yolo_config"]["sha256"] == compute_sha256(yolo_config)
    assert manifest_json["inputs"]["classical_config"]["sha256"] == compute_sha256(classical_config)
    assert "hardware" in manifest_json and "tesseract" in manifest_json
    assert "simulated detector failure" in (out_dir / "per_sample.csv").read_text()


def test_owner_metrics_pool_matches_without_repeating_inference():
    a = Region(id="a", box=(0, 0, 10, 10), label="screen", confidence=None)
    b = Region(id="b", box=(20, 0, 30, 10), label="screen", confidence=None)
    half = Region(id="half", box=(0, 0, 5, 10), label="screen", confidence=0.9)
    photos = [
        ("cemre", [a, b], [a, b]), ("cemre", [a], [half, b]),
        ("deniz", [a], []), ("deniz", [a], None),
    ]
    records = [
        dict(owner=owner, image_id=str(i), image_path=Path(str(i)), rel_path=str(i), gt_boxes=gt)
        for i, (owner, gt, _) in enumerate(photos)
    ]
    calls = []

    def predict(path):
        calls.append(path)
        result = photos[int(path.name)][2]
        if result is None:
            raise RuntimeError("failed")
        return result

    metrics, _, _ = e1.evaluate_detector(records, predict)
    assert len(calls) == 4
    c, d = (metrics["by_owner"][key] for key in ("cemre", "deniz"))
    assert (c["tp"], c["fp"], c["fn"]) == (3, 1, 0)
    assert (c["precision"], c["recall"], c["mean_iou"]) == (0.75, 1.0, 0.8333)
    assert (d["n_total"], d["n_evaluated"], d["n_errors"], d["coverage"]) == (2, 1, 1, 0.5)
    assert d["fn"] == 1 and d["mean_iou"] is None and d["incomplete"]
    assert metrics["by_class"]["paper_document"]["recall"] is None
    for field in ("tp", "fp", "fn"):
        assert c[field] + d[field] == metrics["overall"][field]


def test_macro_f1_missed_paper_counts_as_zero_and_absent_class_is_excluded():
    screen = Region(id="s", box=(1, 1, 9, 9), label="screen", confidence=None)
    paper = Region(id="p", box=(2, 2, 8, 8), label="paper_document", confidence=None)
    record = {"image_id": "val", "image_path": Path("val.jpg"), "rel_path": "val.jpg",
              "gt_boxes": [screen, paper]}
    prediction = Region(id="det", box=screen.box, label="screen", confidence=0.9)
    result = select_confidence_threshold([record], lambda _: [prediction], candidates=(0.4,))
    assert result["val_metrics"]["per_class_f1"] == {"screen": 1.0, "paper_document": 0.0}
    assert result["val_metrics"]["macro_f1"] == 0.5
    assert e1._prf_and_iou(0, 0, 1, [])["f1_supplementary"] == 0.0
    assert e1._prf_and_iou(0, 1, 0, [])["f1_supplementary"] == 0.0
    assert e1._prf_and_iou(0, 0, 0, [])["f1_supplementary"] is None


@pytest.mark.parametrize(("counts", "candidates", "winner"), [
    # Same reported F1 and precision, but the lower threshold misses no GT.
    ([(20000, 0, 0), (19999, 0, 1)], (0.2, 0.6), 0.2),
    # Exactly equal F1. The second precision is slightly higher before rounding.
    ([(20000, 20000, 0), (19999, 19998, 1)], (0.6, 0.2), 0.2),
])
def test_threshold_ranks_before_rounding(monkeypatch, counts, candidates, winner):
    results = iter(counts)

    def evaluate(*args, **kwargs):
        metric = e1._prf_and_iou(*next(results), [])
        by_class = {"screen": metric, "paper_document": e1._prf_and_iou(0, 0, 0, [])}
        return {"overall": metric, "by_class": by_class}, [], []

    monkeypatch.setattr(train_yolo, "evaluate_detector", evaluate)
    result = select_confidence_threshold([], None, candidates=candidates)
    first, second = result["sweep"]
    assert first["macro_f1"] == second["macro_f1"]
    assert first["precision"] == second["precision"]
    assert result["conf"] == winner


def test_prepare_yolo_dataset_and_macro_f1_threshold(tmp_path: Path) -> None:
    photos_dir = tmp_path / "data" / "raw" / "photos"
    screens_dir = tmp_path / "data" / "templates" / "screens"
    labels_dir = tmp_path / "data" / "labels"
    manifests_dir = tmp_path / "manifests"
    for d in (photos_dir, screens_dir, labels_dir, manifests_dir):
        d.mkdir(parents=True)

    img_path = photos_dir / "invoice_001__cemre__01.jpg"
    Image.new("RGB", (200, 200)).save(img_path)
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
    assert (tmp_path / "data" / "yolo_dataset" / "dataset_info.json").exists()

    records = [{
        "image_id": "photo_val",
        "rel_path": "val.jpg",
        "image_path": img_path,
        "gt_boxes": [Region(id="gt_0", box=(20, 20, 120, 120), label="screen", confidence=None)],
    }]

    def mock_predict(_path: Path) -> list[Region]:
        return [
            Region(id="p0", box=(20, 20, 120, 120), label="screen", confidence=0.65),
            Region(id="p1", box=(150, 150, 190, 190), label="paper_document", confidence=0.20),
        ]

    res = select_confidence_threshold(records, mock_predict, candidates=(0.15, 0.40, 0.60))
    assert res["criterion"] == "macro_f1"
    assert res["sweep"][0]["per_class_f1"]["paper_document"] == 0.0
    assert res["sweep"][0]["macro_f1"] == 0.5
    assert res["val_metrics"]["per_class_f1"]["paper_document"] is None
    # Tie between 0.40 and 0.60 -> higher conf (0.60) wins deterministically
    assert res["conf"] == 0.60
    assert res["val_metrics"]["macro_f1"] == pytest.approx(1.0)


def test_heic_dataset_uses_canonical_png_and_preserves_original(tmp_path: Path) -> None:
    heif = pytest.importorskip("pillow_heif")
    source = tmp_path / "photo.HEIC"
    image = Image.new("RGB", (24, 16), (40, 90, 170))
    exif = Image.Exif()
    exif[274] = 6
    heif.from_pillow(image).save(source, exif=exif.tobytes())
    original = source.read_bytes()
    rgb = load_canonical_rgb(source)
    assert rgb.shape == (24, 16, 3)

    labels = tmp_path / "labels"
    labels.mkdir()
    label = labels / "photo.txt"
    label.write_text("0 0.5 0.5 0.5 0.5\n")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow({"image_id": "photo_1", "path": source.name, "kind": "photo", "split": "val"})

    dest = tmp_path / "dataset"
    assert prepare_yolo_dataset(root=tmp_path, manifest_path=manifest, labels_dir=labels,
                                out_dir=dest) == {"train": 0, "val": 1, "test": 0}
    derived = dest / "images" / "val" / "photo.png"
    assert np.array_equal(load_canonical_rgb(derived), rgb)
    assert (dest / "labels" / "val" / label.name).read_bytes() == label.read_bytes()
    assert source.read_bytes() == original
    info = json.loads((dest / "dataset_info.json").read_text())
    assert info["derived_images"] == [{
        "source_path": source.name, "source_sha256": compute_sha256(source),
        "derived_path": "images/val/photo.png", "derived_sha256": compute_sha256(derived),
    }]
    overlay = tmp_path / "overlay.png"
    render_label_overlay(source, [], overlay)
    assert Image.open(overlay).size == (16, 24)
