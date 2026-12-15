"""E2 CER metric and pipeline with synthetic data; OCR is mocked (not evidence for the report)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blackglass import ocr as ocr_mod
from blackglass.contracts import OCRResult, OCRStatus, TextLine
from blackglass.eval import e2


def test_edit_distance_and_cer() -> None:
    assert e2.edit_distance("kitten", "sitting") == 3
    assert e2.edit_distance("", "abc") == 3
    assert e2.cer("abcd", "abcd")[0] == 0.0
    assert e2.cer("abcd", "abxd") == (0.25, 1, 4)
    assert e2.cer("İş  yeri", " İş yeri ")[0] == 0.0  # whitespace normalised, Turkish kept
    assert e2.cer("ab", "abcdef")[0] == 2.0           # insertions can exceed 1
    with pytest.raises(ValueError):
        e2.cer("  ", "x")


def _write_inputs(root: Path, split: str = "val") -> None:
    img = np.full((40, 120, 3), 255, np.uint8)
    (root / "data/raw").mkdir(parents=True)
    Image.fromarray(img).save(root / "data/raw/a.png")
    (root / "manifests").mkdir()
    (root / "manifests/dataset_manifest.csv").write_text(
        f"image_id,relative_path,split\nphoto_a,data/raw/a.png,{split}\n", encoding="utf-8")
    (root / "data/annotations").mkdir(parents=True)
    lines = [
        {"schema_version": "bg-c1-target-line/1", "image_id": "photo_a", "target_id": "t1",
         "box_xyxy": [5, 5, 100, 30], "reference_text": "Ayşe 123", "region_id": None, "status": "verified"},
        {"schema_version": "bg-c1-target-line/1", "image_id": "photo_a", "target_id": "t2",
         "box_xyxy": [5, 5, 100, 30], "reference_text": "", "region_id": None, "status": "illegible"},
    ]
    (root / f"data/annotations/targets_{split}.jsonl").write_text(
        "\n".join(json.dumps(l, ensure_ascii=False) for l in lines) + "\n", encoding="utf-8")


def _fake_ocr(image, regions, *, preprocessing, config):
    text = {"raw": "Ayse 12", "gray_scale2x": "Ayşe 123", "clahe": "Ayşe 123", "adaptive": "Ayşe 1Z3"}[preprocessing]
    return OCRResult(OCRStatus.OK, lines=(TextLine("line/l000", "line", (0, 0, 1, 1), text, ()),))


@pytest.fixture
def mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "tesseract_info", lambda config=None: {
        "available": True, "cmd": "mock", "version": "mock", "languages": ["eng", "tur"]})
    monkeypatch.setattr(ocr_mod, "ocr", _fake_ocr)


def test_e2_val_run_writes_artifacts(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path)
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 0
    (run,) = (tmp_path / "outputs/e2/val").iterdir()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    per_mode = metrics["per_mode"]
    assert per_mode["raw"]["mean_cer"] == pytest.approx(2 / 8)
    assert per_mode["clahe"]["mean_cer"] == 0.0
    assert metrics["counts"]["illegible_excluded"] == 1 and metrics["counts"]["verified"] == 1
    assert metrics["preprocessing_raised_cer"]["adaptive"] == 0  # 1/8 < 2/8
    assert (run / "per_sample.csv").is_file() and (run / "run_manifest.json").is_file()
    assert (run / "figures/cer_by_mode.png").is_file()


def test_e2_test_split_requires_frozen_config(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path, split="test")
    assert e2.main(["--split", "test", "--root", str(tmp_path)]) == 1


def test_e2_rejects_split_leak(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path, split="train")
    (tmp_path / "data/annotations/targets_train.jsonl").rename(tmp_path / "data/annotations/targets_val.jsonl")
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_e2_blocked_without_tesseract_or_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "tesseract_info", lambda config=None: {"available": False, "cmd": None, "version": None, "languages": []})
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1
    monkeypatch.setattr(ocr_mod, "tesseract_info", lambda config=None: {"available": True, "cmd": "m", "version": "m", "languages": ["eng", "tur"]})
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1  # no targets file


def test_e2_tune_freezes_config(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path)
    assert e2.main(["--split", "val", "--tune", "--root", str(tmp_path)]) == 0
    frozen = json.loads((tmp_path / e2.DEFAULT_CONFIG).read_text(encoding="utf-8"))
    assert frozen["selected_on"] == "val" and set(e2.TUNE_GRID) <= set(frozen["params"])
    assert e2.main(["--split", "val", "--tune", "--root", str(tmp_path)]) == 1  # frozen, no --force


def test_cer_empty_output_and_mode_identity() -> None:
    assert e2.cer("abc", "")[0] == 1.0
    assert e2.cer("Çağlar", "Çağlar")[0] == 0.0
    # NFC: decomposed 'ş' (s + combining cedilla) equals the precomposed one
    assert e2.cer("\u015f", "s\u0327")[0] == 0.0


def test_ocr_failures_are_unavailable_not_zero(tmp_path: Path, mocked: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def flaky(image, regions, *, preprocessing, config):
        if preprocessing == "clahe":
            return OCRResult(OCRStatus.ERROR, warnings=("ocr_failed:line: timeout",))
        return _fake_ocr(image, regions, preprocessing=preprocessing, config=config)

    monkeypatch.setattr(ocr_mod, "ocr", flaky)
    _write_inputs(tmp_path)
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 0
    (run,) = (tmp_path / "outputs/e2/val").iterdir()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["complete"] is False
    assert metrics["per_mode"]["clahe"]["unavailable"] == 1 and metrics["per_mode"]["clahe"]["coverage"] == 0.0
    assert metrics["per_mode"]["clahe"]["all_ok"]["mean_cer"] is None   # not 0
    assert metrics["counts"]["paired_cohort"] == 0                      # cohort equality across modes


def test_per_line_delta_vs_raw(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path)
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 0
    (run,) = (tmp_path / "outputs/e2/val").iterdir()
    rows = {r["mode"]: r for r in csv.DictReader((run / "per_sample.csv").open(encoding="utf-8"))}
    assert float(rows["raw"]["delta_vs_raw"]) == 0.0
    assert float(rows["clahe"]["delta_vs_raw"]) == pytest.approx(-0.25)
