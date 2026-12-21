"""E2 CER metric and pipeline with synthetic data; OCR is mocked (not evidence for the report)."""

from __future__ import annotations

import csv
import hashlib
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


MANIFEST_HEADER = "image_id,relative_path,split,kind,width,height,sha256,template_id,gt_path,capture_group\n"


def _image(root: Path, name: str, shade: int = 255) -> tuple[str, str]:
    """Write a 120x40 PNG; return (relative path, sha256)."""
    (root / "data/raw").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 120, 3), shade, np.uint8)).save(root / f"data/raw/{name}.png")
    raw = (root / f"data/raw/{name}.png").read_bytes()
    return f"data/raw/{name}.png", hashlib.sha256(raw).hexdigest()


def _manifest(root: Path, rows: list[tuple[str, str, str, str]], line_ids: tuple[int, ...] = (1,)) -> None:
    """rows: (image_id, split, kind, shade-name); every image is 120x40."""
    lines = []
    for image_id, split, kind, name in rows:
        rel, sha = _image(root, name, 200 + len(lines))
        gt = f"data/{name}.json"
        template = {"template_id": name, "width": 120, "height": 40,
                    "lines": [{"line_id": 0, "targets": []}] + [
                        {"line_id": i, "targets": [{"field": "a"}, {"field": "b"}],
                         "bbox": [5, 5, 100, 30] if j == 0 else [5, 31, 100, 39]}
                        for j, i in enumerate(line_ids)]}
        (root / gt).write_text(json.dumps(template), encoding="utf-8")
        lines.append(f"{image_id},{rel},{split},{kind},120,40,{sha},{name},{gt},{name}\n")
    (root / "manifests").mkdir(exist_ok=True)
    (root / "manifests/dataset_manifest.csv").write_text(MANIFEST_HEADER + "".join(lines), encoding="utf-8")
    groups = {name: split for _, split, _, name in rows}
    (root / "manifests/split_v1.json").write_text(json.dumps({"groups": groups}), encoding="utf-8")


def _target(image_id: str, target_id: str, text: str = "Ayşe 123", box: object = (5, 5, 100, 30),
            status: str = "verified", **extra: object) -> dict:
    record = {"schema_version": "bg-c1-target-line/1", "image_id": image_id, "target_id": target_id,
              "box_xyxy": list(box), "reference_text": text, "region_id": None, "verified_by": "T. Reader", "status": status}
    record.update(extra)
    return record


def _targets(root: Path, split: str, records: list[dict]) -> Path:
    path = root / f"data/annotations/targets_{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    return path


def _write_inputs(root: Path, split: str = "val") -> None:
    _manifest(root, [("photo_a", split, "photo", "a")], (1, 2))
    (root / "data/annotations").mkdir(parents=True)
    lines = [
        {"schema_version": "bg-c1-target-line/1", "image_id": "photo_a", "target_id": "a/L01",
         "box_xyxy": [5, 5, 100, 30], "reference_text": "Ayşe 123", "region_id": None, "verified_by": "T. Reader", "status": "verified"},
        {"schema_version": "bg-c1-target-line/1", "image_id": "photo_a", "target_id": "a/L02",
         "box_xyxy": [5, 31, 100, 39], "reference_text": "", "region_id": None, "verified_by": "T. Reader", "status": "illegible"},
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


def test_incomplete_tune_or_test_fails_and_preserves_config(
        tmp_path: Path, mocked: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _manifest(tmp_path, [("v", "val", "photo", "a"), ("t", "test", "photo", "b")])
    for split in ("val", "test"):
        _targets(tmp_path, split, [_target(split[0], ("a" if split == "val" else "b") + "/L01")])
    args = ["--root", str(tmp_path), "--split"]
    config = tmp_path / e2.DEFAULT_CONFIG
    assert e2.main([*args, "val", "--tune"]) == 0
    original = config.read_bytes()

    def fail_raw(image, regions, *, preprocessing, config):
        if preprocessing == "raw":
            return OCRResult(OCRStatus.ERROR, warnings=("timeout",))
        return _fake_ocr(image, regions, preprocessing=preprocessing, config=config)

    monkeypatch.setattr(ocr_mod, "ocr", fail_raw)
    assert e2.main([*args, "val", "--tune", "--force"]) == 1
    assert config.read_bytes() == original
    assert e2.main([*args, "test"]) == 1
    assert not _run_metrics(tmp_path, "test")["complete"]
    config.unlink()
    assert e2.main([*args, "val", "--tune"]) == 1
    assert not config.exists()


def test_frozen_inputs_checked_before_test_ocr(tmp_path: Path, mocked: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _manifest(tmp_path, [("v", "val", "photo", "a"), ("t", "test", "photo", "b")])
    val = _targets(tmp_path, "val", [_target("v", "a/L01")])
    _targets(tmp_path, "test", [_target("t", "b/L01", text="separate test reference")])
    args = ["--root", str(tmp_path), "--split"]
    assert e2.main([*args, "val", "--tune"]) == 0
    monkeypatch.setattr(ocr_mod, "ocr", lambda *a, **kw: pytest.fail("stale config reached OCR"))
    for path in (val, tmp_path / e2.DEFAULT_MANIFEST, tmp_path / "manifests/split_v1.json"):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        assert e2.main([*args, "test"]) == 1
        path.write_bytes(original)
    config = tmp_path / e2.DEFAULT_CONFIG
    record = json.loads(config.read_text(encoding="utf-8"))
    record["params"]["clahe_tile"] = 16
    config.write_text(json.dumps(record), encoding="utf-8")
    assert e2.main([*args, "test"]) == 1
    assert not (tmp_path / "outputs/e2/test").exists()


def test_tune_rejects_split_disagreement(tmp_path: Path, mocked: None) -> None:
    _write_inputs(tmp_path)
    (tmp_path / "manifests/split_v1.json").write_text('{"groups":{"a":"test"}}')
    assert e2.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert not (tmp_path / e2.DEFAULT_CONFIG).exists()


# --- regression tests for the 17 Dec review (Cemre): cohort, target rules, crop padding ----------

def _run_metrics(root: Path, split: str) -> dict:
    runs = sorted((root / f"outputs/e2/{split}").iterdir())
    return json.loads((runs[-1] / "metrics.json").read_text(encoding="utf-8"))


def test_missing_split_images_are_reported_and_never_complete(tmp_path: Path, mocked: None) -> None:
    # two val photos and one val screenshot in the manifest, targets for one photo only
    _manifest(tmp_path, [("photo_a", "val", "photo", "a"), ("photo_b", "val", "photo", "b"),
                         ("screenshot_s", "val", "screenshot", "s"), ("photo_t", "train", "photo", "t")])
    _targets(tmp_path, "val", [_target("photo_a", "a/L01")])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 0  # development run is allowed
    metrics = _run_metrics(tmp_path, "val")
    assert metrics["complete"] is False
    assert metrics["cohort"]["missing_images"] == ["photo_b", "screenshot_s"]
    assert metrics["cohort"]["required_images"] == 3                   # train photo not required
    assert metrics["cohort"]["missing_by_kind"] == {"photo": 1, "screenshot": 1}
    assert e2.main(["--split", "val", "--tune", "--root", str(tmp_path)]) == 1   # cannot freeze on it
    assert not (tmp_path / e2.DEFAULT_CONFIG).exists()


def test_missing_lines_even_with_all_images_present(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("p", "val", "photo", "a"), ("s", "val", "screenshot", "b")], (8, 12))
    records = [_target("p", "a/L08"), _target("s", "b/L08")]
    _targets(tmp_path, "val", records)
    args = ["--split", "val", "--root", str(tmp_path)]
    assert e2.main(args) == 0
    cohort = _run_metrics(tmp_path, "val")["cohort"]
    assert not cohort["complete"] and not cohort["missing_images"]
    assert (cohort["required_targets"], cohort["covered_targets"]) == (4, 2)
    assert cohort["missing_targets"] == {"p": ["a/L12"], "s": ["b/L12"]}
    assert e2.main([*args, "--tune"]) == 1
    assert not (tmp_path / e2.DEFAULT_CONFIG).exists()
    _targets(tmp_path, "val", records + [
        _target(i, f"{t}/L12", "", (5, 31, 100, 39), status="illegible") for i, t in (("p", "a"), ("s", "b"))])
    assert e2.main([*args, "--tune"]) == 0
    assert _run_metrics(tmp_path, "val")["counts"]["illegible_excluded"] == 2


@pytest.mark.parametrize("second", [
    _target("p", "a/L1", box=(5, 31, 100, 39)),   # unpadded alias of a/L01
    _target("p", "b/L02", box=(5, 31, 100, 39)),  # wrong template
    _target("p", "a/L03", box=(5, 31, 100, 39)),  # invented line
    _target("p", "a/L02"),                        # reused coordinates
    _target("p", "a/t02", box=(5, 31, 100, 39)),  # legacy spelling: ordinal or line_id is ambiguous
    _target("p", "t2", box=(5, 31, 100, 39)),     # legacy local spelling
])
def test_wrong_line_identity_or_geometry(tmp_path: Path, mocked: None, second: dict) -> None:
    _manifest(tmp_path, [("p", "val", "photo", "a")], (1, 2))
    _targets(tmp_path, "val", [_target("p", "a/L01"), second])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_in_bounds_screenshot_box_on_wrong_line(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("s", "val", "screenshot", "s")])
    _targets(tmp_path, "val", [_target("s", "s/L01", box=(5, 31, 100, 39))])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_wrong_canonical_size_even_for_illegible_image(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("p", "val", "photo", "a"), ("q", "val", "photo", "b")])
    _targets(tmp_path, "val", [_target("p", "a/L01"), _target("q", "b/L01", "", status="illegible")])
    path = tmp_path / e2.DEFAULT_MANIFEST
    path.write_text(path.read_text().replace("b.png,val,photo,120", "b.png,val,photo,121"))
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_complete_cohort_includes_screenshots_and_illegible_only_images(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("photo_a", "val", "photo", "a"), ("photo_b", "val", "photo", "b"),
                         ("screenshot_s", "val", "screenshot", "s")])
    _targets(tmp_path, "val", [_target("photo_a", "a/L01"), _target("photo_b", "b/L01", "", status="illegible"),
                               _target("screenshot_s", "s/L01")])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 0
    metrics = _run_metrics(tmp_path, "val")
    assert metrics["complete"] is True and metrics["cohort"]["missing_images"] == []
    assert metrics["counts"]["verified_by_kind"] == {"photo": 1, "screenshot": 1}


def test_test_split_refuses_incomplete_cohort(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("photo_v", "val", "photo", "v"), ("photo_a", "test", "photo", "a"),
                         ("photo_b", "test", "photo", "b")])
    _targets(tmp_path, "val", [_target("photo_v", "v/L01")])
    assert e2.main(["--split", "val", "--tune", "--root", str(tmp_path)]) == 0
    _targets(tmp_path, "test", [_target("photo_a", "a/L01")])            # photo_b has no record
    assert e2.main(["--split", "test", "--root", str(tmp_path)]) == 1
    assert not (tmp_path / "outputs/e2/test").exists()


@pytest.mark.parametrize("bad", [
    {"region_id": "MISSING"},                       # key absent
    {"region_id": 3},                               # wrong type
    {"status": "illegible", "reference_text": "x"},  # illegible must be empty
    {"box_xyxy": [True, 5, 100, 30]},               # bool is not an integer coordinate
    {"box_xyxy": [5, 5, 121, 30]},                  # outside the 120 px wide canonical image
    {"target_id": " "},
    {"image_id": "photo_missing"},
    {"reference_text": None},
])
def test_target_records_are_validated(tmp_path: Path, mocked: None, bad: dict) -> None:
    _manifest(tmp_path, [("photo_a", "val", "photo", "a")])
    record = _target("photo_a", "a/L01")
    for key, value in bad.items():
        if value == "MISSING":
            record.pop(key)
        else:
            record[key] = value
    _targets(tmp_path, "val", [record])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_image_sha_mismatch_and_kind_are_checked(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("photo_a", "val", "photo", "a")])
    _targets(tmp_path, "val", [_target("photo_a", "a/L01")])
    Image.fromarray(np.zeros((40, 120, 3), np.uint8)).save(tmp_path / "data/raw/a.png")  # bytes changed
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1
    _manifest(tmp_path, [("photo_a", "val", "other", "a")])
    assert e2.main(["--split", "val", "--root", str(tmp_path)]) == 1


def test_frozen_crop_padding_is_used_on_test_and_a_different_pad_is_refused(
        tmp_path: Path, mocked: None, monkeypatch: pytest.MonkeyPatch) -> None:
    _manifest(tmp_path, [("photo_v", "val", "photo", "v"), ("photo_t", "test", "photo", "t")])
    _targets(tmp_path, "val", [_target("photo_v", "v/L01")])
    _targets(tmp_path, "test", [_target("photo_t", "t/L01")])
    assert e2.main(["--split", "val", "--tune", "--pad", "9", "--root", str(tmp_path)]) == 0
    assert json.loads((tmp_path / e2.DEFAULT_CONFIG).read_text(encoding="utf-8"))["crop_pad_px"] == 9

    seen: list[tuple[int, int]] = []
    real_crop = e2.crop_line

    def spy(image, box, pad):
        out = real_crop(image, box, pad)
        seen.append((pad, out.shape[1]))
        return out

    monkeypatch.setattr(e2, "crop_line", spy)
    assert e2.main(["--split", "test", "--root", str(tmp_path)]) == 0       # no --pad: frozen 9, not 4
    assert seen == [(9, 109)]   # x 5..100 padded by 9 -> 0..109 (pad 4 would give 1..104)
    assert _run_metrics(tmp_path, "test")["crop_pad_px"] == 9
    assert e2.main(["--split", "test", "--pad", "4", "--root", str(tmp_path)]) == 1
    assert e2.main(["--split", "test", "--pad", "9", "--root", str(tmp_path)]) == 0  # same value is fine
    assert e2.main(["--split", "val", "--pad", "4", "--root", str(tmp_path)]) == 1   # val evaluation too


def test_frozen_config_without_valid_padding_is_refused(tmp_path: Path, mocked: None) -> None:
    _manifest(tmp_path, [("photo_t", "test", "photo", "t")])
    _targets(tmp_path, "test", [_target("photo_t", "t/L01")])
    config = tmp_path / e2.DEFAULT_CONFIG
    config.parent.mkdir(parents=True)
    base = {"selected_on": "val", "params": {}, "line_psm": 7}
    for pad in (None, True, -1, "4"):
        config.write_text(json.dumps({**base, **({} if pad is None else {"crop_pad_px": pad})}), encoding="utf-8")
        assert e2.main(["--split", "test", "--root", str(tmp_path)]) == 1


def test_read_selected_stays_params_only_for_e3_and_ui(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"selected_on": "val", "params": {}}), encoding="utf-8")
    assert e2._read_selected(path) == ocr_mod.resolve_config({})   # E3/UI contract unchanged
    with pytest.raises(ValueError):
        e2._read_frozen(path)                                      # E2 needs crop_pad_px and line_psm
