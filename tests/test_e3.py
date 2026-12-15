"""Synthetic E3 checks. No official measurements or detector weights are used."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from blackglass import ocr, redaction
from blackglass.contracts import OCRResult, OCRStatus, TextLine
from blackglass.data import manifest
from blackglass.eval import _common, e2, e3


def reading(text="", failed=False):
    lines = (TextLine("full/l0", "full", (3, 2, 22, 10), text, ()),) if text else ()
    return OCRResult(OCRStatus.ERROR if failed else OCRStatus.OK, lines=lines)


def target(key="first", reference="ABC12"):
    return e2.Target("sample", key, (3, 2, 22, 10), reference, "verified")


def test_readability_or_boundary_normalization_and_collisions():
    assert redaction.evidence("ABC12", "ABC1X", "")["readable"]
    assert redaction.evidence("ABC12", "ABCXX", "ABC12")["readable"]
    assert not redaction.evidence("ABC12", "ABCXX", "abc12 ABC123 ABC12,")["readable"]
    assert redaction.evidence("A", "ABCD", "")["cer"] > 1
    assert redaction.evidence("é", "", "e\u0301 é")["repeated"]
    assert redaction.evidence("A", "", "")["readable"] is False
    assert redaction.evidence("A", None, "")["readable"] is None
    with pytest.raises(ValueError):
        redaction.evidence("  ", "", "")


def test_all_conditions_and_miss_use_export_and_same_crop(monkeypatch):
    image = np.full((16, 32, 3), 215, np.uint8)
    crops, exports = [], []
    save = redaction.export_png

    def record(pixels):
        exports.append(pixels.copy())
        return save(pixels)

    def reader(pixels, regions, *, preprocessing, config):
        if config.get("psm") == 7:
            crops.append(pixels.shape)
        return reading("ABC12" if pixels.min() else "")

    monkeypatch.setattr(ocr, "ocr", reader)
    monkeypatch.setattr(redaction, "export_png", record)
    rows = e3.evaluate_image(image, [target()], kind="photo", regions=[], params={}, margin=1)
    assert len(exports) == 4 and len(rows) == 4
    assert {r["mode"] for r in rows} == {"raw", "adaptive"}
    assert crops == [(10, 21, 3)] * 6
    for row in rows:
        assert row["crop"] == (2, 1, 23, 11) and row["before_readable"]
        missed = row["strategy"] == "pipeline"
        assert row["miss"] == missed and row["after_readable"] == missed
        assert e3.summarize([row])["rate"] == float(missed)
    assert image.min() == 215


def test_failures_bounds_and_zero_denominator(monkeypatch):
    image = np.ones((16, 32, 3), np.uint8)
    monkeypatch.setattr(ocr, "ocr", lambda *a, **kw: reading("ABC12", failed=True))
    rows = e3.evaluate_image(image, [target()], kind="photo", regions=None, params={}, margin=0)
    row = rows[0]
    assert row["before_readable"] is None
    assert e3.summarize([row])["baseline_unknown"] == 1
    assert not e3.summarize([rows[1]])["complete"]
    assert e3.summarize([dict(row, before_readable=False, after_readable=False)])["rate"] is None
    eligible = dict(row, before_readable=True)
    summary = e3.summarize([eligible, dict(eligible, after_readable=True),
                            dict(row, before_readable=False, after_readable=False)])
    assert summary["rate"] is None and summary["baseline_unreadable"] == 1
    assert summary["lower"] == .5 and summary["upper"] == 1


def fixture(root):
    for directory in ("data/annotations", "manifests", "configs/validation-selected"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    rows = []
    for index, stage in enumerate(("val", "test")):
        image = root / f"{stage}.png"
        Image.new("RGB", (32, 16), (200 + index, 180, 160)).save(image)
        image_id = "screenshot_" + _common.file_sha256(image)[:12]
        rows.append({"image_id": image_id, "kind": "screenshot", "split": stage,
                     "source": "generated", "owner": "generator", "licence": "team-own",
                     "template_type": "email_view",
                     "relative_path": image.name, "capture_group": stage, "template_id": stage,
                     "format": "PNG", "sha256": _common.file_sha256(image), "width": 32, "height": 16})
        item = {"schema_version": e2.TARGET_SCHEMA, "target_id": "l1", "image_id": image_id,
                "region_id": None, "box_xyxy": [3, 2, 22, 10], "status": "verified",
                "reference_text": "ABC12"}
        (root / f"data/annotations/targets_{stage}.jsonl").write_text(json.dumps(item), encoding="utf-8")
    manifest.write_manifest(root / e2.DEFAULT_MANIFEST, rows)
    (root / "manifests/split_v1.json").write_text(json.dumps({
        "version": "v1", "seed": 42, "created_utc": "fixture", "ratios": [.7, .15, .15],
        "groups": {"val": "val", "test": "test"}}), encoding="utf-8")
    (root / ocr.SELECTED_CONFIG_PATH).write_text(json.dumps({"selected_on": "val", "params": {}}))
    (root / "configs/e3_policy.json").write_text(json.dumps({
        "policy": e3.POLICY, "backend": "classical", "decision": "fixture only",
        "detector": {}, "candidates": [2, 0]}))
    return rows


def test_cli_tuning_freeze_and_outputs(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(ocr, "readiness", lambda cfg: {"ready": True, "version": "test-only"})
    monkeypatch.setattr(ocr, "ocr", lambda pixels, *a, **kw: reading("ABC12" if pixels.min() else ""))
    args = ["--root", str(tmp_path), "--split"]
    assert e3.main(args + ["test"]) == 1
    assert e3.main(args + ["test", "--tune"]) == 1
    assert e3.main(args + ["val", "--tune"]) == 0
    frozen = tmp_path / e3.CONFIG_PATH
    assert json.loads(frozen.read_text())["margin_px"] == 0
    assert e3.main(args + ["val", "--tune"]) == 1
    assert e3.main(args + ["test"]) == 0
    [directory] = list((tmp_path / "outputs/e3/test").iterdir())
    metrics = json.loads((directory / "metrics.json").read_text())
    assert metrics["images_by_kind"] == {"screenshot": 1}
    assert len(metrics["conditions"]) == 4 and metrics["complete"]
    for artifact in ("run_manifest.json", "per_sample.csv", "failure_cases.csv",
                     "condition_summary.csv", "figures/conditions.png"):
        assert (directory / artifact).stat().st_size > 0
    assert len(list((directory / "figures").glob("screenshot_*.png"))) == 4
    config = json.loads(frozen.read_text())
    frozen.write_text(json.dumps(dict(config, margin_px=2)))
    assert e3.main(args + ["test"]) == 1
    frozen.write_text(json.dumps(config))
    (tmp_path / ocr.SELECTED_CONFIG_PATH).write_text("{}")
    assert e3.main(args + ["test"]) == 1


@pytest.mark.parametrize("error", ["leak", "wrong_split", "hash", "duplicate", "out_of_bounds"])
def test_bad_inputs_block_before_ocr(tmp_path, error, capsys):
    rows = fixture(tmp_path)
    if error == "leak":
        rows[1]["capture_group"] = "val"
    elif error == "wrong_split":
        (tmp_path / "data/annotations/targets_val.jsonl").write_text(
            (tmp_path / "data/annotations/targets_test.jsonl").read_text())
    elif error == "hash":
        (tmp_path / "val.png").write_bytes(b"changed")
    elif error == "duplicate":
        rows[1]["image_id"] = rows[0]["image_id"]
    else:
        rows[0]["width"] = 4
    manifest.write_manifest(tmp_path / e2.DEFAULT_MANIFEST, rows)
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert "BLOCKED" in capsys.readouterr().err
    assert not (tmp_path / e3.CONFIG_PATH).exists()


def test_heic_loader(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    image = Image.new("RGB", (48, 32), (10, 50, 90))
    path = tmp_path / "sample.heic"
    heif.from_pillow(image).save(path)
    pixels = e2.load_canonical_rgb(path)
    assert pixels.shape == (32, 48, 3) and pixels.dtype == np.uint8


def test_missing_photo_cannot_silently_shrink_cohort(tmp_path, capsys):
    rows = fixture(tmp_path)
    extra = dict(rows[0], image_id="photo_" + "f" * 12, kind="photo",
                 sha256="f" * 64, relative_path="extra.jpg", format="JPEG")
    manifest.write_manifest(tmp_path / e2.DEFAULT_MANIFEST, rows + [extra])
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert "missing target records" in capsys.readouterr().err


def test_real_four_conditions_on_fictional_screen():
    if not ocr.readiness()["ready"]:
        pytest.skip("requires Tesseract 5 tur+eng")
    image = Image.new("RGB", (720, 130), "white")
    ImageDraw.Draw(image).text((28, 24), "DEMO 42816", font=ImageFont.load_default(size=58), fill="black")
    rgb = np.array(image)
    line = e2.Target("demo", "l1", (8, 6, 700, 116), "DEMO 42816", "verified")
    rows = e3.evaluate_image(rgb, [line], kind="screenshot",
                             regions=[ocr.full_image_region(rgb)], params={}, margin=2)
    assert len(rows) == 4
    assert all(r["before_readable"] and r["after_readable"] is not None for r in rows)
    assert all(r["selection_status"] == "ok" for r in rows)
    assert all(not r["after_readable"] for r in rows if r["strategy"] == "annotated")
