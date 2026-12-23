"""Synthetic E3 checks. No official measurements or detector weights are used."""

import csv
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from blackglass import ocr, redaction
from blackglass.contracts import OCRResult, OCRStatus, TextLine, Word
from blackglass.data import manifest
from blackglass.detection import classical, train_yolo, yolo
from blackglass.eval import _common, _detectors, e1, e2, e3
from blackglass.eval.target_overlap import overlap_rows


def reading(text="", failed=False):
    lines = (TextLine("full/l0", "full", (3, 2, 22, 10), text, ()),) if text else ()
    return OCRResult(OCRStatus.ERROR if failed else OCRStatus.OK, lines=lines)


def target(key="first", reference="ABC12"):
    return e2.Target("sample", key, (3, 2, 22, 10), reference, "verified")


def test_margin_reuse_is_exact_and_excludes_crops_and_exports(monkeypatch):
    image = np.full((32, 64, 3), 255, np.uint8)
    calls = []

    def reader(pixels, regions, *, preprocessing, config):
        calls.append((pixels.shape, pixels.min(), config.get("psm"), preprocessing))
        return reading("ABC12" if pixels.min() else "")

    monkeypatch.setattr(ocr, "ocr", reader)
    regions = [ocr.full_image_region(image)]
    options = dict(kind="photo", regions=regions, params={"timeout_s": 180})
    def sweep(cache):
        return [e3.evaluate_image(image, [target()], margin=m, originals=cache, **options)
                for m in (0, 2, 4, 8)]

    baseline = sweep(None)
    reference = calls.copy()
    calls.clear()
    assert sweep({}) == baseline
    assert len(reference) - len(calls) == 3 * 2 * 2
    for predicate in (lambda c: c[2] == 7, lambda c: c[1] == 0):
        assert list(filter(predicate, calls)) == list(filter(predicate, reference))


@pytest.mark.parametrize("failed_call", [1, 2])
def test_margin_reuse_retries_errors_and_separates_inputs(monkeypatch, failed_call):
    calls = []
    def reader(*a, **kw):
        calls.append(kw)
        return reading("ABC12", failed=len(calls) == failed_call)

    monkeypatch.setattr(ocr, "ocr", reader)
    image = np.full((32, 64, 3), 255, np.uint8)
    regions = [ocr.full_image_region(image)]
    cache = {}
    e3._original(image, regions, "raw", {}, cache)
    assert not cache
    e3._original(image, regions, "raw", {}, cache)
    e3._original(image.copy(), regions, "raw", {}, cache)
    assert len(calls) == 4
    e3._original(image, regions, "raw", {"timeout_s": 180}, cache)
    e3._original(image, regions, "adaptive", {}, cache)
    e3._original(image, [ocr.full_image_region(image, "other")], "raw", {}, cache)
    image[0, 0] = 0
    e3._original(image, regions, "raw", {}, cache)
    assert len(cache) == 5 and len(calls) == 12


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


def test_solo_v2_never_overwrites_v1_or_accepts_v1_weights(tmp_path):
    with pytest.raises(SystemExit):
        e3.main(["--root", str(tmp_path), "--solo-v2", "--split", "val", "--tune",
                 "--config", "configs/validation-selected/e3.json.bak"])
    with pytest.raises(ValueError, match="separately validated"):
        _detectors.selected_detector(tmp_path, tmp_path / "manifest.csv", "yolo",
                                     weights=tmp_path / yolo.DEFAULT_WEIGHTS, solo_v2=True)
    (tmp_path / "outputs/e3-solo-v2/test").mkdir(parents=True)
    with pytest.raises(SystemExit):
        e3.main(["--root", str(tmp_path), "--solo-v2", "--split", "test"])
    assert not (tmp_path / e3.CONFIG_PATH).exists()


def test_solo_v3_changes_only_the_time_limit():
    v2, v3 = (json.loads(Path(f"configs/e3_solo_{v}_policy.json").read_text(encoding="utf-8")) for v in ("v2", "v3"))
    assert {key for key in v2.keys() | v3.keys() if v2.get(key) != v3.get(key)} == {
        "policy", "decision", "ocr_timeout_s"}
    assert (v3["policy"], v3["ocr_timeout_s"]) == (e3.SOLO_POLICIES["solo_v3"], e3.SOLO_TIMEOUTS["solo_v3"])
    with pytest.raises(SystemExit):
        e3.main(["--solo-v2", "--solo-v3"])


def test_parallel_images_keep_serial_rows(tmp_path, monkeypatch):
    keys = ["a", "b", "c", "d"]
    pixels = {key: np.full((40, 40 + 8 * i, 3), 255, np.uint8) for i, key in enumerate(keys)}

    def read(image, *args, **kwargs):
        time.sleep(0.02 if image.shape[1] == 40 else 0)  # the first image finishes last
        return reading("ABC12" if image.min() else "")

    monkeypatch.setattr(ocr, "ocr", read)
    items = {key: [SimpleNamespace(**{**vars(target()), "image_id": key})] for key in keys}
    cohort = SimpleNamespace(images={key: {"kind": "screenshot"} for key in keys}, by_image=items, excluded=[],
                             coverage={}, sha256="0" * 64, seed=0, pixels=lambda root, key: pixels[key].copy())
    config = {"policy": e3.POLICY, "backend": "classical", "e2_crop_pad_px": 0, "line_psm": 7}
    tables = []
    for workers in (1, 4):
        _, directory = e3._run_margin(tmp_path, {}, "val", tmp_path / str(workers), cohort, config, {"timeout_s": 1},
                                      0, None, [], {"version": "test-only"}, {}, {}, workers)
        tables.append((directory / "per_sample.csv").read_bytes())
    assert tables[0] == tables[1] and tables[0].count(b"\n") == 1 + 4 * len(keys)


def test_unique_outside_token_is_a_collision_even_with_perfect_coverage(monkeypatch):
    reference = "T.C. No: 12345"
    rgb = np.full((32, 64, 3), 255, np.uint8)
    item = target(reference=reference)

    def reader(pixels, *a, **kw):
        masked = not pixels.min()
        if kw["config"].get("psm") == 7:
            return reading("" if masked else reference)
        text = "Personel No: 123" if masked else reference
        y = 20 if masked else 4
        words = tuple(Word(str(i), "full", (4 + i * 6, y, 8 + i * 6, y + 4), token, 95)
                      for i, token in enumerate(text.split()))
        return OCRResult(OCRStatus.OK, words=words, lines=reading(text).lines)

    monkeypatch.setattr(ocr, "ocr", reader)
    rows = e3.evaluate_image(rgb, [item], kind="photo", regions=[], params={}, margin=2)
    for row in rows:
        if row["strategy"] == "pipeline":
            assert row["after_regional_readable"] and not row["after_outside_match"]
            continue
        assert row["target_coverage"] == 1 and row["after_cer"] == 1
        assert row["after_matched_tokens"] == row["after_outside_tokens"] == ["No:"]
        assert row["after_readable"] and row["after_full_match"] and row["after_outside_only"]
        assert row["after_collision"] and not row["after_repeated"] and not row["after_ambiguous"]
        assert row["after_regional_match"] is row["after_regional_readable"] is False
        stats = e3.summarize([row])
        assert stats["rate"] == 1 and stats["regional_rate"] == 0
        assert stats["after_outside_only"] == stats["residual_from_outside_only"] == 1
    assert rgb.min() == 255


def test_spatial_overlap_half_open_mixed_and_unknown_geometry():
    box = (2, 1, 23, 11)
    inside = Word("w0", "full", (22, 1, 25, 3), "e\u0301", 82)
    outside = Word("w1", "full", (23, 1, 25, 3), "é", 90)
    result = redaction.evidence("é", "", "é é", words=(inside, outside), box=box)
    assert result["regional_tokens"] == result["outside_tokens"] == ["é"]
    assert result["repeated"] and result["regional_readable"] and not result["outside_only"]
    assert result["mixed_match"]
    invalid = Word("w2", "full", (5, 1, 5, 3), "é", 90)
    assert redaction.evidence("é", "", "é", words=(invalid,), box=box)["regional_readable"] is None
    assert redaction.evidence("é", "", "é", words=(outside,), box=box)["outside_only"]
    partial = redaction.evidence("é", "", "é é", words=(outside,), box=box)
    assert partial["readable"] and partial["regional_readable"] is partial["outside_only"] is None
    assert redaction.evidence("ABC12", "ABC1X", "", box=box)["regional_readable"]
    for crop, full in [(None, "é"), ("", None)]:
        failed = redaction.evidence("é", crop, full, words=(inside,), box=box)
        assert failed["readable"] is failed["regional_readable"] is None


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


def write_ocr_record(path, record):
    # Simulate the producer independently, including non-ASCII and nested data.
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    checksum = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(dict(record, record_sha256=checksum), indent=2, ensure_ascii=False),
                    encoding="utf-8")


def fixture(root, *, kind="screenshot", backend="classical", selected_ocr=True, mixed=False):
    for directory in ("data/annotations", "data/labels", "manifests", "configs/validation-selected"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    rows = []
    for index, stage in enumerate(("val", "test")):
        template = root / f"{stage}.json"
        template.write_text(json.dumps({"template_id": stage, "width": 32, "height": 16, "lines": [
            {"line_id": 0, "targets": []},
            {"line_id": 1, "targets": ["fictional"], "bbox": [3, 2, 22, 10]}]}))
        image = root / f"{stage}.png"
        Image.new("RGB", (32, 16), (200 + index, 180, 160)).save(image)
        image_id = kind + "_" + _common.file_sha256(image)[:12]
        (root / f"data/labels/{stage}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        rows.append({"image_id": image_id, "kind": kind, "split": stage,
                     "source": "generated", "owner": "generator", "licence": "team-own",
                     "template_type": "email_view",
                     "gt_path": template.name,
                     "relative_path": image.name, "capture_group": stage, "template_id": stage,
                     "format": "PNG", "sha256": _common.file_sha256(image), "width": 32, "height": 16})
        item = {"schema_version": e2.TARGET_SCHEMA, "target_id": f"{stage}/L01", "image_id": image_id,
                "verified_by": "fixture reviewer",
                "region_id": None, "box_xyxy": [3, 2, 22, 10], "status": "verified",
                "reference_text": "ABC12"}
        items = [item]
        if mixed:
            assert kind == "photo"
            screen = root / f"{stage}_screen.png"
            Image.new("RGB", (32, 16), (120 + index, 130, 140)).save(screen)
            digest = _common.file_sha256(screen)
            rows.append(dict(rows[-1], image_id="screenshot_" + digest[:12], kind="screenshot",
                             relative_path=screen.name, sha256=digest))
            items.append(dict(item, image_id=rows[-1]["image_id"]))
        (root / f"data/annotations/targets_{stage}.jsonl").write_text(
            "\n".join(map(json.dumps, items)), encoding="utf-8")
    manifest.write_manifest(root / e2.DEFAULT_MANIFEST, rows)
    (root / "manifests/split_v1.json").write_text(json.dumps({
        "version": "v1", "seed": 42, "created_utc": "fixture", "ratios": [.7, .15, .15],
        "groups": {"val": "val", "test": "test"}}), encoding="utf-8")
    paths = {"manifest": root / e2.DEFAULT_MANIFEST, "split": root / "manifests/split_v1.json",
             "targets": root / "data/annotations/targets_val.jsonl"}
    provenance = {"selected_on": "val", "manifest_sha256": _common.file_sha256(paths["manifest"]),
                  "split_file_sha256": _common.file_sha256(paths["split"])}
    if selected_ocr:
        write_ocr_record(root / ocr.SELECTED_CONFIG_PATH, {
            "crop_pad_px": 4, "criterion": "ölçüm",
            **provenance, "params": {k: v for k, v in ocr.DEFAULT_CONFIG.items() if k != "tesseract_cmd"},
            "line_psm": 7, "ocr_version": ocr.OCR_VERSION, "grid": e2.TUNE_GRID, "n_lines": len(items),
            "targets_sha256": _common.file_sha256(paths["targets"]),
            "cohort_sha256": e2.load_cohort(root, paths, "val").sha256})
    detector = {}
    if backend == "yolo":
        weights = root / yolo.DEFAULT_WEIGHTS
        weights.parent.mkdir()
        weights.write_bytes(b"mock weights")
        trial = {"conf": 0.4, "macro_f1": 1.0, "precision": 1.0}
        (root / _detectors.YOLO_CONFIG).write_text(json.dumps({
            **provenance, "conf": 0.4, "iou_threshold": 0.5, "criterion": "macro_f1",
            "weights_sha256": _common.file_sha256(weights), "val_metrics": trial, "sweep": [trial]}))
        detector = {"weights": yolo.DEFAULT_WEIGHTS.as_posix(), "conf": 0.4}
    elif kind == "photo":
        classical.tune_classical(root=root, candidates=[{"canny_low": 34.0}])
    else:
        params = classical.resolve_config({"canny_low": 34.0})
        digest = classical.config_sha256(params)
        metrics = {"macro_f1": 1.0, "mean_iou": 1.0, "predicted_boxes": 1}
        (root / classical.DEFAULT_CONFIG_PATH).write_text(json.dumps({
            **provenance, "schema_version": classical.CONFIG_RECORD_SCHEMA, "objective": "macro_f1",
            "params": params, "config_sha256": digest, "metrics": metrics,
            "trials": [{**metrics, "config_sha256": digest}]}))
    (root / "configs/e3_policy.json").write_text(json.dumps({
        "policy": e3.POLICY, "backend": backend, "decision": "fixture only",
        "detector": detector, "candidates": [2, 0]}))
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
    for changed in (dict(config, detector={"canny_low": 66}), dict(config, trials=[]),
                    dict(config, ocr={}), dict(config, selected_on="test")):
        frozen.write_text(json.dumps(changed))
        assert e3.main(args + ["test"]) == 1
    frozen.write_text(json.dumps(config))
    detector = tmp_path / classical.DEFAULT_CONFIG_PATH
    original = detector.read_bytes()
    detector.write_bytes(original + b" ")
    assert e3.main(args + ["test"]) == 1
    assert e1.main(args + ["test", "--detector", "classical"]) != 0
    detector.write_bytes(original)
    (tmp_path / ocr.SELECTED_CONFIG_PATH).write_text("{}")
    assert e3.main(args + ["test"]) == 1
    assert len(list((tmp_path / "outputs/e3/test").iterdir())) == 1


def test_cli_freezes_e3_timeout_without_changing_e2(tmp_path, monkeypatch):
    fixture(tmp_path)
    monkeypatch.setattr(ocr, "readiness", lambda cfg: {"ready": True, "version": "test-only"})

    def read(pixels, *args, config, **kwargs):
        assert config["timeout_s"] == 180
        return reading("ABC12" if pixels.min() else "")

    monkeypatch.setattr(ocr, "ocr", read)
    ocr_path = tmp_path / ocr.SELECTED_CONFIG_PATH
    ocr_bytes = ocr_path.read_bytes()
    policy_path = tmp_path / "configs/e3_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    args = ["--root", str(tmp_path), "--split"]
    policy_path.write_text(json.dumps(dict(policy, ocr_timeout_s=1)), encoding="utf-8")
    assert e3.main(args + ["val", "--tune"]) == 1
    policy_path.write_text(json.dumps(dict(policy, ocr_timeout_s=180)), encoding="utf-8")
    assert e3.main(args + ["val", "--tune"]) == 0
    frozen = json.loads((tmp_path / e3.CONFIG_PATH).read_text(encoding="utf-8"))
    assert frozen["ocr_timeout_s"] == 180
    assert frozen["ocr"]["timeout_s"] == json.loads(ocr_bytes)["params"]["timeout_s"]

    # The test uses the execution budget selected in validation, even if the policy now differs.
    policy_path.write_text(json.dumps(dict(policy, ocr_timeout_s=240)), encoding="utf-8")
    assert e3.main(args + ["test"]) == 0
    [directory] = list((tmp_path / "outputs/e3/test").iterdir())
    assert json.loads((directory / "metrics.json").read_text())["ocr_timeout_s"] == 180
    assert json.loads((directory / "run_manifest.json").read_text())["config"]["ocr"]["timeout_s"] == 180
    assert ocr_path.read_bytes() == ocr_bytes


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


@pytest.mark.parametrize("stage", ["val", "test"])
def test_missing_screenshot_blocks_both_runners(tmp_path, fake_engine, capsys, stage):
    fixture(tmp_path, kind="photo", mixed=True)
    if stage == "test":
        assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 0
        fake_engine.clear()
    path = tmp_path / f"data/annotations/targets_{stage}.jsonl"
    photo, screen = path.read_text().splitlines()
    path.write_text(photo)
    args = ["--root", str(tmp_path), "--split", stage]
    assert e2.main(args) == e3.main(args + (["--tune"] if stage == "val" else [])) == 1
    errors = capsys.readouterr().err
    assert errors.count(json.loads(screen)["image_id"]) == 2
    assert errors.count(f"{stage}/L01") == 2
    assert not fake_engine
    assert all(not (tmp_path / "outputs" / runner / stage).exists() for runner in ("e2", "e3"))


def test_illegible_screenshot_counts_for_coverage_but_only_photo_is_scored(tmp_path):
    fixture(tmp_path, kind="photo", mixed=True, selected_ocr=False)
    paths = {"manifest": tmp_path / e2.DEFAULT_MANIFEST, "split": tmp_path / "manifests/split_v1.json",
             "targets": tmp_path / "data/annotations/targets_val.jsonl"}
    photo, screen = map(json.loads, paths["targets"].read_text().splitlines())
    screen.update(status="illegible", reference_text="")
    paths["targets"].write_text(json.dumps(screen) + "\n" + json.dumps(photo))
    cohort = e2.load_cohort(tmp_path, paths, "val")
    assert cohort.coverage["complete"] and cohort.coverage["covered_targets"] == 2
    assert set(cohort.by_image) == {photo["image_id"]}
    assert cohort.excluded == [{"image_id": screen["image_id"], "target_id": "val/L01", "reason": "illegible"}]
    (tmp_path / "val_screen.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        e2.load_cohort(tmp_path, paths, "val")


def test_shared_coverage_checks_screenshot_geometry_and_duplicate_boxes(tmp_path):
    fixture(tmp_path, kind="photo", mixed=True)
    images = {r["image_id"]: r for r in manifest.read_csv(tmp_path / e2.DEFAULT_MANIFEST, manifest.MANIFEST_COLUMNS)}
    photo, screen = e2.read_targets(tmp_path / "data/annotations/targets_val.jsonl")
    coverage = e2.check_cohort([photo], images, "val", tmp_path)
    assert coverage["required_by_kind"] == {"photo": 1, "screenshot": 1}
    assert coverage["missing_by_kind"] == {"photo": 0, "screenshot": 1}
    assert coverage["missing_targets"] == {screen.image_id: ["val/L01"]}
    edge = (22, 2, 30, 10)
    moved_photo = e2.Target(photo.image_id, photo.target_id, edge, photo.reference, "verified")
    assert e2.check_cohort([moved_photo, screen], images, "val", tmp_path)["complete"]
    with pytest.raises(ValueError, match="misses screenshot line"):
        e2.check_cohort([photo, e2.Target(screen.image_id, screen.target_id, edge, "", "illegible")],
                        images, "val", tmp_path)
    template = tmp_path / "val.json"
    contents = json.loads(template.read_text())
    contents["lines"].append({"line_id": 8, "targets": ["b"], "bbox": [3, 11, 22, 15]})
    template.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="duplicate box"):
        e2.check_cohort([photo, e2.Target(photo.image_id, "val/L08", photo.box, "", "illegible")],
                        images, "val", tmp_path)


@pytest.fixture
def fake_engine(monkeypatch):
    calls = []
    monkeypatch.setattr(ocr, "tesseract_info", lambda config=None: {
        "available": True, "cmd": "mock", "version": "mock", "languages": ["eng", "tur"]})

    def reader(pixels, *args, preprocessing, config):
        calls.append((preprocessing, pixels.shape, config["psm"]))
        return reading("ABC12" if pixels.min() else "")

    monkeypatch.setattr(ocr, "ocr", reader)
    return calls


@pytest.mark.parametrize(("field", "value"), [
    ("crop_pad_px", -1), ("crop_pad_px", True), ("line_psm", 3), ("line_psm", 7.0),
])
def test_invalid_frozen_line_settings_with_valid_checksum(tmp_path, field, value, fake_engine, capsys):
    fixture(tmp_path)
    path = tmp_path / ocr.SELECTED_CONFIG_PATH
    write_ocr_record(path, {**e2._read_frozen(path), field: value})
    args = ["--root", str(tmp_path), "--split", "val"]
    assert e2.main(args) == e3.main(args + ["--tune"]) == 1
    assert capsys.readouterr().err.count(field) == 2
    assert not fake_engine and not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("change", ["missing", "bad_digest", "params", "metadata"])
def test_e3_rejects_changed_ocr_record_before_tuning(tmp_path, fake_engine, capsys, change):
    fixture(tmp_path)
    path = tmp_path / ocr.SELECTED_CONFIG_PATH
    record = json.loads(path.read_text(encoding="utf-8"))
    if change == "missing":
        del record["record_sha256"]
    elif change == "bad_digest":
        record["record_sha256"] = "0" * 64
    elif change == "params":
        record["params"]["clahe_clip"] = 3.0  # still in the grid
    else:
        record["criterion"] = "changed"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert "record_sha256" in capsys.readouterr().err
    assert not fake_engine and not (tmp_path / "outputs").exists()
    assert not (tmp_path / e3.CONFIG_PATH).exists()


def test_mixed_cohort_uses_shared_check_and_team_metrics(tmp_path, monkeypatch, fake_engine, capsys):
    fixture(tmp_path, kind="photo", mixed=True, selected_ocr=False)
    checks = []
    original = e2.check_cohort

    def check(targets, images, split, root):
        report = original(targets, images, split, root)
        checks.append((split, report["required_by_kind"]))
        return report

    monkeypatch.setattr(e2, "check_cohort", check)
    args = ["--root", str(tmp_path), "--split"]
    for stage in ("val", "test"):
        options = args + [stage]
        if stage == "val":
            options.append("--tune")
        assert e2.main(options + (["--pad", "1"] if stage == "val" else [])) == 0
        [path] = (tmp_path / "outputs/e2" / stage).glob("*/metrics.json")
        metrics = json.loads(path.read_text(encoding="utf-8"))
        digest = metrics.pop("cohort_sha256")  # Team metrics have the report and a sibling run manifest.
        assert metrics["crop_pad_px"] == 1 and metrics["line_psm"] == 7
        path.write_text(json.dumps(metrics))
        fake_engine.clear()
        e3_args = options + ["--e2-metrics", str(path)]
        assert e3.main(e3_args) == 0
        for output in (tmp_path / "outputs/e3" / stage).glob("*/metrics.json"):
            data = json.loads(output.read_text())
            assert data["cohort"] == metrics["cohort"] and data["cohort_sha256"] == digest
            assert data["images_by_kind"] == {"photo": 1, "screenshot": 1}
            assert data["e2_crop_pad_px"] == 1 and data["line_psm"] == 7
            assert data["margin_px"] in (0, 2)
        if stage == "val":
            assert {shape for _, shape, psm in fake_engine if psm == 7} == {(12, 23, 3), (8, 19, 3)}
    # E2 test checks its frozen validation inputs by hash. E3 test rebuilds the validation cohort.
    assert checks == [(stage, {"photo": 1, "screenshot": 1})
                      for stage in ("val", "val", "test", "test", "val")]
    fake_engine.clear()
    path.write_text(json.dumps(dict(metrics, crop_pad_px=2)))
    assert e3.main(e3_args) == 1
    path.write_text(json.dumps(metrics))
    targets = tmp_path / "data/annotations/targets_test.jsonl"
    targets.write_text(targets.read_text().replace("ABC12", "XYZ12"))
    assert e3.main(e3_args) == 1
    assert capsys.readouterr().err.count("supplied E2 run") == 2
    assert not fake_engine


def test_team_e2_record_and_template_coverage(tmp_path, fake_engine, capsys):
    template = tmp_path / "val.json"
    fixture(tmp_path)
    path = tmp_path / ocr.SELECTED_CONFIG_PATH
    data = e2._read_frozen(path)
    del data["cohort_sha256"]
    data.update(dataset_manifest_sha256=data.pop("manifest_sha256"),
                split_sha256=data.pop("split_file_sha256"),
                cohort={"complete": True, "required_images": 1, "covered_images": 1,
                        "missing_images": [], "required_targets": 1, "covered_targets": 1,
                        "missing_targets": {}, "required_by_kind": {"photo": 0, "screenshot": 1},
                        "missing_by_kind": {"photo": 0, "screenshot": 0}},
                validation_targets="data/annotations/targets_val.jsonl",
                validation_targets_sha256=data.pop("targets_sha256"),
                validation_templates_sha256=e2._digest({template.name: _common.file_sha256(template)}))
    write_ocr_record(path, data)
    args = ["--root", str(tmp_path), "--split"]
    assert e3.main(args + ["val", "--tune"]) == 0
    assert e3.main(args + ["test"]) == 0
    fake_engine.clear()
    template.write_text(template.read_text() + " ")
    assert e3.main(args + ["test"]) == 1
    assert "template or cohort" in capsys.readouterr().err
    contents = json.loads(template.read_text())
    contents["lines"].append({"line_id": 8, "targets": ["b"], "bbox": [2, 11, 13, 15]})
    template.write_text(json.dumps(contents))
    assert e3.main(args + ["val"]) == 1
    assert "val/L08" in capsys.readouterr().err
    assert not fake_engine


def test_box_overlap_is_per_image_and_excludes_edge_contact():
    boxes = [("a", "L01", (0, 0, 4, 4)), ("a", "L02", (3, 3, 6, 5)),
             ("a", "L03", (3, 0, 5, 1)), ("a", "L04", (6, 0, 7, 5)),
             ("b", "L01", (0, 0, 4, 4))]
    targets = [e2.Target(image, key, box, "text", "verified") for image, key, box in boxes]
    rows = list(overlap_rows(targets))
    assert [row["overlaps"] for row in rows] == [2, 1, 1, 0, 0]
    assert rows[0]["other_target_ids"] == "L02 L03"
    with pytest.raises(ValueError, match="duplicate"):
        list(overlap_rows(targets + targets))


def test_threshold_writer_and_reader_agree(tmp_path, monkeypatch):
    fixture(tmp_path, kind="photo", backend="yolo")
    path = tmp_path / _detectors.YOLO_CONFIG
    path.unlink()
    monkeypatch.setattr(yolo.YoloDetector, "predict", lambda self, p: [
        yolo.Region("r", (8, 4, 24, 12), "screen", 0.4)])
    args = ["select-threshold", "--root", str(tmp_path)]
    assert train_yolo.main(args) == 0
    detector = _detectors.selected_detector(tmp_path, tmp_path / e2.DEFAULT_MANIFEST, "yolo")
    assert detector.params["conf"] == 0.4
    assert train_yolo.main(args) == 1


def _e1_test_manifest(root):
    # Current E1 keeps separate runs. The previous runner wrote directly to test/.
    [path] = [
        *root.glob("outputs/e1/test/*/run_manifest.json"),
        *root.glob("results/e1/test/run_manifest.json"),
    ]
    return json.loads(path.read_text(encoding="utf-8"))


def test_yolo_cache_and_e1_e3_parity(tmp_path, monkeypatch, fake_engine, capsys):
    fixture(tmp_path, kind="photo", backend="yolo")
    loads, predictions, exports = [], [], []
    export = redaction.export_png

    class Model:
        def __init__(self, path):
            loads.append(path)

        def predict(self, *, source, conf, iou, device, verbose):
            assert tuple(source[0, 0]) in ((160, 180, 200), (160, 180, 201))
            predictions.append((conf, iou, device))
            return []  # a valid empty detection must also be cached

    def track(pixels):
        exports.append(int((pixels[:, :, 0] == 0).sum()))
        return export(pixels)

    monkeypatch.setattr(yolo, "_import_ultralytics", lambda: Model)
    monkeypatch.setattr(redaction, "export_png", track)
    args = ["--root", str(tmp_path), "--split"]
    assert e3.main(args + ["val", "--tune"]) == 0
    assert len(loads) == 1 and predictions == [(0.4, 0.5, "cpu")]
    assert len(exports) == 8 and set(exports) == {0, 19 * 8, 23 * 12}
    # The original full page is read once per mode and reused. Crops and exports are read for each margin.
    # 2 original pages + 2 modes x 2 margins x (1 original crop + 2 exports x crop / full)
    assert len(fake_engine) == 2 + 2 * 2 * (1 + 2 * 2)
    assert {shape for _, shape, psm in fake_engine if psm == 7} == {(12, 23, 3), (8, 19, 3)}
    frozen = json.loads((tmp_path / e3.CONFIG_PATH).read_text())
    assert frozen["frozen_inputs"]["detector_config"] == _common.file_sha256(tmp_path / _detectors.YOLO_CONFIG)
    assert frozen["frozen_inputs"]["weights"] == _common.file_sha256(tmp_path / yolo.DEFAULT_WEIGHTS)
    assert e1.main(args + ["test", "--detector", "yolo", "--conf", "0.25"]) != 0
    assert "BLOCKED" in capsys.readouterr().err
    assert e1.main(args + ["test", "--detector", "yolo"]) == 0
    log = _e1_test_manifest(tmp_path)
    if "inputs" in log:
        assert log["config"]["yolo_conf"] == frozen["detector"]["conf"]
        assert log["inputs"]["weights"]["sha256"] == frozen["frozen_inputs"]["weights"]
        assert log["inputs"]["yolo_config"]["sha256"] == frozen["frozen_inputs"]["detector_config"]
    else:
        assert log["yolo_conf"] == frozen["detector"]["conf"]
        assert log["weights_sha256"] == frozen["frozen_inputs"]["weights"]
    assert e3.main(args + ["test"]) == 0
    assert len(loads) == 3 and predictions == [(0.4, 0.5, "cpu")] * 3
    (tmp_path / yolo.DEFAULT_WEIGHTS).write_bytes(b"replaced")
    assert e3.main(args + ["test"]) == 1
    assert e1.main(args + ["test", "--detector", "yolo"]) != 0
    assert len(loads) == 3


def test_changed_record_during_tuning_cannot_be_frozen(tmp_path, monkeypatch, fake_engine, capsys):
    fixture(tmp_path, kind="photo")
    path = tmp_path / classical.DEFAULT_CONFIG_PATH

    def drift(image, **kwargs):
        path.write_bytes(path.read_bytes() + b" ")
        return []

    monkeypatch.setattr(classical, "detect", drift)
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert "detector_config changed during evaluation" in capsys.readouterr().err
    assert not (tmp_path / e3.CONFIG_PATH).exists()


def test_cache_identity_and_mutating_detector(tmp_path, monkeypatch):
    fixture(tmp_path, kind="photo")
    settings = _detectors.selected_detector(tmp_path, tmp_path / e2.DEFAULT_MANIFEST, "classical")
    calls = []

    def detect(image, *, backend, config):
        calls.append(config["canny_low"])
        image[:] = 0
        return [ocr.full_image_region(image)]

    monkeypatch.setattr(classical, "detect", detect)
    rgb = np.full((10, 20, 3), 100, np.uint8)
    cached = e3._photo_detector(settings)
    row = {"image_id": "a", "sha256": "1"}
    first = cached(row, rgb)
    assert first is cached(row, rgb) and isinstance(first, tuple)
    cached(dict(row, image_id="b"), rgb)
    cached(dict(row, sha256="2"), rgb)
    e3._photo_detector(settings)(row, rgb)
    assert calls == [34.0] * 4 and rgb.min() == 100


def test_classical_and_e2_e3_use_same_validation_records(tmp_path, monkeypatch, fake_engine, capsys):
    fixture(tmp_path, kind="photo", selected_ocr=False)
    args = ["--root", str(tmp_path), "--split"]
    val = args + ["val", "--tune"]
    path = tmp_path / "data/annotations/targets_val.jsonl"
    line = json.loads(path.read_text())
    template = tmp_path / "val.json"
    contents = json.loads(template.read_text())
    contents["lines"].append({"line_id": 2, "targets": ["b"], "bbox": [3, 11, 22, 15]})
    template.write_text(json.dumps(contents))
    excluded = dict(line, target_id="val/L02", box_xyxy=[3, 11, 22, 15], reference_text="", status="illegible")
    path.write_text(json.dumps(line) + "\n" + json.dumps(excluded))
    assert e2.main(val) == 0
    assert e3.main(val) == 0
    assert e1.main(args + ["test", "--detector", "classical"]) == 0
    log = _e1_test_manifest(tmp_path)
    frozen = json.loads((tmp_path / e3.CONFIG_PATH).read_text())
    if "inputs" in log:
        params = log["config"]["classical_params"]
        detector_hash = log["inputs"]["classical_config"]["sha256"]
    else:
        selected = log["validation_selected"]["classical"]
        params = selected["params"]
        detector_hash = selected["frozen_inputs"]["detector_config"]
    assert params == frozen["detector"]
    assert params["canny_low"] == 34
    assert detector_hash == frozen["frozen_inputs"]["detector_config"]
    assert e2.main(args + ["test"]) == 0
    [metrics_path] = (tmp_path / "outputs/e2/test").glob("*/metrics.json")
    test_args = args + ["test", "--e2-metrics", str(metrics_path)]
    assert e3.main(test_args) == 0
    for stage in ("val", "test"):
        [e2_dir] = (tmp_path / "outputs/e2" / stage).iterdir()
        metrics = json.loads((e2_dir / "metrics.json").read_text(encoding="utf-8"))
        for directory in (tmp_path / "outputs/e3" / stage).iterdir():
            data = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
            assert data["cohort_sha256"] == metrics["cohort_sha256"]
            assert data["excluded"] == metrics["excluded"]
            assert data["targets"] == metrics["counts"]["targets"]
            with (directory / "per_sample.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 4 and {r["target_id"] for r in rows} == {f"{stage}/L01"}
    test_path = tmp_path / "data/annotations/targets_test.jsonl"
    test_path.write_text(json.dumps(dict(json.loads(test_path.read_text()), reference_text="other")))
    assert e3.main(test_args) == 1
    assert "differs from the supplied E2 run" in capsys.readouterr().err
    path.write_text(json.dumps(dict(line, reference_text="drift")) + "\n" + json.dumps(excluded))
    assert e3.main(args + ["val"]) == 1
    assert "differs from E2 validation" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["conf", "iou", "device", "weights", "sweep", "selected_on",
                                    "manifest_sha256", "missing", "ocr", "classical", "classical_hash",
                                    "classical_losing_trial"])
def test_bad_validation_evidence_blocks_before_model_and_ocr(tmp_path, change, fake_engine, capsys):
    backend = "classical" if change.startswith("classical") else "yolo"
    fixture(tmp_path, kind="photo", backend=backend)
    path = tmp_path / _detectors.CONFIGS[backend]
    record = json.loads(path.read_text())
    if change in ("conf", "iou", "device", "classical"):
        path = tmp_path / "configs/e3_policy.json"
        record = json.loads(path.read_text())
        record["detector"].update({"classical": {"canny_low": 80}, "conf": {"conf": 0.7},
                                   "device": {"device": "cuda"}, "iou": {"iou": 0.4}}[change])
    elif change == "weights":
        (tmp_path / yolo.DEFAULT_WEIGHTS).write_bytes(b"wrong weights")
    elif change == "missing":
        path.unlink()
    elif change == "ocr":
        path = tmp_path / ocr.SELECTED_CONFIG_PATH
        record = {"selected_on": "val", "params": {}}
    elif change == "classical_hash":
        record["params"]["canny_low"] = 12
    elif change == "classical_losing_trial":
        record["trials"].append({"macro_f1": 1.0, "mean_iou": 1.0, "predicted_boxes": 1,
                                 "config_sha256": "1" * 64})
    else:
        record[change] = "test"
    if change != "missing":
        path.write_text(json.dumps(record))
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 1
    assert "BLOCKED" in capsys.readouterr().err
    assert not fake_engine and not (tmp_path / e3.CONFIG_PATH).exists()
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("issue", ["bool", "duplicate", "empty", "illegible", "other_split", "region",
                                   "out_of_bounds", "missing_photo", "hash", "dimensions",
                                   "legacy_id", "wrong_template", "draft", "no_reviewer", "blank_reviewer"])
def test_identical_cohort_rejections_before_ocr(tmp_path, issue, fake_engine, capsys):
    rows = fixture(tmp_path, kind="photo", selected_ocr=False)
    path = tmp_path / "data/annotations/targets_val.jsonl"
    line = json.loads(path.read_text())
    if issue == "bool":
        line["box_xyxy"][0] = True
    elif issue == "legacy_id":
        line["target_id"] = "val/t01"
    elif issue == "wrong_template":
        line["target_id"] = "test/L01"
    elif issue == "draft":
        line["status"] = "pending_review"
    elif issue == "no_reviewer":
        del line["verified_by"]
    elif issue == "blank_reviewer":
        line["verified_by"] = "  "
    elif issue == "empty":
        line["reference_text"] = "  "
    elif issue == "illegible":
        line["status"] = "illegible"
    elif issue == "region":
        del line["region_id"]
    elif issue == "out_of_bounds":
        line["box_xyxy"][2] = 33
    elif issue == "hash":
        (tmp_path / "val.png").write_bytes(b"changed")
    elif issue == "dimensions":
        rows[0]["width"] = 33
        manifest.write_manifest(tmp_path / e2.DEFAULT_MANIFEST, rows)
    lines = [] if issue == "missing_photo" else [line]
    if issue == "other_split":
        lines.append(dict(line, image_id=rows[1]["image_id"], status="illegible", reference_text=""))
    if issue == "duplicate":
        lines.append(line)
    path.write_text("\n".join(json.dumps(t) for t in lines))
    (tmp_path / ocr.SELECTED_CONFIG_PATH).write_text("{}")
    args = ["--root", str(tmp_path), "--split", "val", "--tune"]
    assert e2.main(args + ["--force"]) == e3.main(args) == 1
    assert capsys.readouterr().err.count("BLOCKED") == 2
    assert not fake_engine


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
