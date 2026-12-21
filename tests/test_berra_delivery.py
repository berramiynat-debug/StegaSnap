"""Check Berra's split v1 handoff offline, without passing ground truth to a model."""

import csv
import json
from pathlib import Path

from blackglass.data import manifest
from blackglass.detection.labels import load_yolo_boxes
from blackglass.eval import e2
from blackglass.eval.target_ids import canonical_id

ROOT = Path(__file__).resolve().parents[1]


def _photos():
    rows = manifest.read_csv(ROOT / e2.DEFAULT_MANIFEST, manifest.MANIFEST_COLUMNS)
    return {r["image_id"]: r for r in rows if r["kind"] == "photo" and r["owner"] == "berra"}


def test_berra_labels_cover_active_photos_only():
    labels = ROOT / "data/labels"
    expected = {Path(row["relative_path"]).stem: row for row in _photos().values()}
    assert len(expected) == 20
    assert {p.stem for p in labels.glob("*__berra__*.txt")} == set(expected)
    for stem, row in expected.items():
        regions = load_yolo_boxes(labels / (stem + ".txt"), int(row["width"]), int(row["height"]))
        assert [r.label for r in regions] == ["screen"]


def test_berra_targets_cover_v1_assignments(monkeypatch):
    with (ROOT / "manifests/transcription_assignments.csv").open(encoding="utf-8", newline="") as stream:
        assignments = [row for row in csv.DictReader(stream) if row["owner"] == "berra"]
    photos = {k: r for k, r in _photos().items() if r["split"] in ("val", "test")}
    assert len(assignments) == len(photos) == 4
    assert {r["image_id"] for r in assignments} == set(photos)
    assert all(r["split"] == "test" and r.items() <= photos[r["image_id"]].items() for r in assignments)
    targets = e2.read_targets(ROOT / "data/annotations/berra/targets_test.jsonl")
    # With no image root the shared checker validates the templates without requiring camera files.
    monkeypatch.chdir(ROOT)
    report = e2.check_cohort(targets, photos, "test")
    assert report["complete"] and report["required_targets"] == report["covered_targets"] == 72
    assert all(t.status == "verified" for t in targets)


def test_screenshot_review_forms_match_v1_without_transcriptions():
    rows = manifest.read_csv(ROOT / e2.DEFAULT_MANIFEST, manifest.MANIFEST_COLUMNS)
    for split in ("val", "test"):
        expected = {}
        for row in rows:
            if row["kind"] != "screenshot" or row["split"] != split:
                continue
            template = json.loads((ROOT / row["gt_path"]).read_text(encoding="utf-8"))
            for line in template["lines"]:
                if line["targets"]:
                    key = row["image_id"], canonical_id(row["template_id"], line["line_id"])
                    expected[key] = Path(row["relative_path"]).name, line["bbox"]
        with (ROOT / f"docs/berra/screenshot_review_{split}.csv").open(encoding="utf-8", newline="") as stream:
            form = list(csv.DictReader(stream))
        assert len(form) == len(expected) == 38
        for item in form:
            key = item["image_id"], item["target_id"]
            assert expected.pop(key) == (item["file"], [int(item[k]) for k in ("x1", "y1", "x2", "y2")])
            assert all(item[k] == "" for k in ("reference_text", "status", "annotator", "verified_by", "notes"))
        assert not expected
