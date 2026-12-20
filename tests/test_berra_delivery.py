"""Check Berra's split v1 handoff offline, without passing ground truth to a model."""

import csv
from pathlib import Path

from blackglass.data import manifest
from blackglass.detection.labels import load_yolo_boxes
from blackglass.eval import e2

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
