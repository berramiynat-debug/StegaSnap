"""Capture-group split coverage using temporary manifests."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PIL import Image

from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, read_csv, write_manifest
from blackglass.data.manifest import main as build_main
from blackglass.data.split import assign_groups, check_leakage, main


@pytest.fixture
def root(tmp_path: Path) -> Path:
    templates = tmp_path / "data/templates"
    screens = templates / "screens"
    photos = tmp_path / "data/raw/photos"
    screens.mkdir(parents=True)
    photos.mkdir(parents=True)
    records = ["template_id,template_type\n"]
    for template_type, size, color in (("email_view", 3, 30), ("portal", 8, 50)):
        for index in range(1, size + 1):
            template_id = f"{template_type}_{index:03d}"
            records.append(f"{template_id},{template_type}\n")
            Image.new("RGB", (3, 2), (index, color, 0)).save(screens / f"{template_id}.png")
    Image.new("RGB", (2, 3)).save(photos / "portal_001__cemre__01.jpg")
    (templates / "templates_manifest.csv").write_text("".join(records), encoding="utf-8")
    assert build_main(["build", "--root", str(tmp_path), "--strict"]) == 0
    return tmp_path


def _freeze(root: Path, *options: str) -> int:
    return main(["freeze", "--version", "v1", "--seed", "42", "--root", str(root), *options])


def test_freeze_stratifies_and_prevents_leakage(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--root", str(root)]) == 1
    assert "missing split" in capsys.readouterr().err
    assert _freeze(root) == 0
    frozen = json.loads((root / "manifests/split_v1.json").read_text(encoding="utf-8"))
    assert frozen["version"] == "v1"
    assert frozen["seed"] == 42
    assert frozen["ratios"] == [0.7, 0.15, 0.15]
    assert datetime.fromisoformat(frozen["created_utc"]).utcoffset() == timedelta(0)
    assert len(frozen["groups"]) == 11

    rows = read_csv(root / MANIFEST_PATH, COLUMNS)
    for template_type in ("email_view", "portal"):
        assert {row["split"] for row in rows if row["template_type"] == template_type} == {
            "train", "val", "test",
        }
    group_rows = [row for row in rows if row["capture_group"] == "portal_001"]
    assert {row["kind"] for row in group_rows} == {"screenshot", "photo"}
    assert all(row["split"] == frozen["groups"][row["capture_group"]] for row in rows)
    assert check_leakage(rows) == []
    assert main(["check", "--root", str(root)]) == 0


def test_assign_groups_is_deterministic(root: Path) -> None:
    rows = read_csv(root / MANIFEST_PATH, COLUMNS)
    first = assign_groups(rows, seed=42)
    assert first == assign_groups(rows[::-1], seed=42)
    assert _freeze(root) == 0
    assert first == json.loads((root / "manifests/split_v1.json").read_text(encoding="utf-8"))["groups"]


def test_check_leakage_reports_all_problem_types() -> None:
    rows = [
        {"path": "screen", "capture_group": "g1", "sha256": "same", "split": "train"},
        {"path": "photo", "capture_group": "g1", "sha256": "same", "split": "test"},
        {"path": "unassigned", "capture_group": "g2", "sha256": "other", "split": ""},
    ]
    problems = check_leakage(rows)
    assert len(problems) == 3
    assert any("capture group 'g1' spans multiple splits" in problem for problem in problems)
    assert any("photo: duplicate SHA256" in problem for problem in problems)
    assert "unassigned: missing split" in problems


def test_freeze_refuses_to_overwrite(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _freeze(root) == 0
    split = root / "manifests/split_v1.json"
    original_split = split.read_bytes()
    original_manifest = (root / MANIFEST_PATH).read_bytes()

    assert _freeze(root, "--seed", "99") == 1
    assert "frozen split already exists" in capsys.readouterr().err
    assert split.read_bytes() == original_split
    assert (root / MANIFEST_PATH).read_bytes() == original_manifest


def test_apply_assign_new_keeps_frozen_groups(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _freeze(root, "--ratios", "0.5,0.25,0.25") == 0
    split = root / "manifests/split_v1.json"
    manifest = root / MANIFEST_PATH
    original_split = split.read_bytes()
    before = json.loads(original_split)
    rows = read_csv(manifest, COLUMNS)
    rows.extend([
        dict(rows[0], path="existing_group.png", sha256="new-image", split=""),
        dict(rows[0], path="new_group.png", capture_group="portal_009", sha256="new-group", split=""),
    ])
    for row in rows:
        row["split"] = ""
    write_manifest(manifest, rows)
    unassigned = manifest.read_bytes()
    args = ["apply", "--version", "v1", "--root", str(root)]

    assert main(args) == 1
    assert "portal_009" in capsys.readouterr().err
    assert split.read_bytes() == original_split
    assert manifest.read_bytes() == unassigned

    assert main([*args, "--assign-new"]) == 0
    after = json.loads(split.read_bytes())
    assert after["created_utc"] == before["created_utc"]
    assert after["ratios"] == [0.5, 0.25, 0.25]
    assert {group: after["groups"][group] for group in before["groups"]} == before["groups"]
    digest = hashlib.sha256(b"portal_009:42").digest()
    index = int.from_bytes(digest, "big") / (1 << 256)
    expected = "train" if index < 0.5 else "val" if index < 0.75 else "test"
    assert after["groups"]["portal_009"] == expected
    updated = read_csv(manifest, COLUMNS)
    assert all(row["split"] == after["groups"][row["capture_group"]] for row in updated)
    assert check_leakage(updated) == []

    updated_manifest = manifest.read_bytes()
    updated_split = split.read_bytes()
    write_manifest(manifest, [dict(row, split="") for row in updated])
    assert main(args) == 0
    assert split.read_bytes() == updated_split
    assert manifest.read_bytes() == updated_manifest


def test_summary_and_transcription_assignments(root: Path) -> None:
    from blackglass.data.split import detection_class

    assert main(["export-assignments", "--root", str(root)]) == 1  # no split yet
    assert _freeze(root) == 0
    summary = json.loads((root / "manifests/split_summary.json").read_text(encoding="utf-8"))
    assert summary["n_images"] == 12 and summary["n_groups"] == 11
    assert sum(summary["images_by_split"].values()) == 12
    assert summary["split_file_sha256"] == hashlib.sha256(
        (root / "manifests/split_v1.json").read_bytes()
    ).hexdigest()
    assert summary["manifest_sha256"] == hashlib.sha256((root / MANIFEST_PATH).read_bytes()).hexdigest()
    owners = {(r["split"], r["owner"]) for r in summary["by_split_owner"]}
    assert any(owner == "cemre" for _, owner in owners)

    assert main(["export-assignments", "--root", str(root), "--splits", "val,test"]) == 0
    exported = read_csv(root / "manifests/transcription_assignments.csv", ("image_id", "split", "owner"))
    rows = read_csv(root / MANIFEST_PATH, COLUMNS)
    assert {r["image_id"] for r in exported} == {r["image_id"] for r in rows if r["split"] in ("val", "test")}
    assert main(["export-assignments", "--root", str(root), "--splits", "bogus"]) == 1
    assert detection_class("invoice") == "paper_document"
    assert detection_class("hr_table") == "screen"
    assert detection_class("supplementary") == "unknown"
