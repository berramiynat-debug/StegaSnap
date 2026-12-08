"""E4 metrics and CLI tests using isolated synthetic fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, Row, read_csv, write_manifest
from blackglass.eval import _reference_score, e4
from blackglass.stego.fixtures import CONDITIONS, FIXTURE_COLUMNS, FIXTURE_MANIFEST


def _cli(root: Path, module: str, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *options, "--root", str(root)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )


def _threshold(root: Path, **overrides: object) -> Path:
    path = root / e4.DEFAULT_THRESHOLD
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "threshold": 0.75, "direction": "lower_is_stego", "selected_on": "val",
        "criterion": "balanced_accuracy", "scorer": _reference_score.SCORER_ID,
        "scorer_version": "1.0", "created_utc": "2026-12-08T00:00:00+00:00",
    }
    path.write_text(json.dumps(config | overrides), encoding="utf-8")
    return path


def _row(image_id: str, condition: str, **overrides: str) -> Row:
    fixture_id = f"{image_id}__{condition}"
    return dict.fromkeys(FIXTURE_COLUMNS, "") | {
        "fixture_id": fixture_id, "image_id": image_id, "condition": condition, "split": "val",
        "rate": str(CONDITIONS[condition]), "path": f"data/fixtures/e4/val/{fixture_id}.png",
        "dry_run": "False", "verified": "True",
    } | overrides


def test_metrics_with_fake_scorer() -> None:
    rows = [_row(image_id, condition) for image_id in "abc" for condition in CONDITIONS]
    scores = dict(zip(
        (row["fixture_id"] for row in rows),
        (0.8, 0.4, 0.2, 0.3, 0.5, 0.1, 0.5, 0.7, 0.4),
    ))

    def fake_score(path: Path) -> float:
        return scores[path.stem]

    result = e4.evaluate(rows, {row["fixture_id"]: fake_score(Path(row["path"])) for row in rows}, 0.5)
    assert result["n_covers"] == 3
    comparisons = {"pooled": result["pooled"], **result["per_rate"]}
    expected = {
        "pooled": (3, 6, 2, 1, 2, 4, 2 / 3, 1 / 3, 2 / 3, 25 / 36),
        "lsb010": (3, 3, 2, 1, 2, 1, 0.5, 1 / 3, 1 / 3, 0.5),
        "lsb050": (3, 3, 2, 1, 0, 3, 5 / 6, 1 / 3, 1, 8 / 9),
    }
    fields = (
        "n_clean", "n_stego", "TN", "FP", "FN", "TP",
        "balanced_accuracy", "clean_false_positive_rate", "recall", "roc_auc",
    )
    for name, values in expected.items():
        assert tuple(comparisons[name][field] for field in fields) == pytest.approx(values)
    assert result["paired"]["lsb010"] == pytest.approx(
        {"n_pairs": 3, "share_dropped": 1 / 3, "mean_delta": 0, "median_delta": 0.2},
    )
    assert result["paired"]["lsb050"] == pytest.approx(
        {"n_pairs": 3, "share_dropped": 1, "mean_delta": -0.3, "median_delta": -0.2},
    )


@pytest.mark.parametrize(("overrides", "message"), [
    (None, "requires a validation threshold file"),
    ({"selected_on": "test"}, "selected_on == 'val'"),
    ({"direction": "higher_is_stego"}, "unsupported threshold direction"),
    ({"scorer": e4.REAL_SCORER}, "does not match chosen scorer"),
])
def test_refuses_invalid_test_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], overrides: dict[str, str] | None, message: str,
) -> None:
    if overrides is not None:
        _threshold(tmp_path, **overrides)
    assert e4.main(["--root", str(tmp_path), "--split", "test", "--scorer", "reference"]) != 0
    assert message in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_reference_score_array_and_png(tmp_path: Path) -> None:
    arr = np.array([[[0, 2, 1], [1, 2, 1], [2, 2, 3], [3, 3, 5]]], dtype=np.uint8)
    # R pairs balance, G differs by two in one pair, B has four unmatched counts.
    expected = (0 + 2 / 4 + 4 / 4) / 3
    assert _reference_score.score_array(arr) == expected
    path = tmp_path / "cover.png"
    Image.fromarray(arr).save(path)
    assert _reference_score.score_png(path) == expected
    Image.fromarray(arr).save(path, format="JPEG")
    assert _reference_score.score_png(path) is None
    Image.new("RGBA", (2, 2)).save(path)
    assert _reference_score.score_png(path) is None

    def chunk(kind: bytes, content: bytes) -> bytes:
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))

    header = struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(7))) + chunk(b"IEND", b""),
    )
    with Image.open(path) as image:
        assert image.mode == "RGB"
        image.load()
    assert _reference_score.score_png(path) is None


def test_threshold_free_run_excludes_unverified_and_unavailable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    rows = [
        _row("cover", "clean", dry_run="True"),
        _row("cover", "lsb010"),
        _row("cover", "lsb050", verified="False", verify_error="PNG SHA256 mismatch"),
    ]
    manifest = tmp_path / FIXTURE_MANIFEST
    manifest.parent.mkdir()
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    seen = []

    def scorer(path: Path) -> float | None:
        seen.append(path.stem)
        return 0.8 if path.stem == "cover__clean" else None

    monkeypatch.setattr(e4, "_real_scorer", lambda: scorer)
    assert e4.main(["--root", str(tmp_path), "--split", "val"]) == 0
    report = tmp_path / "results/e4/val"
    result = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
    assert seen == ["cover__clean", "cover__lsb010"]
    assert result["reportable"] is False and "dry-run, not reportable" in result["scorer"]
    assert result["scorer"].startswith(e4.REAL_SCORER)
    assert result["threshold"] is None
    assert result["unverified"] == [{"fixture_id": "cover__lsb050", "verify_error": "PNG SHA256 mismatch"}]
    assert "cover__lsb050: PNG SHA256 mismatch" in capsys.readouterr().err
    assert result["counts"] == {
        "clean": {"scored": 1, "unavailable": 0, "unverified": 0},
        "lsb010": {"scored": 0, "unavailable": 1, "unverified": 0},
        "lsb050": {"scored": 0, "unavailable": 0, "unverified": 1},
    }
    assert result["pooled"] == {"n_clean": 1, "n_stego": 0, "roc_auc": None}
    assert result["paired"]["lsb010"] == {
        "n_pairs": 0, "share_dropped": None, "mean_delta": None, "median_delta": None,
    }
    assert {path.name for path in (report / "figures").glob("*.png")} == {
        "score_distribution.png", "paired_scores.png", "example_histograms.png",
    }
    csv_rows = read_csv(report / "per_image_scores.csv", e4.SCORE_COLUMNS)
    assert [(row["score"], row["prediction"], row["correct"]) for row in csv_rows] == [
        ("0.8", "", ""), ("", "", ""), ("", "", ""),
    ]


def test_e4_cli_on_built_screenshot_fixtures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    rows = []
    for split, rgb in [("val", (110, 120, 130)), ("test", (114, 124, 134))]:
        path = tmp_path / "data/templates/screens" / f"{split}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 16), rgb).save(path)
        rows.append(dict.fromkeys(COLUMNS, "") | {
            "image_id": f"screenshot_{split}", "path": path.relative_to(tmp_path).as_posix(),
            "kind": "screenshot", "template_type": "invoice", "capture_group": split, "split": split,
        })
    write_manifest(tmp_path / MANIFEST_PATH, rows)
    build = _cli(
        tmp_path, "blackglass.stego.fixtures", "build",
        "--splits", "val,test", "--seed", "42", "--kinds", "screenshot",
    )
    assert build.returncode == 0, build.stderr
    assert "Verified 6/6" in build.stdout

    threshold = _threshold(tmp_path)
    report = tmp_path / "output" / "test"
    result = _cli(
        tmp_path, "blackglass.eval", "e4", "--split", "test", "--scorer", "reference",
        "--threshold-file", threshold.relative_to(tmp_path).as_posix(), "--out", "output",
    )
    assert result.returncode == 0, result.stderr
    metrics = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "test" and metrics["reportable"] is False
    assert metrics["scorer"] == _reference_score.SCORER_ID
    assert metrics["n_covers"] == 1
    assert metrics["threshold"] == {
        "value": 0.75, "direction": "lower_is_stego", "selected_on": "val", "criterion": "balanced_accuracy",
        "sha256": hashlib.sha256(threshold.read_bytes()).hexdigest(),
    }
    manifest_hash = hashlib.sha256((tmp_path / FIXTURE_MANIFEST).read_bytes()).hexdigest()
    assert metrics["provenance"]["fixture_manifest_sha256"] == manifest_hash
    assert metrics["provenance"]["threshold_file_sha256"] == metrics["threshold"]["sha256"]
    assert metrics["provenance"]["git_commit"] is None
    scores = read_csv(report / "per_image_scores.csv", e4.SCORE_COLUMNS)
    assert {row["image_id"] for row in scores} == {"screenshot_test"}
    assert [(row["prediction"], row["correct"]) for row in scores] == [
        ("clean", "True"), ("clean", "False"), ("stego", "True"),
    ]
    figures = {path.name for path in (report / "figures").glob("*.png")}
    assert figures == {
        "score_distribution.png", "paired_scores.png", "confusion_pooled.png",
        "confusion_lsb010.png", "confusion_lsb050.png", "example_histograms.png", "near_threshold.png",
    }
    for name in figures:
        assert name in result.stdout
        with Image.open(report / "figures" / name) as image:
            image.verify()
            title = image.info["Title"]
            assert "test" in title and _reference_score.SCORER_ID in title
            assert "DRY-RUN – not reportable" in title
