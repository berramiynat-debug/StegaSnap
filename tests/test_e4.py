"""E4 metrics and CLI tests using isolated synthetic fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import subprocess
import sys
import zlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from blackglass.contracts import ScoreResult, ScoreStatus, is_flagged
from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, Row, read_csv, write_manifest
from blackglass.eval import _reference_score, e4
from blackglass.stego.fixtures import CONDITIONS, FIXTURE_COLUMNS, FIXTURE_MANIFEST, RECIPE_PATH


def _cli(root: Path, module: str, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *options, "--root", str(root)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )


def _threshold(root: Path, **overrides: object) -> Path:
    path = root / e4.DEFAULT_THRESHOLD
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "threshold": 0.5, "decision_rule": "score <= threshold", "selected_on": "val",
        "criterion": "balanced_accuracy", "scorer": e4.REFERENCE_SCORER, "scorer_version": "1.0",
    }
    path.write_text(json.dumps(config | overrides), encoding="utf-8")
    return path


def _row(root: Path, cover_id: str, condition: str, **overrides: str) -> Row:
    fixture_id = f"{cover_id}__{condition}"
    path = root / "fixtures" / f"{fixture_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = fixture_id.encode("utf-8")
    path.write_bytes(raw)
    return dict.fromkeys(FIXTURE_COLUMNS, "") | {
        "fixture_id": fixture_id, "image_id": cover_id, "cover_id": cover_id, "condition": condition,
        "capture_group": f"group_{cover_id}", "split": "val", "expected_rate": str(CONDITIONS[condition]),
        "sha256": hashlib.sha256(raw).hexdigest(), "path": path.relative_to(root).as_posix(),
        "dry_run": "False", "verified": "True", "changed_fraction": str(CONDITIONS[condition] / 2),
    } | overrides


def _manifest(root: Path, rows: list[Row]) -> None:
    path = root / FIXTURE_MANIFEST
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_metrics_with_fake_scorer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e4, "_write_figures", lambda *args: None)
    rows = [_row(tmp_path, cover_id, condition) for cover_id in "abc" for condition in CONDITIONS]
    _manifest(tmp_path, list(reversed(rows)))
    scores = dict(zip(
        (row["fixture_id"] for row in rows),
        (0.8, 0.4, 0.2, 0.3, 0.5, 0.1, 0.5, 0.7, 0.4),
    ))

    def fake_score(raw: bytes, *, threshold: float) -> ScoreResult:
        score = scores[raw.decode("utf-8")]
        return ScoreResult(ScoreStatus.OK, score, threshold, is_flagged(score, threshold))

    config = e4.ThresholdConfig.read(_threshold(tmp_path))
    result = e4.run(tmp_path, "val", fake_score, "fake:score", config, e4.DEFAULT_OUT)
    assert result["n_covers"] == 3 and result["complete"] and result["coverage"] == 1
    comparisons = {"pooled": result["pooled"], **result["per_rate"]}
    expected = {
        "pooled": (3, 6, 1, 2, 1, 5, 7 / 12, 2 / 3, 5 / 6, 25 / 36),
        "lsb010": (3, 3, 1, 2, 1, 2, 0.5, 2 / 3, 2 / 3, 0.5),
        "lsb050": (3, 3, 1, 2, 0, 3, 2 / 3, 2 / 3, 1, 8 / 9),
    }
    fields = (
        "n_clean", "n_embedded", "TN", "FP", "FN", "TP",
        "balanced_accuracy", "clean_false_positive_rate", "recall", "roc_auc",
    )
    for name, values in expected.items():
        comparison = comparisons[name]
        assert tuple(comparison[field] for field in fields) == pytest.approx(values)
        _, _, tn, fp, fn, tp, *_ = values
        assert comparison["confusion_matrix_list"] == [[tn, fp], [fn, tp]]
        assert comparison["confusion_matrix"] == {
            "clean": {"clean": tn, "flagged": fp}, "embedded": {"clean": fn, "flagged": tp},
        }
    assert result["paired"]["lsb010"]["per_cover"] == pytest.approx({"a": -0.4, "b": 0.2, "c": 0.2})
    assert result["paired"]["lsb050"]["mean_delta"] == pytest.approx(-0.3)
    assert result["near_threshold"]["closest"][0]["distance"] == 0
    assert any(item["fixture_id"] == "c__clean" for item in result["near_threshold"]["misclassified"])


@pytest.mark.parametrize(("overrides", "message"), [
    (None, "requires a validation threshold file"),
    ({"selected_on": "test"}, "selected_on == 'val'"),
    ({"decision_rule": "score < threshold"}, "decision_rule"),
    ({"threshold": float("inf")}, "finite numeric threshold"),
    ({"scorer": e4.REAL_SCORER}, "does not match chosen scorer"),
    ({"criterion": "accuracy"}, "criterion == 'balanced_accuracy'"),
    ({"scorer": ""}, "non-empty string scorer"),
    ({"validation_fixture_manifest_sha256": "abc"}, "64 lowercase hex"),
])
def test_refuses_invalid_test_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], overrides: dict[str, object] | None, message: str,
) -> None:
    if overrides is not None:
        _threshold(tmp_path, **overrides)
    assert e4.main(["--root", str(tmp_path), "--split", "test", "--scorer", "reference"]) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / e4.DEFAULT_OUT).exists()


def _png(image: Image.Image, **options: object) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", **options)
    return buffer.getvalue()


def test_reference_score_balanced_pairs_and_uniform_image() -> None:
    balanced = np.array([[[0, 2, 254], [1, 3, 255]]], dtype=np.uint8)
    result = _reference_score.score_png(_png(Image.fromarray(balanced)))
    assert result.status == ScoreStatus.NOT_CALIBRATED and result.score == 0 and result.flagged is None
    result = _reference_score.score_png(_png(Image.new("RGB", (2, 2))), threshold=1)
    assert result.status == ScoreStatus.OK and result.score == 1 and result.flagged is True


@pytest.mark.parametrize("mode", ["RGBA", "P", "I;16"])
def test_reference_rejects_unsupported_png_modes(mode: str) -> None:
    result = _reference_score.score_png(_png(Image.new(mode, (2, 2))))
    assert result.status == ScoreStatus.UNSUPPORTED and result.reason


def test_reference_checks_raw_ihdr_and_transparency_animation() -> None:
    def chunk(kind: bytes, content: bytes) -> bytes:
        return struct.pack(">I", len(content)) + kind + content + struct.pack(">I", zlib.crc32(kind + content))

    raw = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(7))) + chunk(b"IEND", b"")
    )
    with Image.open(BytesIO(raw)) as image:
        assert image.mode == "RGB"
        image.load()
    rgb = Image.new("RGB", (2, 2))
    with_transparency = _png(rgb, transparency=(0, 0, 0))
    animated = _png(rgb, save_all=True, append_images=[Image.new("RGB", (2, 2), "white")])
    for data in (raw, with_transparency, animated, b"not a PNG"):
        assert _reference_score.score_png(data).status == ScoreStatus.UNSUPPORTED
    assert _reference_score.score_png(raw[:33]).status == ScoreStatus.ERROR


def test_fixture_failures_and_invalid_scores(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(e4, "_write_figures", lambda *args: None)
    rows = [
        _row(tmp_path, "a", "clean"),
        _row(tmp_path, "a", "lsb010"),
        _row(tmp_path, "a", "lsb050"),
        _row(tmp_path, "b", "clean", sha256="wrong"),
        _row(tmp_path, "b", "lsb010"),
        _row(tmp_path, "b", "lsb050", verify_error="build error", verified="False", dry_run="True"),
        _row(tmp_path, "c", "clean"),
    ]
    (tmp_path / rows[2]["path"]).unlink()
    _manifest(tmp_path, rows)
    seen = []

    def scorer(raw: bytes, *, threshold: float) -> object:
        if not seen:
            captured = capsys.readouterr().err
            assert "b__clean: PNG SHA256 mismatch" in captured
            assert "a__lsb050: fixture file missing" in captured
            assert "b__lsb050: build error" in captured
        seen.append(raw)
        return {
            b"a__clean": ScoreResult(ScoreStatus.OK, 0.8, threshold, False),
            b"a__lsb010": ScoreResult(ScoreStatus.UNSUPPORTED, reason="unsupported input"),
            b"b__lsb010": ScoreResult(ScoreStatus.ERROR, reason="decode error"),
            b"c__clean": SimpleNamespace(status="ok", score=threshold, flagged=False, reason=""),
        }[raw]

    config = e4.ThresholdConfig.read(_threshold(tmp_path, scorer="different:score"))
    result = e4.run(tmp_path, "val", scorer, "fake:score", config, e4.DEFAULT_OUT)
    assert seen == [b"a__clean", b"a__lsb010", b"b__lsb010", b"c__clean"]
    assert not result["complete"] and result["coverage"] == 1 / 9  # 7 rows + c without lsb010/lsb050
    assert result["fixture_check"]["failed"] == 3
    assert result["counts"]["lsb010"]["invalid_by_reason"] == {
        "unsupported input": 1, "decode error": 1, "missing_fixture": 1,
    }
    assert result["counts"]["clean"]["invalid_by_reason"]["inconsistent_flag"] == 1
    assert result["pooled"]["clean_false_positive_rate"] == 0
    for key in ("balanced_accuracy", "recall", "roc_auc"):
        assert result["pooled"][key] is None
    assert not result["reportable"] and e4.DRY_RUN in result["scorer"]
    report, = (tmp_path / e4.DEFAULT_OUT / "val").iterdir()
    per_sample = {row["fixture_id"]: row for row in read_csv(report / "per_sample.csv", e4.SCORE_COLUMNS)}
    assert per_sample["c__clean"]["reason"] == "inconsistent_flag"
    assert per_sample["c__clean"]["flagged"] == ""
    assert per_sample["b__clean"]["verified"] == "False"


def test_threshold_free_duck_typed_result_and_duplicate_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(e4, "_write_figures", lambda *args: None)
    clean = _row(tmp_path, "a", "clean")
    embedded = _row(tmp_path, "a", "lsb010")
    _manifest(tmp_path, [clean, embedded, _row(tmp_path, "a", "lsb050")])

    def scorer(raw: bytes, *, threshold: float | None) -> object:
        assert threshold is None
        score = 0.7 if raw == b"a__clean" else 0.2
        return SimpleNamespace(status="not_calibrated", score=score, flagged=None, reason="")

    result = e4.run(tmp_path, "val", scorer, "fake:score", None, e4.DEFAULT_OUT)
    assert result["complete"] and result["pooled"]["roc_auc"] == 1
    assert result["near_threshold"] is None
    assert result["paired"]["lsb010"]["per_cover"] == pytest.approx({"a": -0.5})
    _manifest(tmp_path, [clean, clean | {"fixture_id": "duplicate_id"}])
    with pytest.raises(ValueError, match="duplicate fixture"):
        e4.run(tmp_path, "val", scorer, "fake:score", None, e4.DEFAULT_OUT)


def test_real_scorer_only_tries_alternate_if_default_module_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = []

    def load(spec: str) -> e4.Scorer:
        attempted.append(spec)
        if spec == e4.REAL_SCORER:
            raise ModuleNotFoundError(name="blackglass.steganalysis")
        return _reference_score.score_png

    monkeypatch.setattr(e4, "_load_scorer", load)
    assert e4._real_scorer(None)[1] == e4.ALTERNATE_SCORER
    assert attempted == [e4.REAL_SCORER, e4.ALTERNATE_SCORER]

    def missing_dependency(spec: str) -> e4.Scorer:
        attempted.append(spec)
        raise ModuleNotFoundError(name="dependency")

    attempted.clear()
    monkeypatch.setattr(e4, "_load_scorer", missing_dependency)
    with pytest.raises(ValueError, match="BLOCKED: Caglar"):
        e4._real_scorer(None)
    assert attempted == [e4.REAL_SCORER]


def test_e4_cli_outputs_and_unique_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")
    path = tmp_path / "cover.png"
    Image.new("RGB", (24, 16), (110, 120, 130)).save(path)
    write_manifest(tmp_path / MANIFEST_PATH, [dict.fromkeys(COLUMNS, "") | {
        "image_id": "photo_test", "relative_path": path.name, "kind": "photo",
        "template_type": "invoice", "capture_group": "group_a", "split": "test",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }])
    recipe = _cli(tmp_path, "blackglass.stego.fixtures", "freeze-recipe", "--seed", "42")
    assert recipe.returncode == 0, recipe.stderr
    build = _cli(tmp_path, "blackglass.stego.fixtures", "build", "--splits", "test")
    assert build.returncode == 0 and "Verified 3/3" in build.stdout, build.stderr

    threshold = _threshold(tmp_path, threshold=0.75, scorer=e4.REFERENCE_SCORER)
    options = [
        "e4", "--split", "test", "--scorer", "reference",
        "--threshold-file", threshold.relative_to(tmp_path).as_posix(), "--out", "output",
    ]
    result = _cli(tmp_path, "blackglass.eval", *options)
    assert result.returncode == 0, result.stderr
    parent = tmp_path / "output/test"
    report, = parent.iterdir()
    metrics = json.loads((report / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "test" and metrics["reportable"] is False and metrics["complete"]
    assert metrics["scorer"] == _reference_score.SCORER_ID
    assert metrics["threshold"]["decision_rule"] == "score <= threshold"
    assert metrics["threshold"]["sha256"] == hashlib.sha256(threshold.read_bytes()).hexdigest()
    run_manifest = json.loads((report / "run_manifest.json").read_text(encoding="utf-8"))
    for key, relative in (("fixture_manifest", FIXTURE_MANIFEST), ("recipe", RECIPE_PATH)):
        assert run_manifest["inputs"][key]["sha256"] == hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()
    assert run_manifest["seed"] == 42
    assert run_manifest["inputs"]["threshold_config"]["sha256"] == metrics["threshold"]["sha256"]

    scores = read_csv(report / "per_sample.csv", e4.SCORE_COLUMNS)
    assert {row["cover_id"] for row in scores} == {"photo_test"}
    assert [(row["flagged"], row["correct"]) for row in scores] == [
        ("False", "True"), ("False", "False"), ("True", "True"),
    ]
    assert {path.name for path in (report / "figures").glob("*.png")} == {
        "score_distribution.png", "paired_scores.png", "confusion_pooled.png", "confusion_lsb010.png",
        "confusion_lsb050.png", "example_histograms.png", "near_threshold.png", "rate_comparison.png",
        "changed_fractions.png",
    }
    for figure in (report / "figures").glob("*.png"):
        with Image.open(figure) as image:
            assert "test" in image.info["Title"] and e4.DRY_RUN in image.info["Title"]
            image.verify()
    assert str(report) in result.stdout

    monkeypatch.setattr(e4, "_write_figures", lambda *args: None)
    assert e4.main([*options[1:], "--root", str(tmp_path)]) == 0
    other, = set(parent.iterdir()) - {report}
    assert (other / "per_sample.csv").read_bytes() == (report / "per_sample.csv").read_bytes()


def _built_test_fixtures(tmp_path: Path) -> Path:
    path = tmp_path / "cover.png"
    Image.new("RGB", (24, 16), (110, 120, 130)).save(path)
    write_manifest(tmp_path / MANIFEST_PATH, [dict.fromkeys(COLUMNS, "") | {
        "image_id": "photo_test", "relative_path": path.name, "kind": "photo",
        "template_type": "invoice", "capture_group": "group_a", "split": "test",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }])
    assert _cli(tmp_path, "blackglass.stego.fixtures", "freeze-recipe", "--seed", "42").returncode == 0
    assert _cli(tmp_path, "blackglass.stego.fixtures", "build", "--splits", "test").returncode == 0
    return _threshold(tmp_path, threshold=0.75, scorer=e4.REFERENCE_SCORER)


@pytest.mark.parametrize(("column", "value"), [
    ("cover_sha256", "0" * 64), ("capture_group", "group_b"), ("cover_id", "photo_other"),
])
def test_e4_rechecks_fixture_inheritance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, column: str, value: str,
) -> None:
    # Cross-review O-6: a hand-edited fixture manifest must not pass on matching PNG hashes alone.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    threshold = _built_test_fixtures(tmp_path)
    manifest = tmp_path / FIXTURE_MANIFEST
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    rows[0][column] = value
    _manifest(tmp_path, rows)
    metrics = e4.run(
        tmp_path, "test", _reference_score.score_png, e4.REFERENCE_SCORER,
        e4.ThresholdConfig.read(threshold), Path("output"),
    )
    scores = read_csv(next((tmp_path / "output/test").iterdir()) / "per_sample.csv", e4.SCORE_COLUMNS)
    bad = [row for row in scores if row["fixture_id"] == rows[0]["fixture_id"]]
    assert bad and bad[0]["score_status"] == "fixture_check_failed", bad
    assert "dataset manifest" in bad[0]["reason"]
    assert metrics["complete"] is False


def test_e4_test_split_requires_dataset_manifest(tmp_path: Path) -> None:
    threshold = _built_test_fixtures(tmp_path)
    (tmp_path / MANIFEST_PATH).unlink()
    with pytest.raises(ValueError, match="BLOCKED: dataset manifest is missing"):
        e4.run(
            tmp_path, "test", _reference_score.score_png, e4.REFERENCE_SCORER,
            e4.ThresholdConfig.read(threshold), Path("output"),
        )


@pytest.mark.parametrize("drop", ["condition", "cover"])
def test_e4_missing_fixture_rows_are_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], drop: str,
) -> None:
    # Çağlar's 20 Dec audit: expected covers come from the dataset manifest, not from the fixture rows.
    monkeypatch.setattr(e4, "_write_figures", lambda *args: None)
    rows = [_row(tmp_path, cover, condition) for cover in ("a", "b") for condition in CONDITIONS]
    for row in rows:
        row["cover_sha256"] = row["cover_id"] * 64
    write_manifest(tmp_path / MANIFEST_PATH, [dict.fromkeys(COLUMNS, "") | {
        "image_id": key, "relative_path": f"{key}.jpg", "kind": kind, "split": split,
        "capture_group": f"group_{key}", "sha256": key * 64,
    } for key, kind, split in (
        ("a", "photo", "val"), ("b", "photo", "val"), ("c", "screenshot", "val"), ("d", "photo", "test"),
    )])

    def scorer(raw: bytes, *, threshold: float | None) -> object:
        return SimpleNamespace(status="not_calibrated", score=0.5, flagged=None, reason="")

    _manifest(tmp_path, rows)
    full = e4.run(tmp_path, "val", scorer, "fake:score", None, e4.DEFAULT_OUT)
    assert full["complete"] and full["n_covers"] == 2 and full["fixture_check"]["missing"] == []

    kept = rows[:5] if drop == "condition" else rows[:3]
    _manifest(tmp_path, kept)
    capsys.readouterr()
    result = e4.run(tmp_path, "val", scorer, "fake:score", None, e4.DEFAULT_OUT)
    assert not result["complete"] and result["coverage"] == len(kept) / 6
    assert result["n_covers"] == 2 and result["fixture_check"]["expected"] == 6
    assert {item["cover_id"] for item in result["fixture_check"]["missing"]} == {"b"}
    assert result["counts"]["lsb050"]["invalid_by_reason"] == {"missing_fixture": 1}
    assert "b / lsb050" in capsys.readouterr().err
