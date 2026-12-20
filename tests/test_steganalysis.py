"""E4 score (score_png) and validation threshold selection - Çağlar."""

from __future__ import annotations

import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blackglass import steganalysis as st
from blackglass.contracts import ScoreStatus, is_flagged
from blackglass.eval import _reference_score
from blackglass.data.manifest import read_manifest, write_manifest
from blackglass.stego.fixtures import CONDITIONS, FIXTURE_COLUMNS, embed, fixture_seed


def _png(array: np.ndarray, mode: str | None = None, **params: object) -> bytes:
    buffer = BytesIO()
    Image.fromarray(array, mode).save(buffer, format="PNG", **params)
    return buffer.getvalue()


def _cover(seed: int = 0, shape: tuple[int, int] = (64, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # smooth gradient + noise: realistic uneven even/odd histogram, like a natural photo
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    base = np.stack([(x * 2) % 256, (y * 3) % 256, ((x + y) * 1.5) % 256], axis=-1)
    return np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)


def test_score_array_hand_computed() -> None:
    arr = np.zeros((1, 4, 3), dtype=np.uint8)
    arr[0, :, 0] = [0, 0, 1, 2]       # pairs (0,1): |2-1|=1 ; (2,3): |1-0|=1 -> 2/4
    arr[0, :, 1] = [0, 1, 2, 3]       # balanced -> 0
    arr[0, :, 2] = [255, 255, 255, 255]  # (254,255): 4 -> 1
    assert st.score_array(arr) == pytest.approx((0.5 + 0.0 + 1.0) / 3)


def test_matches_reference_formula() -> None:
    cover = _cover(1)
    assert st.score_array(cover) == pytest.approx(_reference_score.score_array(cover))
    raw = _png(cover)
    assert st.score_png(raw).score == pytest.approx(_reference_score.score_png(raw).score)


@pytest.mark.parametrize("bad", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)])
def test_score_array_rejects_bad_input(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        st.score_array(bad)


def test_status_rules() -> None:
    raw = _png(_cover(2))
    uncal = st.score_png(raw)
    assert uncal.status is ScoreStatus.NOT_CALIBRATED and uncal.flagged is None and uncal.score is not None
    ok = st.score_png(raw, threshold=uncal.score)
    assert ok.status is ScoreStatus.OK and ok.flagged is True  # equality flags
    below = st.score_png(raw, threshold=uncal.score - 1e-9)
    assert below.flagged is False and below.flagged == is_flagged(below.score, below.threshold)


def test_unsupported_inputs_are_never_clean() -> None:
    rgb = _cover(3, (16, 16))
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    gray = rgb[:, :, 0].copy()
    jpeg = BytesIO()
    Image.fromarray(rgb).save(jpeg, format="JPEG")
    palette = BytesIO()
    Image.fromarray(rgb).convert("P").save(palette, format="PNG")
    sixteen = BytesIO()
    Image.fromarray(gray.astype(np.uint16) * 257).save(sixteen, format="PNG")
    trns = _png(rgb, transparency=(0, 0, 0))
    cases = [_png(rgba), _png(gray), jpeg.getvalue(), palette.getvalue(), sixteen.getvalue(), trns, b"", b"hello"]
    for raw in cases:
        result = st.score_png(raw, threshold=0.5)
        assert result.status is ScoreStatus.UNSUPPORTED, result
        assert result.flagged is None and result.reason


def test_corrupt_png_is_unsupported_or_error() -> None:
    raw = bytearray(_png(_cover(4, (16, 16))))
    raw[40] ^= 0xFF  # inside IDAT -> CRC mismatch
    result = st.score_png(bytes(raw), threshold=0.5)
    assert result.status in (ScoreStatus.UNSUPPORTED, ScoreStatus.ERROR) and result.flagged is None
    truncated = _png(_cover(4, (16, 16)))[:-20]
    assert st.score_png(truncated).status in (ScoreStatus.UNSUPPORTED, ScoreStatus.ERROR)


def test_invalid_threshold_is_error() -> None:
    assert st.score_png(_png(_cover(5)), threshold=float("nan")).status is ScoreStatus.ERROR


def test_lsb_embedding_lowers_score() -> None:
    # The signal needs a cover whose even/odd pairs are imbalanced (here: mostly even values).
    # A noise-smoothed histogram is already near-balanced, see test_balanced_cover_limits_signal.
    cover = _cover(6, (128, 128)) & np.uint8(0xFE)
    cover[::7, ::5] |= 1
    clean = st.score_array(cover)
    low = st.score_array(embed(cover, 0.10, 11)[0])
    high = st.score_array(embed(cover, 0.50, 12)[0])
    assert high < low < clean


def test_balanced_cover_limits_signal() -> None:
    """Documented limitation: on a cover with an already balanced even/odd histogram the score
    barely moves (it can even rise slightly), so such covers produce overlap / false negatives."""
    cover = _cover(6, (128, 128))
    clean = st.score_array(cover)
    high = st.score_array(embed(cover, 0.50, 12)[0])
    assert abs(high - clean) < 0.02


def test_select_threshold_rules() -> None:
    t, ba = st.select_threshold([0.5, 0.6, 0.7], [0.1, 0.2])
    assert ba == 1.0 and t == 0.2  # lowest perfect threshold
    t, ba = st.select_threshold([0.3], [0.3])  # identical scores: tie between endpoint and 0.3
    assert ba == 0.5 and t < 0.3  # lowest threshold wins
    with pytest.raises(ValueError):
        st.select_threshold([], [0.1])


def test_equal_balanced_accuracy_uses_lowest_threshold_despite_roundoff() -> None:
    clean = [0.2] + [0.4] * 23
    embedded = [0.1] + [0.2] * 2 + [0.5] * 45
    # The second candidate gains two positives but loses one negative.
    assert st.select_threshold(clean, embedded) == (0.1, 49 / 96)
    assert st.balanced_accuracy(clean, embedded, 0.2) == 49 / 96


def _cover_sha(i: int) -> str:
    return hashlib.sha256(f"cover-{i}".encode()).hexdigest()


def _dataset(root: Path, n: int = 4, split: str = "val", extra: tuple[tuple[int, str], ...] = ()) -> None:
    """Fictional dataset-manifest rows for covers c0..c{n-1} (plus (index, split) extras)."""
    rows = [{"image_id": f"photo_c{i}", "relative_path": f"data/raw/photos/c{i}.jpg", "kind": "photo",
             "template_id": f"tpl_{i}", "template_type": "invoice", "capture_group": f"tpl_{i}",
             "owner": "caglar", "source": "team-own", "licence": "team-own", "width": "64", "height": "64",
             "sha256": _cover_sha(i), "gt_path": "", "split": s}
            for i, s in [*[(i, split) for i in range(n)], *extra]]
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    write_manifest(root / "manifests/dataset_manifest.csv", rows)


def _fixture_row(root: Path, i: int, condition: str, split: str = "val", dry_run: str = "False") -> dict:
    cover = _cover(10 + i, (64, 64))
    rate = CONDITIONS[condition]
    pixels = cover if rate == 0 else embed(cover, rate, 100 + i)[0]
    image_id = f"photo_c{i}"
    rel = Path(f"data/fixtures/e4/{split}/{image_id}__{condition}.png")
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    raw = _png(pixels)
    (root / rel).write_bytes(raw)
    row = {c: "" for c in FIXTURE_COLUMNS}
    row.update(fixture_id=f"{image_id}__{condition}", image_id=image_id, cover_id=image_id,
               cover_sha256=_cover_sha(i), capture_group=f"tpl_{i}", template_type="invoice", split=split,
               condition=condition, rate=str(rate), expected_rate=str(rate), base_seed="42",
               seed=str(fixture_seed(42, image_id, condition)), verified="True", dry_run=dry_run,
               path=rel.as_posix(), sha256=hashlib.sha256(raw).hexdigest())
    return row


def _write_fixtures(root: Path, rows: list[dict]) -> Path:
    manifest = root / "manifests/e4_fixtures.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(FIXTURE_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def _fixture_manifest(root: Path, dry_run: str = "False") -> Path:
    _dataset(root)
    return _write_fixtures(root, [_fixture_row(root, i, c, dry_run=dry_run) for i in range(4) for c in CONDITIONS])


def test_select_cli_writes_schema_record(tmp_path: Path) -> None:
    _fixture_manifest(tmp_path)
    assert st.main(["select", "--root", str(tmp_path)]) == 0
    record = json.loads((tmp_path / st.THRESHOLD_PATH).read_text(encoding="utf-8"))
    schema = json.loads(Path("schemas/e4_threshold.schema.json").read_text(encoding="utf-8"))
    for key in schema["required"]:
        assert key in record
    assert record["selected_on"] == "val" and record["decision_rule"] == "score <= threshold"
    assert record["scorer"] == "blackglass.steganalysis:score_png"
    assert record["validation_counts"] == {"clean": 4, "lsb010": 4, "lsb050": 4}
    assert st.load_threshold(tmp_path / st.THRESHOLD_PATH) == record["threshold"]
    # frozen: a second run refuses to overwrite
    assert st.main(["select", "--root", str(tmp_path)]) == 1


def test_select_refuses_dry_run_fixtures(tmp_path: Path) -> None:
    _fixture_manifest(tmp_path, dry_run="True")
    assert st.main(["select", "--root", str(tmp_path)]) == 1
    assert not (tmp_path / st.THRESHOLD_PATH).exists()


def test_e4_loads_this_scorer() -> None:
    from blackglass.eval import e4

    scorer, spec = e4._real_scorer(None)
    assert spec == st.SCORER and scorer is st.score_png


def test_balanced_counts_score_zero_and_constant_score_one() -> None:
    balanced = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert st.score_array(np.dstack([balanced] * 3)) == 0.0
    assert st.score_array(np.full((7, 9, 3), 37, np.uint8)) == 1.0


def test_channel_averaging_and_signed_arithmetic() -> None:
    arr = np.zeros((2, 2, 3), np.uint8)
    arr[..., 0] = [[0, 1], [2, 3]]        # 0
    arr[..., 1] = 1                        # odd-only: h[0]-h[1] = -4 -> |.| = 4 -> 1 (no uint wrap)
    arr[..., 2] = [[10, 10], [11, 200]]    # |2-1| + |0-1|... pairs (10,11):1, (200,201):1 -> 2/4
    assert st.score_array(arr) == pytest.approx((0 + 1 + 0.5) / 3)


def test_score_is_deterministic() -> None:
    raw = _png(_cover(7))
    assert len({st.score_png(raw).score for _ in range(3)}) == 1


def test_ui_labels_exact() -> None:
    raw = _png(_cover(8))
    score = st.score_png(raw).score
    assert st.ui_label(st.score_png(raw, threshold=score)) == "LSB signal flagged"
    assert st.ui_label(st.score_png(raw, threshold=score / 2)) == "No LSB signal flagged"
    assert "not calibrated" in st.ui_label(st.score_png(raw))
    assert "unavailable" in st.ui_label(st.score_png(b"not a png", threshold=0.5))


def test_select_blocked_on_missing_condition(tmp_path: Path) -> None:
    manifest = _fixture_manifest(tmp_path)
    rows = [r for r in csv.DictReader(manifest.open(encoding="utf-8")) if r["condition"] != "lsb050"]
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert st.main(["select", "--root", str(tmp_path)]) == 1
    assert not (tmp_path / st.THRESHOLD_PATH).exists()


def test_select_never_reads_test_fixtures(tmp_path: Path) -> None:
    manifest = _fixture_manifest(tmp_path)
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    test_row = _fixture_row(tmp_path, 9, "clean", split="test")
    (tmp_path / test_row["path"]).unlink()                      # the file does not exist at all
    _write_fixtures(tmp_path, [*rows, test_row])
    assert st.main(["select", "--root", str(tmp_path)]) == 0  # missing test file is never opened
    record = json.loads((tmp_path / st.THRESHOLD_PATH).read_text(encoding="utf-8"))
    assert sum(record["validation_counts"].values()) == 12


# --- regression tests for the 17 Dec review (Cemre): fixture rules and threshold config ----------

def _rows(root: Path) -> list[dict]:
    return [_fixture_row(root, i, c) for i in range(4) for c in CONDITIONS]


def _refused(root: Path, rows: list[dict]) -> bool:
    _write_fixtures(root, rows)
    code = st.main(["select", "--root", str(root)])
    return code == 1 and not (root / st.THRESHOLD_PATH).exists()


def test_missing_entire_cover_blocks_selection_before_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _dataset(tmp_path)
    monkeypatch.setattr(st, "score_png", lambda raw: pytest.fail("incomplete cohort reached scorer"))
    assert _refused(tmp_path, _rows(tmp_path)[3:])


def test_only_validation_photos_are_covers(tmp_path: Path) -> None:
    _dataset(tmp_path, extra=((4, "train"), (5, "test")))
    path = tmp_path / st.DATASET_MANIFEST
    dataset = read_manifest(path)
    dataset[0]["kind"] = "screenshot"
    write_manifest(path, dataset)
    rows = _rows(tmp_path)
    assert _refused(tmp_path, rows)
    _write_fixtures(tmp_path, rows[3:])
    assert st.main(["select", "--root", str(tmp_path)]) == 0


def test_ambiguous_cover_id_blocks_selection(tmp_path: Path) -> None:
    _dataset(tmp_path, extra=((0, "val"),))
    assert _refused(tmp_path, _rows(tmp_path))


def test_select_refuses_two_clean_one_lsb010_one_lsb050(tmp_path: Path) -> None:
    _dataset(tmp_path, n=2)
    rows = [_fixture_row(tmp_path, 0, "clean"), _fixture_row(tmp_path, 1, "clean"),
            _fixture_row(tmp_path, 0, "lsb010"), _fixture_row(tmp_path, 1, "lsb050")]
    assert _refused(tmp_path, rows)


def test_select_refuses_duplicate_cover_condition(tmp_path: Path) -> None:
    _dataset(tmp_path)
    rows = _rows(tmp_path)
    duplicate = dict(rows[0], fixture_id="photo_c0__clean_copy")
    assert _refused(tmp_path, [*rows, duplicate])
    assert _refused(tmp_path, [*rows, dict(rows[0])])          # duplicate fixture_id as well


@pytest.mark.parametrize("change", [
    {"sha256": "DEADBEEF"},                                     # not 64 lowercase hex
    {"cover_sha256": "0" * 64},                                 # cover differs from dataset manifest
    {"capture_group": "tpl_other"},
    {"rate": "0.5"},                                            # rate does not match condition
    {"seed": "1"},                                              # seed does not follow the recipe
    {"path": "data/fixtures/e4/val/elsewhere.png"},             # path outside the recorded layout
    {"verified": "False"},
    {"dry_run": ""},
    {"condition": "lsb020"},
])
def test_select_refuses_invalid_fixture_rows(tmp_path: Path, change: dict) -> None:
    _dataset(tmp_path)
    rows = _rows(tmp_path)
    rows[1] = dict(rows[1], **change)
    assert _refused(tmp_path, rows)


def test_select_refuses_file_hash_mismatch_and_missing_dataset_manifest(tmp_path: Path) -> None:
    _fixture_manifest(tmp_path)
    (tmp_path / "data/fixtures/e4/val/photo_c0__clean.png").write_bytes(_png(_cover(99, (64, 64))))
    assert st.main(["select", "--root", str(tmp_path)]) == 1
    _fixture_manifest(tmp_path)
    (tmp_path / "manifests/dataset_manifest.csv").unlink()
    assert st.main(["select", "--root", str(tmp_path)]) == 1


def test_select_refuses_val_row_whose_cover_is_not_val(tmp_path: Path) -> None:
    _dataset(tmp_path, n=3, extra=((3, "test"),))              # cover c3 belongs to test
    assert _refused(tmp_path, _rows(tmp_path))                  # its fixtures claim split val


def test_select_record_names_covers_and_dataset(tmp_path: Path) -> None:
    _fixture_manifest(tmp_path)
    assert st.main(["select", "--root", str(tmp_path)]) == 0
    record = json.loads((tmp_path / st.THRESHOLD_PATH).read_text(encoding="utf-8"))
    assert record["validation_covers"] == 4 and len(record["dataset_manifest_sha256"]) == 64


_VALID_THRESHOLD = {"threshold": 0.25, "selected_on": "val", "decision_rule": "score <= threshold",
                    "criterion": "balanced_accuracy", "scorer": "blackglass.steganalysis:score_png"}


@pytest.mark.parametrize("change", [
    {"threshold": True}, {"threshold": False}, {"threshold": "0.25"}, {"threshold": None},
    {"selected_on": "test"}, {"decision_rule": "score < threshold"}, {"criterion": "accuracy"},
    {"criterion": None}, {"scorer": ""}, {"scorer": None},
    {"validation_fixture_manifest_sha256": "abc"},
])
def test_load_threshold_rejects_what_e4_rejects(tmp_path: Path, change: dict) -> None:
    from blackglass.eval.e4 import ThresholdConfig

    config = {**_VALID_THRESHOLD, **change}
    config = {k: v for k, v in config.items() if v is not None}
    path = tmp_path / "t.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        ThresholdConfig.read(path)
    with pytest.raises(ValueError):
        st.load_threshold(path)


def test_load_threshold_accepts_what_e4_accepts(tmp_path: Path) -> None:
    from blackglass.eval.e4 import ThresholdConfig

    path = tmp_path / "t.json"
    for value in (0.25, 0, 1):
        path.write_text(json.dumps({**_VALID_THRESHOLD, "threshold": value}), encoding="utf-8")
        assert st.load_threshold(path) == ThresholdConfig.read(path).value == float(value)
    path.write_text("\ufeff" + json.dumps(_VALID_THRESHOLD), encoding="utf-8")   # BOM, as E4 allows
    assert st.load_threshold(path) == 0.25
