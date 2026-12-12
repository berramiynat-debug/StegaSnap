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
from blackglass.stego.fixtures import embed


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


def _fixture_manifest(root: Path, dry_run: str = "False") -> Path:
    rows = []
    for i in range(4):
        cover = _cover(10 + i, (64, 64))
        for condition, rate in (("clean", 0.0), ("lsb010", 0.10), ("lsb050", 0.50)):
            pixels = cover if rate == 0 else embed(cover, rate, 100 + i)[0]
            rel = Path(f"data/fixtures/e4/val/c{i}__{condition}.png")
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            raw = _png(pixels)
            (root / rel).write_bytes(raw)
            rows.append({"fixture_id": f"c{i}__{condition}", "split": "val", "condition": condition,
                         "verified": "True", "dry_run": dry_run, "path": rel.as_posix(),
                         "sha256": hashlib.sha256(raw).hexdigest()})
    manifest = root / "manifests/e4_fixtures.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest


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
    with manifest.open("a", newline="", encoding="utf-8") as stream:
        stream.write("t0__clean,test,clean,True,False,data/fixtures/e4/test/does_not_exist.png,deadbeef\n")
    assert st.main(["select", "--root", str(tmp_path)]) == 0  # missing test file is never opened
    record = json.loads((tmp_path / st.THRESHOLD_PATH).read_text(encoding="utf-8"))
    assert sum(record["validation_counts"].values()) == 12
