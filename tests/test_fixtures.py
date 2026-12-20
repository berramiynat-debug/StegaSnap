"""Synthetic E4 fixture tests with isolated dataset and fixture manifests."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps, PngImagePlugin

from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, Row, read_csv, write_manifest
from blackglass.stego import fixtures
from blackglass.stego.fixtures import RECIPE_PATH, embed, fixture_seed, prepare_cover, verify_array

FIXTURE_MANIFEST = Path("manifests/e4_fixtures.csv")
FIXTURE_COLUMNS = (
    "fixture_id", "image_id", "capture_group", "template_type", "split", "condition", "rate",
    "seed", "base_seed", "width", "height", "resized", "max_side", "n_values", "n_selected",
    "n_changed", "observed_change_fraction", "verified", "verify_error", "sha256", "path",
    "dry_run", "cover_id", "cover_sha256", "expected_rate", "selected_fraction",
    "changed_fraction", "encoder", "recipe_sha256",
)


def _dataset(root: Path, entries: Sequence[tuple[str, str, str]]) -> list[Row]:
    rows = []
    for index, (image_id, kind, split) in enumerate(entries):
        path = root / "inputs" / f"{image_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        info = PngImagePlugin.PngInfo()
        info.add_text("description", "source metadata")
        info.add_text("compressed", "source metadata", zip=True)
        info.add_itxt("international", "source metadata")
        exif = Image.Exif()
        exif[274] = 1
        Image.new("RGB", (24, 12), (80 + index, 141, 200)).save(
            path, pnginfo=info, exif=exif, icc_profile=b"source ICC metadata",
        )
        rows.append(dict.fromkeys(COLUMNS, "") | {
            "image_id": image_id, "path": path.relative_to(root).as_posix(), "kind": kind,
            "capture_group": f"group_{image_id}", "template_type": "invoice", "split": split,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    write_manifest(root / MANIFEST_PATH, rows)
    return rows


def _build(root: Path, *options: str) -> int:
    if not (root / RECIPE_PATH).exists():
        assert fixtures.main(["freeze-recipe", "--seed", "42", "--root", str(root)]) == 0
    return fixtures.main(["build", "--splits", "val,test", "--seed", "42", "--root", str(root), *options])


def _cli(root: Path, command: str, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "blackglass.stego.fixtures", command, "--root", str(root), *options],
        capture_output=True, text=True, check=False,
    )


def _png_chunks(data: bytes) -> set[bytes]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    chunks = set()
    while offset < len(data):
        length = int.from_bytes(data[offset:offset + 4], "big")
        chunks.add(data[offset + 4:offset + 8])
        offset += length + 12  # length, type and CRC are four bytes each
    assert offset == len(data)
    assert b"IEND" in chunks
    return chunks


@pytest.mark.parametrize("condition,rate", [("clean", 0.0), ("lsb010", 0.10), ("lsb050", 0.50)])
def test_png_round_trip(tmp_path: Path, condition: str, rate: float) -> None:
    cover = np.arange(64 * 64 * 3, dtype=np.uint16).astype(np.uint8).reshape(64, 64, 3)
    seed = fixture_seed(42, "photo_a", condition)
    stego, positions, bits = embed(cover, rate, seed)

    rng = np.random.default_rng(seed)
    k = {0.0: 0, 0.10: 1228, 0.50: 6144}[rate]
    expected_positions = rng.choice(cover.size, size=k, replace=False)
    expected_bits = rng.integers(0, 2, size=k, dtype=np.uint8)
    np.testing.assert_array_equal(positions, expected_positions)
    np.testing.assert_array_equal(bits, expected_bits)

    path = tmp_path / "fixture.png"
    Image.fromarray(stego).save(path, "PNG")
    with Image.open(path) as image:
        decoded = np.array(image)
    ok, error, stats = verify_array(decoded, cover, rate, seed)
    assert ok, error
    assert stats["n_values"] == cover.size
    assert stats["n_selected"] == k
    assert stats["n_changed"] == np.count_nonzero(decoded != cover)
    assert stats["observed_change_fraction"] == pytest.approx(rate / 2, abs=0.01)
    np.testing.assert_array_equal(decoded & 0xFE, cover & 0xFE)
    untouched = np.setdiff1d(np.arange(cover.size), positions)
    np.testing.assert_array_equal(decoded.ravel()[untouched], cover.ravel()[untouched])
    if condition == "clean":
        np.testing.assert_array_equal(decoded, cover)


@pytest.mark.parametrize(("selected", "bit", "expected"), [
    (True, 1, "selected LSBs"), (True, 2, "higher bits"), (False, 1, "non-selected values"),
])
def test_detects_changed_channel_value(selected: bool, bit: int, expected: str) -> None:
    cover = np.full((8, 8, 3), 128, dtype=np.uint8)
    seed = fixture_seed(42, "photo_a", "lsb010")
    stego, positions, _ = embed(cover, 0.10, seed)
    untouched = np.setdiff1d(np.arange(cover.size), positions)
    stego.reshape(-1)[positions[0] if selected else untouched[0]] ^= bit
    ok, error, _ = verify_array(stego, cover, 0.10, seed)
    assert not ok
    assert expected in error
    assert np.all(cover == 128)


@pytest.mark.parametrize(("width", "rate", "count"), [(10, 0.1, 3), (3, 0.5, 4), (1, 0.1, 0), (1, 0.5, 1)])
def test_selected_count_floors_fraction(width: int, rate: float, count: int) -> None:
    cover = np.full((1, width, 3), 128, dtype=np.uint8)
    stego, positions, _ = embed(cover, rate, 42)
    assert len(positions) == count
    assert verify_array(stego, cover, rate, 42)[2]["selected_fraction"] == count / cover.size
    if count == 0:
        np.testing.assert_array_equal(stego, cover)


def test_fixture_seed() -> None:
    seed = fixture_seed(42, "photo_a", "lsb010")
    assert seed == int(hashlib.sha256(b"42:photo_a:lsb010").hexdigest()[:16], 16)
    assert seed == fixture_seed(42, "photo_a", "lsb010")
    assert len({seed, fixture_seed(42, "photo_b", "lsb010"), fixture_seed(42, "photo_a", "lsb050")}) == 3


def test_exif_transpose_and_resize(tmp_path: Path) -> None:
    path = tmp_path / "portrait.jpg"
    image = Image.new("RGB", (24, 12), "blue")
    image.paste("orange", (0, 0, 12, 12))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    original = path.read_bytes()

    with Image.open(path) as source:
        expected = np.rot90(np.array(source), k=-1)
    cover, resized = prepare_cover(path, 24)
    assert not resized
    assert cover.shape == (24, 12, 3)
    np.testing.assert_array_equal(cover, expected)

    cover, resized = prepare_cover(path, 8)
    assert resized
    with Image.open(path) as source:
        expected = np.array(ImageOps.exif_transpose(source).resize((4, 8), Image.Resampling.LANCZOS))
    np.testing.assert_array_equal(cover, expected)
    assert path.read_bytes() == original


def test_refuses_unassigned_cover_before_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _dataset(tmp_path, [("a", "photo", "val"), ("z", "photo", "")])
    assert _build(tmp_path, "--limit", "1") == 1
    assert "freeze or apply" in capsys.readouterr().err
    assert not (tmp_path / FIXTURE_MANIFEST).exists()
    assert not (tmp_path / "data/fixtures").exists()


def test_cli_build_and_verify(tmp_path: Path) -> None:
    sources = _dataset(tmp_path, [
        ("c", "photo", "test"), ("b", "photo", "train"), ("a", "photo", "val"),
        ("ignored", "screenshot", ""),
    ])
    original = {row["path"]: (tmp_path / row["path"]).read_bytes() for row in sources}
    forbidden_chunks = {b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"iCCP"}
    assert forbidden_chunks <= _png_chunks(original["inputs/a.png"])

    freeze = _cli(tmp_path, "freeze-recipe", "--seed", "42", "--max-side", "12")
    assert freeze.returncode == 0, freeze.stderr
    recipe_sha = hashlib.sha256((tmp_path / RECIPE_PATH).read_bytes()).hexdigest()
    build = _cli(tmp_path, "build", "--splits", "val,test")
    assert build.returncode == 0, build.stderr
    assert "Verified 6/6" in build.stdout
    assert "expected 0.250000" in build.stdout
    manifest = tmp_path / FIXTURE_MANIFEST
    with manifest.open(encoding="utf-8", newline="") as stream:
        assert next(csv.reader(stream)) == list(FIXTURE_COLUMNS)
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    assert [row["fixture_id"] for row in rows] == [
        f"{image_id}__{condition}" for image_id in ("a", "c") for condition in ("clean", "lsb010", "lsb050")
    ]
    by_id = {row["image_id"]: row for row in sources}
    for row in rows:
        assert row["split"] == {"a": "val", "c": "test"}[row["image_id"]]
        assert row["cover_id"] == row["image_id"]
        assert row["capture_group"] == by_id[row["cover_id"]]["capture_group"]
        assert row["cover_sha256"] == by_id[row["cover_id"]]["sha256"]
        assert row["expected_rate"] == row["rate"]
        assert row["selected_fraction"] == str(int(row["n_selected"]) / int(row["n_values"]))
        assert row["changed_fraction"] == row["observed_change_fraction"]
        assert row["encoder"] == "Pillow PNG (compress_level=6)"
        assert row["recipe_sha256"] == recipe_sha
        assert row["path"] == f"data/fixtures/e4/{row['split']}/{row['fixture_id']}.png"
        assert row["verified"] == "True"
        assert row["dry_run"] == "False"
        assert row["verify_error"] == ""
        assert (row["width"], row["height"], row["resized"], row["max_side"]) == ("12", "6", "True", "12")
        data = (tmp_path / row["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        assert _png_chunks(data) == {b"IHDR", b"IDAT", b"IEND"}
        assert data[24:26] == bytes([8, 2])
    assert original == {path: (tmp_path / path).read_bytes() for path in original}

    verified = _cli(tmp_path, "verify")
    assert verified.returncode == 0, verified.stderr
    assert "Verified 6/6" in verified.stdout

    fixture = tmp_path / rows[0]["path"]
    with Image.open(fixture) as png:
        pixels = np.array(png)
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(fixture)
    before = manifest.read_bytes()
    assert _cli(tmp_path, "verify").returncode == 1
    assert manifest.read_bytes() == before  # verify is read-only unless --write is given
    tampered = _cli(tmp_path, "verify", "--write")
    assert tampered.returncode == 1
    assert "a__clean" in tampered.stderr and "SHA256 mismatch" in tampered.stderr
    checked = read_csv(manifest, FIXTURE_COLUMNS)
    assert len(checked) == 6 and checked[0]["verified"] == "False"

    rows[0]["sha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert fixtures.main(["verify", "--write", "--root", str(tmp_path)]) == 1
    assert "non-selected values" in read_csv(manifest, FIXTURE_COLUMNS)[0]["verify_error"]


def test_recipe_required_for_test_and_immutable(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _dataset(tmp_path, [("a", "photo", "val"), ("b", "photo", "test")])
    options = ["--root", str(tmp_path)]
    assert fixtures.main(["build", "--splits", "test", "--seed", "42", *options]) == 1
    assert "test fixtures need a frozen recipe" in capsys.readouterr().err
    assert fixtures.main(["build", "--splits", "val", *options]) == 1
    assert "--seed is required" in capsys.readouterr().err
    assert fixtures.main(["build", "--splits", "val", "--seed", "42", *options]) == 0
    assert {row["recipe_sha256"] for row in read_csv(tmp_path / FIXTURE_MANIFEST, FIXTURE_COLUMNS)} == {""}
    freeze = ["freeze-recipe", "--max-side", "24", *options]
    assert fixtures.main([*freeze, "--seed", "42"]) == 0
    recipe = tmp_path / RECIPE_PATH
    original = recipe.read_bytes()
    content = json.loads(original)
    assert content["base_seed"] == 42 and content["max_side"] == 24
    assert content["rounding"] == "floor" and content["rates"] == fixtures.CONDITIONS
    assert fixtures.main([*freeze, "--seed", "43"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert recipe.read_bytes() == original
    for flag, value in (("--seed", "43"), ("--max-side", "12")):
        assert fixtures.main(["build", "--splits", "test", flag, value, *options]) == 1
        assert f"{flag} does not match the frozen recipe" in capsys.readouterr().err


def test_verify_rejects_png_metadata_with_matching_hash(tmp_path: Path) -> None:
    _dataset(tmp_path, [("a", "photo", "val")])
    assert _build(tmp_path) == 0
    manifest = tmp_path / FIXTURE_MANIFEST
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    path = tmp_path / rows[0]["path"]
    with Image.open(path) as image:
        rgb = image.copy()
    info = PngImagePlugin.PngInfo()
    info.add_text("description", "unexpected metadata")
    rgb.save(path, pnginfo=info)
    rows[0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert fixtures.main(["verify", "--write", "--root", str(tmp_path)]) == 1
    assert "unexpected PNG chunks" in read_csv(manifest, FIXTURE_COLUMNS)[0]["verify_error"]


@pytest.mark.parametrize("condition", ["lsb999", ""])
def test_verify_reports_unknown_condition(tmp_path: Path, condition: str) -> None:
    # Cross-review O-5: a malformed condition is a reported failure, not an uncaught KeyError.
    _dataset(tmp_path, [("a", "photo", "val")])
    assert _build(tmp_path) == 0
    manifest = tmp_path / FIXTURE_MANIFEST
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    rows[0]["condition"] = condition
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert fixtures.main(["verify", "--write", "--root", str(tmp_path)]) == 1
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    assert rows[0]["verified"] == "False" and "condition" in rows[0]["verify_error"]
    assert all(row["verified"] == "True" for row in rows[1:])


def test_screenshot_dry_run_and_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _dataset(tmp_path, [
        ("z", "screenshot", "val"), ("a", "screenshot", "test"), ("p", "photo", ""),
    ])
    assert _build(tmp_path, "--kinds", "screenshot", "--limit", "1") == 0
    assert "DRY-RUN (not reportable)" in capsys.readouterr().out
    rows = read_csv(tmp_path / FIXTURE_MANIFEST, FIXTURE_COLUMNS)
    assert len(rows) == 3
    assert {row["dry_run"] for row in rows} == {"True"}
    assert {row["image_id"] for row in rows} == {"a"}
    assert fixtures.main(["verify", "--root", str(tmp_path)]) == 0


def test_overwrite_is_scoped_and_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _dataset(tmp_path, [("a", "photo", "val"), ("b", "photo", "test")])
    assert _build(tmp_path) == 0
    manifest = tmp_path / FIXTURE_MANIFEST
    manifest_before = manifest.read_bytes()
    rows = read_csv(manifest, FIXTURE_COLUMNS)
    before = {tmp_path / row["path"]: (tmp_path / row["path"]).read_bytes() for row in rows}
    unrelated = tmp_path / "data/fixtures/e4/val/unrelated__clean.png"
    unrelated.write_bytes(b"keep")

    assert _build(tmp_path) == 1
    assert "already exists" in capsys.readouterr().err
    assert manifest.read_bytes() == manifest_before
    assert _build(tmp_path, "--overwrite") == 0
    assert manifest.read_bytes() == manifest_before
    assert {path: path.read_bytes() for path in before} == before
    assert unrelated.read_bytes() == b"keep"

    manifest.unlink()
    assert _build(tmp_path) == 1
    assert "fixture PNG already exists" in capsys.readouterr().err
    assert _build(tmp_path, "--overwrite", "--limit", "1") == 0
    assert all(not (tmp_path / row["path"]).exists() for row in rows if row["image_id"] == "b")
    assert unrelated.read_bytes() == b"keep"


def test_failed_verification_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _dataset(tmp_path, [("a", "photo", "val")])

    def faulty_embed(cover: np.ndarray, rate: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        stego, positions, bits = embed(cover, rate, seed)
        if rate == 0:
            stego.reshape(-1)[0] ^= 1
        return stego, positions, bits

    monkeypatch.setattr(fixtures, "embed", faulty_embed)
    assert _build(tmp_path) == 1
    captured = capsys.readouterr()
    assert "Verified 2/3" in captured.out
    assert "Fixture ID" in captured.err and "a__clean" in captured.err
    failed = read_csv(tmp_path / FIXTURE_MANIFEST, FIXTURE_COLUMNS)[0]
    assert failed["verified"] == "False"
    assert "non-selected values" in failed["verify_error"]
    assert failed["sha256"]


def test_unavailable_heic_is_a_reported_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = _dataset(tmp_path, [("a", "photo", "val")])
    rows[0]["path"] = "inputs/a.heic"
    write_manifest(tmp_path / MANIFEST_PATH, rows)
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    assert _build(tmp_path) == 1
    assert "unsupported HEIC image (pillow-heif unavailable)" in capsys.readouterr().err
    failed = read_csv(tmp_path / FIXTURE_MANIFEST, FIXTURE_COLUMNS)
    assert len(failed) == 3
    assert all(row["verified"] == "False" and row["verify_error"] for row in failed)


def test_verify_without_pngs_keeps_the_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _dataset(tmp_path, [("a", "photo", "val")])
    assert _build(tmp_path) == 0
    manifest = tmp_path / FIXTURE_MANIFEST
    before = manifest.read_bytes()
    for row in read_csv(manifest, FIXTURE_COLUMNS):
        (tmp_path / row["path"]).unlink()
    assert fixtures.main(["verify", "--root", str(tmp_path)]) == 1
    assert "Verified 0/3" in capsys.readouterr().out
    assert manifest.read_bytes() == before


def test_drive_renamed_heic_is_decoded(tmp_path: Path) -> None:
    heif = pytest.importorskip("pillow_heif")
    path = tmp_path / "photo.HEIC_"
    heif.from_pillow(Image.new("RGB", (64, 48), (110, 120, 130))).save(path, format="HEIF")
    assert prepare_cover(path, 2048)[0].shape == (48, 64, 3)
