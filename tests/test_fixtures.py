"""Synthetic E4 fixture tests with isolated dataset and fixture manifests."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps, PngImagePlugin

from blackglass.data.manifest import COLUMNS, MANIFEST_PATH, Row, read_csv, write_manifest
from blackglass.stego import fixtures
from blackglass.stego.fixtures import embed, fixture_seed, prepare_cover, verify_array

FIXTURE_MANIFEST = Path("manifests/e4_fixtures.csv")
FIXTURE_COLUMNS = (
    "fixture_id", "image_id", "capture_group", "template_type", "split", "condition", "rate",
    "seed", "base_seed", "width", "height", "resized", "max_side", "n_values", "n_selected",
    "n_changed", "observed_change_fraction", "verified", "verify_error", "sha256", "path",
    "dry_run",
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
        })
    write_manifest(root / MANIFEST_PATH, rows)
    return rows


def _build(root: Path, *options: str) -> int:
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
    k = round(rate * cover.size)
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
    if condition == "clean":
        np.testing.assert_array_equal(decoded, cover)


@pytest.mark.parametrize("selected", [True, False])
def test_detects_changed_channel_value(selected: bool) -> None:
    cover = np.full((8, 8, 3), 128, dtype=np.uint8)
    seed = fixture_seed(42, "photo_a", "lsb010")
    stego, positions, _ = embed(cover, 0.10, seed)
    if selected:
        stego.reshape(-1)[positions[0]] ^= 1
        expected = "selected LSBs"
    else:
        untouched = np.setdiff1d(np.arange(cover.size), positions)
        stego.reshape(-1)[untouched[0]] ^= 2
        expected = "non-selected values"
    ok, error, _ = verify_array(stego, cover, 0.10, seed)
    assert not ok
    assert expected in error
    assert np.all(cover == 128)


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

    build = _cli(tmp_path, "build", "--splits", "val,test", "--seed", "42", "--max-side", "12")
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
    for row in rows:
        assert row["split"] == {"a": "val", "c": "test"}[row["image_id"]]
        assert row["path"] == f"data/fixtures/e4/{row['split']}/{row['fixture_id']}.png"
        assert row["verified"] == "True"
        assert row["dry_run"] == "False"
        assert row["verify_error"] == ""
        assert (row["width"], row["height"], row["resized"], row["max_side"]) == ("12", "6", "True", "12")
        data = (tmp_path / row["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["sha256"]
        assert not _png_chunks(data).intersection(forbidden_chunks)
    assert original == {path: (tmp_path / path).read_bytes() for path in original}

    verified = _cli(tmp_path, "verify")
    assert verified.returncode == 0, verified.stderr
    assert "Verified 6/6" in verified.stdout

    fixture = tmp_path / rows[0]["path"]
    with Image.open(fixture) as png:
        pixels = np.array(png)
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(fixture)
    tampered = _cli(tmp_path, "verify")
    assert tampered.returncode == 1
    assert "a__clean" in tampered.stderr and "SHA256 mismatch" in tampered.stderr

    rows[0]["sha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIXTURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert fixtures.main(["verify", "--root", str(tmp_path)]) == 1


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
