"""Manifest coverage with synthetic images and a temporary repository root."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import pytest
from PIL import Image

from blackglass.data.manifest import COLUMNS, MANIFEST_COLUMNS, build_manifest, main, parse_photo_name


@pytest.fixture
def root(tmp_path: Path) -> Path:
    templates = tmp_path / "data/templates"
    (templates / "screens").mkdir(parents=True)
    (templates / "ground_truth").mkdir()
    (tmp_path / "data/raw/photos").mkdir(parents=True)
    (templates / "templates_manifest.csv").write_text(
        "template_id,template_type,png_path,gt_path\n"
        "invoice_003,invoice,papers/invoice_003.png,ground_truth/invoice_003.json\n"
        "email_view_001,email_view,screens/email_view_001.png,ground_truth/email_view_001.json\n",
        encoding="utf-8",
    )
    return tmp_path


def test_parse_photo_name() -> None:
    assert parse_photo_name("invoice_003__cemre__02.JpEg") == ("invoice_003", "cemre", "02")
    assert parse_photo_name("invoice_003__oguz__10.HEIC") == ("invoice_003", "oguz", "10")


@pytest.mark.parametrize("name", ["invoice_003.jpg", "invoice_003__oguz__1.jpg", "a__oguz__01.gif"])
def test_bad_photo_names(name: str) -> None:
    with pytest.raises(ValueError, match="bad photo filename"):
        parse_photo_name(name)


def test_build_reports_invalid_photos(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    photos = root / "data/raw/photos"
    for filename in ("missing_001__oguz__01.png", "invoice_003__guest__01.png", "bad_name.png"):
        Image.new("RGB", (3, 2)).save(photos / filename)
    (photos / "invoice_003__oguz__01.png").write_bytes(b"invalid PNG")

    assert main(["build", "--root", str(root)]) == 1
    errors = capsys.readouterr().err
    assert "unknown template ID 'missing_001'" in errors
    assert "unknown member 'guest'" in errors
    assert "bad photo filename" in errors and "bad_name.png" in errors
    assert "unreadable image" in errors and "invoice_003__oguz__01.png" in errors
    assert not (root / "manifests/dataset_manifest.csv").exists()


def test_duplicate_sha256_across_sources(root: Path) -> None:
    screen = root / "data/templates/screens/email_view_001.png"
    Image.new("RGB", (3, 2)).save(screen)
    photo = root / "data/raw/photos/email_view_001__deniz__01.PNG"
    photo.write_bytes(screen.read_bytes())

    rows, issues = build_manifest(root)
    assert len(rows) == 2
    assert rows[0]["sha256"] == rows[1]["sha256"]
    assert len(issues) == 1
    assert issues[0].severity == "error"
    assert "duplicate SHA256" in issues[0].message
    assert photo.name in issues[0].message and screen.name in issues[0].path


def test_manifest_csv_with_exif_and_supplementary(root: Path) -> None:
    screen = root / "data/templates/screens/email_view_001.png"
    Image.new("RGB", (8, 5)).save(screen)
    (root / "data/templates/ground_truth/email_view_001.json").write_text("{}", encoding="utf-8")
    photo = root / "data/raw/photos/email_view_001__berra__01.JPEG"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (3, 2)).save(photo, exif=exif)
    Image.new("RGB", (1, 1)).save(root / "data/raw/photos/open image.png")
    (root / "data/raw/supplementary.csv").write_text(
        "file,capture_group,source_url,licence,member\n"
        "photos/open image.png,open_001,https://example.org/photo,CC BY 4.0,caglar\n",
        encoding="utf-8",
    )

    assert main(["build", "--root", str(root), "--strict", "--out", "custom.csv"]) == 0
    with (root / "custom.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(MANIFEST_COLUMNS)
        team, supplementary, screenshot = list(reader)

    digest = hashlib.sha256(photo.read_bytes()).hexdigest()
    assert team == {
        "image_id": f"photo_{digest[:12]}",
        "path": "data/raw/photos/email_view_001__berra__01.JPEG",
        "kind": "photo",
        "template_id": "email_view_001",
        "template_type": "email_view",
        "capture_group": "email_view_001",
        "member": "berra",
        "source": "team-own",
        "licence": "team-own",
        "width": "2",
        "height": "3",
        "sha256": digest,
        "gt_path": "data/templates/ground_truth/email_view_001.json",
        "split": "",
        # BG-C1 schema 2 fields and aliases
        "schema_version": "bg-c1-manifest/2",
        "relative_path": "data/raw/photos/email_view_001__berra__01.JPEG",
        "owner": "berra",
        "format": "JPEG",
        "exif_orientation": "6",
        "orientation_policy": "exif_transpose_once",
    }
    assert screenshot["format"] == "PNG" and screenshot["exif_orientation"] == ""
    assert supplementary["path"] == "data/raw/photos/open image.png"
    assert supplementary["kind"] == "photo"
    assert supplementary["template_id"] == supplementary["gt_path"] == ""
    assert supplementary["template_type"] == supplementary["source"] == "supplementary"
    assert supplementary["licence"] == "CC BY 4.0"
    assert supplementary["capture_group"] == "open_001"
    assert screenshot["member"] == "generator"
    assert screenshot["source"] == screenshot["licence"] == "generated"
    assert screenshot["capture_group"] == team["capture_group"]
    assert screenshot["gt_path"] == team["gt_path"]
    assert screenshot["image_id"].startswith("screenshot_")


def test_unsupported_heic_and_ignored_files_are_strict_errors(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    photos = root / "data/raw/photos"
    (photos / "invoice_003__oguz__01.heic").touch()
    (photos / "notes.txt").touch()
    args = ["build", "--root", str(root)]

    assert main(args) == 0
    warnings = capsys.readouterr().err
    assert warnings.count("warning:") == 2
    assert "unsupported HEIC" in warnings and "notes.txt" in warnings
    assert main([*args, "--strict"]) == 1
    assert capsys.readouterr().err.count("error:") == 2


def test_build_reads_heic_with_pillow_heif(root: Path) -> None:
    pillow_heif = pytest.importorskip("pillow_heif")
    photo = root / "data/raw/photos/invoice_003__oguz__01.HEIC"
    pillow_heif.from_pillow(Image.new("RGB", (8, 6))).save(photo)

    rows, issues = build_manifest(root, strict=True)
    assert issues == []
    assert len(rows) == 1
    assert rows[0]["gt_path"] == ""
    assert (rows[0]["width"], rows[0]["height"]) == ("8", "6")


def _jpeg_with_gps(path: Path, with_coordinates: bool) -> None:
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[0] = b"\x02\x02\x00\x00"  # GPSVersionID only: not a location
    if with_coordinates:
        gps.update({1: "N", 2: (41.0, 0.0, 0.0), 3: "E", 4: (29.0, 0.0, 0.0)})
    Image.new("RGB", (4, 3), (90, 120, 150)).save(path, exif=exif)


def test_gps_location_is_warning_and_strict_error(
    root: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    photos = root / "data/raw/photos"
    _jpeg_with_gps(photos / "invoice_003__oguz__01.jpg", with_coordinates=True)
    _jpeg_with_gps(photos / "invoice_003__oguz__02.jpg", with_coordinates=False)

    rows, issues = build_manifest(root)
    assert len(rows) == 2  # a warning never drops the row
    gps_issues = [issue for issue in issues if "GPS" in issue.message]
    assert [issue.path for issue in gps_issues] == ["data/raw/photos/invoice_003__oguz__01.jpg"]
    assert gps_issues[0].severity == "warning"

    assert main(["build", "--root", str(root)]) == 0
    assert "GPS location" in capsys.readouterr().err
    assert main(["build", "--root", str(root), "--strict"]) == 1
