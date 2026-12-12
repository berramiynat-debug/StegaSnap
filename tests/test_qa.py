"""Photo QA tests using synthetic uploads in a temporary repository."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from blackglass.data import qa

PHOTOS = Path("data/raw/photos")
ASSIGNMENTS = Path("data/assignments.csv")
OUTPUT = Path("outputs/qa")
GOOD_NAME = "email_view_001__oguz__01.JPG"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / PHOTOS).mkdir(parents=True)
    (tmp_path / ASSIGNMENTS).write_text(
        "template_id,owner,medium,print_page,expected_photos\n"
        "email_view_001,oguz,screen,,4\n"
        "invoice_001,cemre,print,1,4\n",
        encoding="utf-8",
    )
    return tmp_path


def _run(root: Path, *options: str, status: int = 0) -> Path:
    output = root / OUTPUT
    before = set(output.iterdir()) if output.exists() else set()
    assert qa.main(["--root", str(root), *options]) == status
    (created,) = set(output.iterdir()) - before
    assert {path.name for path in created.iterdir()} == {
        "qa_report.csv", "qa_missing.csv", "qa_summary.json", "gps_quarantine.txt",
    }
    return created


def _csv(run: Path, filename: str) -> list[dict[str, str]]:
    with (run / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _summary(run: Path) -> dict:
    return json.loads((run / "qa_summary.json").read_text(encoding="utf-8"))


def _image(path: Path, *, format: str = "JPEG", exif: Image.Exif | None = None) -> None:
    Image.new("RGB", (16, 12), "navy").save(path, format, exif=exif or Image.Exif())


def test_good_file_and_coverage(root: Path) -> None:
    photo = root / PHOTOS / GOOD_NAME
    _image(photo)
    run = _run(root)

    assert _csv(run, "qa_report.csv") == [{
        "file": GOOD_NAME, "owner": "oguz", "template_id": "email_view_001", "sequence": "01",
        "format_magic": "JPEG", "extension_ok": "True", "decodable": "True",
        "width": "16", "height": "12", "exif_orientation": "", "gps_present": "False",
        "sha256": hashlib.sha256(photo.read_bytes()).hexdigest(), "duplicate_of": "",
        "near_duplicates": "", "manual_confirmation_required": "False", "severity": "ok",
        "reasons": "",
    }]
    missing = _csv(run, "qa_missing.csv")
    assert missing == [
        {"owner": "cemre", "template_id": "invoice_001", "sequence": f"{number:02}"}
        for number in range(1, 5)
    ] + [
        {"owner": "oguz", "template_id": "email_view_001", "sequence": f"{number:02}"}
        for number in range(2, 5)
    ]
    summary = _summary(run)
    assert summary["per_owner"] == {
        "cemre": {"expected": 4, "present": 0, "missing": 4, "extra": 0},
        "oguz": {"expected": 4, "present": 1, "missing": 3, "extra": 0},
    }
    assert summary["totals"] == {"expected": 8, "present": 1, "missing": 7, "extra": 0}
    assert summary["nominal"] == 192
    assert summary["error_count"] == summary["warning_count"] == 0
    assert summary["assignments_sha256"] == hashlib.sha256((root / ASSIGNMENTS).read_bytes()).hexdigest()
    assert datetime.fromisoformat(summary["created_utc"]).tzinfo == timezone.utc


@pytest.mark.parametrize(("filename", "reason", "status", "extras"), [
    ("bad_name.jpg", "bad_filename", 1, 0),
    ("email_view_001__guest__01.jpg", "unknown_member", 1, 0),
    ("other_001__oguz__01.jpg", "unknown_template", 1, 1),
    ("invoice_001__oguz__01.jpg", "wrong_owner", 1, 1),
    ("email_view_001__oguz__05.jpg", "extra_sequence", 0, 1),
])
def test_filename_checks(root: Path, filename: str, reason: str, status: int, extras: int) -> None:
    _image(root / PHOTOS / filename)
    run = _run(root, status=status)
    (row,) = _csv(run, "qa_report.csv")
    assert row["reasons"] == reason
    assert row["severity"] == ("error" if status else "warning")
    assert _summary(run)["totals"] == {"expected": 8, "present": 0, "missing": 8, "extra": extras}


def test_extension_mismatch_and_corrupt_png(root: Path) -> None:
    wrong_suffix = "email_view_001__oguz__01.png"
    corrupt = "email_view_001__oguz__02.png"
    _image(root / PHOTOS / wrong_suffix)
    (root / PHOTOS / corrupt).write_bytes(b"\x89PNG\r\n\x1a\ncorrupt")
    first, second = _csv(_run(root, status=1), "qa_report.csv")
    assert first["file"] == wrong_suffix
    assert first["format_magic"] == "JPEG"
    assert first["extension_ok"] == "False"
    assert first["decodable"] == "True"
    assert first["reasons"] == "extension_mismatch"
    assert second["file"] == corrupt
    assert second["format_magic"] == "PNG"
    assert second["extension_ok"] == "True"
    assert second["decodable"] == "False"
    assert second["reasons"] == "not_decodable"


def test_exact_duplicate(root: Path) -> None:
    first = root / PHOTOS / GOOD_NAME
    second = first.with_name("email_view_001__oguz__02.jpg")
    _image(first)
    second.write_bytes(first.read_bytes())
    original, duplicate = _csv(_run(root, status=1), "qa_report.csv")
    assert original["duplicate_of"] == ""
    assert original["sha256"] == duplicate["sha256"]
    assert duplicate["duplicate_of"] == first.name
    assert duplicate["severity"] == "error"
    assert "exact_duplicate" in duplicate["reasons"].split(";")


def test_near_duplicate_is_advisory_even_in_strict_mode(root: Path) -> None:
    image = Image.linear_gradient("L").rotate(90)
    first = root / PHOTOS / GOOD_NAME
    second = first.with_name("email_view_001__oguz__02.jpg")
    image.save(first, quality=95)
    image.save(second, quality=50)
    left, right = _csv(_run(root, "--strict"), "qa_report.csv")
    assert left["sha256"] != right["sha256"]
    for row, other in ((left, right), (right, left)):
        assert row["near_duplicates"] == other["file"]
        assert row["manual_confirmation_required"] == "True"
        assert row["reasons"] == "near_duplicate_candidate"
        assert row["severity"] != "error"


def test_gps_quarantine_redacts_coordinates_and_strict_fails(
    root: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    exif = Image.Exif()
    exif[34853] = {
        1: "N", 2: (37, 39, IFDRational(246813579, 10000000)),
        3: "E", 4: (42, 15, IFDRational(135792468, 10000000)),
    }
    _image(root / PHOTOS / GOOD_NAME, exif=exif)
    normal = _run(root)
    strict = _run(root, "--strict", status=1)
    for run in (normal, strict):
        (row,) = _csv(run, "qa_report.csv")
        assert row["gps_present"] == "True"
        assert row["severity"] == "warning"
        assert row["reasons"] == "gps_present"
        assert _summary(run)["gps_quarantine"] == [GOOD_NAME]
        assert _summary(run)["warning_count"] == 1
        assert (run / "gps_quarantine.txt").read_text(encoding="utf-8").splitlines() == [GOOD_NAME]
    assert _summary(normal)["effective_error_count"] == 0
    assert _summary(strict)["effective_error_count"] == 1
    captured = capsys.readouterr()
    outputs = captured.out + captured.err + "".join(
        file.read_text(encoding="utf-8") for run in (normal, strict) for file in run.iterdir()
    )
    for value in ("246813579", "135792468", "24.6813579", "13.5792468"):
        assert value not in outputs


def test_exif_orientation_and_photos_unchanged(root: Path) -> None:
    exif = Image.Exif()
    exif[274] = 6
    photo = root / PHOTOS / GOOD_NAME
    _image(photo, exif=exif)
    before = {path.name: hashlib.sha256(path.read_bytes()).digest() for path in photo.parent.iterdir()}
    (row,) = _csv(_run(root), "qa_report.csv")
    assert (row["exif_orientation"], row["width"], row["height"]) == ("6", "12", "16")
    after = {path.name: hashlib.sha256(path.read_bytes()).digest() for path in photo.parent.iterdir()}
    assert before == after


def test_require_complete(root: Path) -> None:
    run = _run(root, "--require-complete", status=1)
    assert _summary(run)["effective_error_count"] == 8
    for template, owner in (("email_view_001", "oguz"), ("invoice_001", "cemre")):
        for number in range(1, 5):
            photo = root / PHOTOS / f"{template}__{owner}__{number:02}.png"
            Image.new("RGB", (9, 8), (number, 1, int(owner == "oguz"))).save(photo)
    run = _run(root, "--require-complete")
    assert _csv(run, "qa_missing.csv") == []


def test_run_directory_never_overwrites(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: timezone | None = None) -> datetime:
            return cls(2026, 12, 12, 1, 2, 3, tzinfo=tz)

    monkeypatch.setattr(qa, "datetime", FrozenDatetime)
    first = _run(root)
    assert first.name == "20261212T010203Z"
    original = {path.name: path.read_bytes() for path in first.iterdir()}
    occupied = first.with_name(f"{first.name}_2")
    occupied.write_text("existing file", encoding="utf-8")
    second = _run(root)
    assert second.name == f"{first.name}_3"
    assert occupied.read_text(encoding="utf-8") == "existing file"
    assert {path.name: path.read_bytes() for path in first.iterdir()} == original


def test_subfolder_and_non_image_are_reported(root: Path) -> None:
    nested = root / PHOTOS / "nested"
    nested.mkdir()
    _image(nested / GOOD_NAME)
    (root / PHOTOS / "readme.txt").write_text("upload notes", encoding="utf-8")
    subfolder, document = _csv(_run(root, status=1), "qa_report.csv")
    assert subfolder["file"] == "nested"
    assert subfolder["reasons"] == "subdirectory"
    assert document["file"] == "readme.txt"
    assert "non_image_file" in document["reasons"].split(";")


def test_rejects_link_outside_photos(root: Path) -> None:
    target = root / "outside"
    target.mkdir()
    _image(target / GOOD_NAME)
    link = root / PHOTOS / "outside_link"
    if sys.platform == "win32":
        from _winapi import CreateJunction

        CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    (row,) = _csv(_run(root, status=1), "qa_report.csv")
    assert row["reasons"] == "path_outside_photos"
    assert row["sha256"] == ""


def test_rejects_output_inside_photos(root: Path) -> None:
    outside = root / PHOTOS / "reports"
    assert qa.main(["--root", str(root), "--out", str(outside)]) == 1
    assert not outside.exists()


def test_heic_unavailable_reports_warning(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pillow_heif", None)
    filename = "email_view_001__oguz__01.heic"
    # HEIC may be identified by a compatible brand rather than by the major brand.
    (root / PHOTOS / filename).write_bytes(b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00heix")
    (row,) = _csv(_run(root), "qa_report.csv")
    assert row["format_magic"] == "HEIC"
    assert row["extension_ok"] == "True"
    assert row["severity"] == "warning"
    assert row["reasons"] == "heic_unsupported"


def test_heic_decodes_when_supported(root: Path) -> None:
    heif = pytest.importorskip("pillow_heif")
    filename = "email_view_001__oguz__01.heic"
    heif.from_pillow(Image.new("RGB", (16, 12), "navy")).save(root / PHOTOS / filename)
    (row,) = _csv(_run(root), "qa_report.csv")
    assert row["format_magic"] == "HEIC"
    assert row["decodable"] == "True"
    assert (row["width"], row["height"]) == ("16", "12")
