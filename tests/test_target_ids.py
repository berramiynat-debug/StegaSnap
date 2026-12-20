"""Canonical target ids and explicit legacy conversion (D-G2-2 proposed). Synthetic records, real templates."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from blackglass.eval import e2
from blackglass.eval import target_ids as tid

REPO = Path(__file__).resolve().parents[1]
GT = "data/templates/ground_truth/{}.json"


def _row(image_id: str, template: str) -> dict[str, str]:
    return {"image_id": image_id, "template_id": template, "gt_path": GT.format(template)}


def _rec(image_id: str, target_id: str, text: str = "x", status: str = "verified") -> dict:
    return {"schema_version": "bg-c1-target-line/1", "image_id": image_id, "target_id": target_id,
            "box_xyxy": [1, 1, 9, 9], "reference_text": text if status == "verified" else "",
            "region_id": None, "status": status}


def _template(name: str) -> dict:
    return json.loads((REPO / GT.format(name)).read_text(encoding="utf-8"))


def _ordinals(image_id: str, template: str, n: int) -> list[dict]:
    return [_rec(image_id, f"{template}/t{k:02d}") for k in range(1, n + 1)]


def test_real_templates_have_colliding_numbering() -> None:
    assert [l["line_id"] for l in tid.target_lines(_template("employee_badge_008"))] == [2, 4, 5]
    assert [l["line_id"] for l in tid.target_lines(_template("hr_table_001"))] == list(range(7, 20))


def test_canonical_id_round_trip_and_strict_parse() -> None:
    assert tid.canonical_id("hr_table_001", 7) == "hr_table_001/L07"
    assert tid.parse_canonical("hr_table_001/L07", "hr_table_001") == 7
    assert tid.parse_canonical("email_view_001/L101", "email_view_001") == 101
    for bad in ("hr_table_001/L7", "hr_table_001/L007", "hr_table_008/L07", "L07", "hr_table_001/l07"):
        with pytest.raises(ValueError):
            tid.parse_canonical(bad, "hr_table_001")
    with pytest.raises(ValueError, match="convert"):
        tid.parse_canonical("hr_table_001/t07", "hr_table_001")


def test_ordinal_hr_table_maps_by_position_not_by_colliding_number() -> None:
    images = {"p": _row("p", "hr_table_001")}
    out, mapping, _ = tid.convert(_ordinals("p", "hr_table_001", 13), images, REPO, "ordinal")
    by_source = {m["source_target_id"]: m["target_id"] for m in mapping}
    assert by_source["hr_table_001/t01"] == "hr_table_001/L07"
    assert by_source["hr_table_001/t07"] == "hr_table_001/L13"   # not line 7
    assert [r["target_id"] for r in out] == [f"hr_table_001/L{i:02d}" for i in range(7, 20)]


def test_ordinal_badge_t02_is_line_4() -> None:
    images = {"b": _row("b", "employee_badge_008")}
    out, _, _ = tid.convert(_ordinals("b", "employee_badge_008", 3), images, REPO, "ordinal")
    assert [r["target_id"] for r in out] == ["employee_badge_008/L02", "employee_badge_008/L04",
                                            "employee_badge_008/L05"]


def test_line_id_scheme_keeps_numbers_and_rejects_non_targets() -> None:
    images = {"i": _row("i", "invoice_002")}
    records = [_rec("i", f"invoice_002/t{n:02d}") for n in range(8, 13)]
    out, _, _ = tid.convert(records, images, REPO, "line_id")
    assert [r["target_id"] for r in out] == [f"invoice_002/L{n:02d}" for n in range(8, 13)]
    with pytest.raises(ValueError, match="not a target line"):
        tid.convert(records[:4] + [_rec("i", "invoice_002/t07")], images, REPO, "line_id")


def test_wrong_scheme_never_binds_silently() -> None:
    # an ordinal badge file read as line_id: t01 and t03 are not target lines -> loud failure
    images = {"b": _row("b", "employee_badge_008")}
    with pytest.raises(ValueError):
        tid.convert(_ordinals("b", "employee_badge_008", 3), images, REPO, "line_id")


@pytest.mark.parametrize("edit, message", [
    (lambda r: r[:-1], "incomplete image"),                                   # t13 missing
    (lambda r: r + [_rec("p", "hr_table_001/t01")], "duplicate"),             # t01 twice
    (lambda r: r[:-1] + [_rec("p", "hr_table_001/t14")], "outside"),          # out of range
    (lambda r: r[:-1] + [_rec("p", "hr_table_001/t1")], "refusing to guess"),  # unpadded
    (lambda r: r[:-1] + [_rec("p", "t13")], "refusing to guess"),             # no template prefix
    (lambda r: r[:-1] + [_rec("p", "hr_table_008/t13")], "refusing to guess"),  # foreign prefix
    (lambda r: r[:-1] + [_rec("p", "hr_table_001/L19")], "refusing to guess"),  # already canonical
    (lambda r: r + [_rec("ghost", "hr_table_001/t01")], "not in the dataset manifest"),
])
def test_conversion_rejects_ambiguous_or_incomplete_input(edit, message: str) -> None:
    images = {"p": _row("p", "hr_table_001")}
    with pytest.raises(ValueError, match=message):
        tid.convert(edit(_ordinals("p", "hr_table_001", 13)), images, REPO, "ordinal")


def test_unknown_scheme_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown scheme"):
        tid.convert([], {}, REPO, "auto")


def test_consistency_report_flags_without_rewriting_reference() -> None:
    lines = tid.target_lines(_template("employee_badge_008"))
    records = [_rec("b", f"employee_badge_008/t{k:02d}", line["text"]) for k, line in enumerate(lines, 1)]
    records[1]["reference_text"] = lines[0]["text"]          # text of another line
    records[2] = _rec("b", "employee_badge_008/t03", status="illegible")
    out, _, findings = tid.convert(records, {"b": _row("b", "employee_badge_008")}, REPO, "ordinal")
    assert [f["target_id"] for f in findings] == ["employee_badge_008/L04"]
    assert out[1]["reference_text"] == lines[0]["text"] and out[2]["reference_text"] == ""


def test_cli_writes_new_files_and_never_touches_the_source(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image_id", "template_id", "gt_path"))
        writer.writeheader()
        writer.writerow(_row("b", "employee_badge_008"))
    source = tmp_path / "cemre_val.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in _ordinals("b", "employee_badge_008", 3)), encoding="utf-8")
    before = source.read_bytes()
    output = tmp_path / "out.jsonl"
    args = ["convert", "--scheme", "ordinal", "--input", str(source), "--output", str(output),
            "--manifest", str(manifest), "--root", str(REPO)]
    assert tid.main(args) == 0
    assert source.read_bytes() == before
    assert [json.loads(l)["target_id"] for l in output.read_text(encoding="utf-8").splitlines()] == [
        "employee_badge_008/L02", "employee_badge_008/L04", "employee_badge_008/L05"]
    mapping = list(csv.DictReader((tmp_path / "out.jsonl.mapping.csv").open(encoding="utf-8")))
    assert {m["source_sha256"] for m in mapping} == {tid._sha256(source)} and len(mapping) == 3
    assert tid.main(args) == 1                                                   # exists, no --force
    assert tid.main([*args[:5], "--output", str(source), *args[7:]]) == 1        # output == input
    assert source.read_bytes() == before


def test_converted_file_completes_the_e2_cohort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    template = {"template_id": "x", "width": 50, "height": 50, "lines": [
        {"line_id": 0, "targets": []},
        {"line_id": 3, "text": "a", "bbox": [1, 1, 9, 9], "targets": [{"text": "a"}]},
        {"line_id": 7, "text": "b", "bbox": [1, 11, 9, 19], "targets": [{"text": "b"}]}]}
    (tmp_path / "x.json").write_text(json.dumps(template), encoding="utf-8")
    row = {"image_id": "p", "template_id": "x", "gt_path": "x.json", "split": "val", "kind": "photo",
           "width": "50", "height": "50", "sha256": "0" * 64, "relative_path": "p.png", "capture_group": "x"}
    legacy = [_rec("p", "x/t01", "a"), _rec("p", "x/t02", "b")]
    legacy[1]["box_xyxy"] = [1, 11, 9, 19]
    out, _, _ = tid.convert(legacy, {"p": row}, tmp_path, "ordinal")
    monkeypatch.chdir(tmp_path)
    targets = [e2.Target(r["image_id"], r["target_id"], tuple(r["box_xyxy"]), r["reference_text"], r["status"])
               for r in out]
    cohort = e2.check_cohort(targets, {"p": row}, "val")
    assert cohort["complete"] and cohort["missing_targets"] == {}
    legacy_targets = [e2.Target("p", "x/t01", (1, 1, 9, 9), "a", "verified")]
    with pytest.raises(ValueError, match="not canonical"):
        e2.check_cohort(legacy_targets, {"p": row}, "val")
