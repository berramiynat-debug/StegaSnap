"""The view model and the page requests, checked without a browser and with stub components."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from blackglass import app
from blackglass.app import AppSettings, ReviewSession, build_app, page_events
from blackglass.contracts import (
    OCRResult, OCRStatus, RedactionResult, ScoreResult, ScoreStatus, Selection, TextLine,
    VerificationResult, Word,
)
from blackglass.detection.types import Region
from blackglass.view import PageState, personal_text, reading_order, score_label, view_model
from test_app import StubComponents, _png_bytes, _sample_rgb

LINES = (
    TextLine("l2", "r", (10, 40, 90, 52), "Kapagan Yaman", ()),
    TextLine("l1", "r", (100, 11, 180, 23), "0 (512) 011 54 31", ()),
    TextLine("l0", "r", (10, 10, 90, 22), "Sücaettin Yaman", ()),
    TextLine("l3", "r", (10, 70, 90, 82), "<img src=x onerror=alert(1)>", ()),
)


def _row(target="l0", mode="raw", readable=False, **extra):
    base = {"id": target, "mode": mode, "readable": readable, "regional_readable": readable,
            "outside_only": False, "outside_tokens": [], "matched_tokens": [], "cer": 1.0,
            "reference_source": "original_ocr"}
    return {**base, **extra}


def _elsewhere(target="l0", mode="raw", words=("Yaman",)):
    return _row(target, mode, True, regional_readable=False, outside_only=True,
                outside_tokens=list(words), matched_tokens=list(words))


@pytest.fixture
def make():
    sessions = []

    def build(rows=None, *, lines=LINES, targets=("l0",), status="ok", error="", warnings=(), **stub):
        session = ReviewSession(StubComponents(**stub), AppSettings())
        sessions.append(session)
        assert session.upload_bytes(_png_bytes(_sample_rgb())).ok
        session.state.regions = (Region("r", (0, 0, 320, 180), "screen", None),)
        session.state.ocr_result = OCRResult(OCRStatus.OK, lines=tuple(lines))
        if rows is not None or error:
            by_id = {line.id: line for line in lines}
            chosen = tuple(
                Selection("line", name, by_id[name].box) if name in by_id
                else Selection("region", "r", (0, 0, 320, 180)) if name == "r"
                else Selection("manual", name, (200, 100, 260, 150)) for name in targets
            )
            boxes = tuple(choice.box for choice in chosen)
            pixels = session.state.image_rgb
            session.state.redaction = RedactionResult(pixels, np.zeros(pixels.shape[:2], bool), boxes)
            session.state.targets = chosen
            export = session.temp_dir / "export.png"
            export.write_bytes(b"png")
            session.state.export_path = str(export)
            session.state.verification = None if error else VerificationResult(status, tuple(rows), warnings)
            session.state.verification_error = error
            session.page.cover_ocr_problem = ""
        return session

    yield build
    for session in sessions:
        session.cleanup()


def _only(view):
    assert len(view["result"]["items"]) == 1
    return view["result"]["items"][0]


# --- hidden data -----------------------------------------------------------------------------

@pytest.mark.parametrize("score, state, short", [
    (ScoreResult(ScoreStatus.OK, 0.5, 0.2, False), "none", "none flagged"),
    (ScoreResult(ScoreStatus.OK, 0.2, 0.2, True), "flagged", "signal flagged"),
    (ScoreResult(ScoreStatus.NOT_CALIBRATED, 0.5), "not_calibrated", "not calibrated"),
    (ScoreResult(ScoreStatus.OK, 0.5), "not_calibrated", "not calibrated"),
    (ScoreResult(ScoreStatus.UNSUPPORTED, reason="JPEG input"), "unavailable", "not available"),
    (ScoreResult(ScoreStatus.ERROR, reason="boom"), "error", "check failed"),
])
def test_every_score_state_has_its_own_short_text(make, score, state, short):
    session = make(score_result=score)
    data = view_model(session)["hidden_data"]
    assert (data["state"], data["short"], data["label"]) == (state, short, score_label(score))
    assert data["reason"] == score.reason
    assert "one synthetic LSB pattern" in data["scope"] and "cannot show" in data["scope"]
    if score.threshold is not None:
        assert "at or below the threshold" in data["rule"]


# --- the check after covering ----------------------------------------------------------------

@pytest.mark.parametrize("raw, adaptive, state", [
    (False, False, "covered"), (True, False, "readable"), (False, True, "readable"),
    (True, None, "readable"), (None, False, "unknown"), (False, None, "unknown"), (None, None, "unknown"),
])
def test_raw_and_adaptive_rows_become_one_state(make, raw, adaptive, state):
    result = view_model(make([_row(readable=raw), _row(mode="adaptive", readable=adaptive)]))["result"]
    assert [item["state"] for item in result["items"]] == [state]
    assert result["clean"] is (state == "covered")
    assert (result["title"] == "No marked text could be read") is (state == "covered")
    assert len(result["items"][0]["evidence"]) == 2


def test_unknown_checks_are_counted_and_never_clean(make):
    session = make([_row("l0"), _row("l1", readable=None, reason="ocr_error"), _elsewhere("l3", words=("Nowhere",))],
                   targets=("l0", "l1", "l3"), status="partial", warnings=("ocr_error",))
    result = view_model(session)["result"]
    assert not result["clean"]
    assert result["title"] == "1 of 3 needs another look"
    assert "1 could not be checked" in result["detail"]
    assert [item["state"] for item in result["items"]] == ["readable", "unknown", "covered"]
    only = view_model(make([_row(readable=None, reason="missing_baseline")], status="partial"))["result"]
    assert only["title"] == "1 of 1 could not be checked"
    assert "nothing to compare" in only["items"][0]["parts"][0][1]


@pytest.mark.parametrize("problem", [None, "OCR unavailable; missing languages: tur", "boom"])
def test_a_check_made_without_ready_ocr_is_never_clean(make, problem):
    """Tesseract reads on with English alone when the Turkish file is missing."""
    session = make([_row("l0"), _elsewhere("l3")], targets=("l0", "l3"))
    session.page.cover_ocr_problem = problem
    result = view_model(session)["result"]
    assert not result["clean"]
    assert {item["id"]: item["state"] for item in result["items"]} == {"l3": "readable", "l0": "unknown"}
    assert "proves nothing" in result["items"][1]["parts"][0][1]
    assert dict(result["facts"])["OCR during the check"].startswith("Not ready.")
    session.page.ocr_problem = ""  # installing the file later does not make the old check valid
    assert not view_model(session)["result"]["clean"]


def test_a_target_without_evidence_is_unknown(make):
    result = view_model(make([_row("l0")], targets=("l0", "l1")))["result"]
    assert not result["clean"] and result["unknown"] == 1


def test_all_covered_but_incomplete_status_is_not_clean(make):
    result = view_model(make([_row()], status="partial", warnings=("odd",)))["result"]
    assert not result["clean"] and result["title"] == "The check is not complete"


def test_word_on_another_line_offers_that_line(make):
    view = view_model(make([_elsewhere(), _row(mode="adaptive")]))
    item = _only(view)
    assert item["reason"] == "elsewhere" and item["title"] == "“Yaman” can still be read"
    assert "".join(text for _, text in item["parts"]) == (
        "You covered Sücaettin Yaman, but the same word is on another line: Kapagan Yaman")
    [action] = item["actions"]
    token = next(line["token"] for line in view["lines"] if line["text"] == "Kapagan Yaman")
    assert (action["do"], action["label"], action["tokens"]) == ("cover_more", "Cover that line too", [token])


def test_many_lines_give_a_count_and_two_actions(make):
    more = tuple(TextLine(f"m{n}", "r", (10, 90 + 6 * n, 90, 95 + 6 * n), f"Row {n} Yaman", ()) for n in range(4))
    item = _only(view_model(make([_elsewhere()], lines=LINES + more)))
    assert "on 5 other lines." in item["parts"][-1][1]
    assert [action["label"] for action in item["actions"]] == ["Cover all 5", "Show them"]
    assert all(len(action["tokens"]) == 5 for action in item["actions"])


def test_marked_or_covered_lines_are_not_offered_again(make):
    session = make([_elsewhere(), _row("l2")], targets=("l0", "l2"))
    item = view_model(session)["result"]["items"][0]
    assert item["elsewhere"] == [] and [a["do"] for a in item["actions"]] == ["change"]
    assert "No line in the list matches" in item["parts"][-1][1]


def test_text_left_at_the_mask_asks_for_a_larger_area(make):
    rows = [_elsewhere(), _row(mode="adaptive", readable=True, regional_readable=True, cer=0.1)]
    item = _only(view_model(make(rows)))
    assert item["reason"] == "at_mask" and "larger area" in item["parts"][0][1]
    assert [action["label"] for action in item["actions"]] == ["Change marks"]


def test_unlocated_match_may_still_be_readable(make):
    item = _only(view_model(make([_row(readable=True, regional_readable=None, outside_only=None)])))
    assert item["reason"] == "maybe" and "may still be readable" in item["title"]


def test_region_and_drawn_box_are_named(make):
    result = view_model(make([_row("r"), _row("manual_x")], targets=("r", "manual_x")))["result"]
    assert [item["name"] for item in result["items"]] == ["Whole screen", "Drawn box"]


def test_verification_error_keeps_the_png_and_says_it_was_not_checked(make):
    result = view_model(make(error="RuntimeError: no tesseract"))["result"]
    assert not result["clean"] and result["title"] == "The result was not checked"
    assert "no tesseract" in result["detail"]
    assert result["export"]["name"] == "export.png"
    assert [item["state"] for item in result["items"]] == ["unknown"]


# --- reading ---------------------------------------------------------------------------------

def test_lines_are_in_reading_order_and_untrusted_text_stays_plain(make):
    view = view_model(make())
    assert [line["text"] for line in view["lines"]] == [
        "Sücaettin Yaman", "0 (512) 011 54 31", "Kapagan Yaman", "<img src=x onerror=alert(1)>"]
    assert json.loads(json.dumps(view)) == view
    assert reading_order(()) == []


# --- suggestions -----------------------------------------------------------------------------

@pytest.mark.parametrize("text, kinds", [
    ("58836464295", ["id"]), ("T.C. 58836464295.", ["id"]), ("05836464295", ["phone"]),
    ("588364642951", []), ("5883646429", ["phone"]), ("0 (512) 011 54 31", ["phone"]),
    ("+90 532 123 45 67", ["phone"]), ("0212 123 45 67", ["phone"]), ("0532-123-45-67", ["phone"]),
    ("ergonul.mansiz60@example.org", ["email"]), ("ergonul.mansiz60©example.org", ["email"]),
    ("aslanhan.guclu17 ©example.net", ["email"]),
    ("TR33 0006 1005 1978 6457 8413 26", ["iban"]), ("TR330006100519786457841326", ["iban"]),
    ("https://ik.example.com/personel", []), ("183 kayıt - Son güncelleme: 20.12.2026", []),
    ("Sücaettin Yaman", []), ("4360", []), ("© 2026 example.com", []),
    ("Ufukay ufukay.durdu39@example.com 0 (546) 011 14 93 36254486738", ["id", "phone", "email"]),
])
def test_personal_text_is_found_by_pattern(text, kinds):
    groups = personal_text([TextLine("a", "r", (0, 0, 9, 9), text, ())])
    assert [group["kind"] for group in groups] == kinds
    assert all(group["count"] == 1 and group["tokens"] == ["a"] for group in groups)


def test_suggestions_mark_nothing_and_name_what_was_left(make):
    lines = (*LINES, TextLine("id1", "r", (200, 10, 290, 22), "58836464295", ()),
             TextLine("id2", "r", (200, 40, 290, 52), "36254486738", ()))
    view = view_model(make(lines=lines))
    [ids, phones] = view["personal"]
    texts = {line["token"]: line["text"] for line in view["lines"]}
    assert (ids["count"], ids["noun"]) == (2, "ID numbers")
    assert [texts[token] for token in ids["tokens"]] == ["58836464295", "36254486738"]
    assert (phones["count"], phones["noun"]) == (1, "phone number")
    assert view["result"] is None
    result = view_model(make([_row("id1")], lines=lines, targets=("id1",)))["result"]
    assert result["clean"] and {group["kind"]: group["count"] for group in result["unmarked"]} == {"id": 1, "phone": 1}
    # The drawn box of `make` is (200, 100, 260, 150); one that holds the number leaves nothing to offer.
    assert personal_text(lines[-1:], covered=[(190, 30, 300, 60)]) == []


def test_a_box_over_part_of_a_line_counts_only_what_it_covers():
    words = (Word("a", "r", (0, 0, 50, 10), "Ufukay", 90.0), Word("b", "r", (60, 0, 160, 10), "36254486738", 90.0))
    line = TextLine("l", "r", (0, 0, 160, 10), "Ufukay 36254486738", ("a", "b"))
    assert personal_text([line], words, [(55, 0, 170, 12)]) == []
    assert personal_text([line], words, [(0, 0, 100, 12)])[0]["count"] == 1
    assert personal_text([line], (), [(55, 0, 170, 12)])[0]["count"] == 1


def test_front_end_never_inserts_markup():
    script = (app.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("//"))
    for name in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment"):
        assert name not in code
    for name in ("app.html", "app.css", "app.js", "page.css"):
        text = (app.STATIC_DIR / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text.replace("https://ik.example.com", "")
    # Gradio evaluates these two as templates, and a value in them would rebuild the DOM.
    for name in ("app.html", "app.css"):
        text = (app.STATIC_DIR / name).read_text(encoding="utf-8")
        assert not any(mark in text for mark in ("${", "{{", "`", "\\"))


def _open(session, tmp_path, request=1, raw=None, **data):
    path = tmp_path / "upload.png"
    path.write_bytes(_png_bytes(_sample_rgb()) if raw is None else raw)
    return list(page_events(session, {
        "action": "open", "request": request, "path": str(path), "name": "Çağrı <b>.png", **data}, tmp_path))


@pytest.fixture
def stub():
    sessions = []

    def build(**kwargs):
        session = ReviewSession(StubComponents(**kwargs), AppSettings())
        sessions.append(session)
        return session

    yield build
    for session in sessions:
        session.cleanup()


def test_opening_shows_the_photo_then_regions_then_text(stub, tmp_path):
    session = stub()
    photo, regions, text = _open(session, tmp_path, settings={"backend": "classical"})
    assert photo["busy"] == "detect" and photo["image"]["name"] == "Çağrı <b>.png"
    assert Path(photo["image"]["path"]).is_file() and photo["run_id"].split("_")[0] in photo["image"]["path"]
    assert regions["busy"] == "ocr" and [r["label"] for r in regions["regions"]] == ["Screen found", "Page found"]
    assert text["busy"] == "" and [line["text"] for line in text["lines"]] == ["DEMO 42816"]
    assert text["problem"] is None and text["margin"] == {"px": 4, "error": ""}
    assert [view["request"] for view in (photo, regions, text)] == [1, 1, 1]
    assert text["sequence"] > regions["sequence"] > photo["sequence"]

    *_, closed = page_events(session, {"action": "close", "request": 2})
    assert closed["image"] is None and list(session.temp_dir.iterdir()) == []


def test_no_regions_and_no_lines_are_valid_results(stub, tmp_path):
    view = _open(stub(detect_returns=([], "none")), tmp_path)[-1]
    assert view["problem"]["kind"] == "no_regions" and view["problem"]["error"] is False
    assert [a["do"] for a in view["problem"]["actions"]] == ["read", "draw"]
    view = _open(stub(ocr_lines_n=0), tmp_path)[-1]
    assert view["problem"]["kind"] == "no_text" and view["problem"]["error"] is False
    assert view["lines_read"] is True


def test_detector_failure_offers_classical(stub, tmp_path):
    session = stub(detect_error="missing weights file")
    view = _open(session, tmp_path, settings={"backend": "yolo"})[-1]
    problem = view["problem"]
    assert problem["error"] and "YOLO model file" in problem["title"] and "missing weights" in problem["cause"]
    assert problem["actions"][0]["settings"]["backend"] == "classical"
    assert view["regions"] == [] and view["image"]["path"]


def test_missing_turkish_file_keeps_photo_and_box_working(stub, tmp_path):
    session = stub(ocr_ready_error="OCR unavailable: Tesseract 5 is required; missing languages: tur")
    view = _open(session, tmp_path)[-1]
    problem = view["problem"]
    assert problem["title"] == "The Turkish language file is missing" == view["ocr"]["title"]
    assert "tur.traineddata" in problem["cause"] and "can’t be checked" in problem["next"]
    assert problem["actions"][0]["do"] == "check"
    # Tesseract still answers, in English only, so an "ok" check must not look clean.
    *_, covered = page_events(session, {"action": "cover", "request": 2, "box": [10, 10, 60, 40]})
    assert session.state.verification.status == "ok"
    assert covered["result"]["title"] == "1 of 1 could not be checked"
    assert not covered["result"]["clean"] and covered["result"]["export"]["name"]
    session.components.verify_raises = "tesseract missing"
    *_, covered = page_events(session, {"action": "cover", "request": 2, "box": [10, 10, 60, 40]})
    assert covered["result"]["title"] == "The result was not checked"
    # Once the file is there, the same button reads the text.
    session.components.ocr_ready_error = None
    *_, read = page_events(session, {"action": "check", "request": 3})
    assert read["ocr"]["state"] == "ready" and read["problem"] is None and read["lines"]


def test_missing_tesseract_is_not_called_a_missing_language(stub, tmp_path):
    session = stub(ocr_ready_error="OCR unavailable: Tesseract 5 is required; missing languages: tur, eng")
    assert _open(session, tmp_path)[-1]["problem"]["title"] == "Tesseract is not ready"


def test_ocr_error_is_not_an_empty_result(stub, tmp_path):
    view = _open(stub(ocr_status="error"), tmp_path)[-1]
    assert view["problem"]["kind"] == "ocr_error" and view["problem"]["error"]
    assert view["lines_read"] is False


@pytest.mark.parametrize("raw, kind", [
    (b"", "empty"), (b"GIF89a....", "unsupported"), (b"\x89PNG\r\n\x1a\nbroken", "damaged"),
    (b"\x89PNG\r\n\x1a\n" + b"0" * 2000, "too_large"),
])
def test_bad_files_are_named_and_leave_nothing_open(tmp_path, raw, kind):
    session = ReviewSession(StubComponents(), AppSettings(max_upload_bytes=1000))
    [view] = _open(session, tmp_path, raw=raw)
    assert view["problem"]["kind"] == kind and view["problem"]["error"] and view["problem"]["next"]
    assert view["image"] is None and view["hidden_data"] is None and view["busy"] == ""
    session.cleanup()


def test_too_many_pixels_is_a_size_problem(tmp_path):
    session = ReviewSession(StubComponents(), AppSettings(max_pixels=100))
    problem = _open(session, tmp_path)[-1]["problem"]
    assert problem["kind"] == "too_large" and "million pixels" in problem["cause"]
    session.cleanup()


def test_a_request_after_a_restart_says_the_image_is_closed(stub):
    [view] = page_events(stub(), {"action": "cover", "request": 5, "box": [1, 1, 50, 50]})
    assert view["problem"]["kind"] == "closed" and view["image"] is None and view["result"] is None


def test_only_uploaded_files_are_opened(stub, tmp_path):
    session = stub()
    outside = tmp_path / "private.png"
    outside.write_bytes(_png_bytes(_sample_rgb()))
    [view] = page_events(session, {"action": "open", "request": 1, "path": str(outside)}, tmp_path / "uploads")
    assert view["problem"]["kind"] == "internal" and view["image"] is None


def test_stale_token_is_refused_and_names_no_file(stub, tmp_path):
    session = stub()
    old = _open(session, tmp_path)[-1]["lines"][0]["token"]
    again = list(page_events(session, {"action": "read", "request": 2, "settings": {"ocr_mode": "clahe"}}))[-1]
    assert again["run_id"] != old.split("|")[0] and again["settings"]["ocr_mode"] == "clahe"
    [view] = page_events(session, {"action": "cover", "request": 3, "lines": [old]})
    assert view["problem"]["kind"] == "stale" and view["result"] is None
    assert session.state.export_path is None


def test_margin_error_is_shown(stub, tmp_path):
    session = stub(margin_value=-1)
    view = _open(session, tmp_path)[-1]
    assert view["margin"]["px"] is None and "invalid redaction margin" in view["margin"]["error"]
    [failed] = page_events(session, {"action": "cover", "request": 2, "box": [1, 1, 50, 50]})
    assert failed["problem"]["kind"] == "not_covered" and failed["result"] is None


def test_newer_request_stops_an_older_job(stub, tmp_path):
    session = stub()
    path = tmp_path / "a.png"
    path.write_bytes(_png_bytes(_sample_rgb()))
    older = page_events(session, {"action": "open", "request": 1, "path": str(path)}, tmp_path)
    next(older)
    session.page.ticket = 2  # what a newer request does before it waits for the lock
    assert list(older) == [] and "ocr" not in session.components.calls
    assert not session.page.lock.locked()


def test_unknown_request_and_settings_are_errors(stub, tmp_path):
    session = stub()
    [view] = page_events(session, {"action": "format_disk", "request": 1})
    assert view["problem"]["kind"] == "internal"
    [view] = _open(session, tmp_path, request=2, settings={"mode": "video"})
    assert view["problem"]["kind"] == "internal" and view["image"] is None


def test_building_the_page_calls_no_component_and_keeps_the_value_out_of_the_template():
    comps = StubComponents()
    comps.ocr_check = lambda: pytest.fail("called while building")
    comps.margin = lambda: pytest.fail("called while building")
    demo = build_app(comps, AppSettings())
    [page] = [block for block in demo.blocks.values() if getattr(block, "elem_id", None) == "blackglass"]
    assert page.apply_default_css is False
    assert "/gradio_api/file=" in page.head and "{{fonts}}" not in page.head
    assert all(fn.api_visibility == "private" for fn in demo.fns.values())


def test_launch_stays_local(monkeypatch):
    import gradio as gr

    seen = {}
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **options: seen.update(options))
    app.launch_app(components=StubComponents())
    assert seen["share"] is False and seen["run_history"] is False and seen["footer_links"] == []
    assert seen["server_name"] == "127.0.0.1"
    seen["theme"]._get_theme_css()
    assert seen["theme"]._stylesheets == []  # no Google Fonts
    assert str(app.STATIC_DIR / "fonts") in seen["allowed_paths"]


def test_page_state_starts_unchecked():
    assert PageState().ocr_problem is None
