"""Opt-in B3 check for an integrated tree with Deniz's app and a real Tesseract.

From the repository root run python -m pytest -q tests/ui_e3.py.
This exercises the controller, without starting a server or opening a browser.
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from blackglass import app, ocr
from blackglass.app import ReviewSession
from blackglass.detection import yolo
from blackglass.eval import _detectors, e3
from blackglass.redaction import decode_export
from test_e3 import fixture, reading


@pytest.mark.parametrize("backend", ["classical", "yolo"])
def test_ui_reads_e3_validation_record(tmp_path, monkeypatch, backend):
    """Exercise the real E3 writer and UI reader with fixture OCR and no trained model."""
    fixture(tmp_path, backend=backend)
    monkeypatch.setattr(ocr, "readiness", lambda cfg: {"ready": True, "version": "test-only"})
    monkeypatch.setattr(ocr, "ocr", lambda pixels, *a, **kw: reading("ABC12" if pixels.min() else ""))
    assert e3.main(["--root", str(tmp_path), "--split", "val", "--tune"]) == 0
    monkeypatch.chdir(tmp_path)
    assert app._default_margin()[0] == 0
    assert app.SessionState().backend == backend
    if backend == "yolo":
        monkeypatch.setattr(yolo, "detect", lambda *a, **kw: [])
    app._default_detect(np.zeros((64, 64, 3), dtype=np.uint8), backend)
    path = _detectors.CONFIGS[backend]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="does not match the detector frozen"):
        app._default_margin()
    path.unlink()
    with pytest.raises(ValueError, match="does not match the detector frozen"):
        app._default_margin()


def _check_export(session, original, **selection):
    result = session.redact_and_verify(**selection)
    assert result.ok, result.message
    state = session.state
    path = Path(state.export_path)
    payload = path.read_bytes()
    assert payload == state.export_bytes
    pixels = decode_export(payload)
    mask = state.redaction.mask
    assert mask.any()
    assert np.array_equal(state.image_rgb, original)
    assert np.array_equal(pixels, state.redacted_rgb)
    assert np.array_equal(pixels[~mask], original[~mask])
    assert np.all(pixels[mask] == session.settings.mask_color_rgb)
    check = state.verification
    assert check is not None and check.status == "ok", (state.verification_error, check)
    assert sorted(row["mode"] for row in check.per_target) == ["adaptive", "raw"]
    for row in check.per_target:
        assert row["reference_source"] == "original_ocr"
        assert row["crop_ok"] and row["full_ok"]
        assert row["readable"] is False
    return path


def _check_removed(session, path):
    state = session.state
    assert not path.exists()
    assert state.export_path is None and state.export_bytes is None
    assert state.redaction is None and state.redacted_rgb is None
    assert state.verification is None and not state.verification_error


def test_controller_download_and_invalidation():
    scene = Image.new("RGB", (720, 130), "white")
    ImageDraw.Draw(scene).text((28, 24), "DEMO 42816", font=ImageFont.load_default(size=58), fill="black")
    original = np.array(scene)
    buf = BytesIO()
    scene.save(buf, format="PNG")
    session = ReviewSession()
    try:
        assert session.upload_bytes(buf.getvalue()).ok
        assert session.set_mode("screenshot").ok
        assert session.detect().ok
        assert not session.redact_and_verify().ok
        _check_removed(session, session.temp_dir / "absent.png")
        result = session.run_ocr()
        assert result.ok, result.message
        assert len(session.line_choices()) == 1
        line = session.line_choices()[0][1]
        region = session.region_choices()[0][1]
        path = _check_export(session, original, line_ids=[line])
        assert not session.state.redaction.mask.all()
        session.invalidate_selection()
        _check_removed(session, path)

        path = _check_export(session, original, region_ids=[region])
        assert session.state.redaction.mask.all()
        assert session.upload_bytes(buf.getvalue()).ok
        _check_removed(session, path)

        path = _check_export(session, original, manual_box=(10, 10, 680, 120))
        stale = session.redact_and_verify(line_ids=[line])
        assert not stale.ok and "stale" in stale.message.lower()
        _check_removed(session, path)

        path = _check_export(session, original, manual_box=(10, 10, 680, 120))
        assert session.set_backend("yolo").ok
        _check_removed(session, path)
    finally:
        session.cleanup()
    assert not session.temp_dir.exists()
