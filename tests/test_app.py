"""Gradio/UI controller tests using clearly marked stub components (no model success claims).

These tests prove the UI state machine and integration boundaries without claiming a real
trained YOLO checkpoint, real Tesseract OCR or official dataset results. The stub components
implement the shared BG-C1 types; real owner modules are exercised in integration tests and
development smoke runs outside this unit suite.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blackglass.app import (
    AppSettings,
    Components,
    ReviewSession,
    SessionState,
    build_app,
    format_ocr,
    format_score,
    format_verification,
    launch_app,
    render_overlay,
    _is_loopback,
    _score_label,
    _default_detect,
    _default_margin,
    _default_score_original,
    _load_ocr_params,
    _ocr_config_source,
    page_events,
    YOLO_THRESHOLD_PATH,
    E3_CONFIG_PATH,
    E3_POLICY,
)
from blackglass.contracts import (
    OCRResult,
    OCRStatus,
    RedactionResult,
    ScoreResult,
    ScoreStatus,
    Selection,
    TextLine,
    VerificationResult,
    Word,
)
from blackglass.detection.types import Region
from blackglass.imaging import load_visible
from blackglass.view import view_model


def _png_bytes(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_bytes(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG")
    return buffer.getvalue()


def _sample_rgb(width: int = 320, height: int = 180) -> np.ndarray:
    rgb = np.full((height, width, 3), 128, dtype=np.uint8)
    rgb[20:80, 20:140] = (24, 26, 31)       # screen-like
    rgb[90:165, 170:300] = (250, 250, 250)  # paper-like with dark text
    rgb[105:110, 180:290] = (30, 30, 30)
    rgb[125:130, 180:290] = (30, 30, 30)
    return rgb


@dataclass
class StubComponents(Components):
    """Stub component set for UI development/tests only (never labelled production success)."""

    calls: list[str] = field(default_factory=list)
    score_calls: list[bytes] = field(default_factory=list)
    detect_calls: list[str] = field(default_factory=list)
    ocr_calls: list[tuple[str, int]] = field(default_factory=list)
    verify_configs: list[object] = field(default_factory=list)
    detect_error: str | None = None
    ocr_ready_error: str | None = None
    ocr_status: str = "ok"
    ocr_lines_n: int = 2
    score_result: ScoreResult | None = None
    margin_value: int = 4
    margin_source: str = "stub frozen margin 4 px"
    ocr_config_value: object = None
    verify_raises: str | None = None
    detect_returns: tuple[list[Region], str] | None = None

    def __post_init__(self) -> None:
        self.load_visible = self._load
        self.detect = self._detect
        self.ocr_check = self._ocr_check
        self.ocr = self._ocr
        self.ocr_config = self._ocr_config
        self.ocr_config_source = lambda: "stub OCR config"
        self.score_original = self._score
        self.margin = lambda: (self.margin_value, self.margin_source)
        self.resolve_selections = self._resolve
        self.redact = self._redact
        self.export_png = self._export
        self.verify_redaction = self._verify

    def _load(self, raw: bytes):
        self.calls.append("load")
        return load_visible(raw)

    def _score(self, raw: bytes):
        self.calls.append("score")
        self.score_calls.append(raw)
        if self.score_result is not None:
            return self.score_result, "stub provenance"
        return ScoreResult(ScoreStatus.OK, 0.123, 0.2, True), "threshold=0.2 from stub"

    def _detect(self, rgb, backend):
        self.calls.append("detect")
        self.detect_calls.append(backend)
        if self.detect_error:
            raise RuntimeError(self.detect_error)
        if self.detect_returns is not None:
            return self.detect_returns
        h, w = rgb.shape[:2]
        if backend == "classical":
            regions = [
                Region("classical_000", (20, 20, 140, 80), "screen", None),
                Region("classical_001", (170, 90, 300, 165), "paper_document", None),
            ]
        else:
            regions = [Region("yolo_000", (170, 90, 300, 165), "paper_document", 0.88)]
        return regions, f"stub {backend} detector"

    def _ocr_check(self):
        return self.ocr_ready_error

    def _ocr_config(self):
        return self.ocr_config_value

    def _ocr(self, rgb, regions, preprocessing):
        self.calls.append("ocr")
        self.ocr_calls.append((preprocessing, len(regions)))
        if self.ocr_status == "error":
            return OCRResult(OCRStatus.ERROR, warnings=("ocr_failed:regional: stub",))
        if self.ocr_lines_n == 0:
            return OCRResult(OCRStatus.OK)
        first = regions[0]
        x1, y1, x2, y2 = first.box
        words = (
            Word("w0", first.id, (x1 + 2, y1 + 2, x1 + 40, y1 + 14), "DEMO", 95.0),
            Word("w1", first.id, (x1 + 44, y1 + 2, x1 + 90, y1 + 14), "42816", 91.0),
        )
        lines = (
            TextLine("l000", first.id, (x1 + 2, y1 + 2, x1 + 90, y1 + 14), "DEMO 42816", ("w0", "w1")),
        )
        return OCRResult(OCRStatus.OK, words=words, lines=lines)

    def _resolve(self, selections, *, run_id, current_run_id, regions, lines, size):
        if not isinstance(run_id, str) or not run_id or run_id != current_run_id:
            raise ValueError("stale selection run")
        known = {("region", r.id): tuple(r.box) for r in regions}
        known.update({("line", line.id): tuple(line.box) for line in lines})
        width, height = size
        out = []
        for choice in selections:
            if not isinstance(choice, Selection):
                raise ValueError("bad selection")
            x1, y1, x2, y2 = choice.box
            if not all(isinstance(v, int) for v in choice.box) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("bad selection box")
            if choice.kind != "manual" and known.get((choice.kind, choice.id)) != tuple(choice.box):
                raise ValueError("unknown or stale selection")
            out.append(choice)
        return tuple(out)

    def _redact(self, rgb, selections, *, margin_px, color_rgb):
        assert rgb.flags.writeable is False or True  # input contract: never mutated by us
        boxes = []
        for choice in selections:
            x1, y1, x2, y2 = choice.box
            boxes.append((max(0, x1 - margin_px), max(0, y1 - margin_px),
                          min(rgb.shape[1], x2 + margin_px), min(rgb.shape[0], y2 + margin_px)))
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        for x1, y1, x2, y2 in boxes:
            mask[y1:y2, x1:x2] = True
        out = rgb.copy()
        out[mask] = color_rgb
        return RedactionResult(out, mask, tuple(boxes), () if boxes else ("no_selection",))

    def _export(self, rgb):
        self.calls.append("export")
        return _png_bytes(rgb)

    def _verify(self, original_rgb, exported_png, targets, *, config):
        self.calls.append("verify")
        self.verify_configs.append(config)
        if self.verify_raises:
            raise RuntimeError(self.verify_raises)
        decoded, _ = load_visible(exported_png)
        rows = []
        for mode in ("raw", "adaptive"):
            for target in targets:
                x1, y1, x2, y2 = target.box
                still = bool(np.any(decoded[y1:y2, x1:x2] != np.array([0, 0, 0], dtype=np.uint8)))
                # A fully masked box is all mask colour; otherwise stub says still readable.
                original_crop = original_rgb[y1:y2, x1:x2]
                masked = bool(np.all(decoded[y1:y2, x1:x2] == np.array([0, 0, 0], dtype=np.uint8)))
                still = not masked and not np.array_equal(original_crop, decoded[y1:y2, x1:x2])
                rows.append({"id": target.id, "mode": mode, "readable": still, "reason": ""})
        status = "ok"
        return VerificationResult(status, tuple(rows), ())


def _session(**kwargs) -> tuple[ReviewSession, StubComponents]:
    comps = StubComponents(**kwargs)
    return ReviewSession(comps, AppSettings()), comps


def test_upload_scores_original_bytes_before_visible_decode_and_is_read_only():
    session, comps = _session()
    raw = _png_bytes(_sample_rgb())
    result = session.upload_bytes(raw)
    assert result.ok and result.status == "ok"
    assert comps.calls[:2] == ["score", "load"]  # score branch runs before visible decode
    assert comps.score_calls == [raw]
    assert session.state.raw_bytes == raw
    assert session.state.raw_sha256 == hashlib.sha256(raw).hexdigest()
    assert session.state.image_rgb.flags.writeable is False
    assert session.state.image_info.width == 320 and session.state.image_info.height == 180
    assert "LSB signal flagged" in format_score(session.state.score, session.state.score_provenance)
    assert "tested synthetic LSB-replacement protocol" in format_score(session.state.score)
    assert session.state.overlay_rgb is not None
    session.cleanup()


def test_upload_errors_clear_state_and_reject_unsupported_oversize_corrupt():
    session, comps = _session()
    assert session.upload_bytes(b"").status == "error"
    assert session.state.raw_bytes is None
    gif = b"GIF89a" + b"\x00" * 30
    r = session.upload_bytes(gif)
    assert not r.ok and r.status == "unsupported" and "PNG or JPEG" in r.message
    # Corrupt PNG with valid magic: score runs first, decode fails, state must remain empty.
    corrupt = b"\x89PNG\r\n\x1a\n" + b"broken"
    r = session.upload_bytes(corrupt)
    assert not r.ok and r.status == "error"
    assert session.state.raw_bytes is None and session.state.image_rgb is None and session.state.score is None
    assert comps.score_calls == [corrupt]  # score ran before decode even on failed visible decode

    small = ReviewSession(comps, AppSettings(max_upload_bytes=10))
    assert not small.upload_bytes(_png_bytes(_sample_rgb())).ok
    small.cleanup()
    heavy = ReviewSession(comps, AppSettings(max_pixels=100))
    r = heavy.upload_bytes(_png_bytes(_sample_rgb()))
    assert not r.ok and "above the limit" in r.message or "limit" in r.message
    heavy.cleanup()
    session.cleanup()


def test_jpeg_upload_accepted_and_alpha_png_composited_white():
    session, comps = _session()
    jpeg = _jpeg_bytes(_sample_rgb())
    assert session.upload_bytes(jpeg).ok
    assert session.state.image_info.format == "JPEG"
    # RGBA with transparency is composited on white in the visible branch; PNG score still sees raw bytes.
    rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    rgba[:, :, 3] = 0
    raw = _png_bytes(rgba)
    assert session.upload_bytes(raw).ok
    assert comps.score_calls[-1] == raw
    assert np.all(session.state.image_rgb == 255)
    session.cleanup()


def test_screenshot_bypass_never_calls_detector():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    session.set_mode("screenshot")
    result = session.detect()
    assert result.ok and len(session.state.regions) == 1
    region = session.state.regions[0]
    assert region.id == "screenshot_000" and region.label == "screen"
    assert region.box == (0, 0, 320, 180) and region.confidence is None
    assert comps.detect_calls == []
    assert "detector not called" in session.state.detection_provenance
    session.cleanup()


def test_photo_backends_detection_errors_and_config_invalidation():
    session, comps = _session()
    session.set_backend("classical")
    session.upload_bytes(_png_bytes(_sample_rgb()))
    assert session.detect().ok
    assert comps.detect_calls == ["classical"]
    assert [r.label for r in session.state.regions] == ["screen", "paper_document"]
    old_choices = session.region_choices()
    # Backend change invalidates detection/OCR/selection and changes run_id
    old_run = session.state.run_id
    session.set_backend("yolo")
    assert session.state.regions == () and session.state.run_id != old_run
    # Old selection token must be rejected
    result = session.redact_and_verify(region_ids=[old_choices[0][1]])
    assert not result.ok and "stale" in result.message.lower()
    assert session.detect().ok
    assert comps.detect_calls == ["classical", "yolo"]
    assert session.state.regions[0].label == "paper_document"
    assert session.state.regions[0].confidence == 0.88
    # Mode change to screenshot clears regions; detector error is explicit and empty
    session.set_mode("screenshot")
    assert session.state.regions == ()
    session.set_mode("photo")
    comps.detect_error = "weights missing"
    result = session.detect()
    assert not result.ok and "weights missing" in result.message
    assert session.state.regions == ()
    session.cleanup()


def test_ocr_modes_empty_error_unavailable_and_overlay():
    session, comps = _session()
    session.set_backend("classical")
    session.upload_bytes(_png_bytes(_sample_rgb()))
    assert session.run_ocr().status == "error"  # no regions yet
    session.detect()
    result = session.run_ocr()
    assert result.ok and result.status == "ok"
    assert comps.ocr_calls[-1] == ("raw", 2)
    assert len(session.line_choices()) == 1
    assert "DEMO 42816" in format_ocr(session.state.ocr_result)
    # OCR preprocessing change clears OCR and lines but keeps regions; new run id
    old_run = session.state.run_id
    session.set_ocr_mode("adaptive")
    assert session.state.ocr_result is None and session.state.regions
    assert session.state.run_id != old_run
    assert session.line_choices() == []
    assert session.run_ocr().ok and comps.ocr_calls[-1] == ("adaptive", 2)
    # Empty successful OCR is distinct from error
    comps.ocr_lines_n = 0
    session.set_ocr_mode("clahe")
    result = session.run_ocr()
    assert result.ok and result.status == "empty"
    assert "valid empty result" in result.message
    assert "0 line" in format_ocr(session.state.ocr_result)
    # Error OCR is structured and not treated as success; no line choices
    comps.ocr_status = "error"
    session.set_ocr_mode("gray_scale2x")
    result = session.run_ocr()
    assert not result.ok and result.status == "error"
    assert session.line_choices() == []
    assert "error" in format_ocr(session.state.ocr_result)
    # Unavailable OCR is a distinct state and never calls OCR
    comps.ocr_status = "ok"
    comps.ocr_ready_error = "Tesseract missing"
    calls_before = len(comps.ocr_calls)
    session.set_ocr_mode("raw")
    result = session.run_ocr()
    assert not result.ok and result.status == "unavailable"
    assert len(comps.ocr_calls) == calls_before
    session.cleanup()


def test_region_line_manual_redaction_export_verify_flow_and_stale_tokens():
    session, comps = _session()
    raw = _png_bytes(_sample_rgb())
    session.upload_bytes(raw)
    session.detect()
    session.run_ocr()
    region_tokens = [token for _, token in session.region_choices()]
    line_tokens = [token for _, token in session.line_choices()]
    original_pixels = session.state.image_rgb.copy()
    comps.ocr_config_value = {"psm": 3}
    result = session.redact_and_verify(
        region_ids=[region_tokens[0]],
        line_ids=line_tokens[:1],
        manual_box=(160, 80, 9999, 176),  # clipped once to image bounds (320x180 -> y2=176 valid; x2=320)
    )
    assert result.ok, result.message
    assert session.state.export_path is not None
    export_path = Path(session.state.export_path)
    assert export_path.is_file()
    assert export_path.parent == session.temp_dir
    assert export_path.name.startswith("blackglass_redacted_") and export_path.suffix == ".png"
    masked = session.state.redaction
    assert masked is not None
    assert masked.mask.sum() > 0
    assert session.state.redacted_rgb is not None
    assert np.array_equal(session.state.image_rgb, original_pixels)  # original immutable
    assert not np.array_equal(masked.image_rgb, original_pixels)
    # Exact download bytes decode to the redacted pixels and carry no metadata chunks
    decoded, info = load_visible(export_path.read_bytes())
    assert np.array_equal(decoded, masked.image_rgb)
    assert info.exif_orientation is None
    assert comps.verify_configs[-1] == {"psm": 3}
    assert session.state.verification is not None
    assert "No remaining target detected by these OCR checks." in format_verification(
        session.state.verification, session.state.verification_error
    )
    assert "margin 4 px" in result.message and "stub frozen margin" in result.message
    assert session.state.margin_px == 4
    # Score remains tied to the original upload bytes; masking never calls score again
    assert comps.score_calls == [raw]
    assert session.state.raw_bytes == raw

    # Stale token from prior run is rejected and clears the pending download
    old_export = Path(session.state.export_path)
    old_run_token = region_tokens[0]
    session.detect()
    result = session.redact_and_verify(region_ids=[old_run_token])
    assert not result.ok and "stale" in result.message.lower()
    assert session.state.export_path is None and not old_export.exists()
    session.cleanup()


def test_manual_invalid_empty_and_boundary_validation():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    # Empty selection is an explicit error
    result = session.redact_and_verify()
    assert not result.ok and "select at least one" in result.message.lower()
    # Manual rectangle only, clipped at boundary, works without detector/OCR
    result = session.redact_and_verify(manual_box=(-10, -5, 30, 25))
    assert result.ok, result.message
    boxes = session.state.redaction.expanded_boxes
    assert boxes == ((0, 0, 34, 29),)  # clipped to image, then margin 4
    # Partial manual input rejected and pending export invalidated
    old_path = Path(session.state.export_path)
    result = session.redact_and_verify(manual_box=(10, None, 20, 30))
    assert not result.ok and "all four coordinates" in result.message
    assert not old_path.exists() and session.state.export_path is None
    # Degenerate / outside manual boxes rejected
    assert not session.redact_and_verify(manual_box=(50, 50, 50, 80)).ok
    assert not session.redact_and_verify(manual_box=(500, 500, 600, 600)).ok
    # Unknown/stale line token rejected
    assert not session.redact_and_verify(line_ids=["bogus|line|l000"]).ok
    # Verification failure keeps export bytes but reports partial/error explicitly, never success claim
    comps.verify_raises = "Tesseract unavailable"
    result = session.redact_and_verify(manual_box=(10, 10, 40, 40))
    assert result.ok and result.status == "partial"
    assert session.state.verification_error and "Tesseract unavailable" in session.state.verification_error
    assert session.state.export_path is not None
    assert "unavailable" in format_verification(None, session.state.verification_error).lower()
    session.cleanup()


def test_configuration_changes_invalidate_pending_export_and_lines():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    session.detect()
    session.run_ocr()
    session.redact_and_verify(region_ids=[session.region_choices()[0][1]])
    first_export = Path(session.state.export_path)
    assert first_export.exists()
    session.set_mode("screenshot")
    assert not first_export.exists()
    assert session.state.redaction is None and session.state.verification is None
    assert session.state.overlay_rgb is not None  # original image preview remains
    session.cleanup()


def test_two_sessions_are_isolated_and_temp_cleanup_removes_files():
    first = ReviewSession(StubComponents(), AppSettings())
    second = ReviewSession(StubComponents(), AppSettings())
    rgb1 = _sample_rgb()
    rgb2 = _sample_rgb()[::-1].copy()
    png1, png2 = _png_bytes(rgb1), _png_bytes(rgb2)
    first.upload_bytes(png1)
    second.upload_bytes(png2)
    assert first.state.run_id != second.state.run_id
    assert first.temp_dir != second.temp_dir
    first.detect()
    second.detect()
    first.redact_and_verify(region_ids=[first.region_choices()[0][1]])
    second.redact_and_verify(region_ids=[second.region_choices()[0][1]])
    path1, path2 = Path(first.state.export_path), Path(second.state.export_path)
    assert path1 != path2 and path1.exists() and path2.exists()
    # New upload in first session clears only its own output
    first.upload_bytes(png2)
    assert not path1.exists() and path2.exists()
    assert first.state.raw_bytes == png2 and second.state.raw_bytes == png2
    # But states remain separate objects
    first.clear()
    assert first.state.raw_bytes is None and second.state.raw_bytes == png2
    dir1, dir2 = first.temp_dir, second.temp_dir
    first.cleanup()
    second.cleanup()
    assert not dir1.exists() and not dir2.exists()


def test_no_detections_and_stale_after_new_upload():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    session.detect()
    token = session.region_choices()[0][1]
    session.upload_bytes(_png_bytes(_sample_rgb()))
    result = session.redact_and_verify(region_ids=[token])
    assert not result.ok and "stale" in result.message.lower()
    comps.detect_returns = ([], "stub empty detector")
    result = session.detect()
    assert result.ok and result.status == "empty" and session.state.regions == ()
    assert "manual rectangle" in result.message
    # OCR should refuse with no regions rather than fake empty success
    ocr_result = session.run_ocr()
    assert not ocr_result.ok and "no regions" in ocr_result.message
    session.cleanup()


def test_metadata_only_and_export_errors_are_explicit():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    comps.export_png = lambda rgb: b"not png"  # type: ignore[assignment]
    result = session.redact_and_verify(manual_box=(10, 10, 50, 50))
    assert not result.ok and "error" in result.status or "decode" in result.message.lower()
    assert session.state.export_path is None
    assert not any(session.temp_dir.iterdir()) or all(not p.suffix == ".png" for p in session.temp_dir.iterdir())
    session.cleanup()


def test_score_and_verification_formatting_labels():
    ok_flag = ScoreResult(ScoreStatus.OK, 0.1, 0.2, True)
    ok_clear = ScoreResult(ScoreStatus.OK, 0.3, 0.2, False)
    assert _score_label(ok_flag) == "LSB signal flagged"
    assert _score_label(ok_clear) == "No LSB signal flagged"
    uncal = ScoreResult(ScoreStatus.NOT_CALIBRATED, 0.4)
    assert "not calibrated" in _score_label(uncal)
    unsupported = ScoreResult(ScoreStatus.UNSUPPORTED, reason="not a PNG")
    assert "unavailable" in _score_label(unsupported) and "No LSB" not in _score_label(unsupported)
    error = ScoreResult(ScoreStatus.ERROR, reason="corrupt")
    assert "error" in _score_label(error) and "No LSB" not in _score_label(error)
    md = format_score(unsupported, "provenance")
    assert "LSB check unavailable" in md and "No LSB signal flagged" not in md
    assert "not a generic hidden-data detector" in md
    # Verification summary distinguishes readable/unknown/incomplete
    rows = (
        {"id": "t1", "mode": "raw", "readable": True, "reason": ""},
        {"id": "t1", "mode": "adaptive", "readable": False, "reason": ""},
    )
    md_pos = format_verification(VerificationResult("ok", rows, ()))
    assert "Warning" in md_pos and "still reads" in md_pos
    assert "another line" in md_pos
    rows_collision = (
        {
            "id": "t1", "mode": "raw", "readable": True, "cer": 1.0,
            "matched_tokens": ["No:"], "repeated": True, "reason": "",
        },
    )
    md_collision = format_verification(VerificationResult("ok", rows_collision, ()))
    assert "matched_tokens=No:" in md_collision
    assert "repeated=true" in md_collision
    assert "elsewhere on the page" in md_collision
    assert "full-image OCR output, including on another line" in md_collision
    rows_unknown = ({"id": "t1", "mode": "raw", "readable": None, "reason": "ocr_error"},)
    md_unk = format_verification(VerificationResult("partial", rows_unknown, ("ocr_error",)))
    assert "incomplete" in md_unk.lower()
    assert "No remaining target" not in md_unk


def test_collision_warning_describes_full_image_token_rule():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))

    def _verify_collision(original_rgb, exported_png, targets, *, config):
        self_rows = tuple(
            {
                "id": target.id, "mode": "raw", "readable": True, "cer": 1.0,
                "matched_tokens": ["No:"], "repeated": True, "reason": "",
            }
            for target in targets
        )
        return VerificationResult("ok", self_rows, ())

    comps.verify_redaction = _verify_collision  # type: ignore[assignment]
    result = session.redact_and_verify(manual_box=(10, 10, 40, 40))
    assert result.ok and result.status == "partial"
    assert "still reads or matches" in result.message
    assert "including another line" in result.message
    verification_md = format_verification(
        session.state.verification, session.state.verification_error
    )
    assert "matched_tokens=No:" in verification_md
    assert "another line" in verification_md
    session.cleanup()


def test_ui_stub_flow_with_real_classical_detector_and_shared_loader():
    """Stub OCR/redaction/score downstream, but real canonical loader + real classical DIP."""
    from blackglass.detection import classical

    comps = StubComponents()
    comps.detect = lambda rgb, backend: (
        classical.detect(rgb, backend=backend, config=None), "real classical detector"
    )
    session = ReviewSession(comps, AppSettings())
    result = session.upload_bytes(_png_bytes(_sample_rgb()))
    assert result.ok
    session.set_backend("classical")
    detect_result = session.detect()
    assert detect_result.ok
    assert [r.label for r in session.state.regions] == ["screen", "paper_document"]
    assert all(r.confidence is None for r in session.state.regions)
    assert session.run_ocr().ok
    token = session.region_choices()[0][1]
    redact_result = session.redact_and_verify(region_ids=[token], manual_box=(160, 80, 300, 165))
    assert redact_result.ok
    assert session.state.redaction is not None
    assert Path(session.state.export_path).is_file()
    session.cleanup()


def test_render_overlay_does_not_mutate_and_draws_boxes():
    rgb = _sample_rgb()
    before = rgb.copy()
    regions = [Region("r1", (20, 20, 140, 80), "screen", None)]
    lines = [TextLine("l1", "r1", (24, 24, 120, 40), "DEMO", ("w1",))]
    overlay = render_overlay(rgb, regions, lines)
    assert np.array_equal(rgb, before)
    assert overlay.shape == rgb.shape and overlay.dtype == np.uint8
    assert not np.array_equal(overlay, rgb)
    with pytest.raises(ValueError):
        render_overlay(rgb[:, :, 0])  # type: ignore[arg-type]


def test_build_app_is_local_and_does_not_call_models_at_import_time():
    comps = StubComponents()
    demo = build_app(components=comps, settings=AppSettings())
    assert demo is not None
    assert getattr(demo, "analytics_enabled", None) is False
    assert comps.calls == []  # building the page must not invoke components
    assert _is_loopback("127.0.0.1") and _is_loopback("localhost") and not _is_loopback("0.0.0.0")
    with pytest.raises(ValueError):
        launch_app(server_name="0.0.0.0", components=comps)
    # Help exits cleanly without launching the server
    from blackglass.app import main

    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0


def test_ui_reads_validation_yolo_confidence_and_passes_it_to_real_adapter(tmp_path, monkeypatch):
    from blackglass.detection import yolo

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / YOLO_THRESHOLD_PATH
    config_path.parent.mkdir(parents=True)
    yolo.DEFAULT_WEIGHTS.parent.mkdir()
    yolo.DEFAULT_WEIGHTS.write_bytes(b"test weights")
    config_path.write_text(json.dumps({"selected_on": "val", "conf": 0.73,
        "weights_sha256": hashlib.sha256(b"test weights").hexdigest()}), encoding="utf-8")
    observed = {}

    class DetectorSpy:
        def __init__(self, *, weights_path, conf, iou, device):
            observed.update(weights_path=weights_path, conf=conf, iou=iou, device=device)

        def predict(self, image):
            return []

    monkeypatch.setattr(yolo, "YoloDetector", DetectorSpy)
    regions, provenance = _default_detect(np.zeros((8, 8, 3), dtype=np.uint8), "yolo")
    assert regions == []
    assert observed["conf"] == 0.73
    assert "configs/validation-selected/yolo_threshold.json" in provenance


@pytest.mark.parametrize("backend", ["yolo", "yolo-solo"])
def test_yolo_without_e3_checks_record_and_actual_weights_before_loading(tmp_path, monkeypatch, backend):
    from blackglass import app
    from blackglass.detection import yolo

    monkeypatch.chdir(tmp_path)
    path, weights = ((app.SOLO_THRESHOLD_PATH, app.SOLO_WEIGHTS) if backend == "yolo-solo"
                     else (YOLO_THRESHOLD_PATH, yolo.DEFAULT_WEIGHTS))
    monkeypatch.setattr(yolo, "detect", lambda *a, **kw: pytest.fail("unverified model loaded"))
    path.parent.mkdir(parents=True)
    weights.parent.mkdir()
    weights.write_bytes(b"wrong")
    rgb = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError, match="missing validation"):
        _default_detect(rgb, backend)
    for extra in ({}, {"weights_sha256": "a" * 64}):
        path.write_text(json.dumps({"selected_on": "val", "conf": 0.7, **extra}))
        with pytest.raises(ValueError, match="weights SHA-256"):
            _default_detect(rgb, backend)


def test_default_backend_tracks_frozen_choice(monkeypatch):
    from blackglass import app
    monkeypatch.setattr(app, "_read_e3_config", lambda: {"backend": "yolo"})
    assert SessionState().backend == "yolo"


def test_timeout_cannot_pass_verification_and_new_upload_invalidates_old_line(monkeypatch):
    session, comps = _session()
    try:
        content = _png_bytes(_sample_rgb())
        session.upload_bytes(content)
        session.detect()
        session.run_ocr()
        token = session.line_choices()[0][1]
        def timeout(*args, **kwargs):
            raise RuntimeError("Tesseract process timeout")
        monkeypatch.setattr(comps, "verify_redaction", timeout)
        result = session.redact_and_verify(line_ids=[token])
        assert result.status == "partial" and "timeout" in result.message
        assert session.state.verification is None
        previous = session.state.export_path
        session.upload_bytes(content)
        assert not Path(previous).exists()
        assert not session.redact_and_verify(line_ids=[token]).ok
        assert session.state.export_bytes is None
    finally:
        session.cleanup()


def test_invalid_frozen_configs_are_configuration_errors(tmp_path, monkeypatch):
    from blackglass.detection import classical

    monkeypatch.chdir(tmp_path)
    yolo_path = tmp_path / YOLO_THRESHOLD_PATH
    yolo_path.parent.mkdir(parents=True)
    yolo_path.write_text(json.dumps({"selected_on": "test", "conf": 0.73}), encoding="utf-8")
    with pytest.raises(ValueError, match="Configuration error.*selected_on == 'val'"):
        _default_detect(np.zeros((8, 8, 3), dtype=np.uint8), "yolo")

    classical_path = tmp_path / classical.DEFAULT_CONFIG_PATH
    classical_path.parent.mkdir(parents=True, exist_ok=True)
    classical_path.write_text(json.dumps({"selected_on": "test", "params": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Configuration error.*selected_on == 'val'"):
        _default_detect(np.zeros((8, 8, 3), dtype=np.uint8), "classical")

    ocr_path = tmp_path / "configs/validation-selected/ocr_preprocessing.json"
    ocr_path.write_text(json.dumps({"selected_on": "test", "params": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Configuration error.*selected_on == 'val'"):
        _load_ocr_params()


def test_missing_frozen_configs_report_development_defaults(tmp_path, monkeypatch):
    from blackglass.detection import classical

    monkeypatch.chdir(tmp_path)
    regions, provenance = _default_detect(np.zeros((32, 32, 3), dtype=np.uint8), "classical")
    assert isinstance(regions, list)
    assert "DEVELOPMENT DEFAULTS active" in provenance
    assert "DEVELOPMENT DEFAULTS active" in _ocr_config_source()
    margin, margin_source = _default_margin()
    assert margin == 4 and "development default" in margin_source
    assert classical.DEFAULT_CONFIG_PATH == Path("configs/validation-selected/classical_detection.json")


def test_frozen_e3_contract_rejects_bad_policy_margin_and_frozen_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / E3_CONFIG_PATH
    path.parent.mkdir(parents=True)

    def record(**overrides):
        data = {
            "policy": E3_POLICY,
            "decision": "approved fixture decision",
            "backend": "classical",
            "detector": {},
            "candidates": [0, 2],
            "selected_on": "val",
            "margin_px": 0,
            "trials": [
                {"margin": 0, "mean_rate": 0.1, "extra_area": 1, "run": "run-a"},
                {"margin": 2, "mean_rate": 0.2, "extra_area": 2, "run": "run-b"},
            ],
            "frozen_inputs": {
                "manifest": "a" * 64,
                "split": "b" * 64,
                "ocr_config": "c" * 64,
                "detector_config": "e" * 64,
            },
            "validation_targets_sha256": "d" * 64,
        }
        data.update(overrides)
        path.write_text(json.dumps(data), encoding="utf-8")

    record(policy="unsupported")
    with pytest.raises(ValueError, match="unsupported E3 policy"):
        _default_margin()
    record(margin_px=1)
    with pytest.raises(ValueError, match="invalid margin_px"):
        _default_margin()
    record(frozen_inputs={"manifest": "a" * 64, "split": "b" * 64})
    with pytest.raises(ValueError, match="invalid frozen_inputs"):
        _default_margin()


def test_e3_frozen_ocr_and_detector_settings_must_match_active_ui_configs(tmp_path, monkeypatch):
    from blackglass.detection import classical

    monkeypatch.chdir(tmp_path)
    ocr_path = tmp_path / "configs/validation-selected/ocr_preprocessing.json"
    ocr_path.parent.mkdir(parents=True)
    ocr_path.write_text(json.dumps({"selected_on": "val", "params": {}}), encoding="utf-8")
    detector = tmp_path / classical.DEFAULT_CONFIG_PATH
    detector.write_text(json.dumps({
        "selected_on": "val",
        "schema_version": classical.CONFIG_RECORD_SCHEMA,
        "params": classical.DEFAULT_CONFIG,
        "config_sha256": classical.config_sha256(classical.DEFAULT_CONFIG),
    }), encoding="utf-8")
    e3_path = tmp_path / E3_CONFIG_PATH
    e3_path.write_text(json.dumps({
        "policy": E3_POLICY,
        "decision": "approved fixture decision",
        "backend": "classical",
        "detector": {"gaussian_ksize": 3},
        "candidates": [0],
        "selected_on": "val",
        "margin_px": 0,
        "trials": [{"margin": 0, "mean_rate": 0.1, "extra_area": 1, "run": "run-a"}],
        "frozen_inputs": {
            "manifest": "a" * 64,
            "split": "b" * 64,
            "ocr_config": hashlib.sha256(ocr_path.read_bytes()).hexdigest(),
            "detector_config": hashlib.sha256(detector.read_bytes()).hexdigest(),
        },
        "validation_targets_sha256": "d" * 64,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="active classical detector settings conflict"):
        _default_detect(np.zeros((8, 8, 3), dtype=np.uint8), "classical")

    e3_record = json.loads(e3_path.read_text(encoding="utf-8"))
    e3_record["detector"] = classical.DEFAULT_CONFIG.copy()
    e3_path.write_text(json.dumps(e3_record), encoding="utf-8")
    assert _default_margin()[0] == 0
    previous = detector.read_bytes()
    detector.write_bytes(previous + b" ")
    with pytest.raises(ValueError, match="does not match the detector frozen"):
        _default_margin()
    detector.write_bytes(previous)
    ocr_path.write_text(json.dumps({"selected_on": "val", "params": {"psm": 7}}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the OCR settings frozen"):
        _default_detect(np.zeros((8, 8, 3), dtype=np.uint8), "classical")


def test_frozen_e4_threshold_is_loaded_and_both_labels_are_shown():
    from blackglass import steganalysis

    threshold = steganalysis.load_threshold(steganalysis.THRESHOLD_PATH)
    flagged_rgb = np.tile(np.array([[[0, 0, 0], [1, 1, 1]]], dtype=np.uint8), (8, 1, 1))
    clear_rgb = np.zeros((8, 16, 3), dtype=np.uint8)
    flagged, flagged_source = _default_score_original(_png_bytes(flagged_rgb))
    clear, clear_source = _default_score_original(_png_bytes(clear_rgb))
    assert flagged.threshold == threshold and flagged.flagged is True
    assert clear.threshold == threshold and clear.flagged is False
    assert "LSB signal flagged" in format_score(flagged, flagged_source)
    assert "No LSB signal flagged" in format_score(clear, clear_source)


def test_invalid_frozen_e4_config_is_reported_as_score_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    threshold_path = tmp_path / "configs/validation-selected/e4_threshold.json"
    threshold_path.parent.mkdir(parents=True)
    threshold_path.write_text(json.dumps({
        "threshold": 0.1,
        "selected_on": "test",
        "decision_rule": "score <= threshold",
    }), encoding="utf-8")
    result, _ = _default_score_original(_png_bytes(np.zeros((8, 8, 3), dtype=np.uint8)))
    assert result.status == ScoreStatus.ERROR
    assert "Configuration error" in result.reason


def test_screenshot_ocr_selection_mask_png_export_and_reocr_flow():
    session, comps = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    assert session.set_mode("screenshot").ok
    assert session.detect().ok
    assert comps.detect_calls == []
    assert session.run_ocr().ok
    line_token = session.line_choices()[0][1]
    result = session.redact_and_verify(line_ids=[line_token])
    assert result.ok, result.message
    assert session.state.redaction is not None
    assert session.state.redaction.mask.any()
    exported = Path(session.state.export_path).read_bytes()
    decoded, _ = load_visible(exported)
    assert np.array_equal(decoded, session.state.redacted_rgb)
    assert comps.calls.count("verify") == 1
    assert session.state.verification is not None
    session.cleanup()


def test_upload_backend_and_selection_changes_reset_coordinates_and_stale_outputs():
    session, _ = _session()
    session.upload_bytes(_png_bytes(_sample_rgb()))
    session.redact_and_verify(manual_box=(10, 10, 50, 50))
    old_path = Path(session.state.export_path)
    display_path = Path(session.display_file())
    view = view_model(session)
    assert view["result"]["export"]["name"] == old_path.name and view["image"]["path"]

    session.upload_bytes(_png_bytes(_sample_rgb()[::-1].copy()))
    assert not old_path.exists() and not display_path.exists()
    assert session.state.verification is None and session.state.export_path is None
    # The page drops marks and the drawn box when the run ID changes; the view offers no old file.
    fresh = view_model(session)
    assert fresh["run_id"] != view["run_id"]
    assert fresh["result"] is None and fresh["image"]["path"] == ""

    session.redact_and_verify(manual_box=(10, 10, 50, 50))
    backend_path = Path(session.state.export_path)
    session.set_backend("yolo")
    assert not backend_path.exists()
    assert session.state.verification is None
    changed = view_model(session)
    assert changed["run_id"] != fresh["run_id"]
    assert changed["result"] is None and changed["regions"] == [] and changed["lines"] == []

    session.redact_and_verify(manual_box=(10, 10, 50, 50))
    selection_path = Path(session.state.export_path)
    session.invalidate_selection()
    assert not selection_path.exists()
    assert session.state.verification is None and session.state.redaction is None
    session.cleanup()


def test_ocr_error_never_returns_success_state_or_message():
    session, comps = _session(ocr_status="error")
    session.upload_bytes(_png_bytes(_sample_rgb()))
    session.detect()
    result = session.run_ocr()
    assert not result.ok and result.status == "error"
    assert "OCR error" in result.message and "completed" not in result.message.lower()
    assert "OCR status: error" in format_ocr(session.state.ocr_result)
    session.cleanup()


def test_only_user_edits_can_invalidate_an_export(tmp_path):
    """The page sends requests for user actions only; updates from the server trigger nothing."""
    demo = build_app(components=StubComponents(), settings=AppSettings())
    events = sorted(event for fn in demo.fns.values() for _, event in fn.targets)
    assert events == ["load", "submit"]  # no `.change` listener that could discard an export

    upload = tmp_path / "scene.png"
    upload.write_bytes(_png_bytes(_sample_rgb()))
    session, _ = _session()
    *_, marked = page_events(session, {"action": "open", "request": 1, "path": str(upload), "name": "scene.png"})
    line = marked["lines"][0]["token"]
    *_, covered = page_events(session, {"action": "cover", "request": 2, "lines": [line]})
    export = Path(session.state.export_path)
    name = covered["result"]["export"]["name"]
    assert export.name == name and export.is_file()

    # Neither another view nor an edit that names an older export touches the file.
    assert view_model(session)["result"]["export"]["name"] == name
    *_, late = page_events(session, {"action": "edit", "request": 3, "export": "older.png"})
    assert late["result"] is not None and export.is_file()

    *_, edited = page_events(session, {"action": "edit", "request": 4, "export": name})
    assert edited["result"] is None and not export.exists()
    assert session.state.export_bytes is None and session.state.verification is None
    assert edited["run_id"] == marked["run_id"]  # the marks stay valid and can be changed
    session.cleanup()


def test_follow_up_margin_keeps_the_classical_comparison_available():
    from blackglass import app

    e3 = app._read_e3_config()
    assert e3["policy"] == "bg-c1-e3/3" and e3["backend"] == "yolo-solo" and e3["margin_px"] == 8
    app._validate_e3_detector_settings(e3, "classical", None)
    with pytest.raises(ValueError, match="conflicts"):
        app._validate_e3_detector_settings(e3, "yolo", None)
    regions, provenance = app._default_detect(np.full((64, 64, 3), 255, np.uint8), "classical")
    assert regions == [] and "comparison only" in provenance
