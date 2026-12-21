"""Berra's BG-C1 CPU acceptance tests. Only the final test invokes the real engine."""

import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from blackglass import ocr, redaction as r
from blackglass.contracts import OCRResult, OCRStatus, Selection, TextLine


def test_union_clip_rgb_and_immutability():
    image = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    original = image.copy()
    choices = [Selection("manual", "a", (-2, 1, 4, 3)), Selection("line", "b", (3, 2, 6, 6))]
    result = r.redact(image, choices, margin_px=1, color_rgb=(255, 8, 0))
    mask = np.zeros((8, 12), dtype=bool)
    mask[:4, :5] = True
    mask[1:7, 2:7] = True
    assert result.expanded_boxes == ((0, 0, 5, 4), (2, 1, 7, 7))
    assert np.array_equal(result.mask, mask)
    assert np.all(result.image_rgb[mask] == (255, 8, 0))
    assert np.array_equal(result.image_rgb[~mask], original[~mask])
    assert np.array_equal(image, original)
    unchanged = r.redact(image, [], margin_px=0)
    assert "no_selection" in unchanged.warnings and not unchanged.mask.any()
    assert np.array_equal(image, unchanged.image_rgb)
    assert not np.shares_memory(image, unchanged.image_rgb)


@pytest.mark.parametrize("box", [(2, 1, 2, 4), (5, 6, 3, 7), (-3, 0, -1, 1),
                                  (2, 4, 5, 6), (False, 0, 1, 1), (0, 0, np.inf, 4),
                                  (0, 2, float("nan"), 3), (2, 3, 4)])
def test_invalid_before_margin(box):
    with pytest.raises(ValueError):
        r.redact(np.ones((4, 8, 3), np.uint8), [Selection("manual", "x", box)], margin_px=9)


@pytest.mark.parametrize("options", [{"margin_px": -1}, {"margin_px": True}, {"margin_px": 1.5},
                                     {"margin_px": 0, "color_rgb": (0, 0, 0, 1)},
                                     {"margin_px": 0, "color_rgb": (0, 0, 256)}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        r.redact(np.zeros((2, 3, 3), np.uint8), [], **options)


def test_current_run_and_geometry():
    assert r.map_box((4, 5, 11, 9), (20, 10), scale=(2, 2), padding=(1, 1),
                     offset=(2, 3)) == (3, 5, 7, 7)
    assert r.map_box((.25, 0, .75, 1), (8, 4), scale=(1/8, 1/4)) == (2, 0, 6, 4)
    line = TextLine("l", "r", (2, 0, 5, 3), "demo", ())
    state = dict(run_id="a", current_run_id="a", lines=[line], regions=[], size=(8, 4))
    selected = Selection("line", "l", line.box)
    assert r.resolve_selections([selected], **state) == (selected,)
    for bad in (Selection("line", "other", line.box), Selection("line", "", line.box),
                Selection("line", "l", (2, 0, 7, 4)), Selection("region", "l", line.box)):
        with pytest.raises(ValueError):
            r.resolve_selections([bad], **state)
    state["current_run_id"] = "b"
    with pytest.raises(ValueError, match="stale"):
        r.resolve_selections([selected], **state)


def test_clean_export_crc_and_trailing_bytes():
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "fictional metadata")
    source = io.BytesIO()
    Image.new("RGB", (23, 15), (238, 3, 12)).save(source, "PNG", pnginfo=meta)
    pixels = np.array(Image.open(source))
    data = r.export_png(pixels)
    assert b"fictional" not in data
    assert np.array_equal(r.decode_export(data), pixels)
    assert Image.open(io.BytesIO(data)).mode == "RGB"
    broken = bytearray(data)
    broken[30] ^= 1
    for bad in (source.getvalue(), data[2:], data[:-5], data + b"source", bytes(broken)):
        with pytest.raises(ValueError):
            r.decode_export(bad)
    with pytest.raises(ValueError):
        r.export_png(np.zeros((10, 10, 4), np.uint8))
    chunk = b"tIME" + bytes(7)
    timestamp = struct.pack(">I", 7) + chunk + struct.pack(">I", zlib.crc32(chunk))
    with pytest.raises(ValueError):
        r.decode_export(data[:33] + timestamp + data[33:])


def test_verify_decodes_export_and_handles_partial(monkeypatch):
    image = np.full((12, 15, 3), 240, np.uint8)
    line = TextLine("l", "r", (1, 1, 8, 7), "DEMO", ())
    calls = []

    def reader(pixels, regions, *, preprocessing, config):
        assert not pixels.any()
        calls.append((preprocessing, pixels.shape))
        return OCRResult(OCRStatus.OK if preprocessing == "raw" else OCRStatus.ERROR, lines=())

    monkeypatch.setattr(ocr, "ocr", reader)
    verified = r.verify_redaction(image, r.export_png(image * 0), [line])
    assert verified.status == "partial"
    assert [row["readable"] for row in verified.per_target] == [False, None]
    assert calls == [(mode, shape) for mode in r.MODES for shape in (image.shape, (6, 7, 3))]
    assert r.verify_redaction(image, b"broken", [line]).status == "error"


def test_runtime_outside_token_is_diagnostic_only(monkeypatch):
    from blackglass.contracts import Word

    image = np.full((16, 32, 3), 240, np.uint8)
    line = TextLine("l", "r", (1, 1, 28, 7), "T.C. No: 12345", ())
    elsewhere = Word("w", "r", (4, 10, 9, 15), "No:", 95)
    page = OCRResult(OCRStatus.OK, (elsewhere,), (TextLine("o", "r", elsewhere.box, "No:", ("w",)),))
    monkeypatch.setattr(ocr, "ocr", lambda pixels, *a, **k:
                        page if pixels.shape == image.shape else OCRResult(OCRStatus.OK))
    masked = r.redact(image, [Selection("line", "l", line.box)], margin_px=0)
    result = r.verify_redaction(image, r.export_png(masked.image_rgb), [line])
    assert result.status == "ok"
    for row in result.per_target:
        assert row["readable"] and row["outside_only"] and not row["regional_readable"]


def test_missing_baseline(monkeypatch):
    image = np.zeros((12, 15, 3), np.uint8)
    monkeypatch.setattr(ocr, "ocr", lambda *a, **k: OCRResult(OCRStatus.OK))
    result = r.verify_redaction(image, r.export_png(image), [Selection("manual", "m", (0, 0, 5, 5))])
    assert result.status == "partial" and "missing_baseline" in result.warnings


def test_real_cpu_tesseract():
    if not ocr.readiness()["ready"]:
        pytest.skip("requires Tesseract 5 tur+eng")
    sample = Image.new("RGB", (720, 130), "white")
    ImageDraw.Draw(sample).text((28, 24), "DEMO 42816", font=ImageFont.load_default(size=58), fill="black")
    pixels = np.array(sample)
    original = r.read_area(pixels, "raw", {}, line=True)
    assert original.status == OCRStatus.OK and original.lines
    target = Selection("line", "test", (8, 6, 700, 116))
    masked = r.redact(pixels, [target], margin_px=2)
    result = r.verify_redaction(pixels, r.export_png(masked.image_rgb), [target])
    assert result.status == "ok" and len(result.per_target) == 2
    assert all(row["readable"] is False for row in result.per_target)
