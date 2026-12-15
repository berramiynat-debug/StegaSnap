"""OCR wrapper and preprocessing - Çağlar. Tesseract itself is mocked except in the smoke test."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pytest

from blackglass import ocr as ocr_mod
from blackglass.contracts import OCR_MODES, OCRStatus


@dataclass(frozen=True)
class R:
    id: str
    box: tuple[int, int, int, int]


def _image(h: int = 60, w: int = 200) -> np.ndarray:
    img = np.full((h, w, 3), 230, np.uint8)
    img[:, : w // 2] = 120  # uneven background
    return img


def _data(entries: list[dict]) -> dict[str, list]:
    keys = ("text", "conf", "left", "top", "width", "height", "block_num", "par_num", "line_num", "word_num")
    return {k: [e[k] for e in entries] for k in keys}


def _entry(text, conf, left, top, w, h, block=1, par=1, line=1, word=1):
    return dict(text=text, conf=conf, left=left, top=top, width=w, height=h, block_num=block,
                par_num=par, line_num=line, word_num=word)


def test_preprocess_cumulative_shapes_and_purity() -> None:
    img = _image()
    before = img.copy()
    raw, s0 = ocr_mod.preprocess(img, "raw")
    gray, s1 = ocr_mod.preprocess(img, "gray_scale2x")
    assert s0 == (1.0, 1.0) and s1 == (2.0, 2.0)
    clahe, _ = ocr_mod.preprocess(img, "clahe")
    binary, _ = ocr_mod.preprocess(img, "adaptive")
    assert np.array_equal(img, before) and raw is not img
    assert raw.shape == img.shape
    assert gray.shape == (120, 400) and gray.dtype == np.uint8
    assert clahe.shape == gray.shape and not np.array_equal(clahe, gray)
    assert set(np.unique(binary)) <= {0, 255}
    # cumulative: clahe = CLAHE(gray_scale2x)
    expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    assert np.array_equal(clahe, expected)


@pytest.mark.parametrize("bad", [{"nope": 1}, {"adaptive_block": 4}, {"scale": 0.5}, {"psm": 99}, {"clahe_clip": 0}])
def test_config_validation(bad: dict) -> None:
    with pytest.raises(ValueError):
        ocr_mod.resolve_config(bad)


def test_bad_mode_and_image() -> None:
    with pytest.raises(ValueError):
        ocr_mod.preprocess(_image(), "sharpen")
    with pytest.raises(ValueError):
        ocr_mod.ocr(np.zeros((4, 4), np.uint8), [], preprocessing="raw")
    with pytest.raises(ValueError):
        ocr_mod.ocr(_image(), [R("a", (0, 0, 500, 10))])  # outside image
    with pytest.raises(ValueError):
        ocr_mod.ocr(_image(), [R("a", (0, 0, 10, 10)), R("a", (20, 0, 30, 10))])  # duplicate ids


def test_boxes_map_back_to_canonical_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    # region at (50, 10); gray_scale2x -> scale 2. A word at (10, 4, 21x9) in scaled crop pixels
    # maps to x: 50+5=55 .. ceil(50+15.5)=66 ; y: 10+2=12 .. ceil(10+6.5)=17
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([_entry("Ad", 91.5, 10, 4, 21, 9)]))
    result = ocr_mod.ocr(_image(), [R("r0", (50, 10, 150, 50))], preprocessing="gray_scale2x")
    assert result.status is OCRStatus.OK
    (word,) = result.words
    assert word.box == (55, 12, 66, 17) and word.region_id == "r0" and word.confidence == 91.5


def test_line_grouping_filtering_and_order(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [
        _entry("world", 80, 60, 0, 40, 10, line=1, word=2),
        _entry("Hello", 90, 0, 0, 50, 10, line=1, word=1),
        _entry("", -1, 0, 0, 200, 60, word=0),          # layout row: excluded
        _entry("   ", 50, 0, 0, 5, 5, line=2, word=1),   # blank: excluded
        _entry("Ödeme", 70, 0, 20, 60, 12, line=2, word=1),
    ]
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data(entries))
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 200, 60))])
    assert [w.text for w in result.words] == ["Hello", "world", "Ödeme"]
    assert [l.text for l in result.lines] == ["Hello world", "Ödeme"]
    first = result.lines[0]
    assert first.word_ids == ("r/w0000", "r/w0001") and first.box == (0, 0, 100, 10)


def test_tesseract_failure_is_structured_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(image, cfg):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(ocr_mod, "_run_tesseract", boom)
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 10, 10))])
    assert result.status is OCRStatus.ERROR and not result.words and "timeout" in result.warnings[0]


def test_missing_binary_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "tesseract_cmd", lambda cfg=None: None)
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 10, 10))])
    assert result.status is OCRStatus.ERROR


def test_empty_regions_ok_and_overlap_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ocr_mod.ocr(_image(), []).status is OCRStatus.OK
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([]))
    result = ocr_mod.ocr(_image(), [R("a", (0, 0, 50, 50)), R("b", (40, 0, 90, 50))])
    assert result.status is OCRStatus.OK and any("overlap" in w for w in result.warnings)


def test_full_image_region() -> None:
    region = ocr_mod.full_image_region(_image(30, 40))
    assert region.box == (0, 0, 40, 30) and region.id == "full"


@pytest.mark.skipif(ocr_mod.tesseract_cmd() is None, reason="Tesseract binary not installed (real smoke test)")
@pytest.mark.parametrize("mode", OCR_MODES)
def test_real_tesseract_smoke(mode: str) -> None:
    img = np.full((80, 520, 3), 255, np.uint8)
    cv2.putText(img, "BLACKGLASS 2026", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    result = ocr_mod.ocr(img, [ocr_mod.full_image_region(img)], preprocessing=mode, config={"lang": "eng", "psm": 7})
    assert result.status is OCRStatus.OK, result.warnings
    assert "BLACKGLASS" in " ".join(l.text for l in result.lines).upper()


def test_explicit_rgb_to_gray_conversion() -> None:
    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0] = 255  # pure red in RGB order
    gray, _ = ocr_mod.preprocess(img, "gray_scale2x", {"scale": 1.0})
    assert int(gray[0, 0]) == 76  # 0.299 * 255 (would be 29 if treated as BGR)


def test_odd_dimensions_actual_scale_and_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    img = np.full((41, 77, 3), 200, np.uint8)
    out, (sx, sy) = ocr_mod.preprocess(img[0:5, 0:7], "gray_scale2x", {"scale": 1.5})
    assert out.shape == (8, 10) and sx == pytest.approx(10 / 7) and sy == pytest.approx(8 / 5)
    # a word covering the whole scaled crop maps back exactly to the region (odd offset 13, 9)
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([_entry("x", 50, 0, 0, image.shape[1], image.shape[0])]))
    region = (13, 9, 13 + 7, 9 + 5)
    for mode in ("raw", "gray_scale2x", "adaptive"):
        result = ocr_mod.ocr(img, [R("r", region)], preprocessing=mode, config={"scale": 1.5})
        assert result.words[0].box == region, mode


def test_box_at_image_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    img = _image(30, 50)
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([_entry("edge", 50, 0, 0, 500, 500)]))
    result = ocr_mod.ocr(img, [R("r", (40, 20, 50, 30))], preprocessing="gray_scale2x")
    assert result.words[0].box == (40, 20, 50, 30)  # clipped to region, inside image


@pytest.mark.parametrize("shape", [(1, 1), (2, 9), (3, 3), (5, 40)])
def test_tiny_crops(shape: tuple[int, int]) -> None:
    crop = np.full((*shape, 3), 128, np.uint8)
    for mode in OCR_MODES:
        out, _ = ocr_mod.preprocess(crop, mode, {"scale": 1.0})
        assert out.shape[:2] == shape
    assert ocr_mod.effective_block(31, 2, 9) is None
    assert ocr_mod.effective_block(31, 4, 40) == 3
    assert ocr_mod.effective_block(31, 10, 40) == 9
    assert ocr_mod.effective_block(15, 100, 100) == 15


def test_multiple_regions_ids_and_determinism(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [_entry("a", 90, 0, 0, 4, 4, line=1), _entry("b", 90, 0, 6, 4, 4, line=2)]
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data(entries))
    regions = [R("z", (100, 0, 150, 40)), R("a", (0, 0, 50, 40))]
    first = ocr_mod.ocr(_image(), regions)
    second = ocr_mod.ocr(_image(), list(reversed(regions)))
    assert first == second
    assert [l.id for l in first.lines] == ["a/l000", "a/l001", "z/l000", "z/l001"]
    assert first.words[2].box[0] == 100  # second region offset applied


@pytest.mark.parametrize("bad", [{}, {"text": ["a"]}, {**{k: [1] for k in ("conf", "left", "top", "width", "height",
                                  "block_num", "par_num", "line_num", "word_num")}, "text": ["a", "b"]}])
def test_malformed_output_is_error(monkeypatch: pytest.MonkeyPatch, bad: dict) -> None:
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: bad)
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 10, 10))])
    assert result.status is OCRStatus.ERROR and "ocr_failed:r" in result.warnings[0]


def test_partial_failure_keeps_successful_regions(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(image, cfg):
        if image.shape[1] == 20:
            raise RuntimeError("crash")
        return _data([_entry("ok", 88, 0, 0, 5, 5)])

    monkeypatch.setattr(ocr_mod, "_run_tesseract", run)
    result = ocr_mod.ocr(_image(), [R("good", (0, 0, 50, 10)), R("bad", (60, 0, 80, 10))])
    assert result.status is OCRStatus.ERROR
    assert [w.region_id for w in result.words] == ["good"]
    assert any(w.startswith("ocr_failed:bad") for w in result.warnings) and result.warnings[-1] == "partial: 1/2 regions failed"


def test_empty_valid_output_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([_entry("", -1, 0, 0, 10, 10)]))
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 10, 10))])
    assert result.status is OCRStatus.OK and result.words == () and result.lines == ()


def test_confidence_filter_and_unicode(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [_entry("Şişli", 0, 0, 0, 5, 5, word=1), _entry("İĞÜ", "96.25", 6, 0, 5, 5, word=2),
               _entry("junk", "nan", 12, 0, 5, 5, word=3), _entry("x", "bad", 18, 0, 5, 5, word=4)]
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data(entries))
    result = ocr_mod.ocr(_image(), [R("r", (0, 0, 60, 20))])
    assert [w.text for w in result.words] == ["Şişli", "İĞÜ"] and result.words[1].confidence == 96.25
    assert result.lines[0].text == "Şişli İĞÜ"


def test_warnings_do_not_contain_ocr_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "_run_tesseract", lambda image, cfg: _data([_entry("SECRET-ID-123", 90, 0, 0, 5, 5)]))
    result = ocr_mod.ocr(_image(), [R("a", (0, 0, 50, 50)), R("b", (40, 0, 90, 50))])
    assert all("SECRET" not in w for w in result.warnings)


def test_readiness_reports_missing_language(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr_mod, "tesseract_info", lambda cfg=None: {"available": True, "cmd": "t", "version": "5.4.0", "languages": ["eng"]})
    ready = ocr_mod.readiness()
    assert ready["missing_languages"] == ["tur"] and ready["ready"] is False and "--psm 3" in ready["options"]
