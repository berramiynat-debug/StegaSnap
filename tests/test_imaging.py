"""Shared canonical visible loader tests (BG-C1 §3; synthetic images only)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from blackglass.imaging import (
    ImageLoadError,
    UnsupportedImageError,
    load_visible,
    load_visible_file,
    raw_bytes_are_supported_upload,
)


def _png_bytes(image: Image.Image, **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **kwargs)
    return buffer.getvalue()


def _jpeg_bytes(image: Image.Image, **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", **kwargs)
    return buffer.getvalue()


def test_load_png_returns_canonical_rgb_copy_and_info():
    pixels = np.zeros((7, 11, 3), dtype=np.uint8)
    pixels[:, :, 0] = 200
    raw = _png_bytes(Image.fromarray(pixels))
    rgb, info = load_visible(raw)
    assert rgb.shape == (7, 11, 3) and rgb.dtype == np.uint8
    assert info.width == 11 and info.height == 7 and info.format == "PNG"
    assert info.image_id is None
    assert np.array_equal(rgb, pixels)
    rgb[0, 0] = 0
    assert pixels[0, 0, 0] == 200  # output is a fresh copy, not a view


def test_load_jpeg_reports_jpeg():
    raw = _jpeg_bytes(Image.new("RGB", (32, 20), (120, 30, 200)))
    rgb, info = load_visible(raw)
    assert rgb.shape == (20, 32, 3)
    assert info.format == "JPEG"
    assert info.width == 32 and info.height == 20


def test_exif_orientation_applied_once_and_recorded():
    # Create a 40x20 JPEG with orientation 6 (rotate 90 CW on display => 20x40 portrait).
    base = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    raw = _jpeg_bytes(base, exif=exif)
    rgb, info = load_visible(raw)
    assert rgb.shape == (40, 20, 3)  # rotated once to portrait (H=40, W=20)
    assert (info.width, info.height) == (20, 40)
    assert info.exif_orientation == 6


def test_alpha_composited_on_white_and_palette_converted():
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    rgba.putpixel((0, 0), (255, 0, 0, 255))
    rgb, info = load_visible(_png_bytes(rgba))
    assert rgb.shape == (4, 4, 3) and info.format == "PNG"
    assert tuple(rgb[1, 1]) == (255, 255, 255)  # transparent becomes white
    assert tuple(rgb[0, 0]) == (255, 0, 0)

    palette = Image.new("P", (3, 3), 0)
    palette.putpalette([10, 20, 30] + [0, 0, 0] * 255)
    rgb_p, _ = load_visible(_png_bytes(palette))
    assert tuple(rgb_p[0, 0]) == (10, 20, 30)


def test_unsupported_and_corrupt_inputs_are_explicit_errors():
    with pytest.raises(ImageLoadError):
        load_visible(b"")
    with pytest.raises(ImageLoadError):
        load_visible(b"not an image at all")
    with pytest.raises(ImageLoadError):
        load_visible(b"GIF89a" + b"\x00" * 32)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="BMP")
    with pytest.raises(UnsupportedImageError):
        load_visible(buffer.getvalue())
    with pytest.raises(TypeError):
        load_visible("not bytes")  # type: ignore[arg-type]


def test_truncated_png_rejected():
    raw = _png_bytes(Image.new("RGB", (16, 16), (1, 2, 3)))
    with pytest.raises(ImageLoadError):
        load_visible(raw[: len(raw) // 2])


def test_load_visible_file_heif_and_limits(tmp_path: Path):
    image = Image.new("RGB", (12, 9), (4, 5, 6))
    png_path = tmp_path / "sample.png"
    image.save(png_path)
    rgb, info = load_visible_file(png_path)
    assert rgb.shape == (9, 12, 3) and info.format == "PNG"
    with pytest.raises(ImageLoadError):
        load_visible_file(png_path, max_bytes=10)
    with pytest.raises(ImageLoadError):
        load_visible_file(png_path, max_pixels=50)
    missing = tmp_path / "missing.png"
    with pytest.raises(ImageLoadError):
        load_visible_file(missing)

    # HEIC round-trip if pillow-heif is installed (it is pinned in requirements.txt).
    pillow_heif = pytest.importorskip("pillow_heif")
    heic_path = tmp_path / "sample.heic"
    pillow_heif.from_pillow(image).save(heic_path)
    rgb_h, info_h = load_visible_file(heic_path, allow_heif=True)
    assert rgb_h.shape == (9, 12, 3) and info_h.format == "HEIF"
    with pytest.raises(UnsupportedImageError):
        load_visible(heic_path.read_bytes())  # strict PNG/JPEG public loader
    with pytest.raises(UnsupportedImageError):
        load_visible_file(heic_path, allow_heif=False)


def test_upload_magic_gate():
    png = _png_bytes(Image.new("RGB", (2, 2)))
    jpeg = _jpeg_bytes(Image.new("RGB", (2, 2)))
    assert raw_bytes_are_supported_upload(png) == (True, "PNG")
    assert raw_bytes_are_supported_upload(jpeg) == (True, "JPEG")
    assert raw_bytes_are_supported_upload(b"")[0] is False
    assert raw_bytes_are_supported_upload(b"GIF89a")[0] is False
    assert raw_bytes_are_supported_upload(png, max_bytes=3)[0] is False
