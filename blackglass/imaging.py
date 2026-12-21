"""Shared canonical visible-image decoder (BG-C1 §3, owner: Deniz for UI integration).

Public contract::

    load_visible(raw_bytes) -> (H x W x 3 uint8 RGB, ImageInfo)

Policy decisions (recorded in docs/decisions.md D-G0-16):

* Visible inputs are PNG or JPEG (Pillow reports multi-picture JPEG ``MPO`` as ``JPEG``).
  Anything else, including truncated/corrupt data, raises :class:`ImageLoadError` (a
  ``ValueError``). ``HEIC`` raw camera photos are supported only through
  :func:`load_visible_file` because the team's raw dataset contains HEIC files; the Gradio
  upload path keeps the proposal's PNG/JPEG scope.
* EXIF orientation is resolved exactly once with Pillow ``ImageOps.exif_transpose``. The
  original orientation tag (1..8) is recorded in ``ImageInfo.exif_orientation``.
* Alpha inputs are composited onto an opaque white background ``(255, 255, 255)``; the
  visible branch never carries alpha (matching the E2 loader's documented policy).
  Palette images without transparency are converted to RGB.
* Output arrays are fresh copies in RGB channel order; the input bytes are never mutated.
* The PNG steganalysis score branch must NOT use this module: it inspects the original
  stored PNG bytes/IHDR separately (BG-C1 §3).
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from blackglass.contracts import ImageInfo, RGBImage

VISIBLE_FORMATS = ("PNG", "JPEG")
HEIF_FORMATS = ("HEIF", "HEIC")
_FIXED_ALPHA_BACKGROUND = (255, 255, 255)
_HEIF_REGISTERED = False


class ImageLoadError(ValueError):
    """Explicit error for unsupported, corrupt or undecodable visible inputs."""


class UnsupportedImageError(ImageLoadError):
    """The container/format is outside the visible-image policy."""


def _register_heif() -> None:
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    try:
        import pillow_heif  # type: ignore[import-not-found]

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    _HEIF_REGISTERED = True


def _normalize_format(pillow_format: str | None) -> str:
    if pillow_format in ("JPEG", "MPO"):
        return "JPEG"
    if pillow_format == "PNG":
        return "PNG"
    if pillow_format in HEIF_FORMATS:
        return "HEIF"
    return (pillow_format or "UNKNOWN").upper()


def _composite_or_convert(image: Image.Image) -> Image.Image:
    """Return an opaque RGB image; alpha is composited on fixed white (policy)."""
    if image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*_FIXED_ALPHA_BACKGROUND, 255))
        rgba = Image.alpha_composite(background, rgba)
        return rgba.convert("RGB")
    if image.mode == "RGB":
        return image.copy()
    return image.convert("RGB")


def _decode(raw_bytes: bytes, *, allow_heif: bool, max_pixels: int | None) -> tuple[RGBImage, ImageInfo]:
    if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("load_visible expects raw image bytes")
    raw = bytes(raw_bytes)
    if not raw:
        raise ImageLoadError("empty image data")
    if allow_heif:
        _register_heif()

    try:
        with Image.open(BytesIO(raw)) as image:
            fmt = _normalize_format(image.format)
            allowed = VISIBLE_FORMATS + (HEIF_FORMATS if allow_heif else ())
            if fmt not in allowed:
                raise UnsupportedImageError(
                    f"unsupported image format {fmt!r}; expected PNG or JPEG"
                    + (" or HEIC" if allow_heif else "")
                )
            if fmt == "PNG" and getattr(image, "is_animated", False):
                raise UnsupportedImageError("animated PNG is not supported")
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ImageLoadError(f"invalid image dimensions {width}x{height}")
            if max_pixels is not None:
                if not isinstance(max_pixels, int) or isinstance(max_pixels, bool) or max_pixels <= 0:
                    raise ValueError("max_pixels must be a positive integer or None")
                if width * height > max_pixels:
                    raise ImageLoadError(
                        f"image has {width * height} pixels, above the limit of {max_pixels}"
                    )
            orientation: int | None = None
            try:
                tag = image.getexif().get(0x0112)
                if isinstance(tag, int) and 1 <= tag <= 8:
                    orientation = tag
            except Exception:
                orientation = None
            # Resolve EXIF orientation exactly once before any visible-content work.
            try:
                transposed = ImageOps.exif_transpose(image)
            except Exception as exc:  # pragma: no cover - defensive for exotic EXIF
                raise ImageLoadError(f"failed to apply EXIF orientation: {type(exc).__name__}") from exc
            rgb_image = _composite_or_convert(transposed)
            rgb = np.asarray(rgb_image, dtype=np.uint8).copy()
    except UnsupportedImageError:
        raise
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"cannot decode visible image: {type(exc).__name__}: {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ImageLoadError("decoded image is not an H x W x 3 uint8 RGB array")
    h, w = rgb.shape[:2]
    info = ImageInfo(image_id=None, width=w, height=h, format=fmt, exif_orientation=orientation)
    return rgb, info


def load_visible(raw_bytes: bytes) -> tuple[RGBImage, ImageInfo]:
    """Decode PNG/JPEG bytes into canonical EXIF-oriented RGB pixels (BG-C1 §3)."""
    return _decode(raw_bytes, allow_heif=False, max_pixels=None)


def load_visible_file(
    path: str | Path,
    *,
    allow_heif: bool = True,
    max_bytes: int | None = None,
    max_pixels: int | None = None,
) -> tuple[RGBImage, ImageInfo]:
    """Read a local image file and decode it through the shared visible policy.

    ``allow_heif`` defaults to True so dataset paths (which include raw HEIC photos) use the
    same EXIF/alpha policy. The returned pixels are always canonical RGB.
    """
    file_path = Path(path)
    if max_bytes is not None:
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer or None")
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        raise ImageLoadError(f"cannot read image file: {exc}") from exc
    if size <= 0:
        raise ImageLoadError("empty image file")
    if max_bytes is not None and size > max_bytes:
        raise ImageLoadError(f"image file is {size} bytes, above the limit of {max_bytes}")
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise ImageLoadError(f"cannot read image file: {exc}") from exc
    return _decode(raw, allow_heif=allow_heif, max_pixels=max_pixels)


def raw_bytes_are_supported_upload(raw: bytes, *, max_bytes: int | None = None) -> tuple[bool, str]:
    """Cheap upload gate for PNG/JPEG magic (used before decoding in the UI)."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return False, "expected raw file bytes"
    data = bytes(raw)
    if not data:
        return False, "empty upload"
    if max_bytes is not None and len(data) > max_bytes:
        return False, f"file is {len(data)} bytes; limit is {max_bytes} bytes"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True, "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return True, "JPEG"
    return False, "unsupported file type; upload a PNG or JPEG image"
