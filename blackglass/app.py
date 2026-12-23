"""BLACKGLASS single-page local Gradio application (BG-C1 §3, Proposal V6 §3.7, owner: Deniz).

Design goals:
* Pure, testable session controller (:class:`ReviewSession`) with injectable components
  (:class:`Components`); the Gradio page is a thin layer over it.
* Local-only: no network calls, no public share, no automatic uploads; ``build_app`` does not
  import model engines or launch a server. Gradio is imported only when the page is built.
* The uploaded raw bytes are preserved unchanged for the independent PNG score branch. The
  visible branch is decoded once through :mod:`blackglass.imaging` and stored read-only.
* Detection/OCR/redaction/export use the shared BG-C1 records and owners' modules through
  :class:`Components`. Missing modules/weights/thresholds/Tesseract produce explicit error or
  unavailable states, never mock success and never "clean" for a failed score.
* Every new upload and relevant configuration change invalidates dependent outputs and
  pending exports. Selection values are bound to the current ``run_id``; stale values raise
  an error before masking.
* Export files are written to a per-session temporary directory with neutral names and
  removed when a new upload/config change/selection invalidates them. No user data is logged.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import shutil
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from blackglass.contracts import (
    OCR_MODES,
    OCRResult,
    OCRStatus,
    ImageInfo,
    RedactionResult,
    RGBImage,
    ScoreResult,
    ScoreStatus,
    Selection,
    VerificationResult,
)
from blackglass.detection.types import Region, canonicalize_box
from blackglass.imaging import load_visible, raw_bytes_are_supported_upload

MASK_COLOR_RGB = (0, 0, 0)
DEFAULT_MARGIN_PX = 4
READABILITY_RULE_NOTE = (
    "The current verification rule flags a target when its masked crop has CER <= 0.2 OR any "
    "token of its reference text (for example a common label such as `No:`) appears anywhere "
    "in the full-image OCR output, including on another line."
)
SESSION_ROOT = Path(tempfile.gettempdir()) / "blackglass_sessions"
YOLO_THRESHOLD_PATH = Path("configs/validation-selected/yolo_threshold.json")
SOLO_THRESHOLD_PATH = Path("configs/validation-selected/yolo_solo_v2.json")
SOLO_WEIGHTS = Path("weights/yolo11n_solo_v2.pt")
OCR_CONFIG_PATH = Path("configs/validation-selected/ocr_preprocessing.json")
E3_CONFIG_PATH = Path("configs/validation-selected/e3.json")
E3_SOLO_PATH = Path("configs/validation-selected/e3_solo_v3.json")
E3_POLICY = "bg-c1-e3/1"
_ACTIVE_TEMP_DIRS: set[Path] = set()


def _cleanup_temp_dirs() -> None:
    for directory in list(_ACTIVE_TEMP_DIRS):
        shutil.rmtree(directory, ignore_errors=True)
    _ACTIVE_TEMP_DIRS.clear()


atexit.register(_cleanup_temp_dirs)


class ComponentUnavailable(RuntimeError):
    """A real owner component is not importable or not ready (never fake success)."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- default component adapters (lazy imports; owners' modules stay single-source) ----------

def _default_load_visible(raw_bytes: bytes) -> tuple[RGBImage, ImageInfo]:
    return load_visible(raw_bytes)


def _read_config_object(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Configuration error: {path}: cannot read valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Configuration error: {path}: expected a JSON object")
    return data


def _require_validation_selection(data: Mapping[str, Any], path: Path) -> None:
    if data.get("selected_on") != "val":
        raise ValueError(f"Configuration error: {path} must have selected_on == 'val'")


def _read_e3_config() -> dict[str, Any] | None:
    if E3_CONFIG_PATH.is_file() and E3_SOLO_PATH.is_file():
        raise ValueError("Configuration error: ambiguous E3 validation records")
    solo = E3_SOLO_PATH.is_file()
    path = E3_SOLO_PATH if solo else E3_CONFIG_PATH
    if not path.is_file():
        return None
    data = _read_config_object(path)
    _require_validation_selection(data, path)
    required = {
        "policy", "decision", "backend", "detector", "candidates", "selected_on",
        "margin_px", "trials", "frozen_inputs", "validation_targets_sha256",
    }
    missing = required - data.keys()
    if missing:
        raise ValueError(
            f"Configuration error: {E3_CONFIG_PATH} is missing required fields: "
            f"{', '.join(sorted(missing))}"
        )
    if data["policy"] != ("bg-c1-e3/3" if solo else E3_POLICY):
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has unsupported E3 policy")
    if not isinstance(data["decision"], str) or not data["decision"].strip():
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} requires an approved decision reference")
    backend = data["backend"]
    if backend not in ("classical", "yolo") or not isinstance(data["detector"], dict):
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has invalid detector settings")
    candidates = data["candidates"]
    if (
        not isinstance(candidates, list) or not candidates
        or any(type(value) is not int or value < 0 for value in candidates)
        or len(set(candidates)) != len(candidates)
    ):
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} requires distinct nonnegative candidates")
    if type(data["margin_px"]) is not int or data["margin_px"] not in candidates:
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has invalid margin_px")
    trials = data["trials"]
    if not isinstance(trials, list) or [trial.get("margin") for trial in trials if isinstance(trial, dict)] != candidates:
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has incomplete validation trials")
    for trial in trials:
        if (
            not isinstance(trial, dict)
            or type(trial.get("margin")) is not int
            or isinstance(trial.get("mean_rate"), bool)
            or not isinstance(trial.get("mean_rate"), (int, float))
            or not math.isfinite(float(trial["mean_rate"]))
            or not 0 <= float(trial["mean_rate"]) <= 1
            or isinstance(trial.get("extra_area"), bool)
            or not isinstance(trial.get("extra_area"), (int, float))
            or not math.isfinite(float(trial["extra_area"]))
            or float(trial["extra_area"]) < 0
            or not isinstance(trial.get("run"), str)
            or not trial["run"].strip()
        ):
            raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has malformed validation trials")
    best = min(trials, key=lambda trial: (trial["mean_rate"], trial["extra_area"], trial["margin"]))
    if best["margin"] != data["margin_px"]:
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} margin_px disagrees with validation trials")
    frozen_inputs = data["frozen_inputs"]
    expected_inputs = {"manifest", "split", "detector_config", "ocr_config"}
    if backend == "yolo":
        expected_inputs.add("weights")
    if not isinstance(frozen_inputs, dict) or set(frozen_inputs) != expected_inputs:
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has invalid frozen_inputs")
    for name, digest in frozen_inputs.items():
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has an invalid {name} hash")
    if backend == "classical":
        from blackglass.detection import classical

        detector_path = classical.DEFAULT_CONFIG_PATH
    else:
        detector_path = SOLO_THRESHOLD_PATH if solo else YOLO_THRESHOLD_PATH
    if not detector_path.is_file() or _file_sha256(detector_path) != frozen_inputs["detector_config"]:
        raise ValueError(f"Configuration error: {detector_path} does not match the detector frozen by {E3_CONFIG_PATH}")
    digest = data["validation_targets_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"Configuration error: {E3_CONFIG_PATH} has an invalid validation target hash")
    if solo:
        if (backend != "yolo" or data["detector"].get("weights") != SOLO_WEIGHTS.as_posix()
                or data.get("ocr_timeout_s") != 900 or candidates != [0, 2, 4, 8]):
            raise ValueError("Configuration error: incompatible E3 v3 validation record")
        data["backend"] = "yolo-solo"
    return data


def _validate_e3_ocr_settings(e3: Mapping[str, Any] | None) -> None:
    if e3 is None:
        return
    path = OCR_CONFIG_PATH
    if not path.is_file():
        raise ValueError(
            f"Configuration error: {E3_CONFIG_PATH} freezes OCR settings, but {path} is missing"
        )
    data = _read_config_object(path)
    _require_validation_selection(data, path)
    from blackglass import ocr

    ocr.load_config(path)
    expected = e3["frozen_inputs"]["ocr_config"]
    if _file_sha256(path) != expected:
        raise ValueError(
            f"Configuration error: {path} does not match the OCR settings frozen by {E3_CONFIG_PATH}"
        )


def _default_backend() -> str:
    frozen = _read_e3_config()
    return frozen["backend"] if frozen else "classical"


def _load_yolo_config(path: Path, weights: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Configuration error: missing validation record {path}")
    data = _read_config_object(path)
    _require_validation_selection(data, path)
    allowed_fields = {
        "weights", "conf", "iou", "device", "selected_on", "criterion", "tie_break",
        "iou_threshold", "val_metrics", "sweep", "created_utc", "weights_sha256",
        "manifest_sha256", "split_file_sha256",
    }
    unknown = set(data) - allowed_fields
    if unknown:
        raise ValueError(
            f"Configuration error: {path} has unknown fields: "
            f"{', '.join(sorted(unknown))}"
        )
    config = {key: data[key] for key in ("weights", "conf", "iou", "device") if key in data}
    conf = config.get("conf")
    if conf is None or (
        isinstance(conf, bool) or not isinstance(conf, (int, float))
        or not math.isfinite(float(conf)) or not 0 <= float(conf) <= 1
    ):
        raise ValueError(f"Configuration error: {path} conf must be a finite number in [0, 1]")
    metrics = data.get("val_metrics")
    if metrics is not None and (
        not isinstance(metrics, dict) or metrics.get("conf") != conf
    ):
        raise ValueError(f"Configuration error: {path} conf disagrees with val_metrics")
    iou_threshold = data.get("iou_threshold")
    if iou_threshold is not None and (
        isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(float(iou_threshold)) or not 0 <= float(iou_threshold) <= 1
    ):
        raise ValueError(f"Configuration error: {path} has an invalid iou_threshold")
    # Matching IoU and inference NMS IoU are independent settings.
    config.setdefault("iou", 0.50)
    config.setdefault("device", "cpu")
    for key in ("weights_sha256", "manifest_sha256", "split_file_sha256"):
        digest = data.get(key)
        if digest is not None and (
            not isinstance(digest, str) or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"Configuration error: {path} has an invalid {key}")
    if (Path(config.get("weights", weights)) != weights or not data.get("weights_sha256")
            or not weights.is_file() or not weights.stat().st_size
            or _file_sha256(weights) != data["weights_sha256"]):
        raise ValueError(f"Configuration error: missing or mismatched weights SHA-256 for {path}")
    config["weights"] = weights.as_posix()
    return config


def _validate_e3_detector_settings(
    e3: Mapping[str, Any] | None, backend: str, config: Mapping[str, Any] | None,
) -> None:
    if e3 is None:
        return
    if e3["backend"] == "yolo-solo" and backend == "classical":
        # The follow-up selection covers the rebuilt model. The classical detector keeps its own
        # validation record and stays available for comparison.
        return
    if e3["backend"] != backend:
        raise ValueError(
            f"Configuration error: active {backend} detector conflicts with {E3_CONFIG_PATH} "
            f"frozen backend {e3['backend']!r}"
        )
    frozen = dict(e3["detector"])
    active = dict(config or {})
    if backend == "classical":
        from blackglass.detection import classical

        frozen = classical.resolve_config(frozen)
        active = classical.resolve_config(active)
    else:
        from blackglass.detection import yolo

        frozen = {
            "weights": Path(frozen.get("weights", yolo.DEFAULT_WEIGHTS)).as_posix(),
            "conf": float(frozen.get("conf", yolo.DEFAULT_CONF)),
            "iou": float(frozen.get("iou", 0.50)),
            "device": str(frozen.get("device", "cpu")),
        }
        active = {
            "weights": Path(active.get("weights", yolo.DEFAULT_WEIGHTS)).as_posix(),
            "conf": float(active.get("conf", yolo.DEFAULT_CONF)),
            "iou": float(active.get("iou", 0.50)),
            "device": str(active.get("device", "cpu")),
        }
        if "weights" in e3["frozen_inputs"]:
            weights_path = Path(frozen["weights"])
            if not weights_path.is_file() or _file_sha256(weights_path) != e3["frozen_inputs"]["weights"]:
                raise ValueError(f"Configuration error: active YOLO weights do not match {E3_CONFIG_PATH}")
    if frozen != active:
        raise ValueError(
            f"Configuration error: active {backend} detector settings conflict with "
            f"{E3_CONFIG_PATH} frozen_inputs"
        )


def _default_detect(image_rgb: RGBImage, backend: str) -> tuple[list[Region], str]:
    e3 = _read_e3_config()
    if backend == "classical":
        from blackglass.detection import classical

        path = classical.DEFAULT_CONFIG_PATH
        if path.is_file():
            config = _read_config_object(path)
            _require_validation_selection(config, path)
            if config.get("schema_version") != classical.CONFIG_RECORD_SCHEMA:
                raise ValueError(f"Configuration error: {path} has an unsupported schema_version")
            params = config.get("params")
            if not isinstance(params, dict) or not params:
                raise ValueError(f"Configuration error: {path} requires a non-empty params object")
            resolved = classical.resolve_config(config)
            if params != resolved or config.get("config_sha256") != classical.config_sha256(resolved):
                raise ValueError(f"Configuration error: {path} has mismatched params/config_sha256")
            provenance = f"classical config: {path} (sha256 {_file_sha256(path)[:12]})"
        else:
            config = None
            provenance = "DEVELOPMENT DEFAULTS active: classical detector (no frozen validation config)"
        if e3 is not None and e3["backend"] != backend:
            provenance += f"; comparison only, the margin was selected with {e3['backend']}"
        _validate_e3_ocr_settings(e3)
        _validate_e3_detector_settings(e3, backend, config)
        return list(classical.detect(image_rgb, backend="classical", config=config)), provenance
    if backend in ("yolo", "yolo-solo"):
        from blackglass.detection import yolo

        solo = backend == "yolo-solo"
        path = SOLO_THRESHOLD_PATH if solo else YOLO_THRESHOLD_PATH
        config = _load_yolo_config(path, SOLO_WEIGHTS if solo else yolo.DEFAULT_WEIGHTS)
        label = "Retrained validation demo" if solo else "YOLO config"
        provenance = f"{label}: {path.as_posix()} (sha256 {_file_sha256(path)[:12]})"
        _validate_e3_ocr_settings(e3)
        _validate_e3_detector_settings(e3, backend, config)
        return list(yolo.detect(image_rgb, backend="yolo", config=config)), provenance
    raise ValueError(f"unknown detector backend {backend!r}")


def _load_ocr_params() -> dict[str, Any] | None:
    path = OCR_CONFIG_PATH
    e3 = _read_e3_config()
    if path.is_file():
        from blackglass import ocr

        data = _read_config_object(path)
        _require_validation_selection(data, path)
        _validate_e3_ocr_settings(e3)
        return ocr.load_config(path)
    _validate_e3_ocr_settings(e3)
    return None


def _ocr_config_source() -> str:
    path = OCR_CONFIG_PATH
    if path.is_file():
        _load_ocr_params()
        return f"frozen {path} (sha256 {_file_sha256(path)[:12]})"
    _load_ocr_params()
    return "DEVELOPMENT DEFAULTS active: OCR preprocessing (not validation-frozen)"


def _default_ocr_check() -> str | None:
    try:
        from blackglass import ocr as ocr_mod
    except ImportError as exc:
        return f"OCR component unavailable: {exc}"
    try:
        cfg = _load_ocr_params()
        info = ocr_mod.readiness(cfg)
    except Exception as exc:
        return f"OCR readiness check failed: {type(exc).__name__}: {exc}"
    if not info.get("ready"):
        missing = info.get("missing_languages") or []
        detail = f"; missing languages: {', '.join(missing)}" if missing else ""
        if info.get("error"):
            detail += f"; {info['error']}"
        return f"OCR unavailable: Tesseract 5 and configured language data are required{detail}"
    return None


def _default_ocr(image_rgb: RGBImage, regions: Sequence[Region], preprocessing: str) -> OCRResult:
    from blackglass import ocr as ocr_mod

    return ocr_mod.ocr(
        image_rgb, regions, preprocessing=preprocessing, config=_load_ocr_params()
    )


def _default_score_original(raw_bytes: bytes) -> tuple[ScoreResult, str]:
    try:
        from blackglass import steganalysis
    except ImportError as exc:
        return (
            ScoreResult(ScoreStatus.ERROR, reason=f"steganalysis component unavailable: {exc}"),
            "score provenance: component unavailable",
        )
    threshold_path = steganalysis.THRESHOLD_PATH
    threshold: float | None = None
    provenance = (
        "threshold: none (no frozen validation threshold file "
        "configs/validation-selected/e4_threshold.json)"
    )
    if threshold_path.is_file():
        try:
            threshold = steganalysis.load_threshold(threshold_path)
            provenance = (
                f"threshold={threshold:g} from {threshold_path} "
                f"(sha256 {_file_sha256(threshold_path)[:12]})"
            )
        except Exception as exc:
            return (
                ScoreResult(
                    ScoreStatus.ERROR,
                    reason=f"Configuration error: {type(exc).__name__}: {exc}",
                ),
                f"invalid frozen threshold config: {threshold_path}",
            )
    try:
        result = steganalysis.score_png(raw_bytes, threshold=threshold)
        return result, provenance
    except Exception as exc:
        return (
            ScoreResult(ScoreStatus.ERROR, reason=f"score failed: {type(exc).__name__}: {exc}"),
            provenance,
        )


def _default_margin() -> tuple[int, str]:
    path = E3_SOLO_PATH if E3_SOLO_PATH.is_file() else E3_CONFIG_PATH
    if path.is_file():
        data = _read_e3_config()
        _validate_e3_ocr_settings(data)
        return data["margin_px"], f"validation-selected margin {data['margin_px']} px from {path} (sha256 {_file_sha256(path)[:12]})"
    return (
        DEFAULT_MARGIN_PX,
        f"development default margin {DEFAULT_MARGIN_PX} px (no frozen validation E3 config)",
    )


def _default_resolve_selections(*args: Any, **kwargs: Any) -> tuple[Selection, ...]:
    try:
        from blackglass import redaction
    except ImportError as exc:
        raise ComponentUnavailable(f"redaction component unavailable: {exc}") from exc
    return redaction.resolve_selections(*args, **kwargs)


def _default_redact(*args: Any, **kwargs: Any) -> RedactionResult:
    try:
        from blackglass import redaction
    except ImportError as exc:
        raise ComponentUnavailable(f"redaction component unavailable: {exc}") from exc
    return redaction.redact(*args, **kwargs)


def _default_export_png(image_rgb: RGBImage) -> bytes:
    try:
        from blackglass import redaction
    except ImportError as exc:
        raise ComponentUnavailable(f"redaction component unavailable: {exc}") from exc
    return redaction.export_png(image_rgb)


def _default_verify_redaction(*args: Any, **kwargs: Any) -> VerificationResult:
    try:
        from blackglass import redaction
    except ImportError as exc:
        raise ComponentUnavailable(f"redaction component unavailable: {exc}") from exc
    return redaction.verify_redaction(*args, **kwargs)


@dataclass
class Components:
    """Dependency-injection surface for the UI controller (defaults call owners' modules)."""

    load_visible: Callable[[bytes], tuple[RGBImage, ImageInfo]] = _default_load_visible
    detect: Callable[[RGBImage, str], tuple[list[Region], str]] = _default_detect
    ocr_check: Callable[[], str | None] = _default_ocr_check
    ocr: Callable[[RGBImage, Sequence[Region], str], OCRResult] = _default_ocr
    ocr_config: Callable[[], Mapping[str, Any] | None] = _load_ocr_params
    ocr_config_source: Callable[[], str] = _ocr_config_source
    score_original: Callable[[bytes], tuple[ScoreResult, str]] = _default_score_original
    margin: Callable[[], tuple[int, str]] = _default_margin
    resolve_selections: Callable[..., tuple[Selection, ...]] = _default_resolve_selections
    redact: Callable[..., RedactionResult] = _default_redact
    export_png: Callable[[RGBImage], bytes] = _default_export_png
    verify_redaction: Callable[..., VerificationResult] = _default_verify_redaction


@dataclass(frozen=True)
class AppSettings:
    max_upload_bytes: int = 25 * 1024 * 1024
    max_pixels: int = 40_000_000
    mask_color_rgb: tuple[int, int, int] = MASK_COLOR_RGB
    host: str = "127.0.0.1"
    port: int = 7860

    def __post_init__(self) -> None:
        if type(self.max_upload_bytes) is not int or self.max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be a positive integer")
        if type(self.max_pixels) is not int or self.max_pixels <= 0:
            raise ValueError("max_pixels must be a positive integer")
        color = self.mask_color_rgb
        if (
            not isinstance(color, tuple)
            or len(color) != 3
            or any(type(v) is not int or not 0 <= v <= 255 for v in color)
        ):
            raise ValueError("mask_color_rgb must be three RGB bytes")
        if type(self.port) is not int or not (1 <= self.port <= 65535):
            raise ValueError("port must be in 1..65535")


@dataclass(frozen=True)
class StepResult:
    ok: bool
    status: str  # ok | empty | partial | error | unavailable | unsupported | not_calibrated
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionState:
    raw_bytes: bytes | None = None
    raw_sha256: str | None = None
    image_rgb: RGBImage | None = None  # read-only H x W x 3 uint8 RGB
    image_info: ImageInfo | None = None
    score: ScoreResult | None = None
    score_provenance: str = ""
    mode: str = "photo"
    backend: str = field(default_factory=_default_backend)
    ocr_mode: str = "raw"
    run_id: str = ""
    regions: tuple[Region, ...] = ()
    detection_provenance: str = ""
    ocr_result: OCRResult | None = None
    ocr_provenance: str = ""
    redaction: RedactionResult | None = None
    verification: VerificationResult | None = None
    verification_error: str = ""
    margin_px: int | None = None
    margin_provenance: str = ""
    export_bytes: bytes | None = None
    export_path: str | None = None
    overlay_rgb: RGBImage | None = None
    redacted_rgb: RGBImage | None = None


def _score_label(result: ScoreResult) -> str:
    """Exact UI labels (matching blackglass.steganalysis.ui_label contract)."""
    status = ScoreStatus(result.status)
    if status is ScoreStatus.OK:
        return "LSB signal flagged" if result.flagged else "No LSB signal flagged"
    if status is ScoreStatus.NOT_CALIBRATED:
        return "LSB check not calibrated (no validation threshold)"
    if status is ScoreStatus.UNSUPPORTED:
        return f"LSB check unavailable: {result.reason}"
    return f"LSB check error: {result.reason}"


def format_score(result: ScoreResult | None, provenance: str = "") -> str:
    if result is None:
        return "**PNG steganalysis preview:** no upload."
    label = _score_label(result)
    lines = [
        f"**PNG steganalysis preview (original bytes):** {label}",
        f"- Status: `{ScoreStatus(result.status).value}`",
    ]
    if result.score is not None:
        lines.append(f"- Score: `{result.score:.6f}`")
    if result.threshold is not None:
        lines.append(f"- Threshold: `{result.threshold:.6f}`")
    if provenance:
        lines.append(f"- Provenance: {provenance}")
    lines.append(
        "- Scope: tested synthetic LSB-replacement protocol on supported original 8-bit RGB "
        "PNG pixels only. This is not a generic hidden-data detector or a privacy guarantee; "
        "false positives and false negatives are possible. The score always refers to the "
        "original uploaded bytes, never to a masked/redacted image."
    )
    return "\n".join(lines)


def format_ocr(result: OCRResult | None) -> str:
    if result is None:
        return ""
    status = OCRStatus(result.status)
    if status is OCRStatus.ERROR:
        head = "**OCR status: error** (not an empty result)"
    else:
        head = f"**OCR status: ok** ({len(result.lines)} line(s), {len(result.words)} word(s))"
    parts = [head]
    if result.warnings:
        parts.append("Warnings: " + "; ".join(result.warnings))
    if status is OCRStatus.OK:
        if not result.lines:
            parts.append("OCR returned no text lines (valid empty result, not an error).")
        else:
            for line in result.lines:
                x1, y1, x2, y2 = line.box
                text = line.text if len(line.text) <= 160 else line.text[:157] + "…"
                parts.append(f"- `{line.id}` ({x1},{y1},{x2},{y2}): {text}")
    return "\n".join(parts)


def format_verification(result: VerificationResult | None, error: str = "") -> str:
    if error:
        return (
            "**Re-OCR verification unavailable/error:** "
            f"{error}\n\nNo claim about residual readability can be made from this run."
        )
    if result is None:
        return ""
    parts = [f"**Re-OCR verification status: `{result.status}`**"]
    if result.warnings:
        parts.append("Warnings: " + "; ".join(str(w) for w in result.warnings))
    if result.per_target:
        for row in result.per_target:
            readable = row.get("readable")
            readable_text = "unknown" if readable is None else ("yes" if readable else "no")
            extras = []
            if row.get("mode") is not None:
                extras.append(f"mode={row['mode']}")
            if row.get("reason"):
                extras.append(f"reason={row['reason']}")
            if row.get("cer") is not None:
                extras.append(f"cer={row['cer']}")
            matched = row.get("matched_tokens")
            if matched:
                if isinstance(matched, (list, tuple, set)):
                    matched_text = ", ".join(str(token) for token in matched)
                else:
                    matched_text = str(matched)
                extras.append(f"matched_tokens={matched_text}")
            if row.get("repeated") is True:
                extras.append("repeated=true")
            extra_text = f" ({', '.join(extras)})" if extras else ""
            parts.append(f"- `{row.get('id', '?')}`: readable={readable_text}{extra_text}")
    positives = [r for r in result.per_target if r.get("readable") is True]
    unknowns = [r for r in result.per_target if r.get("readable") is None]
    if result.status == "ok" and not positives and not unknowns:
        parts.append("No remaining target detected by these OCR checks.")
    elif positives:
        parts.append(
            "**Warning:** re-OCR still reads or matches at least one selected target. "
            "A match elsewhere on the page is not residual text inside the mask; review the "
            "per-target evidence and masked pixels, and consider a larger selection/margin if "
            "the masked crop itself is still read."
        )
    else:
        parts.append("Verification is incomplete; do not treat this as confirmed.")
    parts.append(READABILITY_RULE_NOTE)
    parts.append(
        "Re-OCR is an OCR proxy for the selected targets; a negative observation cannot "
        "prove that no other text remains or establish privacy."
    )
    return "\n".join(parts)


def render_overlay(
    image_rgb: RGBImage,
    regions: Sequence[Region] = (),
    lines: Sequence[Any] = (),
) -> RGBImage:
    """Draw boxes on a separate RGB copy; the canonical image is never mutated."""
    if not isinstance(image_rgb, np.ndarray) or image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("render_overlay expects a canonical H x W x 3 uint8 RGB array")
    height, width = image_rgb.shape[:2]
    canvas = Image.fromarray(image_rgb.copy(), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, min(width, height) // 250)
    colors = {"screen": (30, 120, 255), "paper_document": (30, 170, 30)}
    for region in regions:
        x1, y1, x2, y2 = region.box
        draw.rectangle((x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
                       outline=colors.get(region.label, (255, 0, 255)), width=stroke)
    for line in lines:
        x1, y1, x2, y2 = line.box
        draw.rectangle((x1, y1, max(x1, x2 - 1), max(y1, y2 - 1)),
                       outline=(255, 150, 0), width=max(1, stroke - 1))
    return np.asarray(canvas, dtype=np.uint8).copy()


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


class ReviewSession:
    """Per-session immutable-upload state machine; one instance per browser session."""

    def __init__(self, components: Components | None = None, settings: AppSettings | None = None) -> None:
        self.components = components or Components()
        self.settings = settings or AppSettings()
        SESSION_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = Path(tempfile.mkdtemp(prefix=f"deniz_{uuid.uuid4().hex[:8]}_", dir=SESSION_ROOT))
        _ACTIVE_TEMP_DIRS.add(self.temp_dir)
        self.state = SessionState()
        self._run_counter = 0
        self._export_counter = 0
        self._upload_counter = 0

    # --- identifiers, choices and temp-file handling -------------------------------------
    def _new_run_id(self) -> str:
        self._run_counter += 1
        return f"run{self._run_counter:04d}_{uuid.uuid4().hex[:8]}"

    def _choice_token(self, kind: str, record_id: str) -> str:
        return f"{self.state.run_id}|{kind}|{record_id}"

    def region_choices(self) -> list[tuple[str, str]]:
        choices = []
        for region in self.state.regions:
            x1, y1, x2, y2 = region.box
            conf = "" if region.confidence is None else f" · conf={region.confidence:.2f}"
            label = f"{region.id} · {region.label} · ({x1},{y1},{x2},{y2}){conf}"
            choices.append((label, self._choice_token("region", region.id)))
        return choices

    def line_choices(self) -> list[tuple[str, str]]:
        result = self.state.ocr_result
        if result is None or OCRStatus(result.status) is not OCRStatus.OK:
            return []
        choices = []
        for line in result.lines:
            x1, y1, x2, y2 = line.box
            text = line.text if len(line.text) <= 60 else line.text[:57] + "…"
            label = f"{line.id} · ({x1},{y1},{x2},{y2}) · {text}"
            choices.append((label, self._choice_token("line", line.id)))
        return choices

    def current_lines(self) -> tuple[Any, ...]:
        result = self.state.ocr_result
        if result is None or OCRStatus(result.status) is not OCRStatus.OK:
            return ()
        return result.lines

    def _remove_export_file(self) -> None:
        path = self.state.export_path
        if path:
            try:
                candidate = Path(path).resolve()
                if candidate.is_relative_to(self.temp_dir.resolve()):
                    candidate.unlink(missing_ok=True)
            except OSError:
                pass
        self.state.export_path = None
        self.state.export_bytes = None

    def _clear_redaction_outputs(self) -> None:
        self._remove_export_file()
        self.state.redaction = None
        self.state.verification = None
        self.state.verification_error = ""
        self.state.redacted_rgb = None
        self.state.margin_px = None
        self.state.margin_provenance = ""

    def _clear_ocr_outputs(self) -> None:
        self.state.ocr_result = None
        self.state.ocr_provenance = ""
        self._clear_redaction_outputs()

    def _clear_detection_outputs(self) -> None:
        self.state.regions = ()
        self.state.detection_provenance = ""
        self.state.overlay_rgb = None
        self._clear_ocr_outputs()

    def _reset_assignment(self) -> None:
        self._remove_export_file()
        self.state = SessionState(
            mode=self.state.mode, backend=self.state.backend, ocr_mode=self.state.ocr_mode
        )

    def cleanup(self) -> None:
        self._remove_export_file()
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        _ACTIVE_TEMP_DIRS.discard(self.temp_dir)

    # --- upload / configuration -----------------------------------------------------------
    def upload_bytes(self, raw_bytes: bytes, *, source_path: str | Path | None = None) -> StepResult:
        """Ingest exact raw bytes (or a temp upload path) and recompute the PNG score branch."""
        self._reset_assignment()
        self._upload_counter += 1
        if source_path is not None:
            path = Path(source_path)
            try:
                size = path.stat().st_size
            except OSError as exc:
                return StepResult(False, "error", f"**Upload error:** cannot read file: {exc}")
            if size <= 0:
                return StepResult(False, "error", "**Upload error:** empty file")
            if size > self.settings.max_upload_bytes:
                return StepResult(
                    False, "error",
                    f"**Upload error:** file is {size} bytes; limit is {self.settings.max_upload_bytes} bytes.",
                )
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                return StepResult(False, "error", f"**Upload error:** cannot read file: {exc}")
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            return StepResult(False, "error", "**Upload error:** expected raw file bytes.")
        raw = bytes(raw_bytes)
        if not raw:
            return StepResult(False, "error", "**Upload error:** empty upload.")
        if len(raw) > self.settings.max_upload_bytes:
            return StepResult(
                False, "error",
                f"**Upload error:** file is {len(raw)} bytes; limit is {self.settings.max_upload_bytes} bytes.",
            )
        ok_magic, detail = raw_bytes_are_supported_upload(raw, max_bytes=self.settings.max_upload_bytes)
        if not ok_magic:
            return StepResult(False, "unsupported", f"**Upload error:** {detail}")

        # Score branch first, on original bytes, before any visible transformation.
        try:
            score, score_provenance = self.components.score_original(raw)
            if not isinstance(score, ScoreResult):
                raise TypeError("score component did not return ScoreResult")
        except Exception as exc:
            score = ScoreResult(
                ScoreStatus.ERROR, reason=f"score component failed: {type(exc).__name__}: {exc}"
            )
            score_provenance = "score provenance: component failure"
        try:
            rgb, info = self.components.load_visible(raw)
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("decoder returned an invalid RGB array")
            if rgb.shape[1] != info.width or rgb.shape[0] != info.height:
                raise ValueError("decoded dimensions disagree with ImageInfo")
            if rgb.shape[0] * rgb.shape[1] > self.settings.max_pixels:
                raise ValueError(
                    f"decoded image has {rgb.shape[0] * rgb.shape[1]} pixels; "
                    f"limit is {self.settings.max_pixels}"
                )
        except Exception as exc:
            self._reset_assignment()
            return StepResult(
                False, "error", f"**Upload error:** cannot decode visible image: {type(exc).__name__}: {exc}"
            )

        protected = np.array(rgb, dtype=np.uint8, copy=True)
        protected.setflags(write=False)
        self.state.raw_bytes = raw
        self.state.raw_sha256 = hashlib.sha256(raw).hexdigest()
        self.state.image_rgb = protected
        self.state.image_info = info
        self.state.score = score
        self.state.score_provenance = score_provenance
        self.state.run_id = self._new_run_id()
        self.state.overlay_rgb = render_overlay(protected, (), ())
        orientation = "none" if info.exif_orientation is None else str(info.exif_orientation)
        message = (
            f"**Upload ok:** {info.format} {info.width}×{info.height} px "
            f"(EXIF orientation: {orientation}; canonical RGB, alpha composited on white if present). "
            f"SHA-256: `{self.state.raw_sha256[:12]}…`"
        )
        return StepResult(True, "ok", message, {"info": info, "score": score})

    def upload_file(self, file_path: str | Path | None) -> StepResult:
        if file_path is None or str(file_path).strip() == "":
            self._reset_assignment()
            return StepResult(False, "error", "**Upload error:** no file selected.")
        return self.upload_bytes(b"", source_path=file_path)

    def set_mode(self, mode: str) -> StepResult:
        if mode not in ("photo", "screenshot"):
            return StepResult(False, "error", f"**Configuration error:** invalid mode {mode!r}.")
        if mode == self.state.mode:
            return StepResult(True, "ok", "")
        self.state.mode = mode
        self._clear_detection_outputs()
        if self.state.image_rgb is not None:
            self.state.run_id = self._new_run_id()
            self.state.overlay_rgb = render_overlay(self.state.image_rgb, (), ())
        return StepResult(True, "ok", f"Mode set to {mode}; detection/OCR/selection outputs invalidated.")

    def set_backend(self, backend: str) -> StepResult:
        if backend not in ("classical", "yolo", "yolo-solo"):
            return StepResult(False, "error", f"**Configuration error:** invalid backend {backend!r}.")
        if backend == self.state.backend:
            return StepResult(True, "ok", "")
        self.state.backend = backend
        self._clear_detection_outputs()
        if self.state.image_rgb is not None:
            self.state.run_id = self._new_run_id()
            self.state.overlay_rgb = render_overlay(self.state.image_rgb, (), ())
        return StepResult(True, "ok", f"Backend set to {backend}; detection/OCR/selection outputs invalidated.")

    def set_ocr_mode(self, mode: str) -> StepResult:
        if mode not in OCR_MODES:
            return StepResult(False, "error", f"**Configuration error:** invalid OCR preprocessing {mode!r}.")
        if mode == self.state.ocr_mode:
            return StepResult(True, "ok", "")
        self.state.ocr_mode = mode
        self._clear_ocr_outputs()
        if self.state.image_rgb is not None:
            self.state.run_id = self._new_run_id()
            self.state.overlay_rgb = render_overlay(self.state.image_rgb, self.state.regions, ())
        return StepResult(True, "ok", f"OCR preprocessing set to {mode}; OCR/selection outputs invalidated.")

    def clear(self) -> None:
        self._reset_assignment()

    def invalidate_selection(self) -> None:
        """Invalidate derived output when a user changes the pending selection."""
        self._clear_redaction_outputs()

    # --- detection ------------------------------------------------------------------------
    def detect(self) -> StepResult:
        if self.state.image_rgb is None or self.state.image_info is None:
            return StepResult(False, "error", "**Detection error:** upload a PNG or JPEG first.")
        self._clear_detection_outputs()
        width = self.state.image_info.width
        height = self.state.image_info.height
        if self.state.mode == "screenshot":
            # Screenshot bypass: full-image screen region, no YOLO/classical detector call.
            regions = [Region(id="screenshot_000", box=(0, 0, width, height), label="screen", confidence=None)]
            provenance = "screenshot bypass: full-image screen region (detector not called)"
        else:
            try:
                result = self.components.detect(self.state.image_rgb, self.state.backend)
                if not isinstance(result, tuple) or len(result) != 2:
                    raise TypeError("detector component must return (regions, provenance)")
                raw_regions, provenance = result
                regions = []
                for item in raw_regions:
                    if not isinstance(item, Region):
                        raise TypeError("detector returned a non-Region object")
                    x1, y1, x2, y2 = item.box
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError(f"detector returned out-of-bounds box {item.box}")
                    regions.append(item)
                if len({r.id for r in regions}) != len(regions):
                    raise ValueError("detector returned duplicate region IDs")
            except Exception as exc:
                self._clear_detection_outputs()
                self.state.run_id = self._new_run_id()
                return StepResult(
                    False, "error",
                    f"**Detector unavailable/error:** {type(exc).__name__}: {exc}",
                )
        self.state.regions = tuple(regions)
        self.state.detection_provenance = str(provenance)
        self.state.run_id = self._new_run_id()
        self.state.overlay_rgb = render_overlay(self.state.image_rgb, self.state.regions, ())
        if not self.state.regions:
            status, message = "empty", (
                "Detection completed: 0 regions found (valid empty result). "
                "You can still use a manual rectangle."
            )
        else:
            status, message = "ok", (
                f"Detection completed: {len(self.state.regions)} region(s) via {self.state.mode}"
                + (f"/{self.state.backend}" if self.state.mode == "photo" else "")
                + f". {self.state.detection_provenance}"
            )
        return StepResult(
            True, status, message,
            {"regions": self.state.regions, "provenance": self.state.detection_provenance},
        )

    # --- OCR ------------------------------------------------------------------------------
    def run_ocr(self) -> StepResult:
        if self.state.image_rgb is None:
            return StepResult(False, "error", "**OCR error:** upload an image first.")
        if not self.state.regions:
            return StepResult(False, "error", "**OCR error:** run detection first (no regions to read).")
        self._clear_ocr_outputs()
        try:
            readiness = self.components.ocr_check()
        except Exception as exc:
            readiness = f"OCR readiness check failed: {type(exc).__name__}: {exc}"
        if readiness:
            self.state.run_id = self._new_run_id()
            self.state.overlay_rgb = render_overlay(self.state.image_rgb, self.state.regions, ())
            return StepResult(False, "unavailable", f"**OCR unavailable:** {readiness}")
        try:
            result = self.components.ocr(self.state.image_rgb, self.state.regions, self.state.ocr_mode)
            if not isinstance(result, OCRResult):
                raise TypeError("OCR component did not return OCRResult")
            for record in (*result.words, *result.lines):
                x1, y1, x2, y2 = record.box
                if not (0 <= x1 < x2 <= self.state.image_info.width and 0 <= y1 < y2 <= self.state.image_info.height):
                    raise ValueError("OCR returned an out-of-bounds canonical box")
        except Exception as exc:
            self.state.run_id = self._new_run_id()
            self.state.overlay_rgb = render_overlay(self.state.image_rgb, self.state.regions, ())
            return StepResult(
                False, "error",
                f"**OCR error:** {type(exc).__name__}: {exc}",
            )
        self.state.ocr_result = result
        try:
            source = self.components.ocr_config_source()
        except Exception:
            source = "configuration source unavailable"
        self.state.ocr_provenance = f"preprocessing={self.state.ocr_mode}; config: {source}"
        self.state.run_id = self._new_run_id()
        status_ok = OCRStatus(result.status) is OCRStatus.OK
        self.state.overlay_rgb = render_overlay(
            self.state.image_rgb, self.state.regions, result.lines if status_ok else ()
        )
        if not status_ok:
            return StepResult(
                False, "error",
                f"**OCR error:** {self.state.ocr_provenance}"
                + (f"; warnings: {', '.join(result.warnings)}" if result.warnings else ""),
            )
        if not result.lines:
            return StepResult(
                True, "empty",
                f"OCR completed with no text lines (valid empty result, not an error). {self.state.ocr_provenance}",
            )
        return StepResult(
            True, "ok",
            f"OCR completed: {len(result.lines)} line(s), {len(result.words)} word(s). {self.state.ocr_provenance}",
        )

    # --- selection / redaction / export / verification ------------------------------------
    def _parse_choice_token(
        self, token: Any, *, kind: str, records: Sequence[Any]
    ) -> Selection:
        if not isinstance(token, str) or "|" not in token:
            raise ValueError("invalid selection encoding")
        run_id, token_kind, record_id = token.split("|", 2)
        if run_id != self.state.run_id:
            raise ValueError("stale selection from a previous upload/configuration/run")
        if token_kind != kind:
            raise ValueError(f"selection kind mismatch: expected {kind}")
        lookup = {record.id: record for record in records}
        if record_id not in lookup:
            raise ValueError(f"unknown or stale {kind} selection {record_id!r}")
        record = lookup[record_id]
        return Selection(kind=kind, id=record.id, box=tuple(record.box))

    def _manual_selection(self, manual_box: Sequence[Any] | None) -> Selection | None:
        if manual_box is None:
            return None
        values = list(manual_box)
        if len(values) != 4:
            raise ValueError("manual rectangle requires x1, y1, x2, y2")
        if all(value is None or value == "" for value in values):
            return None
        if any(value is None or value == "" for value in values):
            raise ValueError("manual rectangle requires all four coordinates x1, y1, x2, y2")
        numeric: list[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("manual rectangle coordinates must be numbers")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("manual rectangle coordinates must be finite")
            numeric.append(number)
        box = canonicalize_box(
            (numeric[0], numeric[1], numeric[2], numeric[3]),
            self.state.image_info.width, self.state.image_info.height,
        )
        if box is None:
            raise ValueError("manual rectangle is degenerate or fully outside the image")
        return Selection(kind="manual", id=f"manual_{self.state.run_id}_000", box=box)

    def redact_and_verify(
        self,
        region_ids: Sequence[str] | None = None,
        line_ids: Sequence[str] | None = None,
        manual_box: Sequence[Any] | None = None,
    ) -> StepResult:
        if self.state.image_rgb is None or self.state.image_info is None:
            return StepResult(False, "error", "**Selection error:** upload an image first.")
        # Any attempted redaction invalidates the previous pending download first.
        self._clear_redaction_outputs()
        try:
            choices: list[Selection] = []
            seen: set[tuple[str, str]] = set()
            for token in region_ids or ():
                selection = self._parse_choice_token(token, kind="region", records=self.state.regions)
                key = (selection.kind, selection.id)
                if key in seen:
                    raise ValueError("duplicate selection ID")
                seen.add(key)
                choices.append(selection)
            lines = self.current_lines()
            for token in line_ids or ():
                selection = self._parse_choice_token(token, kind="line", records=lines)
                key = (selection.kind, selection.id)
                if key in seen:
                    raise ValueError("duplicate selection ID")
                seen.add(key)
                choices.append(selection)
            manual = self._manual_selection(manual_box)
            if manual is not None:
                key = (manual.kind, manual.id)
                if key in seen:
                    raise ValueError("duplicate selection ID")
                seen.add(key)
                choices.append(manual)
            if not choices:
                raise ValueError("select at least one region, line, or manual rectangle before masking")
            margin_px, margin_source = self.components.margin()
            if type(margin_px) is not int or margin_px < 0:
                raise ValueError(f"invalid redaction margin {margin_px!r}")
            size = (self.state.image_info.width, self.state.image_info.height)
            resolved = self.components.resolve_selections(
                tuple(choices), run_id=self.state.run_id, current_run_id=self.state.run_id,
                regions=self.state.regions, lines=lines, size=size,
            )
            if not isinstance(resolved, (tuple, list)) or not resolved:
                raise ValueError("no resolved selections")
            resolved = tuple(resolved)
            masked = self.components.redact(
                self.state.image_rgb, resolved, margin_px=margin_px,
                color_rgb=self.settings.mask_color_rgb,
            )
            if not isinstance(masked, RedactionResult):
                raise TypeError("redaction component did not return RedactionResult")
            if masked.image_rgb.shape != self.state.image_rgb.shape or masked.image_rgb.dtype != np.uint8:
                raise ValueError("redacted image has wrong shape or dtype")
            payload = self.components.export_png(masked.image_rgb)
            if not isinstance(payload, (bytes, bytearray)) or not payload:
                raise ValueError("PNG export returned no bytes")
            payload = bytes(payload)
            # Verify the exact download bytes decode to the masked pixels.
            decoded, decoded_info = self.components.load_visible(payload)
            if decoded.shape != masked.image_rgb.shape or not np.array_equal(decoded, masked.image_rgb):
                raise ValueError("exported PNG does not decode to the redacted pixels")
            if decoded_info.exif_orientation not in (None, 1):
                raise ValueError("exported PNG unexpectedly carries EXIF orientation")
        except Exception as exc:
            self._clear_redaction_outputs()
            return StepResult(
                False, "error",
                f"**Selection/redaction/export error:** {type(exc).__name__}: {exc}",
            )

        # Write the exact encoder bytes to a neutral, per-session file name.
        self._export_counter += 1
        export_name = f"blackglass_redacted_{self.state.run_id}_{self._export_counter:03d}.png"
        export_path = self.temp_dir / export_name
        try:
            with export_path.open("xb") as stream:
                stream.write(payload)
        except OSError as exc:
            self._clear_redaction_outputs()
            return StepResult(False, "error", f"**Export error:** cannot store PNG: {exc}")

        self.state.redaction = masked
        self.state.redacted_rgb = masked.image_rgb.copy()
        self.state.margin_px = margin_px
        self.state.margin_provenance = margin_source
        self.state.export_bytes = payload
        self.state.export_path = str(export_path)

        # Targets for runtime OCR verification: selected TextLine objects preserve original
        # OCR text; regions/manual use original-crop OCR (Berra's verify_redaction contract).
        line_lookup = {line.id: line for line in lines}
        targets = [line_lookup[c.id] if c.kind == "line" else c for c in resolved]
        verification: VerificationResult | None = None
        verification_error = ""
        try:
            verification = self.components.verify_redaction(
                self.state.image_rgb, payload, targets, config=self.components.ocr_config()
            )
            if not isinstance(verification, VerificationResult):
                raise TypeError("verification component did not return VerificationResult")
        except Exception as exc:
            verification = None
            verification_error = f"{type(exc).__name__}: {exc}"
        self.state.verification = verification
        self.state.verification_error = verification_error

        status = "ok"
        notes: list[str] = [
            f"Masked {len(resolved)} selection(s), margin {margin_px} px ({margin_source}); "
            f"exported {len(payload)} bytes to {export_name}."
        ]
        if masked.warnings:
            notes.append("Redaction warnings: " + ", ".join(masked.warnings))
        if verification_error:
            status = "partial"
            notes.append(f"Re-OCR verification unavailable/error: {verification_error}")
        elif verification is not None and verification.status != "ok":
            status = "partial"
            notes.append(
                f"Re-OCR verification status is {verification.status}; review required"
                + (f" (warnings: {', '.join(str(w) for w in verification.warnings)})" if verification.warnings else "")
                + "."
            )
        elif verification is not None:
            positives = [r for r in verification.per_target if r.get("readable") is True]
            unknowns = [r for r in verification.per_target if r.get("readable") is None]
            if positives:
                status = "partial"
                notes.append(
                    "Re-OCR still reads or matches at least one selected target under the "
                    "current rule (masked-crop CER <= 0.2 or any target token in full-image "
                    "OCR, including another line); review the masked result and per-target "
                    "evidence."
                )
            elif unknowns:
                status = "partial"
                notes.append("Some target checks are unknown; verification is incomplete.")
            else:
                notes.append(
                    "Re-OCR did not flag any selected target as readable under the current rule."
                )
        return StepResult(
            True, status, " ".join(notes),
            {
                "redaction": masked,
                "verification": verification,
                "export_path": str(export_path),
                "export_bytes": payload,
                "margin_px": margin_px,
                "margin_source": margin_source,
            },
        )


# --- Gradio presentation layer ---------------------------------------------------------------

def _ui_state_view(
    session: ReviewSession, message: str, *,
    selected_regions: Sequence[str] | None = None,
    selected_lines: Sequence[str] | None = None,
) -> tuple[Any, ...]:
    """Build the fixed output tuple used by the Gradio event handlers."""
    import gradio as gr

    state = session.state
    has_image = state.image_rgb is not None
    has_regions = bool(state.regions)
    export_path = state.export_path
    upload_md = message
    if has_image and state.image_info is not None:
        info = state.image_info
        orientation = "none" if info.exif_orientation is None else str(info.exif_orientation)
        upload_md = (
            f"{message}\n\n**Loaded image:** {info.format} {info.width}×{info.height} px "
            f"(EXIF orientation {orientation}; canonical EXIF-oriented RGB). "
            f"Current mode: `{state.mode}`, backend: `{state.backend}`, OCR mode: `{state.ocr_mode}`."
        )
    return (
        session,
        upload_md,
        format_score(state.score, state.score_provenance),
        state.overlay_rgb,
        state.redacted_rgb,
        gr.update(choices=session.region_choices(), value=list(selected_regions or ())),
        gr.update(choices=session.line_choices(), value=list(selected_lines or ())),
        format_verification(state.verification, state.verification_error),
        "",
        gr.update(interactive=has_image),
        gr.update(interactive=has_image and has_regions),
        gr.update(interactive=has_image),
        gr.update(value=export_path, interactive=bool(export_path)),
        gr.update(value=None),
        gr.update(value=None),
        gr.update(value=None),
        gr.update(value=None),
    )


def build_app(components: Components | None = None, settings: AppSettings | None = None):
    """Build the single local Gradio Blocks page (no server launch, no model loading)."""
    import gradio as gr

    components = components or Components()
    settings = settings or AppSettings()

    def get_session(state: Any) -> ReviewSession:
        if isinstance(state, ReviewSession):
            return state
        return ReviewSession(components, settings)

    with gr.Blocks(
        title="BLACKGLASS – Local Image Privacy Review",
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# BLACKGLASS – Local Image Privacy Review\n"
            "Local prototype for COMP 4360. Upload a **PNG or JPEG**, detect screens/paper "
            "documents (or use the screenshot bypass), read text with Tesseract 5, select "
            "regions/lines or a **canonical-pixel manual rectangle**, apply an **opaque mask**, "
            "re-check OCR and download a new metadata-free PNG.\n\n"
            "**Scope:** reviewed selection only (no automatic sensitive-text classifier). "
            "The PNG steganalysis preview screens the tested synthetic LSB-replacement protocol "
            "on supported original 8-bit RGB PNG bytes only; it is not a generic hidden-data "
            "detector or a privacy guarantee. Nothing is sent to remote services.\n\n"
            "**Interactive check** uses your selections and OCR references (60 s per call). "
            "E3 uses reviewed references and a 900 s limit. The yolo-solo option uses the "
            "rebuilt model that E3 was run with."
        )
        session_state = gr.State(
            None,
            delete_callback=lambda value: value.cleanup() if isinstance(value, ReviewSession) else None,
        )

        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(
                    label="Upload PNG or JPEG",
                    file_types=[".png", ".jpg", ".jpeg"],
                    type="filepath",
                    file_count="single",
                )
                upload_md = gr.Markdown("")
                score_md = gr.Markdown(format_score(None))
            with gr.Column(scale=1):
                mode = gr.Radio(
                    choices=["photo", "screenshot"], value="photo",
                    label="Input mode (screenshot bypasses detection)",
                )
                backend = gr.Radio(
                    choices=["classical", "yolo", "yolo-solo"], value=_default_backend(),
                    label="Photo detector backend (ignored for screenshots)",
                )
                ocr_mode = gr.Dropdown(
                    choices=list(OCR_MODES), value="raw",
                    label="OCR preprocessing (cumulative; raw/gray_scale2x/clahe/adaptive)",
                )
                detect_btn = gr.Button("1. Detect regions", interactive=False)
                ocr_btn = gr.Button("2. Run OCR", interactive=False)
                status_md = gr.Markdown("")

        with gr.Row():
            overlay_img = gr.Image(
                label="Original + detection/OCR overlay", type="numpy",
                format="png", interactive=False, buttons=[],
            )
            redacted_img = gr.Image(
                label="Redacted preview (opaque mask)", type="numpy",
                format="png", interactive=False, buttons=[],
            )

        with gr.Row():
            region_box = gr.CheckboxGroup(choices=[], label="Select detected region(s)")
            line_box = gr.CheckboxGroup(choices=[], label="Select OCR text line(s)")
        gr.Markdown(
            "**Manual rectangle fallback:** canonical original-image pixels (x1, y1, x2, y2), "
            "top-left origin, half-open; integer bounds are clipped once to the image. "
            "Leave all four blank to use only regions/lines."
        )
        with gr.Row():
            mx1 = gr.Number(label="Manual x1", precision=0, value=None)
            my1 = gr.Number(label="Manual y1", precision=0, value=None)
            mx2 = gr.Number(label="Manual x2", precision=0, value=None)
            my2 = gr.Number(label="Manual y2", precision=0, value=None)

        with gr.Row():
            redact_btn = gr.Button(
                "3. Apply opaque mask, re-OCR check and prepare PNG", interactive=False,
                variant="primary",
            )
            download_btn = gr.DownloadButton(
                "Download redacted PNG", value=None, interactive=False,
            )

        reocr_md = gr.Markdown("")
        gr.Markdown(
            "**Interpretation limits:** re-OCR is an OCR check on the exact exported bytes. "
            f"{READABILITY_RULE_NOTE} A warning can therefore come from the same word (such as "
            "`No:`) appearing on another unmasked line. A negative reading cannot prove that "
            "all sensitive content is gone. PNG score labels apply only to the tested synthetic "
            "LSB protocol and only to the original upload; unsupported/error/uncalibrated "
            "scores are never reported as clean."
        )

        ALL_OUTPUTS = [
            session_state, upload_md, score_md, overlay_img, redacted_img,
            region_box, line_box, reocr_md, status_md,
            detect_btn, ocr_btn, redact_btn, download_btn,
            mx1, my1, mx2, my2,
        ]

        def on_upload(file_path: Any, state: Any):
            session = get_session(state)
            result = session.upload_file(file_path)
            outputs = list(_ui_state_view(session, result.message))
            outputs[8] = result.message  # status line shows upload error/ok distinctly
            return tuple(outputs)

        def on_mode(mode_value: str, backend_value: str, ocr_value: str, state: Any):
            session = get_session(state)
            session.set_backend(backend_value)
            session.set_ocr_mode(ocr_value)
            result = session.set_mode(mode_value)
            outputs = list(_ui_state_view(session, result.message or ""))
            outputs[8] = result.message
            return tuple(outputs)

        def on_backend(backend_value: str, mode_value: str, ocr_value: str, state: Any):
            session = get_session(state)
            session.set_mode(mode_value)
            session.set_ocr_mode(ocr_value)
            result = session.set_backend(backend_value)
            outputs = list(_ui_state_view(session, result.message or ""))
            outputs[8] = result.message
            return tuple(outputs)

        def on_ocr_mode(ocr_value: str, mode_value: str, backend_value: str, state: Any):
            session = get_session(state)
            session.set_mode(mode_value)
            session.set_backend(backend_value)
            result = session.set_ocr_mode(ocr_value)
            outputs = list(_ui_state_view(session, result.message or ""))
            outputs[8] = result.message
            return tuple(outputs)

        def on_detect(mode_value: str, backend_value: str, state: Any):
            session = get_session(state)
            session.set_mode(mode_value)
            session.set_backend(backend_value)
            result = session.detect()
            outputs = list(_ui_state_view(session, ""))
            outputs[8] = result.message
            if session.state.ocr_result is not None:
                outputs[7] = format_ocr(session.state.ocr_result)  # normally empty after detect
            return tuple(outputs)

        def on_ocr(ocr_value: str, state: Any):
            session = get_session(state)
            session.set_ocr_mode(ocr_value)
            result = session.run_ocr()
            outputs = list(_ui_state_view(session, ""))
            if session.state.ocr_result is not None:
                outputs[7] = format_ocr(session.state.ocr_result)
            if not result.ok:
                outputs[7] = format_ocr(session.state.ocr_result) or result.message
            outputs[8] = result.message
            return tuple(outputs)

        def on_redact(
            region_values: Any, line_values: Any,
            x1: Any, y1: Any, x2: Any, y2: Any, state: Any,
        ):
            session = get_session(state)
            result = session.redact_and_verify(
                region_values or [], line_values or [], (x1, y1, x2, y2)
            )
            # Keep the selection visible so the reviewer can extend it after a warning.
            outputs = list(_ui_state_view(
                session, "", selected_regions=region_values or [], selected_lines=line_values or [],
            ))
            outputs[7] = format_verification(session.state.verification, session.state.verification_error)
            outputs[8] = result.message
            outputs[13:17] = [gr.update(value=value) for value in (x1, y1, x2, y2)]
            return tuple(outputs)

        def on_selection_change(region_values: Any, line_values: Any, state: Any):
            session = get_session(state)
            session.invalidate_selection()
            message = "Selection changed; previous PNG export and verification were invalidated."
            outputs = list(_ui_state_view(
                session, message,
                selected_regions=region_values or [],
                selected_lines=line_values or [],
            ))
            outputs[8] = message
            return tuple(outputs)

        def on_manual_change(
            x1: Any, y1: Any, x2: Any, y2: Any,
            region_values: Any, line_values: Any, state: Any,
        ):
            session = get_session(state)
            session.invalidate_selection()
            message = "Manual rectangle changed; previous PNG export and verification were invalidated."
            outputs = list(_ui_state_view(
                session, message,
                selected_regions=region_values or [],
                selected_lines=line_values or [],
            ))
            outputs[8] = message
            outputs[13:17] = [gr.update(value=value) for value in (x1, y1, x2, y2)]
            return tuple(outputs)

        upload.change(on_upload, inputs=[upload, session_state], outputs=ALL_OUTPUTS)
        # `.input` fires only for user edits. `.change` would also fire when a handler resets a
        # widget, and the finished export would then be discarded as if the user had edited it.
        mode.input(on_mode, inputs=[mode, backend, ocr_mode, session_state], outputs=ALL_OUTPUTS)
        backend.input(on_backend, inputs=[backend, mode, ocr_mode, session_state], outputs=ALL_OUTPUTS)
        ocr_mode.input(on_ocr_mode, inputs=[ocr_mode, mode, backend, session_state], outputs=ALL_OUTPUTS)
        region_box.input(
            on_selection_change,
            inputs=[region_box, line_box, session_state],
            outputs=ALL_OUTPUTS,
        )
        line_box.input(
            on_selection_change,
            inputs=[region_box, line_box, session_state],
            outputs=ALL_OUTPUTS,
        )
        for coordinate in (mx1, my1, mx2, my2):
            coordinate.input(
                on_manual_change,
                inputs=[mx1, my1, mx2, my2, region_box, line_box, session_state],
                outputs=ALL_OUTPUTS,
            )
        detect_btn.click(on_detect, inputs=[mode, backend, session_state], outputs=ALL_OUTPUTS)
        ocr_btn.click(on_ocr, inputs=[ocr_mode, session_state], outputs=ALL_OUTPUTS)
        redact_btn.click(
            on_redact,
            inputs=[region_box, line_box, mx1, my1, mx2, my2, session_state],
            outputs=ALL_OUTPUTS,
        )
    return demo


def launch_app(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    components: Components | None = None,
    settings: AppSettings | None = None,
):
    """Launch the local-only Gradio page (loopback only, no public share, no analytics)."""
    if not _is_loopback(server_name):
        raise ValueError("BLACKGLASS must bind to a loopback address (127.0.0.1/localhost/::1)")
    settings = settings or AppSettings(host=server_name, port=server_port)
    demo = build_app(components=components, settings=settings)
    SESSION_ROOT.mkdir(parents=True, exist_ok=True)
    return demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=False,
        inbrowser=False,
        quiet=False,
        allowed_paths=[str(SESSION_ROOT)],
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m blackglass.app")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host only (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    if not _is_loopback(args.host):
        parser.error("local-only app: --host must be a loopback address")
    launch_app(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
