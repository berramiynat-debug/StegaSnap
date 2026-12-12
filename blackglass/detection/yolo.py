"""YOLO11n screen and paper-document detector conforming to BG-C1 (Cemre)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from blackglass.detection.types import CLASSES, Region, canonicalize_box

DEFAULT_WEIGHTS = Path("weights/yolo11n_blackglass.pt")
DEFAULT_CONF = 0.25


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_ultralytics() -> Any:
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for YOLO11n inference/training. "
            "Install it in your environment (see configs/yolo_train.yaml)."
        ) from exc
    return YOLO


def load_canonical_rgb(image_or_path: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Decode/validate input into canonical H x W x 3 uint8 RGB array (BG-C1 §3)."""
    if isinstance(image_or_path, np.ndarray):
        if image_or_path.ndim != 3 or image_or_path.shape[2] != 3:
            raise ValueError(
                f"Expected H x W x 3 RGB numpy array, got shape {image_or_path.shape}"
            )
        if image_or_path.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB numpy array, got dtype {image_or_path.dtype}"
            )
        return image_or_path

    if isinstance(image_or_path, (str, Path)):
        path = Path(image_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as img:
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode not in ("RGB", "L"):
                if transposed.mode in ("RGBA", "LA", "P"):
                    raise ValueError(
                        f"Unsupported alpha/palette image mode {transposed.mode!r} for {path}; "
                        "convert explicitly before calling detector."
                    )
            rgb = transposed.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)

    if isinstance(image_or_path, Image.Image):
        transposed = ImageOps.exif_transpose(image_or_path)
        if transposed.mode in ("RGBA", "LA", "P"):
            raise ValueError(
                f"Unsupported alpha/palette PIL image mode {transposed.mode!r}; "
                "convert explicitly before calling detector."
            )
        return np.asarray(transposed.convert("RGB"), dtype=np.uint8)

    raise TypeError(f"Unsupported image input type: {type(image_or_path).__name__}")


class YoloDetector:
    """Lazy-loading local YOLO11n detector (CPU default, no hidden downloads)."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        conf: float = DEFAULT_CONF,
        iou: float = 0.50,
        device: str = "cpu",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {self.weights_path}. "
                "No hidden download is permitted during inference. "
                "Train on Colab GPU using configs/yolo_train.yaml or place the local checkpoint."
            )
        if not self.weights_path.is_file() or self.weights_path.stat().st_size == 0:
            raise ValueError(f"YOLO weights file is empty or invalid: {self.weights_path}")
        YOLO = _import_ultralytics()
        try:
            self._model = YOLO(str(self.weights_path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load YOLO weights from {self.weights_path}: {exc}"
            ) from exc
        return self._model

    def predict_regions(self, image_rgb: np.ndarray) -> list[Region]:
        """Run YOLO11n on canonical H x W x 3 uint8 RGB array and return sorted Regions.

        Note: Ultralytics expects BGR for numpy arrays, so we explicitly convert RGB -> BGR
        at the library boundary. Returned boxes from `results[0].boxes.xyxy` are already in
        original input-image pixel coordinates (do not double-unletterbox).
        """
        rgb = load_canonical_rgb(image_rgb)
        height, width = rgb.shape[:2]
        model = self._load()

        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        results = model.predict(
            source=bgr,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        return parse_ultralytics_results(results, width=width, height=height)

    def predict(self, image_or_path: str | Path | Image.Image | np.ndarray) -> list[Region]:
        """Accept path, PIL Image, or canonical RGB ndarray and return list[Region]."""
        rgb = load_canonical_rgb(image_or_path)
        return self.predict_regions(rgb)


def parse_ultralytics_results(results: Any, *, width: int, height: int) -> list[Region]:
    """Convert raw Ultralytics prediction output to validated, deterministically sorted Regions."""
    if not results:
        return []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return []

    xyxy_list = boxes.xyxy.tolist()
    if not xyxy_list:
        return []
    cls_list = boxes.cls.tolist()
    conf_list = boxes.conf.tolist()

    raw_items: list[tuple[tuple[int, int, int, int], str, float]] = []
    for coords, cls_raw, score in zip(xyxy_list, cls_list, conf_list):
        class_id = int(cls_raw)
        if class_id not in range(len(CLASSES)):
            raise ValueError(
                f"Model emitted unexpected class_id {class_id}; expected 0..{len(CLASSES) - 1}"
            )
        canon = canonicalize_box(
            (float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])),
            width=width,
            height=height,
        )
        if canon is None:
            continue
        conf_val = float(score)
        raw_items.append((canon, CLASSES[class_id], conf_val))

    # Deterministic order: descending confidence, then label, then canonical box coordinates
    raw_items.sort(key=lambda item: (-item[2], item[1], item[0]))
    return [
        Region(id=f"yolo_{idx:03d}", box=box, label=label, confidence=conf)
        for idx, (box, label, conf) in enumerate(raw_items)
    ]


def detect(
    image_rgb: str | Path | Image.Image | np.ndarray,
    *,
    backend: str = "yolo",
    config: dict[str, Any] | None = None,
) -> list[Region]:
    """BG-C1 public detect entry point for Cemre's YOLO backend."""
    if backend != "yolo":
        raise ValueError(
            f"Unsupported backend {backend!r} in blackglass.detection.yolo:detect; expected 'yolo'."
        )
    cfg = config or {}
    detector = YoloDetector(
        weights_path=cfg.get("weights", DEFAULT_WEIGHTS),
        conf=float(cfg.get("conf", DEFAULT_CONF)),
        iou=float(cfg.get("iou", 0.50)),
        device=str(cfg.get("device", "cpu")),
    )
    return detector.predict(image_rgb)
