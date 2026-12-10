"""YOLO11n screen and paper-document detector (Cemre)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from blackglass.detection.types import CLASSES, Detection

DEFAULT_WEIGHTS = Path("weights/yolo11n_blackglass.pt")
DEFAULT_CONF = 0.25


def _import_ultralytics() -> Any:
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for YOLO11n inference/training. "
            "Install it in your environment (see requirements.txt)."
        ) from exc
    return YOLO


class YoloDetector:
    """Wrapper around fine-tuned YOLO11n running on CPU by default."""

    def __init__(
        self,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        conf: float = DEFAULT_CONF,
        device: str = "cpu",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf = float(conf)
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {self.weights_path}. "
                "Train on Colab GPU using configs/yolo_train.yaml or download weights."
            )
        YOLO = _import_ultralytics()
        self._model = YOLO(str(self.weights_path))
        return self._model

    def predict(self, image_or_path: str | Path | Image.Image) -> list[Detection]:
        """Run YOLO11n inference on an image path or PIL Image (EXIF-transposed)."""
        model = self._load()
        if isinstance(image_or_path, (str, Path)):
            with Image.open(image_or_path) as img:
                pil_img = ImageOps.exif_transpose(img).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(image_or_path).convert("RGB")

        results = model.predict(
            source=pil_img,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy_list = boxes.xyxy.tolist()
        cls_list = boxes.cls.tolist()
        conf_list = boxes.conf.tolist()
        for coords, cls_raw, score in zip(xyxy_list, cls_list, conf_list):
            class_id = int(cls_raw)
            if class_id not in range(len(CLASSES)):
                continue
            x1, y1, x2, y2 = (float(c) for c in coords)
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_name=CLASSES[class_id],
                    class_id=class_id,
                    confidence=float(score),
                )
            )
        return detections


def detect(
    image_or_path: str | Path | Image.Image,
    weights_path: str | Path = DEFAULT_WEIGHTS,
    conf: float = DEFAULT_CONF,
    device: str = "cpu",
) -> list[Detection]:
    """Convenience functional interface for single-image YOLO11n detection."""
    return YoloDetector(weights_path=weights_path, conf=conf, device=device).predict(image_or_path)
