"""Reference even/odd histogram-pair score for E4 pipeline dry-runs."""

from __future__ import annotations

from io import BytesIO
from statistics import mean

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.contracts import ScoreResult, ScoreStatus, is_flagged
from blackglass.stego.fixtures import PNG_SIGNATURE, _png_structure

SCORER_ID = "reference (dry-run, not reportable)"


def score_array(arr: NDArray[np.uint8]) -> float:
    """Return the mean normalized even/odd histogram imbalance across RGB."""
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or not arr.size:
        raise ValueError("expected a nonempty H x W x 3 uint8 RGB array")

    imbalances = []
    for channel in range(3):
        values = arr[:, :, channel].ravel()
        histogram = np.bincount(values, minlength=256).astype(np.int64)
        imbalances.append(int(np.abs(histogram[::2] - histogram[1::2]).sum()) / values.size)
    return mean(imbalances)


def score_png(raw_bytes: bytes, *, threshold: float | None = None) -> ScoreResult:
    """Score the stored RGB pixels using the BG-C1 result contract."""
    try:
        if not raw_bytes.startswith(PNG_SIGNATURE):
            return ScoreResult(ScoreStatus.UNSUPPORTED, threshold=threshold, reason="expected PNG bytes")
        depth, color, chunks = _png_structure(raw_bytes)
        if (depth, color) != (8, 2) or {b"tRNS", b"acTL"} & chunks:
            return ScoreResult(
                ScoreStatus.UNSUPPORTED, threshold=threshold,
                reason="expected 8-bit truecolor RGB PNG without transparency or animation",
            )
        with Image.open(BytesIO(raw_bytes)) as image:
            if image.mode != "RGB":
                raise ValueError("decoded PNG pixels must be RGB")
            score = score_array(np.asarray(image))
        if threshold is None:
            return ScoreResult(ScoreStatus.NOT_CALIBRATED, score=score)
        return ScoreResult(ScoreStatus.OK, score=score, threshold=threshold,
                           flagged=is_flagged(score, threshold))
    except Exception as exc:
        return ScoreResult(ScoreStatus.ERROR, threshold=threshold, reason=str(exc) or type(exc).__name__)
