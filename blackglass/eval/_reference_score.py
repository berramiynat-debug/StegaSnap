"""Reference even/odd histogram-pair score for E4 pipeline dry-runs only (not reportable).

Implemented in Phase 3 (docs/oguz/SPEC.md section 5.2). Final results use Caglar's
`blackglass.steganalysis.score:score_png`.
"""

from __future__ import annotations

from pathlib import Path
from statistics import mean

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from blackglass.stego.fixtures import IMAGE_ERRORS

SCORER_ID = "reference (dry-run, not reportable)"


def score_array(arr: NDArray[np.uint8]) -> float:
    """Return the mean normalized even/odd histogram imbalance across RGB."""
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8 or not arr.size:
        raise ValueError("expected a nonempty H x W x 3 uint8 RGB array")

    imbalances = []
    for channel in range(3):
        values = arr[:, :, channel].ravel()
        histogram = np.bincount(values, minlength=256)
        imbalances.append(int(np.abs(histogram[::2] - histogram[1::2]).sum()) / values.size)
    return mean(imbalances)


def score_png(path: str | Path) -> float | None:
    """Decode and score an 8-bit RGB PNG, or return None for unsupported inputs."""
    try:
        with Path(path).open("rb") as stream, Image.open(stream) as image:
            if image.format != "PNG" or image.mode != "RGB":
                return None
            # Pillow also exposes 16-bit truecolor PNGs as RGB after downsampling.
            stream.seek(24)  # Bit depth in the PNG's required first IHDR chunk.
            if stream.read(1) != b"\x08":
                return None
            return score_array(np.asarray(image))
    except IMAGE_ERRORS:
        return None
