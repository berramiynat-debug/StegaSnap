#!/usr/bin/env python3
"""Generate clearly labelled synthetic method figures for the Deniz handoff/report draft.

These are synthetic development illustrations (not collected photos, not experimental data).
Run from the repository root: python docs/deniz/make_method_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from blackglass.detection.classical import detect_with_intermediates  # noqa: E402


def synthetic_scene() -> np.ndarray:
    rgb = np.full((420, 640, 3), (118, 124, 132), dtype=np.uint8)
    # Screen-like dark quadrilateral (slightly skewed) with a saturated accent bar.
    screen = np.array([[70, 55], [300, 40], [330, 235], [95, 260]], dtype=np.int32)
    cv2.fillConvexPoly(rgb, screen, (24, 26, 31))
    cv2.rectangle(rgb, (115, 82), (285, 108), (37, 99, 235), -1)
    cv2.rectangle(rgb, (115, 130), (270, 142), (150, 156, 168), -1)
    cv2.rectangle(rgb, (115, 155), (255, 167), (150, 156, 168), -1)
    # Paper-like white quadrilateral with dark text-like rules.
    paper = np.array([[410, 150], [605, 165], [585, 385], [385, 360]], dtype=np.int32)
    cv2.fillConvexPoly(rgb, paper, (250, 250, 250))
    for y in (195, 230, 265, 300, 335):
        cv2.line(rgb, (430, y), (565, y + 10), (40, 40, 40), 4)
    return rgb


def main() -> int:
    out_dir = ROOT / "docs" / "deniz" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = synthetic_scene()
    regions, stages, _ = detect_with_intermediates(rgb)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = [
        ("Original synthetic scene", rgb),
        ("1. Grayscale (RGB2GRAY)", stages["gray"]),
        ("2. Gaussian smoothing", stages["smoothed"]),
        ("3. Canny edges", stages["edges"]),
        ("4. Morphological closing", stages["closed"]),
        ("5. Contours + candidates", stages["candidates"]),
    ]
    figure = Figure(figsize=(12, 8), layout="constrained")
    axes = figure.subplots(2, 3)
    for axis, (title, image) in zip(axes.flat, panels):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title)
        axis.set_axis_off()
    figure.suptitle(
        "Classical DIP pipeline - synthetic development illustration (not a real photo or result)\n"
        f"Detected: {[(r.id, r.box, r.label) for r in regions]}"
    )
    FigureCanvasAgg(figure).print_figure(out_dir / "classical_stages.png", dpi=120)
    # Also save the overlay copy (drawn on a separate RGB copy; original untouched).
    from PIL import Image

    Image.fromarray(stages["candidates"]).save(out_dir / "overlay_synthetic.png")
    print("wrote", out_dir / "classical_stages.png")
    print("regions", [(r.id, r.box, r.label) for r in regions])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
