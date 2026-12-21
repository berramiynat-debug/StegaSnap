#!/usr/bin/env python3
"""Generate classical DIP method figures from a real validation photo using the frozen config.

Run from the repository root:
    python docs/deniz/make_method_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from blackglass.detection.classical import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    detect_with_intermediates,
    resolve_config,
)
from blackglass.detection.labels import load_yolo_boxes  # noqa: E402
from blackglass.eval.e1 import compute_iou  # noqa: E402
from blackglass.imaging import load_visible_file  # noqa: E402

VAL_PHOTO = ROOT / "data" / "raw" / "photos" / "student_form_007__oguz__01.JPG"
VAL_LABEL = ROOT / "data" / "labels" / "student_form_007__oguz__01.txt"


def main() -> int:
    if not VAL_PHOTO.is_file():
        raise FileNotFoundError(
            f"Missing validation photo {VAL_PHOTO}. Stage team val photos under data/raw/photos/."
        )
    out_dir = ROOT / "docs" / "deniz" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = resolve_config(ROOT / DEFAULT_CONFIG_PATH)
    rgb, info = load_visible_file(VAL_PHOTO, allow_heif=True)
    regions, stages, _ = detect_with_intermediates(rgb, config=cfg)

    gt_boxes = load_yolo_boxes(VAL_LABEL, info.width, info.height) if VAL_LABEL.is_file() else []
    iou_str = ""
    if regions and gt_boxes:
        iou = compute_iou(regions[0].box, gt_boxes[0].box)
        iou_str = f" | IoU={iou:.3f}"

    # Render a thick, print-legible overlay copy (green = GT, blue = classical prediction)
    thick_overlay = rgb.copy()
    thickness = max(6, min(info.width, info.height) // 160)
    for gt in gt_boxes:
        x1, y1, x2, y2 = gt.box
        cv2.rectangle(thick_overlay, (x1, y1), (x2 - 1, y2 - 1), (34, 197, 94), thickness)
    for reg in regions:
        x1, y1, x2, y2 = reg.box
        cv2.rectangle(thick_overlay, (x1, y1), (x2 - 1, y2 - 1), (37, 99, 235), thickness)

    # Dilate edges/closed slightly only for downscaled display legibility in the 2x3 overview
    disp_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges_vis = cv2.dilate(stages["edges"], disp_kernel, iterations=1)
    closed_vis = cv2.dilate(stages["closed"], disp_kernel, iterations=1)

    panels = [
        ("Original val photo (EXIF-oriented)", rgb),
        ("1. Grayscale (RGB2GRAY)", stages["gray"]),
        (f"2. Gaussian blur (k={cfg['gaussian_ksize']}, σ={cfg['gaussian_sigma']})", stages["smoothed"]),
        (f"3. Canny edges ({int(cfg['canny_low'])}/{int(cfg['canny_high'])})", edges_vis),
        (f"4. Morph. closing (k={cfg['close_ksize']}, iter={cfg['close_iterations']})", closed_vis),
        ("5. Prediction (blue) vs GT (green)", thick_overlay),
    ]
    figure = Figure(figsize=(13, 9), layout="constrained")
    axes = figure.subplots(2, 3)
    for axis, (title, image) in zip(axes.flat, panels):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title, fontsize=11)
        axis.set_axis_off()

    summary = [(r.id, r.box, r.label) for r in regions]
    figure.suptitle(
        f"Classical DIP pipeline — real val photo ({VAL_PHOTO.name}, split=val, frozen classical_detection.json){iou_str}\n"
        f"Detected: {summary}",
        fontsize=11,
    )
    FigureCanvasAgg(figure).print_figure(out_dir / "classical_stages.png", dpi=140)

    # Save a compact web/report-ready overlay PNG (max side 1280)
    overlay_pil = Image.fromarray(thick_overlay)
    overlay_pil.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    overlay_pil.save(out_dir / "overlay_val_real.png", optimize=True)

    print("wrote", out_dir / "classical_stages.png")
    print("wrote", out_dir / "overlay_val_real.png")
    print("regions", summary, iou_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
