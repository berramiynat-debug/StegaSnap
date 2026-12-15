"""Offline CPU demo using a fictional screen. Run from repo root, see the handoff."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from blackglass import ocr, redaction
from blackglass.contracts import OCRStatus, Selection


def main():
    if not ocr.readiness()["ready"]:
        raise SystemExit("Tesseract 5 tur+eng required")
    scene = Image.new("RGB", (720, 160), "white")
    ImageDraw.Draw(scene).text((34, 43), "DEMO 42816", font=ImageFont.load_default(size=56), fill="black")
    rgb = np.array(scene)
    region = ocr.full_image_region(rgb)
    result = ocr.ocr(rgb, [region], preprocessing="raw", config={})
    if result.status != OCRStatus.OK or not result.lines:
        raise SystemExit("No usable original OCR line")
    line = result.lines[0]
    selections = [Selection("line", line.id, line.box),
                  Selection("region", region.id, region.box),
                  Selection("manual", "box1", (20, 26, 690, 139))]
    directory = Path("outputs/berra-demo")
    directory.mkdir(parents=True, exist_ok=True)
    folder = directory / "fictional"
    count = 1
    while folder.exists():
        folder = directory / f"fictional-{count}"
        count += 1
    folder.mkdir()
    for item in selections:
        choices = redaction.resolve_selections(
            [item], run_id="demo", current_run_id="demo", regions=[region],
            lines=result.lines, size=scene.size)
        masked = redaction.redact(rgb, choices, margin_px=2)
        path = folder / f"{item.kind}.png"
        path.write_bytes(redaction.export_png(masked.image_rgb))
        data = path.read_bytes()
        check = redaction.verify_redaction(rgb, data, [line] if item.kind == "line" else choices)
        panel = Image.new("RGB", (1450, 160), "#668099")
        panel.paste(scene)
        panel.paste(Image.fromarray(redaction.decode_export(data)), (730, 0))
        panel.save(folder / f"{item.kind}-comparison.png")
        print(path, check.status, [(r["mode"], r["readable"]) for r in check.per_target])
        if check.status != "ok":
            raise SystemExit("Incomplete verification. Review OCR readiness and baseline.")


if __name__ == "__main__":
    main()
