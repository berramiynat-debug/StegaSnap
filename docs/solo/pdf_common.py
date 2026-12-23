"""Shared drawing helpers for the report and the slides (ReportLab 4.4.9, Windows fonts)."""
import json
import os
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIGURES = HERE / "figures"
_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
for _name, _file in (("Body", "calibri"), ("Strong", "calibrib"), ("Serif", "georgia")):
    pdfmetrics.registerFont(TTFont(_name, str(_fonts / (_file + ".ttf"))))
INK, SEA, DIM, RED = "#102938", "#006C69", "#465E69", "#A33F23"
MINT, PALE, WHITE = "#9BE3D2", "#E9F2F1", "#FFFFFF"
TEAM = "Berra Senem Mıynat, Cemre Karabulut, Çağlar Mesci, Deniz Şafak and Hüseyin Oğuz Çetin"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def cover():
    """Confirmed title page facts. cover.local.json is ignored by Git because it holds student IDs."""
    local = HERE / "cover.local.json"
    data = json.loads((local if local.is_file() else HERE / "cover.json").read_text(encoding="utf-8"))
    data["confirmed"] = bool(data["group"] and data["submission_date"] and data["students"]
                             and all(s["name"] and s["id"] for s in data["students"]))
    return data


def e3_result(split):
    """Frozen E3 v3 selection plus the metrics it points to, or None while no result exists."""
    selection = ROOT / "configs/validation-selected/e3_solo_v3.json"
    metrics = HERE / f"e3-{'validation' if split == 'val' else 'test'}" / "metrics.json"
    if not selection.is_file() or not metrics.is_file():
        return None
    chosen = json.loads(selection.read_text(encoding="utf-8"))
    result = json.loads(metrics.read_text(encoding="utf-8"))
    assert result["complete"] and result["split"] == split and result["margin_px"] == chosen["margin_px"]
    return dict(result, trials=chosen["trials"])


class Page:
    """Top-down coordinates on one canvas. Overflowing text raises instead of being clipped."""

    def __init__(self, path, size, title):
        self.w, self.h = size
        self.pdf = Canvas(str(path), pagesize=size, pageCompression=1, invariant=1)
        self.pdf.setTitle(title)
        self.pdf.setAuthor(TEAM)

    def text(self, x, top, string, size=11.7, font="Body", color=INK, width=None, leading=1.25):
        lines = simpleSplit(string, font, size, width) if width else [string]
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        for line in lines:
            if x + pdfmetrics.stringWidth(line, font, size) > self.w - 18 or top + size > self.h - 12:
                raise ValueError((self.pdf.getPageNumber(), top, line))
            self.pdf.drawString(x, self.h - top - size, line)
            top += size * leading
        return top

    def picture(self, path, x, y, w, h, frame=None):
        image = ImageReader(str(path))
        a, b = image.getSize()
        k = min(w / a, h / b)
        left, bottom = x + (w - a * k) / 2, self.h - y - h + (h - b * k) / 2
        self.pdf.drawImage(image, left, bottom, a * k, b * k)
        if frame:
            self.pdf.setStrokeColor(HexColor(frame))
            self.pdf.rect(left, bottom, a * k, b * k, stroke=1, fill=0)

    def box(self, x, y, w, h, fill, radius=0):
        self.pdf.setFillColor(HexColor(fill))
        self.pdf.roundRect(x, self.h - y - h, w, h, radius, stroke=0, fill=1)

    def table(self, rows, x, y, widths, size=11.3, step=23):
        for i, row in enumerate(rows):
            left = x
            for j, item in enumerate(row):
                font = "Strong" if i == 0 or j == 0 else "Body"
                if pdfmetrics.stringWidth(item, font, size) > widths[j] - 3:
                    raise ValueError((item, widths[j]))
                self.text(left, y, item, size, font, SEA if i == 0 else INK)
                left += widths[j]
            y += step
        return y
