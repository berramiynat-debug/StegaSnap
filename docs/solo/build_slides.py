"""Generate docs/solo/presentation.pdf from the checked-in evidence: python docs/solo/build_slides.py [--out PATH]"""
import argparse
import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth

from pdf_common import (DIM, FIGURES, HERE, INK, MINT, PALE, RED, ROOT, SEA, WHITE, Page, cover,
                        e3_result, load)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=HERE / "presentation.pdf")
args = parser.parse_args()
doc = Page(args.out, (960, 540), "BLACKGLASS | Presentation")
pdf, W, H, text, picture, box = doc.pdf, doc.w, doc.h, doc.text, doc.picture, doc.box
LEFT, WIDE = 54, 852

e1 = load("docs/cemre/e1-test/metrics.json")["detectors"]
e2 = load("docs/caglar/e2-test/metrics.json")
e4 = load("docs/oguz/e4_results/metrics_test.json")
rebuilt = load("configs/validation-selected/yolo_solo_v2.json")
shot = load("docs/solo/demo_screenshot.json")
private = shot["checks"]["private"]
fired = [o for o in private["observations"] if o["readable"]]
assert len(private["observations"]) == 14 and len(fired) == 6 and all(o["outside_only"] for o in fired)
timing = load("docs/solo/validation-timing.json")
facts = cover()
e3_val, e3_test = e3_result("val"), e3_result("test")
assert e4["pooled"]["confusion_matrix_list"] == [[24, 0], [30, 18]]


def slide(kicker, title, source):
    box(0, 0, W, 6, SEA)
    text(LEFT, 30, kicker.upper(), 12, "Strong", SEA)
    text(LEFT, 50, title, 30, "Serif", width=WIDE)
    text(LEFT, 508, source, 9.5, "Body", DIM)
    text(W - 78, 508, f"{pdf.getPageNumber():02}", 10, "Strong", SEA)


def note(string, x=LEFT, y=448, width=WIDE, color=SEA, size=18):
    text(x, y, string, size, "Strong", color, width)


def bars(rows, x, y, width, label=170, step=46, high=1.0, fmt="{:.2%}"):
    """Horizontal bars. Each row holds a label, a value, a color and an optional text override."""
    for name, value, color, *shown in rows:
        text(x, y + 6, name, 16, "Body", INK)
        full = width - label - 90
        box(x + label, y, full, 28, PALE, 3)
        if value:
            box(x + label, y, max(3, full * value / high), 28, color, 3)
        text(x + label + full + 10, y + 5, shown[0] if shown else fmt.format(value), 16, "Strong", INK)
        y += step
    return y


def arrow(x, y, length=22):
    pdf.setStrokeColor(HexColor(SEA))
    pdf.setLineWidth(2)
    pdf.line(x, H - y, x + length, H - y)
    pdf.line(x + length - 6, H - y + 5, x + length, H - y)
    pdf.line(x + length - 6, H - y - 5, x + length, H - y)
    pdf.setLineWidth(1)


# 1. Title
box(0, 0, W, H, INK)
text(LEFT, 48, "COMP 4360   /   IMAGE PROCESSING", 14, "Strong", MINT)
text(LEFT, 120, "BLACKGLASS", 66, "Strong", WHITE)
text(LEFT, 212, "What does your photo give away?", 27, "Serif", WHITE)
text(LEFT, 262, "Image privacy review before publication", 17, "Body", MINT)
text(LEFT, 400, "Presented by Çağlar Mesci", 17, "Strong", WHITE)
text(LEFT, 428, "Project team: " + " · ".join(s["name"] for s in facts["students"]), 13, "Body", MINT)
text(LEFT, 452, "   ·   ".join(filter(None, [facts["group"], facts["instructor"], facts["submission_date"]])), 13, "Body", MINT)
picture(FIGURES / "photo_yolo.png", 640, 60, 270, 330)
pdf.showPage()

# 2. Problem
slide("The problem", "A screen in the background is still readable",
      "Validation photo hr_table_008__oguz__01 with fictional content. BLACKGLASS project team (2026).")
picture(FIGURES / "photo_yolo.png", LEFT, 108, 300, 384)
y = 120
for title_, body in (("A phone photo", "The laptop is only part of the scene."),
                     ("13 staff records on it", "Names, e-mail addresses and phone numbers."),
                     ("Zoom in, and OCR reads them", "The app recognised 72 text lines in this photo."),
                     ("Our goal", "Find it, mask it, then check that the mask worked.")):
    text(400, y, title_, 21, "Strong", SEA)
    text(400, y + 27, body, 17, "Body", INK, 500)
    y += 82
pdf.showPage()

# 3. Pipeline and questions
slide("Approach", "Four stages, and one question for each",
      "BLACKGLASS project team (2026), proposal V6. Everything runs locally on the CPU.")
stages = (("Detect", "Contours or YOLO11n", "E1", "Which one finds\nmore screens?"),
          ("Read", "DIP steps + Tesseract", "E2", "Which step lowers\nOCR error?"),
          ("Mask", "Opaque box, new PNG", "E3", "Can OCR still\nread the text?"),
          ("Screen the PNG", "Histogram score", "E4", "Does it reveal\nhidden bits?"))
for i, (name, how, code, question) in enumerate(stages):
    x = LEFT + i * 217
    box(x, 130, 190, 118, SEA, 8)
    text(x + 16, 146, name, 22, "Strong", WHITE)
    text(x + 16, 184, how, 14.5, "Body", MINT, 165)
    box(x, 266, 190, 132, PALE, 8)
    text(x + 16, 280, code, 26, "Strong", SEA)
    for k, line in enumerate(question.split("\n")):
        text(x + 16, 322 + 22 * k, line, 17, "Body", INK)
    if i < 3:
        arrow(x + 193, 189)
note("Settings were chosen on validation images only. Each official test ran once.")
pdf.showPage()

# 4. Data
slide("Data", "196 images, and no capture group crosses a split",
      "dataset_manifest.csv, split_v1.json and data/labels. BLACKGLASS project team (2026).")
rows = [["", "Screens", "Printed pages", "Screenshots", "Groups"], ["Training", "112", "12", "18", "31"],
        ["Validation", "20", "4", "3", "6"], ["Test", "24", "0", "3", "6"]]
doc.table(rows, LEFT, 130, [150, 110, 140, 130, 90], 18, 42)
box(690, 122, 216, 170, PALE, 8)
text(706, 136, "Fictional people only", 17, "Strong", SEA)
text(706, 164, "Generated e-mails, HR tables, invoices, forms, badges and profiles, photographed by five people.", 15, "Body", INK, 188)
text(LEFT, 326, "Label the surface, not the content", 20, "Strong", SEA)
text(LEFT, 354, "Twelve test photos show a document, but on a laptop display. The camera sees a screen, so the label is “screen”.",
     17, "Body", INK, WIDE)
note("Consequence: the test set has no printed page. We make no claim about paper.", color=RED)
pdf.showPage()

# 5. Classical DIP
slide("Digital image processing", "The classical detector looks for four corners",
      "Figure: Deniz Şafak, classical_stages.png, validation photo. Edge detector: Canny (1986).")
picture(ROOT / "docs/deniz/figures/classical_stages.png", LEFT, 104, 540, 372)
y = 112
for name, why in (("Gaussian blur, 7 × 7, σ 1.5", "removes texture before edges"),
                  ("Canny, 70 / 180", "keeps strong and connected edges"),
                  ("Closing, 5 × 5, twice", "bridges gaps in the outline"),
                  ("Convex quadrilateral ≥ 2%", "drops small clutter"),
                  ("HSV statistics", "separates screen from paper")):
    text(622, y, name, 17, "Strong", SEA)
    text(622, y + 21, why, 15.5, "Body", INK, 290)
    y += 58
text(622, y + 12, "One hidden corner is enough to lose the screen.", 17, "Strong", RED, 280)
pdf.showPage()

# 6. YOLO
slide("Machine learning", "YOLO11n learns the screen instead of its outline",
      "Cemre Karabulut, E1 method. Losses: Zheng et al. (2020), Li et al. (2020). Model: Ultralytics (n.d.).")
for i, (name, body) in enumerate((("Backbone", "features at several scales"), ("Neck", "mixes detail and context"),
                                  ("Head", "class scores and box edges"))):
    x = LEFT + i * 290
    box(x, 112, 262, 78, SEA, 8)
    text(x + 16, 122, name, 20, "Strong", WHITE)
    text(x + 16, 152, body, 15.5, "Body", MINT)
    if i < 2:
        arrow(x + 265, 151)
text(LEFT, 214, "Three losses, three jobs", 20, "Strong", SEA)
doc.table([["Loss", "Weight", "What it corrects"], ["CIoU", "7.5", "overlap, center distance and aspect ratio of the box"],
           ["BCE", "0.5", "screen or printed document"], ["DFL", "1.5", "where exactly each box edge lies"]],
          LEFT, 246, [90, 80, 420], 17, 31)
box(690, 214, 216, 170, PALE, 8)
text(706, 226, "Training", 17, "Strong", SEA)
for k, line in enumerate(("124 photos, 640 px", "COCO-pretrained", "100 epochs, seed 42", "Local laptop GPU", "CPU inference at 0.70")):
    text(706, 252 + 24 * k, line, 15.5, "Body", INK)
note("Fine-tuning a small pretrained model fits a small dataset.")
pdf.showPage()

# 7. E1
c, y_ = e1["classical"]["overall"], e1["yolo"]["overall"]
slide("E1   Detection, official test", f"YOLO found {y_['tp']} of 24 screens, the classical detector {c['tp']}",
      "docs/cemre/e1-test/metrics.json, original checkpoint, match at IoU ≥ 0.50. Photo: validation, rebuilt checkpoint.")
text(LEFT, 112, "Recall", 17, "Strong", SEA)
bars([("Classical", c["recall"], RED), ("YOLO11n", y_["recall"], SEA)], LEFT, 138, 470, 110, 38, fmt="{:.1%}")
text(LEFT, 226, "Precision", 17, "Strong", SEA)
bars([("Classical", c["precision"], RED), ("YOLO11n", y_["precision"], SEA)], LEFT, 252, 470, 110, 38, fmt="{:.1%}")
text(LEFT, 342, "Why the classical detector missed 15", 17, "Strong", SEA)
text(LEFT, 366, "9 photos: no box at all.  5: box overlapped too little.  1: screen labelled as paper.", 15.5, "Body", INK, 470)
picture(FIGURES / "photo_classical.png", 556, 112, 170, 250)
picture(FIGURES / "photo_yolo.png", 738, 112, 170, 250)
text(556, 366, "Classical: fits the panel", 14, "Body", DIM)
text(738, 366, "YOLO: includes the frame", 14, "Body", DIM)
note("24 photos from six capture groups, all of screens. That is a strong but narrow result.")
pdf.showPage()

# 8. E2 numbers
labels = {"raw": "Raw crop", "gray_scale2x": "Gray + 2× bicubic", "clahe": "+ CLAHE", "adaptive": "+ Adaptive threshold"}
means = {k: v["mean_cer"] for k, v in e2["per_mode"].items()}
slide("E2   OCR preprocessing, official test", "More processing did not mean better reading",
      "docs/caglar/e2-test/metrics.json. CER = edits / reference length, lower is better. CLAHE: Zuiderveld (1994). OCR: Smith (2007).")
text(LEFT, 112, "Mean character error rate on the same 229 lines", 17, "Strong", SEA)
bars([(labels[k], means[k], RED if k == "adaptive" else SEA) for k in labels], LEFT, 142, 852, 200, 48, 0.7)
text(LEFT, 350, "Lines that got worse than raw", 17, "Strong", SEA)
raised = e2["preprocessing_raised_cer"]
text(330, 350, "      ".join(f"{labels[k]}: {raised[k]}" for k in ("gray_scale2x", "clahe", "adaptive")), 16, "Body", INK)
kinds = e2["per_mode"]["raw"]["by_kind"]
text(LEFT, 384, f"The camera is the hard part. Raw error is {kinds['photo']['mean_cer']:.1%} on photo lines and "
     f"{kinds['screenshot']['mean_cer']:.2%} on screenshot lines.", 16.5, "Body", INK, WIDE)
note("Best average: enlarge only. The gain is small, 0.70 points.")
pdf.showPage()

# 9. E2 pictures
slide("E2   What the numbers look like", "The same threshold rescues one line and destroys another",
      "Figure: Çağlar Mesci, docs/caglar/e2-test/figures/examples_before_after.png. Fictional text.")
picture(ROOT / "docs/caglar/e2-test/figures/examples_before_after.png", LEFT - 6, 92, WIDE + 12, 350)
note("Dark, uneven photo: it helps. Light text on a dark header: it breaks the letters.", y=456)
pdf.showPage()

# 10. Masking and E3
slide("E3   Redaction", "A black box is a claim, so we read the file again",
      "Berra Senem Mıynat, E3 method. Validation screenshot email_view_001, BLACKGLASS controller, 8 px margin from E3 validation.")
picture(FIGURES / "screenshot_ocr.png", LEFT, 104, 416, 236, frame="#C9D5D8")
picture(FIGURES / "screenshot_masked.png", 490, 104, 416, 236, frame="#C9D5D8")
text(LEFT, 346, "Before: 33 recognised lines", 15, "Body", DIM)
text(490, 346, "After: new PNG, reopened and read again", 15, "Body", DIM)
text(LEFT, 378, f"Seven private lines masked. All {private['pixels']:,} selected pixels are black, every other pixel is unchanged.", 17, "Body", INK, WIDE)
text(LEFT, 404, "“Still readable” means crop CER ≤ 0.20, or one exact word of the target anywhere on the page.", 17, "Body", INK, WIDE)
note("The second reading caught our mistake: “Refet Çetin” and “Leyli Güçlü” are still visible elsewhere.", y=444, color=RED)
pdf.showPage()

# 11. E3 status or result
names = {"annotated/raw": "Exact boxes, raw OCR", "annotated/adaptive": "Exact boxes, adaptive OCR",
         "pipeline/raw": "Automatic, raw OCR", "pipeline/adaptive": "Automatic, adaptive OCR"}
shown = e3_test or e3_val
if shown:
    stage = "official test" if e3_test else "validation only"
    conditions = shown["conditions"]
    slide(f"E3   Residual readability, {stage}", "How much can OCR still read after masking?",
          "docs/solo/e3-*/metrics.json, rebuilt checkpoint, protocol bg-c1-e3/3. R of B lines that were readable before masking.")
    bars([(names[k], s["rate"], SEA if k.startswith("annotated") else RED,
           f"{s['still_readable']}/{s['baseline_readable']}, {s['rate']:.0%}") for k, s in conditions.items()], LEFT, 122, 852, 230, 50)
    text(LEFT, 350, f"Margin chosen on validation: {shown['margin_px']} px", 18, "Strong", SEA)
    outside = "   ·   ".join(f"{names[k]}: {s['residual_from_outside_only']}" for k, s in conditions.items())
    text(LEFT, 380, "Matches found only outside the target box", 16, "Strong", INK)
    text(LEFT, 403, outside, 14, "Body", INK, WIDE)
    note("Exact boxes: nothing was read inside a mask. The automatic pipeline is the weak link.", y=450)
else:
    slide("E3   Status", "E3 has no official result, and we say so",
          "docs/solo/validation-timing.json and configs/e3_solo_v3_policy.json. BLACKGLASS project team (2026).")
    for i, (big, small) in enumerate((("98 MP", "the largest page after 2× enlargement"),
                                      (f"{timing['longest_s']:.0f} s", "the slowest Tesseract call, against a 180 s limit"),
                                      ("16", "4 margins × 4 conditions, all must be complete"))):
        x = LEFT + i * 290
        box(x, 122, 266, 132, PALE, 8)
        text(x + 18, 138, big, 38, "Strong", SEA)
        text(x + 18, 196, small, 15.5, "Body", INK, 232)
    text(LEFT, 288, "A timeout counts as unknown. Counting it as “not readable” would make masking look better than we measured.",
         18, "Body", INK, WIDE)
    text(LEFT, 350, "The rule was fixed in advance: no complete validation, no test.", 18, "Body", INK, WIDE)
    note("We can show exact masking on an example. We cannot report a residual rate.", color=RED)
pdf.showPage()

# 12. E3 failure
missed = {k: e3_test["conditions"][f"pipeline/{k}"]["missed_targets"] for k in ("raw", "adaptive")}
slide("E3   Where it fails, official test", "The pipeline can only mask what OCR has read",
      "Test photo photo_3e83ff982839, fictional content, raw OCR, 8 px margin. BLACKGLASS E3 output, docs/solo/e3-test.")
picture(FIGURES / "e3_exact.png", LEFT, 104, 416, 278)
picture(FIGURES / "e3_automatic.png", 490, 104, 416, 278)
text(LEFT, 388, "Exact boxes: every target line is covered", 15.5, "Body", DIM)
text(490, 388, "Automatic: six names on the left stay readable", 15.5, "Body", DIM)
text(LEFT, 416, f"Lines never masked, of 229: {missed['raw']} with raw OCR, {missed['adaptive']} with adaptive OCR.", 17, "Body", INK, WIDE)
note("That is why the app asks a person to review the selection.", color=RED, y=450)
pdf.showPage()

# 13. E4
slide("E4   Hidden bits in PNG files, official test", "No false alarm, but 30 of 48 altered files passed",
      "Hüseyin Oğuz Çetin, metrics_test.json and paired_scores.png. Score idea: Westfeld and Pfitzmann (2000).")
picture(ROOT / "docs/oguz/e4_results/paired_scores.png", LEFT, 104, 500, 300)
text(590, 108, "Replacing the lowest bit evens out neighbouring histogram bins. A low score is suspicious.", 16, "Body", INK, 316)
doc.table([["Bits changed in", "Flagged", "Missed"], ["Nothing (clean)", "0 / 24", "—"], ["10% of values", "4 / 24", "20"],
           ["50% of values", "14 / 24", "10"]], 590, 192, [150, 90, 70], 16, 32)
text(590, 332, "68.75%", 34, "Strong", SEA)
text(590, 374, "balanced accuracy on 72 files", 16, "Body", INK)
note("“Not flagged” does not mean clean. The app never says that an image is safe.", color=RED, y=440)
pdf.showPage()

# 14. Demo
slide("Live demo", "One screenshot, from upload to checked export",
      "python -m blackglass.app on 127.0.0.1. Backup: recorded video. BLACKGLASS project team (2026).")
for i, (name, body) in enumerate((("1   Upload", "The untouched PNG gets its hidden-bit score first."),
                                  ("2   Detect", "Screenshot mode uses the whole image as one region."),
                                  ("3   Read", "OCR lists every line with its box."),
                                  ("4   Select", "The reviewer decides what is private."),
                                  ("5   Redact", "New PNG without metadata, reopened and read again."))):
    text(LEFT, 118 + 66 * i, name, 21, "Strong", SEA)
    text(LEFT, 145 + 66 * i, body, 15.5, "Body", INK, 350)
picture(FIGURES / "screenshot_masked.png", 440, 116, 466, 270, frame="#C9D5D8")
note("Watch the last step. A warning there means: look again.", x=440, y=410, width=466)
pdf.showPage()

# 15. Limits
slide("Discussion", "What we would not claim",
      "Details in report.pdf, sections 6.3 and 7. BLACKGLASS project team (2026).")
for i, (claim, fact) in enumerate((
        ("“YOLO always finds the screen.”", "24 photos, six groups, familiar devices, no paper in the test."),
        ("“Preprocessing helps OCR.”", "Enlargement gained 0.70 points on average, yet 36 of 229 lines got worse. Thresholding hurt."),
        ("“The model in the demo produced the E1 score.”",
         f"The original file is unavailable. The rebuilt model reached {rebuilt['val_metrics']['mean_iou']:.2f} IoU on validation and has no E1 test."),
        ("“The masked image is safe to publish.”", "We test one OCR engine. People and other tools may read more."))):
    y = 116 + 84 * i
    text(LEFT, y, claim, 20, "Serif", RED)
    text(LEFT, y + 29, fact, 16.5, "Body", INK, WIDE)
pdf.showPage()

# 16. Conclusion
box(0, 0, W, H, INK)
text(LEFT, 44, "TAKE-AWAY", 13, "Strong", MINT)
text(LEFT, 68, "Detect with a learned model. Process gently. Verify the export.", 28, "Serif", WHITE, WIDE)
for i, (big, small) in enumerate((("24 vs 9", "screens found of 24"), ("28.5%", "best mean CER, enlarging only"),
                                  ("18 of 48", "altered PNGs flagged, 0 false alarms"))):
    text(LEFT + i * 290, 168, big, 40, "Strong", MINT)
    text(LEFT + i * 290, 218, small, 16, "Body", WHITE, 260)
text(LEFT, 280, "Next", 17, "Strong", MINT)
text(LEFT, 304, "Printed pages and new cameras in the test set. Masking whole screens by default. Human readers next to OCR.", 17, "Body", WHITE, WIDE)
text(LEFT, 354, "Who built what", 17, "Strong", MINT)
text(LEFT, 378, "Cemre Karabulut: original YOLO, E1.   Deniz Şafak: classical detector, app.   Çağlar Mesci: OCR, E2, PNG score, rebuild, "
     "E3 runs, integration.   Berra Senem Mıynat: redaction, E3 method, first report.   Hüseyin Oğuz Çetin: data, splits, E4.", 15, "Body", WHITE, WIDE)
text(LEFT, 462, "Thank you. Questions?", 24, "Serif", MINT)
pdf.showPage()

# 17. References
slide("References", "Sources", "Full provenance and licences are in report.pdf, section 8.")
y = 106
for ref in ("BLACKGLASS project team. (2026). Image privacy review before publication [Proposal, fictional dataset, code and experiment records]. COMP 4360.",
            "Canny, J. (1986). A computational approach to edge detection. IEEE TPAMI, PAMI-8(6), 679–698.",
            "Li, X., et al. (2020). Generalized focal loss. Advances in Neural Information Processing Systems, 33, 21002–21012.",
            "Lin, T.-Y., et al. (2014). Microsoft COCO: Common objects in context. ECCV 2014, 740–755. Springer.",
            "Smith, R. (2007). An overview of the Tesseract OCR engine. ICDAR 2007, 2, 629–633.",
            "Ultralytics. (n.d.). YOLO11 [Model documentation, AGPL-3.0]. https://docs.ultralytics.com/models/yolo11/",
            "Westfeld, A., & Pfitzmann, A. (2000). Attacks on steganographic systems. Information Hiding, 61–76. Springer.",
            "Zheng, Z., et al. (2020). Distance-IoU loss. Proceedings of the AAAI Conference on Artificial Intelligence, 34(7), 12993–13000.",
            "Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. Graphics Gems IV, 474–485. Academic Press."):
    y = text(LEFT, y, ref, 15, "Body", INK, WIDE) + 9
pdf.showPage()
pdf.save()
print(args.out, pdf.getPageNumber() - 1, "slides")
