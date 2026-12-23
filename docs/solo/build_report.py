"""Generate docs/solo/report.pdf from the checked-in evidence: python docs/solo/build_report.py [--out PATH]"""
import argparse
from pathlib import Path

from reportlab.lib.pagesizes import A4

from pdf_common import DIM, FIGURES, HERE, INK, RED, ROOT, SEA, Page, cover, e3_result, load

e2fig = ROOT / "docs/caglar/e2-test/figures/examples_before_after.png"
stagefig = ROOT / "docs/deniz/figures/classical_stages.png"
e4fig = ROOT / "docs/oguz/e4_results/paired_scores.png"
solo = load("configs/validation-selected/yolo_solo_v2.json")
v = solo["val_metrics"]
val = f"At confidence {solo['conf']:.2f}, the rebuild reached {v['macro_f1']:.4f} macro F1 and {v['mean_iou']:.4f} mean matched IoU on validation."
e4 = load("docs/oguz/e4_results/metrics_test.json")
assert e4["pooled"]["confusion_matrix_list"] == [[24, 0], [30, 18]]
details = load("docs/solo/demo_screenshot.json")
private = details["checks"]["private"]
fired = [o for o in private["observations"] if o["readable"]]
assert details["lines"] == 33 and private["pixels"] == 318068 and private["margin"] == 8
assert len(private["observations"]) == 14 and len(fired) == 6 and all(o["outside_only"] for o in fired)
timing = load("docs/solo/validation-timing.json")
assert timing["split"] == "val" and timing["policy_limit_s"] == 180
facts = cover()
e3_val, e3_test = e3_result("val"), e3_result("test")
abstract = """Photographs of workspaces and screenshots can reveal names and identifiers outside the area a reviewer intended to share. BLACKGLASS combines local screen and document detection, optical character recognition (OCR), opaque redaction and an experimental check for synthetic least significant bit replacement. We compared a contour detector with a fine-tuned YOLO11n model on the same 24 test photographs. The original model matched all 24 screens, while the classical detector matched nine. No printed page occurred in the test photographs. On 229 verified text lines, grayscale conversion and bicubic enlargement reduced mean character error from 29.20% to 28.50%. Adding contrast enhancement and adaptive thresholding raised it to 61.48%. On 72 controlled PNG files, a histogram score achieved 68.75% balanced accuracy and missed 30 of 48 embedded variants. After masking exact boxes, OCR read nothing inside them, although 5.0% (raw) and 14.1% (adaptive) of readable lines matched a token elsewhere. Automatic line selection with a rebuilt detector left 16.1% readable with raw OCR and 39.1% with adaptive OCR, partly because lines were never selected. These findings support manual review."""
assert 150 <= len(abstract.split()) <= 200

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=HERE / "report.pdf")
args = parser.parse_args()
doc = Page(args.out, A4, "BLACKGLASS | Report")
pdf, W, H = doc.pdf, doc.w, doc.h
text, picture, table = doc.text, doc.picture, doc.table


def page(title, source):
    global y
    number = pdf.getPageNumber()
    text(44, 31, "BLACKGLASS    /    COMP 4360", 10, "Strong", SEA)
    text(W-65, 31, f"{number:02}", 10, "Strong", SEA)
    y = text(44, 60, title, 23, "Serif", width=W-88) + 16
    text(44, H-50, source, 9, "Body", DIM, W-88)


def para(s, size=11.7, color=INK):
    global y
    y = text(44, y, s, size, "Body", color, W-88, 1.28)+10


def head(s):
    global y
    y = text(44, y+4, s, 15, "Strong", SEA, W-88)+6


def grid(rows, widths):
    global y
    y = table(rows, 44, y, widths)+8


def figure(paths, height, caption):
    global y
    w = (W-88)/len(paths)
    for i, path in enumerate(paths):
        picture(path, 44+i*w, y, w-4, height)
    y += height+8
    para(caption, 10, DIM)


def end():
    print(pdf.getPageNumber(), round(y), "of", round(H-50))
    if y > H-42:
        raise ValueError("Reduce copy before the source line.")
    pdf.showPage()


data = [
    ["Split", "Screen photos", "Printed pages", "Screenshots", "Groups"],
    ["Training", "112", "12", "18", "31"],
    ["Validation", "20", "4", "3", "6"],
    ["Test", "24", "0", "3", "6"]]
ocr_table = [
    ["Cumulative input", "Mean CER", "Median", "Worse than raw"],
    ["Raw", "29.20%", "0%", "Reference"],
    ["Grayscale and 2×", "28.50%", "0%", "36 / 229"],
    ["With CLAHE", "29.08%", "0%", "42 / 229"],
    ["With adaptive threshold", "61.48%", "76.92%", "142 / 229"]]
matrices = [
    ["Comparison", "TN", "FP", "FN", "TP", "Recall", "Balanced accuracy"],
    ["0.10", "24", "0", "20", "4", "16.67%", "58.33%"],
    ["0.50", "24", "0", "10", "14", "58.33%", "79.17%"],
    ["Pooled", "24", "0", "30", "18", "37.50%", "68.75%"]]
text(44, 47, "COMP 4360    /    IMAGE PROCESSING", 12, "Strong", SEA)
text(44, 120, "BLACKGLASS", 54, "Strong")
text(44, 201, "Image privacy review before publication", 23, "Serif", width=500)
text(44, 250, "Screen detection, text redaction and experimental PNG analysis", 14, "Body", DIM)
picture(FIGURES / "screenshot_masked.png", 44, 290, W-88, 224, frame="#C9D5D8")
text(44, 540, "Group", 11, "Strong", SEA)
text(150, 540, facts["group"] or "Awaiting confirmation", 11, color=INK if facts["group"] else RED)
text(44, 562, "Students and IDs", 11, "Strong", SEA)
y = 562
for student in facts["students"]:
    text(150, y, student["name"], 11)
    text(330, y, student["id"] or "ID awaiting confirmation", 11, color=INK if student["id"] else RED)
    y += 17
text(44, y+8, "Course", 11, "Strong", SEA)
text(150, y+8, facts["course"], 11)
text(44, y+27, "Instructor", 11, "Strong", SEA)
text(150, y+27, facts["instructor"], 11)
text(44, y+46, "Submission date", 11, "Strong", SEA)
text(150, y+46, facts["submission_date"] or "Awaiting confirmation", 11, color=INK if facts["submission_date"] else RED)
text(44, 798, "Cover image. Masked validation screenshot email_view_001 with fictional content (BLACKGLASS project team, 2026).", 9, "Body", DIM)
pdf.showPage()

page("2. Abstract", "Sources   BLACKGLASS (2026), proposal V6 and archived E1 to E4 measurements.")
para(abstract)
head("3. Introduction")
para("A camera can capture a second screen behind the subject of a photograph. Detecting the screen gives a reviewer a starting point, but a box alone says little about which characters can still be read. We separate localization, transcription and verification so that errors in one stage remain visible.")
para("We ask how learned and geometric localization compare on identical photos, which preprocessing steps reduce transcription errors, and whether Tesseract still recognizes selected text after export. A separate experiment measures how often a histogram statistic flags two controlled embedding rates. The implementation uses local inference and fictional content.")
head("4. Methodology")
head("4.1 Digital image processing")
para("The loader applies EXIF orientation once, composites transparency on white and keeps the resulting RGB array immutable. All coordinates use half-open original-pixel rectangles. Screenshots bypass detection. For a photo, a 7 × 7 Gaussian filter (σ = 1.5) suppresses fine texture in grayscale. Canny hysteresis thresholds of 70 and 180 retain connected edges (Canny, 1986). Two 5 × 5 closing iterations bridge short breaks.")
para("External contours are approximated at 4% of perimeter. Convex quadrilaterals must cover at least 2% of the frame. An IoU cutoff of 0.50 removes duplicate proposals. These constraints suppress small clutter, but a cropped corner can eliminate a genuine screen. The validation search ranked 28 configurations by class-macro F1, then matched overlap and proposal count.")
end()

page("4.1 Image processing and verification", "Sources   BLACKGLASS (2026), classical_detection.json, ocr_preprocessing.json and redaction.py.")
para("To distinguish a screen from paper, the classifier checks HSV statistics. A box becomes a screen if at least 25% of its pixels have V ≤ 80, its mean saturation reaches 40, or at least 2% have S ≥ 40. Dark borders and saturated display elements motivate this rule. A bright monitor can still resemble paper.")
figure([stagefig], 205, "Figure 1. Classical detector stages on a validation image. Şafak, BLACKGLASS classical_stages.png.")
head("OCR preprocessing")
para("Bicubic interpolation doubles each dimension to enlarge small glyphs. Contrast-limited adaptive histogram equalization (CLAHE) redistributes local intensities under uneven illumination (Zuiderveld, 1994). The chosen clip limit of 1.0 and 4 × 4 tile grid restrict local amplification. Gaussian adaptive thresholding compares a pixel with a 31 × 31 weighted neighborhood mean minus 15. Small crops use a smaller odd block. Each step includes all previous steps.")
para("Two searches minimized validation mean character error. We compared 12 clip and grid combinations, then 20 window and offset pairs with CLAHE fixed. The OCR adapter maps boxes back using actual scale and crop offsets.")
head("Masking and the independent PNG check")
para("The app expands selected boxes in original pixels, clips their union to the frame and replaces covered pixels with RGB (0, 0, 0). It writes a new PNG, accepts only IHDR, IDAT and IEND chunks and reopens the bytes for OCR. A separate check scores the untouched input only when it is a supported opaque RGB8 PNG.")
para("For each channel, sum |h(2k) − h(2k+1)| over 128 adjacent bin pairs, divide by the pixel count and average the three results. Replacement can reduce the pair imbalance (Westfeld & Pfitzmann, 2000). A low score can also occur naturally.")
end()

page("4.2 Learned detection and recognition", "Sources   Karabulut, E1 method and training.csv. Mesci, E2 run_manifest.json. BLACKGLASS split v1 and labels.")
para("The original experiment fine-tuned YOLO11n, pretrained on COCO (Lin et al., 2014), for screens and printed documents. A convolutional backbone extracts features at several scales. The neck combines fine spatial detail with deeper features, and the detection head predicts class scores and box distances (Ultralytics, n.d.).")
para("Complete IoU penalizes poor overlap, center separation and aspect-ratio mismatch (Zheng et al., 2020). Binary cross-entropy penalizes disagreement with class targets. Distribution focal loss represents each edge distance as a distribution over neighboring bins (Li et al., 2020). The respective loss weights were 7.5, 0.5 and 1.5.")
para("Training used 640-pixel inputs, batches of 16, seed 42 and a 20-epoch patience setting. The original run completed 100 epochs. The validation sweep considered 12 thresholds from 0.15 to 0.70. It maximized macro F1, breaking ties by precision and then higher confidence. The original checkpoint used 0.70 and non-maximum suppression at IoU 0.50.")
para("Tesseract 5.4.0.20240606 used the pretrained Turkish and English LSTM models with OEM 1, automatic layout for pages (PSM 3) and single-line segmentation (PSM 7) for line crops. A successful empty string counts as a reading. A failed process yields an unknown observation (Smith, 2007).")
head("5. Experimental setup")
grid(data, [96, 112, 103, 110, 70])
para("The 196 images belong to 43 disjoint capture groups. A photo and its template stay together. The physical label controls the class. Twelve test photographs show print-style content on displays. All 24 test objects are screens. The capture audit reported 20 exclusions and 60 active photographs with similar capture conditions, which limits diversity.")
para("Colab was proposed. The original training used a local RTX 3060 Laptop GPU, Python 3.13.5, PyTorch 2.14.1+cu130 and Ultralytics 8.4.240. E1 used CPU Torch 2.15.0. E2 used Python 3.13.14. The rebuild used an RTX 5070 Laptop GPU and Python 3.11.14. Local CPU verification used the pinned Torch 2.16.0 and OpenCV 5.1.0.95 stack.")
end()

page("6.1 Detection on held-out photographs", "Sources   BLACKGLASS (2026), docs/cemre/e1-test/{per_class,matches}.csv and separate solo validation records.")
para("A true positive requires the same label and intersection over union (IoU) of at least 0.50. Greedy matching takes the highest overlap first and uses each prediction and reference once. Precision is TP/(TP+FP), recall is TP/(TP+FN) and F1 is their harmonic mean. Mean IoU uses matched boxes only.")
grid([["Detector / class", "TP", "FP", "FN", "Precision", "Recall", "F1", "IoU"],
      ["Classical / screen", "9", "5", "15", "0.6429", "0.3750", "0.4737", "0.7856"],
      ["Classical / paper", "0", "1", "0", "0", "—", "0", "—"],
      ["Classical / pooled", "9", "6", "15", "0.6000", "0.3750", "0.4615", "0.7856"],
      ["YOLO / screen", "24", "0", "0", "1.0000", "1.0000", "1.0000", "0.9654"],
      ["YOLO / paper", "0", "0", "0", "—", "—", "—", "—"]],
     [118, 34, 34, 34, 76, 65, 64, 70])
para("Dashes indicate undefined values. YOLO’s pooled results equal its screen results. Nine classical runs returned no box. Five other predictions overlapped too little, and one screen was labeled paper. The difference concerns this small screen-only sample.")
head("6.2 Qualitative comparison on a validation photo")
figure([FIGURES/"photo_classical.png", FIGURES/"photo_yolo.png"], 209,
       "Figure 2. Left, classical output. Right, rebuilt YOLO11n. Both show hr_table_008__oguz__01.JPG, an owned validation image processed by the BLACKGLASS app. The table above uses the original checkpoint.")
para("The original model file was absent from the accessible materials. The first rebuild stopped at epoch 21 and produced 51 false positives at 0.30 confidence on validation. A second run disabled early stopping and trained for the full 100 epochs. "+val+" Neither rebuild has an official E1 test. Only the second one is used, in E3 and in the app.")
end()

page("6.1–6.2 OCR on the same lines", "Sources   Mesci, BLACKGLASS E2 test metrics, per_sample.csv and examples_before_after.png.")
para("We padded each annotated line by four pixels and used the same crop in all four conditions. NFC normalization collapses whitespace while preserving punctuation and case. Character error rate (CER) divides the minimum number of insertions, deletions and substitutions by reference length. A longer hypothesis can yield a CER above 100%.")
para("Each evaluation split contained 24 camera photos, three screenshots and 262 target records. Validation had 249 verified and 13 illegible lines. Test had 229 verified lines, 191 from photos and 38 from screenshots. All four modes returned comparable observations on all 229 lines. We retained the 33 illegible records in coverage only.")
grid(ocr_table, [176, 100, 92, 126])
figure([e2fig], 193, "Figure 3. Paired crops and recognized strings from the archived E2 test. Rows show the largest gains and regressions for adaptive thresholding relative to raw OCR. Source artwork by Çağlar Mesci.")
head("A character lost during enlargement")
para("For employee_badge_008/L02 in photo_1d3f74857678, raw OCR read “Akver Erdoğan”. Scaling produced “Akver Erdogan”, losing the breve. CLAHE restored “Erdoğan”. The binary crop produced an empty reading. This example uses fictional text.")
para("Enlargement improved mean CER by 0.70 percentage points but worsened 36 lines. A median of zero means at least half the lines were exact. Character-weighted CER was 42.53%, 38.19%, 38.37% and 68.76% respectively. Capture dominates the error. Raw mean CER was 34.90% on the 191 photo lines and 0.55% on the 38 screenshot lines.")
end()

page("6.1–6.2 What remains after masking?", "Sources   Mıynat, E3 method. BLACKGLASS decision D-G0-15, demo_screenshot.json and validation_demo.py.")
para("E3 crosses annotated and pipeline-selected boxes with raw and cumulative adaptive OCR. The pipeline receives detected regions only. For each margin of 0, 2, 4 or 8 original pixels, the evaluator expands the reference crop and checks the original and the reopened PNG. A crop CER ≤ 0.20 or one exact reference token anywhere on the page counts as readable.")
para("For B baseline-readable lines, R still readable and U unknown post-mask observations, the bounds are R/B and (R+U)/B. Unknown baselines are counted separately. A zero denominator gives no rate. Collisions, missed targets, area and extra union area qualify the result. B-1 checks positive word-box overlap for diagnosis only.")
para("A valid choice requires all four conditions at every margin, complete observations and positive denominators. It minimizes the mean residual rate, then extra masked area, then margin. The official test may run once, and only with that frozen margin.")
head("A reviewer’s mistake, caught by the second reading")
figure([FIGURES/"screenshot_ocr.png", FIGURES/"screenshot_masked.png"], 146, "Figure 4. Validation screenshot email_view_001 with recognized lines (left) and after masking seven private lines (right). BLACKGLASS controller outputs, validation-selected margin of eight pixels.")
para("The controller found 33 lines and 175 words with CLAHE. A reviewer selected the seven lines with sender, recipient, identity number, birth date, phone, e-mail and address. All 318,068 selected pixels reopened black and every other pixel matched the original.")
para("Six of 14 checks still fired, all through matches outside the masked boxes. Four of them are useful: “Refet Çetin” and “Leyli Güçlü” remained visible in lines the reviewer had not selected. The other two matched a lone zero and a hyphen, which reveal nothing. Interactive checks use the recognized text as reference and allow 60 s per call, so this example is not an E3 measurement.")
end()

page("6.1–6.2 E3 time limit and validation", "Sources   BLACKGLASS (2026), decisions D-S-1 and D-S-2, validation-timing.json and docs/solo/e3-*/metrics.json.")
para("The first protocol names the original checkpoint, which is missing. Version 2 replaced only the checkpoint and stopped at its first validation image: adaptive OCR of the detected screen in invoice_002__caglar__04.HEIC did not finish within 180 s. We kept that run as blocked, because a timeout is an unknown observation and not evidence that text became unreadable.")
figure([FIGURES/"slow_page.png", FIGURES/"slow_page_adaptive.png"], 176, "Figure 5. The slow validation photograph (left) and its adaptive threshold output (right). Shadow and wood grain become many small components that the page layout analysis must sort. BLACKGLASS outputs.")
slow = sorted((r["seconds"] for r in timing["results"]), reverse=True)
para(f"We then timed {timing['calls']} adaptive calls on validation images only. All of them finished, {timing['calls'] - timing['over_policy_limit']} within 180 s. The two others belong to this photograph and took {slow[1]:.0f} s and {slow[0]:.0f} s. Version 3 therefore allows 900 s per call and changes nothing else. We fixed this limit before any residual rate was known.")
para("Validation of version 3 was complete: 26 images, 249 verified lines and no unknown observation at any margin. The mean over the four conditions selects eight pixels.")
grid([["Margin", "Mean residual rate", "Extra masked area"]] + [
    [f"{t['margin']} px", f"{t['mean_rate']:.2%}", f"{t['extra_area'] / 1e6:.2f} megapixels"] for t in e3_val["trials"]], [90, 160, 190])
para("Eight pixels is the largest candidate, so a wider margin might do better. The margin also widens the crop that is read, which changes the number of baseline-readable lines slightly between rows.")
end()

page("6.1–6.2 E3 on the official test split", "Sources   BLACKGLASS (2026), docs/solo/e3-test/{metrics.json,per_sample.csv}, rebuilt checkpoint, protocol bg-c1-e3/3.")
cond = e3_test["conditions"]
assert e3_test["targets"] == 262 and all(c["targets"] == 229 and c["images"] == 24 for c in cond.values())
para("The test ran once with the frozen margin. All 27 images and 262 lines were covered. The 33 illegible lines, which include every line of three photographs, have no reference text, so 229 lines from 21 photos and three screenshots enter each condition. No observation is unknown and no selection failed.")
names = {"annotated/raw": "Exact boxes, raw OCR", "annotated/adaptive": "Exact boxes, adaptive OCR",
         "pipeline/raw": "Automatic, raw OCR", "pipeline/adaptive": "Automatic, adaptive OCR"}
grid([["Condition", "Readable before", "Still readable", "Rate", "Only outside", "Never masked"]] + [
    [names[k], str(c["baseline_readable"]), str(c["still_readable"]), f"{c['rate']:.1%}",
     str(c["residual_from_outside_only"]), f"{c['missed_targets']} / 229"] for k, c in cond.items()], [150, 88, 78, 44, 72, 74])
assert all(cond[f"annotated/{m}"]["still_readable"] == cond[f"annotated/{m}"]["residual_from_outside_only"] for m in ("raw", "adaptive"))
para("With exact boxes, no residual match came from inside a mask. All 22 matches were tokens found elsewhere on the page, such as “No:” or a single digit. The mask itself worked, and these warnings mostly reflect the strict page-wide rule.")
figure([FIGURES/"e3_exact.png", FIGURES/"e3_automatic.png"], 172, "Figure 6. Test photograph photo_3e83ff982839 after masking exact boxes (left) and automatically selected lines (right), both with raw OCR. Orange marks the annotated targets, blue the lines read after export. Fictional content, BLACKGLASS E3 output.")
para("The automatic pipeline can only mask what OCR has read. In Figure 6 it left six names in the message list untouched and covered only part of the sender and recipient lines. Across the test, 72 lines were never masked with raw OCR and 111 with adaptive thresholding. This matches E2, where thresholding destroyed many lines.")
para("The rates are higher than on validation, where the mean was 8.0% against 18.6% here. Two photographs account for 19 of the 29 lines left by the automatic pipeline with raw OCR. It missed all 13 readable lines of photo_8c1e0cf821b3 and six in Figure 6.")
end()

page("6.1–6.2 Controlled PNG screening", "Sources   Çetin, E4 metrics_test.json and paired_scores.png. Mesci, score_png and e4_threshold.json.")
para("Each cover yields a clean RGB PNG and two synthetic variants. A seeded sample selects 10% or 50% of RGB channel values for least significant bit replacement. About half the selected values already contain the desired bit. Mean observed changes were 4.998% and 25.001%. All 72 test fixtures passed verification.")
para("We selected the cutoff on 24 validation covers and their variants by maximizing balanced accuracy, the mean of recall and specificity. Ties favored the lower cutoff. Scores at or below 0.028731875949435767 were flagged. The positive class is an embedded fixture.")
grid(matrices, [105, 43, 43, 43, 43, 75, 146])
para("Each row encodes a 2 × 2 matrix with the clean row first and predicted clean in the first column. The two rates reuse the same clean controls. The pooled matrix counts those 24 controls once. Pooled ROC AUC was 0.7170.")
figure([e4fig], 225, "Figure 7. Matched test scores by cover. Variants from the same photograph are related observations. Source figure by Hüseyin Oğuz Çetin.")
head("A missed high-rate variant")
para("The embedded photo_351839004544__lsb050 scored 0.029610, just above the cutoff. It was one of ten misses at the higher rate. Across rates, 30 of the 48 embedded fixtures went unflagged. No clean example triggered a false alarm in this small sample.")
para("For a separate validation demonstration, photo_01b2166317ed scored 0.029650 when clean and 0.015542 at the higher rate. This pair crossed the threshold. JPEG inputs have no score.")
end()
page("6.3 Discussion", "Sources   BLACKGLASS project records cited throughout. References continue on the following page.")
para("The detector, recognizer and export checks answer different questions. A high overlap score shows that a predicted screen resembles its annotated location. A single misplaced edge can still leave a line outside a mask. Conversely, expanding a box can hide neighboring text. This is why E3 tracks both readability and the area cost of each margin.")
para("The detection advantage is credible for the observed displays, with only six held-out groups. Printed material remains an open question. The first rebuilt model’s high recall and low precision also illustrate why a successful training run alone gives insufficient evidence for choosing a detector.")
para("In E2, thresholding may erase fine strokes or turn texture into character-like components. The paired crops demonstrate the direction of the error, but do not isolate a single cause. Choosing a different mode for each test image after observing its transcription would bias the comparison.")
para("E3 has an additional ambiguity. The primary token rule searches the whole page. In the screenshot it found two names left visible in other lines, which is useful. On the test split it reacted mostly to labels and single digits when the boxes were exact. Restricting token matches to overlapping words would change the research question, so that alternative stays diagnostic.")
para("E4’s clean and embedded scores overlap. A global histogram discards location, and clean images can already have similar counts in neighboring bins. Neither an unflagged score nor a visually opaque mask certifies that an image is safe to publish.")
head("7. Conclusion and future work")
para("The local prototype combines visible-content review with a limited statistical indicator. Learned detection improved screen coverage on this split. Simple enlargement gave the lowest average line error. More preprocessing often degraded recognition. Opaque masks removed the text they covered in every test case. The weak point is selection: a pipeline that masks only recognized lines leaves behind what OCR misses.")
para("Next steps include a separately frozen evaluation with printed pages and unseen devices, blinded human reading judgments, and comparison of oriented polygons with rectangular masks. Masking the whole detected screen by default would remove the dependence on OCR. A token rule that ignores labels and single digits would make the warnings easier to act on.")
head("Contributions")
para("Cemre Karabulut trained the original detector and evaluated E1. Deniz Şafak developed classical detection and Gradio. Çağlar Mesci implemented OCR, E2 and the PNG score. Berra Senem Mıynat developed redaction, E3 and the first report. Hüseyin Oğuz Çetin built templates, splits and fixtures and ran E4. The rebuild and the E3 runs are a separate follow-up by Çağlar Mesci.")
end()

page("8. References and provenance", "Software versions and full license notices are available in the pinned distributions. No license is granted for third-party images.")
refs = [
"BLACKGLASS project team. (2026). Image privacy review before publication [Course proposal, revision 6, fictional dataset, source code and experiment records]. COMP 4360 Image Processing. See manifests/dataset_manifest.csv, docs/cemre/e1-test, docs/caglar/e2-test, docs/oguz/e4_results and docs/solo.",
"Canny, J. (1986). A computational approach to edge detection. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8(6), 679–698. https://doi.org/10.1109/TPAMI.1986.4767851",
"Li, X., Wang, W., Wu, L., Chen, S., Hu, X., Li, J., Tang, J., & Yang, J. (2020). Generalized focal loss: Learning qualified and distributed bounding boxes for dense object detection. Advances in Neural Information Processing Systems, 33, 21002–21012. https://arxiv.org/abs/2006.04388",
"Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. In D. Fleet, T. Pajdla, B. Schiele, & T. Tuytelaars (Eds.), Computer vision – ECCV 2014 (pp. 740–755). Springer. https://doi.org/10.1007/978-3-319-10602-1_48",
"OpenCV. (n.d.). Image processing [Software documentation]. https://docs.opencv.org/4.x/d7/dbd/group__imgproc.html",
"Smith, R. (2007). An overview of the Tesseract OCR engine. Ninth International Conference on Document Analysis and Recognition, 2, 629–633. https://doi.org/10.1109/ICDAR.2007.4376991",
"Ultralytics. (n.d.). YOLO11 [Model documentation]. https://docs.ultralytics.com/models/yolo11/ and https://docs.ultralytics.com/reference/utils/loss/",
"Westfeld, A., & Pfitzmann, A. (2000). Attacks on steganographic systems. In A. Pfitzmann (Ed.), Information hiding (pp. 61–76). Springer. https://doi.org/10.1007/10719724_5",
"Zheng, Z., Wang, P., Liu, W., Li, J., Ye, R., & Ren, D. (2020). Distance-IoU loss: Faster and better learning for bounding box regression. Proceedings of the AAAI Conference on Artificial Intelligence, 34(7), 12993–13000. https://arxiv.org/abs/1911.08287",
"Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), Graphics gems IV (pp. 474–485). Academic Press."
]
for ref in refs:
    para(ref, 10.8)
head("Data, models and software")
para("All displayed project images derive from team photographs or generated fictional templates. The manifest records provenance and use rights. COCO enters through pretrained weights only. No COCO images are redistributed. Ultralytics provides the model under AGPL-3.0 or a separate enterprise license (https://www.ultralytics.com/license).")
para("Tesseract, tessdata_fast, pytesseract, Gradio and OpenCV use Apache-2.0. Pillow uses MIT-CMU. Pillow-HEIF and pandas use BSD-3-Clause. NumPy and PyTorch include additional third-party notices. Consult the installed package licenses and https://github.com/tesseract-ocr/tessdata_fast for model terms.", 10.8)
end()
pdf.save()
