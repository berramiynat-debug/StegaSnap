# BLACKGLASS Presentation Slides — Deniz (Classical DIP & Live Local Demo)

Slide material for Berra to merge into `presentation.pdf` (COMP 4360 Image Processing).

---

## Slide 1 — Classical DIP Detector Pipeline (Proposal §3.2)

- **Deterministic CPU-only pipeline** (no learned weights) on EXIF-oriented canonical RGB:
  1. `RGB2GRAY` luma conversion
  2. Gaussian blur (`k=7, σ=1.5`) — suppresses sensor noise & text texture
  3. Canny edges (`70 / 180`) + morphological closing (`5×5`, 2 iterations) — bridges bezel gaps
  4. External contours → `approxPolyDP` (`ε = 0.04·P`) convex quadrilaterals (`area ≥ 2%`)
  5. Canonical half-open boxes (`floor`/`ceil`/clip) + deterministic IoU deduplication (`0.50`)
  6. HSV box statistics (`dark_fraction`, `mean_S`, `colored_fraction`) → `screen` vs `paper_document`
- **Visual:** `docs/deniz/figures/classical_stages.png` (real val photo `student_form_007__oguz__01.JPG`, IoU = `0.817`)

---

## Slide 2 — Classical DIP Validation & E1 Test Results

- **Validation-only tuning** (`configs/validation-selected/classical_detection.json`, 24 val photos, 28-candidate extended grid):
  - Val Macro F1: `0.2581` · Val Mean IoU: `0.7878` (12 predictions)
- **Official E1 Test Comparison (24 test photos, `docs/cemre/e1-test/metrics.json`):**

| Detector | TP | FP | FN | Precision | Recall | F1 | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical DIP (frozen) | 9 | 6 | 15 | 0.6000 | 0.3750 | 0.4615 | 0.7856 |
| YOLO11n (`conf=0.70`) | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9654 |

- **Why Classical DIP struggles on real photos:**
  - Frame-boundary close-ups, angled perspectives, glare, and background rectangles break the convex-quadrilateral assumption.
  - When a clean quadrilateral is found, localization is tight (`mean IoU = 0.7856`).
  - *Limitation (D-G2-3):* 0 printed `paper_document` samples in test split.

---

## Slide 3 — Local Gradio Application Architecture (Proposal §3.7)

- **100% local, privacy-preserving workflow** (`127.0.0.1`, `share=False`, `analytics_enabled=False`):
  - **Dual-branch upload:** Original raw bytes are scored immediately for PNG LSB steganalysis (E4) *before* any visible decoding or re-encoding.
  - **Canonical visible loader (`blackglass/imaging.py`, D-G0-16):** EXIF orientation applied once, alpha composited on white, read-only RGB array.
  - **Two modes:** `photo` (`classical` or `yolo` detector) vs `screenshot` (full-image screen bypass).
  - **Human-in-the-loop redaction:** Select detected regions, OCR lines, or manual pixel boxes → opaque mask → metadata-stripped PNG export → re-OCR readability verification.
  - **Honest failure states:** Missing weights/configs/Tesseract languages or unsupported JPEG/RGBA PNGs are surfaced explicitly — never disguised as "clean".

---

## Slide 4 — End-to-End Live Demo (Real Photo & Screenshot)

- **Val Screenshot (`email_view_001.png`, 1920×1080 PNG):**
  - Original-byte E4 preview (`e4_threshold.json`): **`No LSB signal flagged`**
  - Screenshot bypass → OCR (`ocr_preprocessing.json`) → 3 sensitive lines masked → metadata-free PNG export (`139 KB`) → re-OCR verified (`ok`).
  - **Visual:** `docs/deniz/demo/demo_val_screenshot_chain.png`
- **Val Photo (`hr_table_008__oguz__01.JPG`, 3024×4032 JPEG):**
  - Original-byte E4 preview: explicitly `unavailable (not a PNG file)`
  - Classical DIP (`classical_detection.json`) → OCR (`ocr_preprocessing.json`, 18 lines) → 3 sensitive HR rows masked → PNG export → re-OCR verified (`ok`).
  - **Visual:** `docs/deniz/demo/demo_val_photo_chain.png`
