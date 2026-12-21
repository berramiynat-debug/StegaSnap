# Classical DIP detector, local Gradio interface and PNG preview (Deniz)

Report and presentation material for COMP 4360 Image Processing (BLACKGLASS), updated on
`integration/v1` (2026-12-21) with real validation-selected classical DIP parameters
(`configs/validation-selected/classical_detection.json`), real validation pipeline figures,
official E1 test results (`docs/cemre/e1-test/metrics.json`), and end-to-end Gradio demo
evidence (`docs/deniz/demo/`).

## 1. Scope and ownership

- **D2 classical detector** — `blackglass/detection/classical.py` (`detect`, `detect_with_intermediates`,
  `resolve_config`, `hsv_features`, `classify_hsv`, `deduplicate_candidates`, validation-only
  `tune` CLI). Proposal V6 §3.2, BG-C1 §3.
- **Shared canonical visible loader** — `blackglass/imaging.py` (`load_visible`,
  `load_visible_file`). Proposed shared policy D-G0-16: PNG/JPEG strict for upload; HEIC accepted
  only via the file helper for team raw photos; EXIF orientation applied once; alpha composited on
  opaque white; explicit `ImageLoadError`/`UnsupportedImageError`.
- **D3/D4 local Gradio application** — `blackglass/app.py` (`ReviewSession`, `Components`,
  `AppSettings`, `build_app`, `launch_app`, pure formatting/overlay helpers). UI integration,
  not a replacement for other owners' detectors, OCR, redaction or score.
- Not owned: YOLO/E1 (Cemre), OCR/E2 and histogram score/threshold (Çağlar), redaction/export/E3
  (Berra), templates/manifest/split/E4 evaluation (Oğuz).

## 2. Classical detector method (Proposal V6 §3.2)

All public inputs are canonical `H × W × 3` uint8 RGB arrays in EXIF-oriented original-image
pixels (BG-C1 §3). Internally OpenCV operates in its own convention; the detector never mutates
the input. OpenCV calls are deterministic on CPU. For compatibility with the current E1 detector
callable (`Callable[[Path], list[Region]]`) a `str`/`Path` is decoded once through
`load_visible_file`; canonical arrays remain the contract interface and E1 is expected to migrate
to array calls (review finding C-2).

### 2.1 Pipeline stages

1. **Grayscale conversion**: explicit `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` (OpenCV luma
   weights Y = 0.299 R + 0.587 G + 0.114 B on uint8 RGB).
2. **Gaussian smoothing**: `cv2.GaussianBlur` with odd kernel `gaussian_ksize` (default 5) and
   `gaussian_sigma` (default 1.2), suppressing sensor noise and text texture before edges.
3. **Canny edge detection**: `cv2.Canny(smoothed, canny_low, canny_high)` (defaults 50/150 on
   the 0..255 gradient scale). High/low thresholds control edge connectivity and clutter.
4. **Morphological closing**: rectangular structuring element `close_ksize × close_ksize`
   (default 5) with `close_iterations` (default 1), applied to the binary edge map to bridge
   small gaps in screen bezels, page borders and partially broken edges. `close_iterations=0`
   disables the step.
5. **External contours**: `cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`.
6. **Polygon approximation**: for each contour of perimeter `P`, `cv2.approxPolyDP(contour,
   approx_epsilon_ratio · P, True)` (default epsilon ratio 0.02). Only approximations with
   exactly four vertices that satisfy `cv2.isContourConvex(approx)` are kept — this encodes
   the "convex quadrilateral" requirement.
7. **Minimum area cutoff**: a candidate is kept when its quadrilateral area is at least
   `max(min_area_fraction · W · H, min_area_px)` (defaults 0.01 and 0 px). The resolution-
   normalized fraction keeps the cutoff valid for differently sized camera photos.
8. **Canonical boxes**: each kept quadrilateral becomes a bounding box
   `(x1, y1, x2, y2)` mapped once with `blackglass.detection.types.canonicalize_box`:
   lower edges floored, upper edges ceiled, clipped to `[0,W] × [0,H]`, half-open, degenerate or
   fully out-of-bounds boxes rejected. Boxes are always integer canonical original-image pixels.
9. **Deterministic deduplication**: candidates are sorted by descending quadrilateral area, then
   canonical box. A candidate is suppressed when its IoU with an already kept box is
   `>= dedup_iou` (default 0.5; `dedup_iou` must be in `(0,1]`). Ties are broken by box order,
   so the result is independent of OpenCV contour discovery order.
10. **HSV statistics and class rule**: OpenCV uint8 HSV (`cv2.COLOR_RGB2HSV`):
    **H: 0..179, S: 0..255, V: 0..255**. For each box crop, three deterministic features are
    computed:
    - `dark_fraction` = share of pixels with `V <= dark_v_max` (default 80);
    - `mean_saturation` = mean of `S`;
    - `colored_fraction` = share of pixels with `S >= colored_sat_min` (default 40).

    The deterministic rule (first matching branch gives `screen`) is:

    ```text
    screen          if dark_fraction >= dark_fraction_threshold (0.25)
                    or mean_saturation >= mean_sat_threshold (40.0)
                    or colored_fraction >= colored_fraction_threshold (0.02)
    paper_document  otherwise
    ```

    The rationale relates to the fictional templates: dark-mode screens have large dark areas;
    light UI screens carry saturated accent/panel colors; printed paper is near-neutral with
    mostly dark text. The rule uses only HSV box statistics as required by the proposal.
11. **Regions and ordering**: output `Region(id, box, label, confidence=None)`. Classical
    confidence is `None` because no calibrated probability is defined — no fake score is
    produced. Final order is deterministic top-to-bottom/left-to-right:
    `(y1, x1, y2, x2, label)`, with IDs `classical_000`, `classical_001`, … in that order.

`detect_with_intermediates` returns the same regions plus `gray`, `smoothed`, `edges`, `closed`,
`contours` (RGB overlay) and `candidates` (RGB overlay) arrays plus candidate HSV features for
report figures and error analysis. These overlays are drawn on separate copies; the canonical
input image and original bytes are never modified.

![Real validation classical DIP pipeline stages on student_form_007__oguz__01.JPG (split=val, frozen classical_detection.json, IoU=0.817)](figures/classical_stages.png)

### 2.2 Configuration and validation-only tuning

The config validates a strict allow-list; unknown keys or invalid ranges raise `ValueError`.
Defaults are **untuned development defaults**, not validation-frozen settings:

| Key | Default | Meaning |
|---|---|---|
| `gaussian_ksize`, `gaussian_sigma` | 5, 1.2 | odd kernel >= 1; sigma >= 0 |
| `canny_low`, `canny_high` | 50.0, 150.0 | 0..255, low <= high |
| `close_ksize`, `close_iterations` | 5, 1 | odd kernel >= 1; iterations >= 0 |
| `approx_epsilon_ratio` | 0.02 | fraction of contour perimeter, (0, 0.5] |
| `min_area_fraction`, `min_area_px` | 0.01, 0 | resolution-normalized + absolute area |
| `dedup_iou` | 0.5 | duplicate suppression threshold in (0, 1] |
| `dark_v_max` | 80 | V threshold for dark pixels |
| `colored_sat_min` | 40 | S threshold for "colored" pixels |
| `dark_fraction_threshold` | 0.25 | screen rule |
| `mean_sat_threshold` | 40.0 | screen rule |
| `colored_fraction_threshold` | 0.02 | screen rule |

**Validation-selected frozen configuration (`configs/validation-selected/classical_detection.json`):**
After freezing `manifests/dataset_manifest.csv` (`284e7cdaaf0d`) and `manifests/split_v1.json`
(`d9879d248cc5`), validation-only tuning was executed on all **24 validation photos** (`kind=photo`,
`split=val`) using the deterministic `extended` grid (28 candidates):

```bash
python -m blackglass.detection.classical tune --preset extended --labels-dir data/labels
```

The tuner reads only rows with `split == "val"` and `kind == "photo"`, refuses the test split,
verifies manifest SHA-256 and EXIF-transposed dimensions, and maximizes **macro F1** under Cemre's
E1 matching rule (same class, `IoU >= 0.5`, highest-IoU greedy matching with deterministic ID
tie-break). Selected validation-frozen parameters (`config_sha256: 527a829a2350…`):
`gaussian_ksize=7`, `gaussian_sigma=1.5`, `canny_low=70.0`, `canny_high=180.0`, `close_ksize=5`,
`close_iterations=2`, `approx_epsilon_ratio=0.04`, `min_area_fraction=0.02`, `dedup_iou=0.5`,
`dark_v_max=80`, `colored_sat_min=40`, `dark_fraction_threshold=0.25`, `mean_sat_threshold=40.0`,
`colored_fraction_threshold=0.02`.

- **Validation metrics (24 val photos):** `macro_f1 = 0.2581`, `mean_iou = 0.7878`, `predicted_boxes = 12`.
- **Official E1 test metrics (24 test photos, `docs/cemre/e1-test/metrics.json`):**
  - Classical DIP: `TP = 9`, `FP = 6`, `FN = 15`, overall `precision = 0.6000`, `recall = 0.3750`,
    `F1 = 0.4615`, `mean_iou = 0.7856` (`screen`: `TP=9, FP=5, FN=15, P=0.6429, R=0.3750, F1=0.4737`;
    `paper_document`: 0 GT in test per D-G2-3, 1 FP).
  - YOLO11n comparison (Cemre, `conf=0.70`): `TP = 24`, `FP = 0`, `FN = 0`, `precision = 1.0000`,
    `recall = 1.0000`, `F1 = 1.0000`, `mean_iou = 0.9654`.
  - **Limitation (D-G2-3):** Printed `paper_document` appears in 4 validation photos (Çağlar) and
    **0 test photos**; `paper_document` test recall cannot be evaluated on split v1.

## 3. Local Gradio application (Proposal V6 §3.7, BG-C1 §3)

### 3.1 Flow and architecture

`blackglass/app.py` separates a pure per-session state machine (`ReviewSession`) with injectable
`Components` from a thin Gradio Blocks page (`build_app`, `launch_app`). Importing the module does
not import model engines, download weights or launch a server; Gradio is imported only when the
page is built.

1. **Upload** (`gr.File`, PNG/JPEG only; raw bytes read once, bounded 25 MiB / 40 MP by default).
   - The exact **original bytes** are scored first on the independent PNG score branch
     (`score_original(raw)`), before any visible decode/transform. The score is never recomputed
     from a re-encoded preview, masked image or export; it stays attached to the original upload
     for the session until a new upload.
   - The visible branch is decoded once through the shared canonical loader
     (`load_visible`); EXIF orientation is resolved once; alpha is composited on white; the RGB
     array is copied and marked read-only. New uploads clear regions, OCR, selections, mask,
     export bytes and old export files.
2. **Mode/backend/preprocessing** — explicit `photo` vs `screenshot`; for photos the backend
   selector chooses `classical` or `yolo`. Screenshots bypass detection: a single full-image
   `screen` region is constructed and no detector is called. OCR preprocessing is one of the
   cumulative BG-C1 modes `raw`, `gray_scale2x`, `clahe`, `adaptive`. Any relevant change
   invalidates dependent outputs, selection tokens and pending downloads.
3. **Detection** — calls the owner detector through `detect(rgb, backend)`; validates canonical
   boxes/bounds/IDs; draws boxes on a separate overlay copy. Zero regions is a valid empty state
   that allows manual-rectangle fallback; detector/module/weight errors are explicit errors.
4. **OCR** — calls Çağlar's `ocr(image_rgb, regions, preprocessing=..., config=...)` after a
   readiness check. Structured OCR errors, missing Tesseract/language data, and valid empty
   line results are displayed as distinct states. Words/lines stay in canonical pixels; overlay
   draws line boxes.
5. **Selection** — reviewer selects detected region checkbox(es), OCR line checkbox(es), and/or
   enters a manual rectangle in canonical pixels `(x1, y1, x2, y2)` (explicit numeric fallback
   that avoids display/resize/letterbox coordinate ambiguity; bounds are canonicalized/clipped
   once). Selection values embed the current `run_id`; stale/unknown/duplicate values are
   rejected before any masking. Empty selection is an error and invalidates any pending download.
6. **Mask, export and verify** — Berra's `resolve_selections` binds choices to the current run,
   `redact` applies the opaque mask on a copy (using validation-frozen margin when
   `configs/validation-selected/e3.json` exists, otherwise a clearly labelled development default
   of 4 px), and `export_png` produces the exact download bytes. The app verifies those bytes
   decode to the masked RGB pixels, stores them under a neutral per-session filename, and calls
   Berra's `verify_redaction` on the decoded export with the selected targets. Verification
   status/warnings/readable flags are shown explicitly, including matched tokens and the
   repeated-token flag; unavailable/failed OCR verification is never presented as proof of
   privacy. The warning explains Berra's current readability rule (masked-crop CER <= 0.2 OR a
   target token anywhere in full-image OCR, so a common label like `No:` on another line can
   trigger it) and distinguishes a match elsewhere on the page from residual masked text; update
   that wording if the owner's rule changes. Preview images display the masked RGB output; the
   download is the encoder's exact bytes.
7. **Session isolation and cleanup** — each Gradio session receives its own `ReviewSession` with
   a unique run id and per-session temporary directory; export files are removed on new
   upload/config change/selection failure and temp dirs on session cleanup/process exit. No user
   filename or OCR transcript is logged.

### 3.2 PNG steganalysis preview scope (Proposal V6 §3.6)

The preview calls Çağlar's `score_png(original_raw_bytes, threshold=...)` and shows the exact
proposal labels **“LSB signal flagged”** / **“No LSB signal flagged”** only when a calibration
threshold from `configs/validation-selected/e4_threshold.json` yields `status == ok`. Without a
frozen threshold the result is `not_calibrated` (score shown, no flag). Unsupported inputs (e.g.
JPEG, palette/RGBA/16-bit PNG, tRNS/animated PNG) show `unsupported` with a reason; decoder or
config errors show `error`. These states are never shown as “clean”. The page explains that the
score applies only to the tested synthetic LSB-replacement protocol on supported original 8-bit
RGB PNG pixels, with possible false positives/negatives, and is not a generic hidden-data
detector or privacy guarantee. No runtime embedding feature exists; the demo uses a prepared
clean/embedded pair from Oğuz's verified fixtures.

### 3.3 Local-only and failure behaviour

`launch_app`/`python -m blackglass.app` binds loopback by default (`127.0.0.1`), rejects
non-loopback hosts, passes `share=False`, disables Gradio analytics/telemetry
(`analytics_enabled=False`) and serves only the session export root. Missing teammate modules,
YOLO weights, Tesseract languages, OCR config, frozen E3 margin or E4 threshold are reported as
explicit error/unavailable/uncalibrated states; the application never displays mock output as
production success.

## 4. Failure cases and limitations

- **Non-quadrilateral targets**: curled/creased pages, folded corners, torn edges, strong
  perspective with rounded corners or partially occluded pages fail the convex-quadrilateral
  test; this is a limitation of the classical method, not something to hide with a learned model.
- **Polygonal approximation sensitivity**: clutter/background rectangles, keyboards, monitors,
  tables or shadows can produce four-corner convex contours (false positives); low-contrast or
  broken edges may break a true quad before closing (misses). The epsilon ratio, Canny thresholds
  and closing kernel must therefore be selected on validation photos, not test.
- **Screen vs paper HSV ambiguity**: light-mode screens can be near-white/gray with small accent
  areas; paper photographed under colored lighting, on colored surfaces, or with strong glare
  can have elevated saturation; dark/grayscale screens or mostly blank paper can confuse the
  simple threshold rule. Validation tuning must report per-class errors, not only overall accuracy.
- **Multiple/overlapping regions**: nested contours and overlapping objects can be merged or
  deduplicated by area/IoU; dedup may suppress a legitimate overlapping second object if their
  boxes overlap heavily. Minimum area removes distant small objects.
- **Frame-boundary targets**: objects touching the image border without a visible outer edge can
  fail to close; evaluation requires the entire screen/paper visible in the frame.
- **No semantics**: the classical detector finds geometric screen/paper regions only; it does
  not read text, classify sensitivity, or assess privacy. OCR/redaction verification is limited
  to Tesseract 5 observations on selected targets and cannot prove absence of other text.
- **PNG score scope**: histogram-pair imbalance is specific to the tested synthetic LSB
  replacement protocol; clean images can be flagged and embedded images missed, and non-RGB /
  JPEG inputs are explicitly unsupported.

## 5. Integration & end-to-end demo evidence (`integration/v1`, 2026-12-21)

- **Full integrated test suite:** `TESSDATA_PREFIX="$PWD/.venv/tessdata" python -m pytest -q tests tests/ui_e3.py`
  passed **416/416 tests** (including Berra's `d5acaed` E3 record patch in `blackglass/app.py` and
  `tests/ui_e3.py`). Local Gradio server launch (`127.0.0.1:7869`, `share=False`) returned HTTP 200.
- **Real validation DIP figure:** `docs/deniz/figures/classical_stages.png` and
  `docs/deniz/figures/overlay_val_real.png` generated from `student_form_007__oguz__01.JPG`
  (`split=val`) with the frozen `configs/validation-selected/classical_detection.json` (`IoU = 0.817`).
- **End-to-end demo walkthroughs (`docs/deniz/demo/`):**
  - `demo_val_photo_yolo_chain.png` (`hr_table_008__oguz__01.JPG`, `photo/yolo` with Cemre's
    verified `weights/yolo11n_blackglass.pt` SHA-256 `1bcfb826…3e33` + frozen
    `yolo_threshold.json` `conf=0.70` + frozen `ocr_preprocessing.json` + Berra redaction/PNG
    export/re-OCR verification `ok`, 0 selected targets readable).
  - `demo_val_photo_chain.png` (`hr_table_008__oguz__01.JPG`, `photo/classical` + frozen
    `classical_detection.json` + frozen `ocr_preprocessing.json` + Berra redaction/PNG export/re-OCR
    verification + original-byte JPEG E4 unsupported status).
  - `demo_val_screenshot_chain.png` (`email_view_001.png`, `screenshot` bypass + frozen
    `e4_threshold.json` original-byte E4 preview `"No LSB signal flagged"` + frozen
    `ocr_preprocessing.json` + Berra redaction/PNG export/re-OCR verification).
  - Note on pending external input: `configs/validation-selected/e3.json` (from Berra after E3
    validation tuning) is not yet frozen, so the app uses its explicitly labelled 4 px development
    default margin.

## 6. References (APA 7)

- Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools, 25*(11), 120–125.
- Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern
  Analysis and Machine Intelligence, PAMI-8*(6), 679–698.
  https://doi.org/10.1109/TPAMI.1986.4767851
- Douglas, D. H., & Peucker, T. K. (1973). Algorithms for the reduction of the number of points
  required to represent a digitized line or its caricature. *Cartographica, 10*(2), 112–122.
  https://doi.org/10.3138/FM57-6770-U75U-7727
- OpenCV. (2026). *OpenCV documentation: Image processing, color conversions and contour
  features*. https://docs.opencv.org/
- Gradio. (2026). *Gradio documentation: Blocks, File, Image, DownloadButton and State*.
  https://www.gradio.app/docs
- BLACKGLASS team. (2026). *BLACKGLASS project proposal COMP 4360* (Rev. 6, 7 December 2026).
  COMP 4360 Image Processing, Dr. Suphi Uçar.
- BLACKGLASS team. (2026). *BG-C1 shared architecture and execution contract* (contract
  `docs/contracts/BG-C1.md`, SHA-256 `ffca0d1a…10b5`).
