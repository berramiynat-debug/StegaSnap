# Classical DIP detector, local Gradio interface and PNG preview (Deniz)

Draft report/presentation material for COMP 4360 Image Processing (BLACKGLASS). This file is
method and interface text plus development evidence. **No real validation or test results exist
yet for the classical detector, E1, or the UI demo**; the validation split is not frozen and the
photo collection is not complete in the repository. Synthetic illustrations below are labelled
development examples and must not be cited as experimental results.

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

![Synthetic classical pipeline stages (development illustration, not experimental data)](figures/classical_stages.png)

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

**Validation protocol (G2, not yet executed):** after Oğuz freezes `manifests/split_v1.json` and
the team verifies validation photos/labels, run validation-only tuning:

```bash
python -m blackglass.detection.classical tune --split val \
  --out configs/validation-selected/classical_detection.json
```

The tuner reads only rows with `split == "val"` (and `kind == "photo"`); it refuses the test split,
refuses overwrite of an existing frozen file, verifies manifest SHA-256 and decoded dimensions,
and requires the frozen split groups to agree. It uses Cemre's E1 matching rule (same class,
IoU >= 0.5, highest-IoU greedy with deterministic ID tie-break) and maximizes **macro F1** over
classes present in validation GT/predictions, with deterministic tie order: higher macro F1,
higher mean IoU of matches, fewer predicted boxes, then lexicographically smallest params JSON.
The frozen record (`schema_version = bg-c1-classical-config/1`) stores the chosen params,
`config_sha256`, objective, validation counts/metrics, input hashes, trial summary and timestamp;
the record itself can be passed directly to `detect(..., config=record)`. No test data are read
and no test-driven tuning is allowed. The resulting config must be delivered to Cemre (E1) and
Berra (E3) before test evaluation; **currently no frozen classical config exists**.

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

## 5. Development evidence (not experimental results)

Synthetic CPU tests and development smoke runs only (full outputs in `docs/handoffs/deniz.md`):

- `python -m pytest -q tests/test_imaging.py tests/test_classical.py tests/test_app.py` —
  stub-based UI tests plus real classical detector/loader; full suite output recorded in the
  handoff.
- Synthetic method figure: `docs/deniz/figures/classical_stages.png` generated by
  `python docs/deniz/make_method_figure.py` (synthetic scene, not a photo).
- Merged scratch-worktree development smoke (not committed; actual modules from other branches
  merged locally): canonical loader + real classical detector + real Tesseract 5 (`tur+eng`
  local tessdata) + Berra redaction/export/verification + Çağlar score (`not_calibrated` without
  threshold file, calibrated label with a temporary test threshold) produced a PNG export with
  only `IHDR/IDAT/IEND` chunks and appended no EXIF; see handoff §3.
- No E1/E2/E3/E4 official metrics and no frozen validation configs exist. Real photos, labels,
  split, YOLO weights, frozen OCR/margin/E4 threshold and validation tuning remain pending.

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
