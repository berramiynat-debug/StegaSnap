# BLACKGLASS – Integration & Cross-Review Report (2026-12-13)

**Reviewer:** Çağlar (prepared with Claude in Çağlar's working session)
**Scope:** every branch on `origin` as of 2026-12-13 ~23:00 (TRT), checked against the shared contract
`docs/contracts/BG-C1.md` (BG-C1/1, SHA-256 `ffca0d1a…10b5`) and `docs/decisions.md`.
**Nothing was changed on anyone's branch.** All checks ran in a throw-away local worktree that has been deleted.

> **How to use this file:** give it to your own AI assistant together with your Work Package and BG-C1.
> Read **§1 (shared facts)** and then **your own section**. Each finding names the file and line,
> what goes wrong, and a suggested fix. Fixes are suggestions; a change to a shared interface needs a
> decision row in `docs/decisions.md` (BG-C1 §6), not a silent edit of someone else's module.

---

## 0. Update 2026-12-15 (read this first; the sections below describe 13 December)

| Item | State on 2026-12-15 |
|---|---|
| O-1 Tesseract lookup (Oğuz) | **Fixed** in `59947b9` |
| Berra's branch, handoff, G0 and D-G0-14 sign-off | **Done** (`f2490c1`); review: [2026-12-15_berra_cross_review.md](2026-12-15_berra_cross_review.md) |
| Photos | **192/192 expected names** in Drive (118 jpg, 76 HEIC) plus 2 extra files: `email_view_001__oguz__05.JPG`, `email_view_002__berra__01 (1).jpg` |
| C-1 … C-5 (Cemre) | **Open**; no new commit since `a798bc3`. HEIC affects 76 photos: Çağlar 36 and Cemre 40 |
| Deniz | **Open**; no branch, handoff or sign-off |
| Split freeze (Oğuz) | **Open**; it blocks transcription, E2, E3, E4 fixtures and YOLO training |
| All four branches merged locally | **191 tests passed**; only `README.md` conflicts |

Additional point for Cemre and Deniz: Ultralytics normally installs `opencv-python`, while the project pins
`opencv-python-headless`. The two packages overwrite each other, so agree on one variant when pinning Ultralytics (C-5).

---

## 1. Shared facts (everyone)

### 1.1 Branches reviewed

| Owner | Branch | Head | Date | G0 sign-off in `docs/decisions.md` |
|---|---|---|---|---|
| Oğuz | `feature/oguz-data-e4` (also remote `HEAD`) | `e687514` | 2026-12-12 | confirmed (author) |
| Cemre | `feature/cemre-yolo-e1` | `a798bc3` | 2026-12-12 | **pending** |
| Çağlar | `feature/caglar-ocr-score` | `c7ff83f` | 2026-12-13 | confirmed (proposes D-G0-14) |
| Berra | **no branch** | – | – | **pending** |
| Deniz | **no branch** | – | – | **pending** |

History: Çağlar's branch is built on top of Oğuz's `e687514`. Cemre's branch forks from the older
`2888b8e` (before the BG-C1 commit), so it does not yet contain `blackglass/contracts.py`, `_common.py`, schemas, etc.

### 1.2 Integration test (Oğuz + Çağlar + Cemre merged)

- Command: merge `origin/feature/cemre-yolo-e1` into `feature/caglar-ocr-score` (which already contains Oğuz).
- **Conflicts: only `README.md`** (section "6. Experiments": the `e1` command line). Code merges cleanly.
- `python -m pytest -q` on the merged tree (Python 3.13.14, Windows 11): **159 passed, 0 failed.**
- `python -m blackglass.eval e1 --split val` on the merged tree → `E1 error: No annotated photos found for split='val'`
  (expected: the manifest has no split yet).

### 1.3 Cross-module checks that passed

- **E4 (Oğuz) ↔ score (Çağlar):** `blackglass/eval/e4.py` loads `blackglass.steganalysis:score_png`;
  decision rule `"score <= threshold"` and the threshold-file fields (`selected_on`, `decision_rule`, `scorer`,
  `scorer_version`, …) are identical on both sides. E4 rejects a `ScoreResult` whose `flagged` disagrees with the rule.
- **End-to-end synthetic smoke (development only, not evidence):** Oğuz's `blackglass.stego.fixtures.embed` →
  Çağlar's `score_png` on an even-biased synthetic cover: clean 1.000, LSB 10 % 0.901, LSB 50 % 0.500 – behaves as designed.
- **Box/Region:** Cemre's `blackglass/detection/types.py` (`Region{id, box, label, confidence}`, half-open int xyxy,
  floor/ceil canonicalisation, classes `0=screen, 1=paper_document`) matches BG-C1 §3 and `blackglass/contracts.py`.
  Çağlar's `ocr.full_image_region` already uses Cemre's `Region` when importable.

### 1.4 Data fact everyone must know: **many team photos are HEIC**

The Drive `Photos` folder contains `.HEIC` files (e.g. all 36 of Çağlar's, Cemre's `profile_settings_00x__cemre__0N.HEIC`).
Every module that opens a photo must call `pillow_heif.register_heif_opener()` (pin `pillow-heif==1.9.0` is already in
`requirements.txt`) **or** read a documented derived JPG/PNG copy. Status today:

| Module | HEIC |
|---|---|
| Oğuz `data/manifest.py`, `data/qa.py`, `stego/fixtures.py` | ✅ supported |
| Çağlar `eval/e2.py` | ✅ supported |
| Cemre `detection/yolo.py`, `detection/labels.py`, `eval/e1.py`, `detection/dataset.py` | ❌ **fails** (see C-1) |
| Berra / Deniz | not yet visible |

Verified: a valid HEIC passed to `blackglass.detection.yolo.load_canonical_rgb` raises
`UnidentifiedImageError: cannot identify image file …x.heic`.
Note: with `register_heif_opener()`, pillow-heif applies the orientation itself and resets the tag, so a following
`ImageOps.exif_transpose` is a harmless no-op – geometry stays consistent with BG-C1 "EXIF transpose once".

---

## 2. Cemre – YOLO, labels, E1

Overall: well structured; IoU, one-to-one greedy matching with deterministic tie-break, per-class P/R/IoU, error
coverage (`incomplete`), val-only macro-F1 confidence selection and YOLO⇄canonical box conversion are correct.
RGB→BGR at the Ultralytics boundary is correct. Two findings block E1 on real data.

### C-1 (blocking) – HEIC photos cannot be opened
- `blackglass/detection/yolo.py:55` (`load_canonical_rgb`), `blackglass/eval/e1.py:347` (`_load_records`),
  `blackglass/detection/labels.py:215` (`render_label_overlay`) use `Image.open` without registering the HEIF opener.
  `train_yolo.py:236` reuses `_load_records`, so threshold selection fails too.
- `blackglass/detection/dataset.py:77` copies the raw photo into `data/yolo_dataset/images/<split>/`;
  **Ultralytics cannot read `.heic`**, so HEIC photos would be silently unusable for training.
- **Fix:** register `pillow_heif` (as `blackglass/data/manifest.py:236` does) before decoding; in `dataset.py` write a
  derived, EXIF-transposed JPG/PNG for HEIC sources (record source sha256 → derived sha256 in `dataset_info.json`;
  BG-C1 §7 says conversion is a documented derived artifact, raw files stay untouched). Add a test with a tiny HEIC
  (`pillow_heif.from_bytes(...).save(...)`).

### C-2 (blocking for E1 "classical") – detector call does not match the BG-C1 `detect` signature
- `blackglass/eval/e1.py:34` `DetectorFn = Callable[[Path], list[Region]]` and `e1.py:137` `preds = detector(img_path)`.
- BG-C1 §3: `detect(image_rgb, *, backend, config) -> list[Region]` (H×W×3 uint8 RGB). The default classical spec is
  `blackglass.detection.classical:detect` (Deniz). If Deniz implements the contract signature, every image fails in E1
  with an exception (counted as `error`, coverage → 0).
- **Fix (proposed):** E1 decodes each photo once with the shared canonical loader and calls
  `detect(image_rgb, backend=..., config=...)` for both backends; the YOLO path already accepts arrays
  (`YoloDetector.predict_regions`). Agree with Deniz and record it in `docs/decisions.md`.

### C-3 (minor) – test run without a validation-frozen threshold
- `run_e1(... split="test")` uses `DEFAULT_CONF = 0.25` when `--config` is missing (`e1.py:438–464`).
- BG-C1 §4: thresholds are chosen on val and recorded before test. E2 and E4 refuse `--split test` without the frozen file.
- **Fix:** for `--split test` require `configs/validation-selected/<e1 file>.json` with `"selected_on": "val"`, else BLOCKED.

### C-4 (minor) – output location / run manifest convention
- `e1.py:505` writes to `results/e1/<split>/`; BG-C1 §4 + Oğuz's `blackglass/eval/_common.py` use
  `outputs/<experiment>/<split>/<UTC>_<sha>/` via `unique_run_dir` and `write_run_manifest` (adds Tesseract, hardware,
  input hashes). File names (`metrics.json`, `per_sample.csv`, `run_manifest.json`, `figures/`) are already correct.
- **Fix:** after rebasing on `e687514`, switch to `_common.unique_run_dir` / `write_run_manifest`.

### C-5 (minor) – dependency pin and housekeeping
- `ultralytics` is not pinned in `requirements.txt` (only mentioned in `configs/yolo_train.yaml`). Pin the tested version.
- Rebase/merge onto `feature/oguz-data-e4` (`e687514`) so the branch contains BG-C1 files; resolve the one README conflict.
- Sign off G0 in `docs/decisions.md` (your row is still *pending*).

---

## 3. Deniz – classical detector, Gradio UI

No branch, handoff or sign-off yet. To stay compatible:
- Implement `blackglass/detection/classical.py:detect(image_rgb, *, backend="classical", config=None) -> list[Region]`
  using `blackglass.detection.types.Region` / `canonicalize_box` (Cemre's module); `confidence=None` unless defined (BG-C1 §3).
  Coordinate with Cemre on **C-2** (whether E1 passes an array – recommended – or a path).
- Every photo decode must support HEIC (§1.4).
- UI must call Çağlar's `blackglass.ocr.ocr(image_rgb, regions, preprocessing=..., config=...)` and
  `blackglass.steganalysis.score_png(raw_bytes, threshold=...)` on the **original bytes**; labels for the score
  are `steganalysis.ui_label(...)` ("LSB signal flagged" / "No LSB signal flagged"); `unsupported`/`error`/`not_calibrated`
  must never be shown as "clean".
- Agree with Çağlar on the OpenCV variant (`opencv-python-headless==5.1.0.95` is pinned).
- Publish branch `feature/deniz-<module>`, `docs/handoffs/deniz.md`, sign off G0.

## 4. Berra – redaction, export, E3

No branch, handoff or sign-off yet. To stay compatible:
- Use Çağlar's shared CER/normalisation: `blackglass.text_metrics` (`normalize_text`, `cer`, `tokens`; NFC, case-sensitive,
  whitespace collapsed, punctuation kept – D-G0-14, **pending your confirmation**).
- Re-OCR via `blackglass.ocr.ocr(image_rgb, [full_image_region(...)], preprocessing="raw"|"adaptive")` on the **decoded
  exported PNG** (BG-C1 §3). OCR failure returns `OCRResult(status="error", …)` with partial words – treat as error, never as
  "nothing readable".
- Photos may be HEIC (§1.4).
- Publish branch, `docs/handoffs/berra.md`, sign off G0 (and D-G0-14).

## 5. Oğuz – data, env, E4

Overall: correct and the most complete. Split is by capture group (= template), stratified by template type, seeded;
with 8 templates per type this gives 6/1/1 templates per type → about 24 val and 24 test photos. E4 refuses test without
a val-selected threshold and checks flag consistency. HEIC handled in manifest, QA and fixtures.

### O-1 (minor) – Tesseract version only from PATH
- `blackglass/eval/_common.py:66` `tesseract_version()` runs `tesseract` from PATH. On Windows the UB-Mannheim install
  is usually not on PATH, so run manifests would record `null`. Suggested: fall back to `blackglass.ocr.tesseract_cmd()`
  (config → `$TESSERACT_CMD` → PATH → `C:\Program Files\Tesseract-OCR\tesseract.exe`).

### O-2 (info) – integration order
- Cemre's branch is behind `e687514`; when integrating, expect only the README conflict (§1.2).
- Photo QA in `outputs/qa/20261212T141718Z/` predates the 13 Dec uploads; rerun after the deadline.

## 6. Çağlar – OCR/E2, E4 score (self-check)

- Compatible with Oğuz (E4) and Cemre (Region); 150 own tests pass on Python 3.13 and 3.11.
- Photos uploaded: 36/36 in Drive Photos, named `<template>__caglar__NN.HEIC`, no GPS (checked on device).
- Stale cell: `docs/handoffs/status.md:10` still lists "G0 sign-off" as a blocker – already confirmed; to be updated.
- Still blocked on: val/test target-line ground truth (`data/annotations/targets_<split>.jsonl`) for E2;
  Oğuz's val fixtures (`manifests/e4_fixtures.csv`) for threshold selection.

---

## 7. Action list

| # | Owner | Action | Blocks |
|---|---|---|---|
| 1 | Cemre | HEIC support in loaders + derived JPG/PNG in YOLO dataset (C-1) | E1, training, label QA |
| 2 | Cemre + Deniz | Agree `detect(image_rgb, *, backend, config)` call in E1; record decision (C-2) | E1 classical |
| 3 | Cemre | Rebase on `e687514`, pin `ultralytics`, require frozen val config for test, use `_common` (C-3…C-5) | G2/G3 hygiene |
| 4 | Berra, Deniz | Publish branch + handoff; implement against BG-C1 interfaces above | E3, UI, E1 classical |
| 5 | Cemre, Berra, Deniz | G0 sign-off in `docs/decisions.md` (Berra also D-G0-14) | G0 |
| 6 | Oğuz | Rerun photo QA after 13 Dec, freeze split; optional O-1 fix | G2 |
| 7 | Everyone | Annotate own photos, transcribe val/test target lines after split freeze | E1, E2, E3 |
