# Handoff — Çağlar (OCR + preprocessing, E2, E4 score + threshold)

| Item | Value |
|---|---|
| Work package | `BLACKGLASS_Caglar_Work_Package` (A1–A5) + BG-C1 common contract |
| Contract | BG-C1/1, SHA-256 `ffca0d1a…10b5` (unchanged; `tests/test_contracts.py` passes) |
| Branch | `feature/caglar-ocr-score` (package name). Pushed. Includes `feature/oguz-data-e4` up to `59947b9`. |
| Instructor approval | Oğuz reported it on 2026-12-12 (D-G0-1). The written evidence is not in the repo yet, so it is still MANUAL_ACTION_REQUIRED for Oğuz. |
| G0 sign-off | **Confirmed by Çağlar on 2026-12-13** in `docs/decisions.md` (BG-C1/1 + D-G0-1…13). Çağlar's OCR/CER/E2 policy is recorded as D-G0-14, confirmed by Berra on 2026-12-15 (on Berra's branch); Oğuz, Cemre and Deniz pending. |
| Last update | 2026-12-20 (data/integration audit `docs/reviews/2026-12-20_caglar_data_audit.md`, D-G2-2 target ids, E4 threshold frozen, 235 tests); 2026-12-18 (Cemre's 17 Dec review fixed, 200 tests; merged Oğuz's split v1); 2026-12-15 (Berra cross-review, labels); full audit 2026-12-13 on Windows 11, Python 3.13.14 venv, Tesseract 5.4.0.20240606 (UB-Mannheim), CPU only |

## Gate readiness (each gate reported separately)

| Gate | Status | Evidence / blocker |
|---|---|---|
| G1 OCR wrapper, config, adapter, CPU smoke | **COMPLETE** (code), real smoke run with `eng` | `pytest`: 150 passed, 0 skipped; 4 of those are real-Tesseract smoke tests |
| G1 histogram score and tests | **COMPLETE** | `tests/test_steganalysis.py` |
| G1 E2 runner | **IMPLEMENTED_INTEGRATION_PENDING** | Mock-tested end to end; the real run is blocked (rows below) |
| G1 Tesseract `tur` language data | **COMPLETE** (this machine) | `tur.traineddata` from `tesseract-ocr/tessdata_fast` (sha256 `7393381111e1…c6b7`, 4,550,554 B) in `C:\Users\cagla\tessdata`, user env `TESSDATA_PREFIX` set with `setx`; `readiness()` → `ready: True ['eng','osd','tur']` |
| G2 frozen preprocessing parameters | **COMPLETE** (2026-12-21) | `python -m blackglass.eval e2 --split val --tune` on the complete val cohort (262 lines, 249 verified, 13 illegible; 24 photos + 3 screenshots, every file SHA-256 checked). Frozen `configs/validation-selected/ocr_preprocessing.json` (`record_sha256` `4f805ff1…d82c`): `clahe_clip` 1.0, `clahe_tile` 4, `adaptive_block` 31, `adaptive_c` 15, `crop_pad_px` 4, line PSM 7, Tesseract 5.4.0, `tur+eng`. Val mean / median CER: raw 0.3581 / 0.0588, gray_scale2x 0.3579 / 0.0714, clahe 0.3650 / 0.1000, adaptive 0.5270 / 0.5000 (screenshots ≤ 0.005 in every mode). Both selections lie on a grid edge (lowest clip, highest C); the grid is fixed by D-G0-14, so this is reported as a limitation, not extended. Evidence: `docs/caglar/e2-validation/`. Checked with E2's `_read_frozen`/`_check_selection` and E3's `_validate_selected` (val and test cohorts). |
| G2 frozen E4 threshold | **COMPLETE** (2026-12-20) | `configs/validation-selected/e4_threshold.json` (commit `7361569`, code `7626e19`): threshold 0.028731875949435767, val BA pooled 0.71875, lsb010 0.5833, lsb050 0.8542; 24 covers × 3. The 72 val PNGs were rebuilt from the original photos with the frozen recipe and each matched its SHA-256 in `e4_fixtures.csv` before it was written (git-ignored `data/fixtures/e4/val/`); no manifest was rewritten. |
| G2 real CPU smoke on a verified val clean/embedded pair | **COMPLETE** (2026-12-20) | `python -m blackglass.steganalysis score data/fixtures/e4/val/photo_01b2166317ed__{clean,lsb010,lsb050}.png --threshold-file …`: scores 0.02965 / 0.02657 / 0.01554, flagged false / true / true |
| G3 official E2 | **COMPLETE** (2026-12-21, run once) | `python -m blackglass.eval e2 --split test` on `aa89279` with the frozen val config, same machine and versions. Cohort complete: 262 lines, 229 verified, 33 illegible excluded; 191 photo and 38 screenshot lines, no OCR failure. Test mean / median CER (paired, n = 229): raw 0.2920 / 0.0000, gray_scale2x 0.2850 / 0.0000, clahe 0.2908 / 0.0000, adaptive 0.6148 / 0.7692. Photos: raw 0.349, gray_scale2x 0.341, clahe 0.348, adaptive 0.688. Screenshots: ≤ 0.006 except adaptive 0.245 (noise and merged glyphs on the `email_view_002` and `hr_table_001` rows). Lines where a mode raised CER over raw: gray_scale2x 36, clahe 42, adaptive 142. Evidence: `docs/caglar/e2-test/`. |
| A1 36 photos | **COMPLETE** | 36/36 in Drive Photos with canonical names (listing checked 2026-12-15), original HEIC files. One photo checked on the phone shows no location; Oğuz's QA must confirm GPS for all |
| A1 box labels | **COMPLETE** | 36 files in `data/labels/` (20 `screen`, 16 `paper_document`), proposed by Claude and approved by Çağlar on 2026-12-15; Cemre's format check passes. Boxes were drawn on 960×1280 / 1200×1600 copies with the same framing as the Drive originals. Screen boxes cover the lid with bezel, without the keyboard. In five dark photos the bezel is invisible, so the box follows the lit panel (`email_view_004__02`, `hr_table_001__01`, `hr_table_006__01`, `profile_settings_003__01`, `profile_settings_008__01`); to be confirmed with Cemre |
| A1 val/test line transcription | **COMPLETE** (2026-12-20) | `data/annotations/caglar/targets_val.jsonl` (20 lines, invoice_002: 20 verified) and `targets_test.jsonl` (52 lines, hr_table_001: 39 verified, 13 illegible), canonical ids (D-G2-2), `verified_by` Çağlar Mesci. Checked by Çağlar on the review page (boxes: Codex draft of 18 Dec, unchanged). The 13 rows of `hr_table_001__caglar__01` (dark, far, glare on e-mail/phone/ID digits) were set to `illegible` with empty text by Çağlar's decision (D-G0-8: never guessed). `e2.read_targets` and `e2.check_cohort` accept both files; the 8 images are fully covered. Merge into the team files `data/annotations/targets_<split>.jsonl` waits for the other members' lines. |

## Changed files

| File | Contents |
|---|---|
| `blackglass/ocr.py` | `ocr`, `preprocess`, `effective_block`, `full_image_region`, `resolve_config`, `load_config`, `tesseract_cmd`, `tesseract_info`, `readiness` |
| `blackglass/text_metrics.py` | **Shared with Berra (E3):** `normalize_text`, `edit_distance`, `cer`, `tokens`, `NORMALIZATION_POLICY` |
| `blackglass/steganalysis.py` | `score_png`, `score_array`, `check_png_header`, `decode_png_rgb`, `ui_label`, `select_threshold`, `select_from_manifest`, `load_threshold`, CLI |
| `blackglass/eval/e2.py` | `python -m blackglass.eval e2` |
| `tests/test_ocr.py`, `tests/test_e2.py`, `tests/test_steganalysis.py` | 63 tests (4 use the real engine) |
| `docs/caglar/METHOD.md` | Report draft: §4.1/§4.2/E2/E4 method, limitations, APA references; all results are placeholders |
| `requirements.txt` | Appended my section: `opencv-python-headless==5.1.0.95`, `pytesseract==0.3.13` (Oğuz owns this file, please review) |
| `docs/handoffs/status.md` | My row only |

No other owner's file was edited.

## Public interfaces and exact imports

### OCR

```python
from blackglass.ocr import ocr, full_image_region, load_config, readiness
cfg = load_config()                       # frozen val params; before G2 pass None (defaults)
res = ocr(image_rgb, regions, preprocessing="raw" | "gray_scale2x" | "clahe" | "adaptive", config=cfg)
res.status            # OCRStatus.OK / OCRStatus.ERROR
res.words, res.lines  # Word/TextLine with canonical original-pixel boxes
res.warnings          # "ocr_failed:<region_id>: <reason>", "partial: k/n regions failed", overlap notes
```

- **Regions:** any object with `id` and `box`, such as Cemre's `Region`. For screenshots and for E3 full-image verification, use `full_image_region(img)` (id `"full"`).
- **Modes are cumulative, in this order:**
  1. `raw`: the unaltered RGB crop.
  2. `gray_scale2x`: explicit `RGB2GRAY`, then bicubic upscale ×`scale`.
  3. `clahe`: the above plus CLAHE.
  4. `adaptive`: the above plus adaptive Gaussian threshold.
- **E3 (Berra):** uses `raw` and `adaptive`.
- **Geometry:**
  - The actual per-axis scale is computed as output size / input size.
  - Boxes are mapped back through that scale and the crop offset, then floored or ceiled and clipped once to the region.
  - The input array is never modified.
- **Tiny-crop policy:**
  - The adaptive block shrinks to the largest odd value ≤ the shorter side, never below 3.
  - If the shorter side is under 3 px, thresholding is skipped.
- **Failure codes:**
  - `status=error` when any region fails. Successful regions are still returned as a partial result.
  - `ok` with no words is a valid empty reading, not a failure.
  - Invalid arguments raise `ValueError`.
  - OCR text is never written to warnings or logs.
- **Config keys** (allow-list; any other key raises `ValueError`):

  | Key | Default |
  |---|---|
  | `lang` | `tur+eng` |
  | `oem` | 1 (LSTM) |
  | `psm` | 3 (E2 line crops use 7) |
  | `scale` | 2.0 |
  | `clahe_clip` | 2.0 |
  | `clahe_tile` | 8 |
  | `adaptive_block` | 31 |
  | `adaptive_c` | 10 |
  | `timeout_s` | 60 |
  | `tesseract_cmd` | — |

- **Finding the binary:** config, then `$TESSERACT_CMD`, then `PATH`, then `C:\Program Files\Tesseract-OCR\tesseract.exe`. `readiness()` requires major version 5 and checks the language data.
- **Confidence policy:** Tesseract word confidence on its 0..100 scale. `conf < 0`, NaN, non-numeric values and empty text are excluded.

### CER (E2 and E3)

```python
from blackglass.text_metrics import cer, normalize_text, tokens, NORMALIZATION_POLICY
cer(reference, hypothesis) -> (cer, edits, ref_chars)
```

- **Normalisation:** NFC, case-sensitive, whitespace collapsed, punctuation kept.
- **Edge cases:** CER can exceed 1. An empty reference raises `ValueError`. An empty successful output scores 1.0.

### E4 score

```python
from blackglass.steganalysis import score_png, load_threshold, ui_label
r = score_png(original_png_bytes, threshold=load_threshold())   # never the redacted/resized image
ui_label(r)  # exactly "LSB signal flagged" / "No LSB signal flagged" when ok
```

- **Statuses:**
  - `ok`: flagged when `score <= threshold`.
  - `not_calibrated`: a score but no threshold.
  - `unsupported`: anything that is not an 8-bit truecolor RGB PNG, has `tRNS` or `acTL`, fails a CRC check, or is not a PNG.
  - `error`: a decoder failure or an invalid threshold.
- **Threshold file** (`configs/validation-selected/e4_threshold.json`, written by `python -m blackglass.steganalysis select`):
  - follows `schemas/e4_threshold.schema.json`;
  - also records `score_definition`, `candidate_method`, `pooling` and per-rate validation balanced accuracy;
  - refuses dry-run fixtures, unverified fixtures, sha256 mismatches and missing conditions;
  - never opens test files;
  - never overwrites an existing file without `--force`.

### E2 CLI

```
python -m blackglass.eval e2 --split val --tune      # val only: grid search + freeze configs/validation-selected/ocr_preprocessing.json
python -m blackglass.eval e2 --split val|test       # test refuses without the frozen val config
  [--targets data/annotations/targets_<split>.jsonl] [--pad 4] [--manifest] [--config] [--out outputs/e2] [--root .]
```

- **Outputs:** `outputs/e2/<split>/<run>/` contains `metrics.json`, `per_sample.csv`, `run_manifest.json` and `figures/`.
  - `metrics.json`, per mode: coverage and unavailable counts; paired-cohort mean, median and sum of CER; all-ok stats; char-weighted CER; a per-kind breakdown.
  - `metrics.json`, run level: the `complete` flag, lines where preprocessing raised CER, and tuning trials.
  - `per_sample.csv`: one row per line and mode, including `delta_vs_raw`.
  - `figures/`: `cer_by_mode.png` and `examples_before_after.png`.
- **Tuning:**
  - Stage 1 selects CLAHE `clip × tile` by the `clahe` mode.
  - Stage 2 selects threshold `block × C` by the `adaptive` mode.
  - Objective: mean CER. Tie-break: median CER, then grid order.
- **Blocked inputs:** missing Tesseract 5, missing language data, missing ground truth or missing verified lines print `BLOCKED` and exit with 1.

## Evidence (commands and real outputs, 2026-12-13)

```
python -m pytest -q                         -> 150 passed in 10.39s   (87 pre-existing + 63 new, 0 skipped)
                                            -> 2026-12-15, after merging 59947b9: 151 passed in 8.58s (Python 3.13.14, 0 skipped)
tesseract --version                         -> tesseract v5.4.0.20240606, leptonica-1.84.1
python -m blackglass.eval e2 --split val    -> before tur: BLOCKED: Tesseract language data missing: tur (exit 1)
                                            -> after tur:  BLOCKED: no verified target-line ground truth at data/annotations/targets_val.jsonl (exit 1)
python -m blackglass.steganalysis select    -> BLOCKED: [Errno 2] No such file ... e4_fixtures.csv  (exit 1)
python -m blackglass.eval e4 --split val    -> error: BLOCKED: fixture manifest is missing ...      (exit 1)
```

A real-engine OCR smoke was run on a fictional two-line synthetic image with an uneven background (`lang=eng`, `psm 6`, default untuned parameters). It is development evidence only, **not E2 data**:

| Mode | Time | Line 1 | Line 2 |
|---|---|---|---|
| raw | 0.45 s | `Invoice No: INV-2026-0042` | `Email: demo.user@example.com` |
| gray_scale2x | 0.14 s | identical to raw | identical to raw |
| clahe | 0.14 s | identical to raw | identical to raw |
| adaptive | 0.13 s | `Invoice No: Nvrzozeron?` | `Email: demo.user@exampie-com` |

Box example: `full/l000` → `(17, 39, 402, 60)` in original pixels.

Turkish check (real engine, fictional text rendered in Arial 34 px, `raw`, `psm 6`; development evidence, not E2):

| lang | `Öğrenci: Ayşe Yılmaz Çiftçi` | `İletişim: ornek.kisi@example.com` |
|---|---|---|
| `tur+eng` | exact, CER 0.000 | exact, CER 0.000 |
| `eng` only | `OGrenci: Ayse Yilmaz Ciftci`, CER 0.222 | `iletisim: …`, CER 0.062 |

This justifies `lang=tur+eng`: without `tur`, every Turkish character is lost.

**Observation:** with *untuned* block 31 / C 10, adaptive thresholding damaged text that crossed the background step. This is exactly the kind of failure E2 must measure. It also motivates tuning on val, and it must not be presented as a result.

## Known issues and risks

1. **`tur` language data: resolved on this machine.**
   - The UB-Mannheim winget package ships only `eng` and `osd`.
   - `tur.traineddata` (`tessdata_fast` variant) plus copies of `eng` and `osd` are in `C:\Users\cagla\tessdata`, and the user environment variable `TESSDATA_PREFIX` points there.
   - Why not under `AppData\Local`: the Microsoft Store Python virtualises that folder, so its child processes could not see the files.
   - Every teammate who runs OCR needs the same `tur` file. Record the `tessdata_fast` variant in the report.
2. **Score limitation:** clean covers with balanced histograms give low scores, and embedding barely changes them (`test_balanced_cover_limits_signal`). Expect overlap, especially at 0.10. Do not claim the score improves for every image.
3. **Python version: checked.**
   - `python -m pytest -q` gives 150 passed on **Python 3.11.14** (fresh venv from `miniconda3/envs/py311`, `pip install -r requirements.txt`, real Tesseract with `TESSDATA_PREFIX` set).
   - Same result on Python 3.13.14.
4. **OpenCV variant:** the pin is `opencv-python-headless`. Agree with Deniz on one OpenCV package; the two variants cannot coexist.\g<1>
6. **Cemre's review of 17 Dec 2026: resolved** in this branch. E2 checks the whole split cohort
   (every val/test photo and designated screenshot needs target records; missing images are listed in
   `metrics.json`, never `complete`, and `--tune`/`--split test` refuse them) with one target rule set
   (`read_targets` + `check_cohort`, shared with E3). The frozen `crop_pad_px` is reused on every later
   run and a different `--pad` is refused. E4 `select` requires one clean/lsb010/lsb050 fixture per val
   cover and Oğuz's fixture checks; `load_threshold` uses E4's `ThresholdConfig.read`. Merged with all
   branches: 281 tests, 280 passed (the remaining UI test needs `gradio`, not installed here).
6. **Branch renamed** from `feature/caglar-ocr-e2-score` to `feature/caglar-ocr-score` to match the package. Nothing had been pushed under the old name.

## Dependencies: who must deliver what, and how to resume

| Needed | From | Then run |
|---|---|---|
| Verified val/test target lines (`data/annotations/targets_{val,test}.jsonl`) and the frozen split | all members transcribe; Oğuz publishes the manifest and split | `eval e2 --split val --tune`, then `eval e2 --split test` once |
| Verified val E4 fixtures (`fixtures build --split val`, not dry-run) | Oğuz | `python -m blackglass.steganalysis select`; real smoke: `python -m blackglass.steganalysis score <clean.png>` and `… <lsb050.png>` |
| Frozen threshold file | Çağlar → Oğuz (E4 test run), Deniz (UI) | Oğuz: `eval e4 --split test --scorer real` |
| G0 sign-off | all five | add to `docs/decisions.md` |

## Integration notes per teammate

- **Berra (E3):**
  - Import `cer`, `tokens` and `normalize_text` from `blackglass.text_metrics`.
  - Re-OCR the decoded exported PNG with `ocr(img, [full_image_region(img)], preprocessing="raw"|"adaptive", config=load_config())`.
  - Treat `status == error` as a failure, not as "no text left".
- **Deniz (UI):**
  - OCR overlays use `res.lines[*].box` (already in original pixels).
  - For the PNG check, call `score_png` on the uploaded original bytes only, and show `ui_label(result)`.
- **Oğuz (E4):**
  - The scorer is `blackglass.steganalysis:score_png`, and `e4._real_scorer(None)` finds it (tested).
  - The threshold file comes from `steganalysis select`.

## Requirements traceability (work package → implementation → evidence → status)

| Source | Requirement | Implementation | Test / evidence | Status |
|---|---|---|---|---|
| A1 | 36 real photos, annotations, val/test transcriptions | photos on Drive; `data/labels/` | Drive listing 36/36; 36/36 labels approved by Çağlar; transcription waits for the split | MANUAL_ACTION_REQUIRED |
| A2 | Tesseract 5 local CPU, version and language validation, options recorded | `tesseract_info`, `readiness` | `test_readiness_reports_missing_language`; real 5.4.0 with `tur`, `eng` detected | COMPLETE |
| A2 | Timeout and error handling, no external service | `timeout_s`, structured `ocr_failed` | `test_tesseract_failure_is_structured_error`, `test_missing_binary_is_error` | COMPLETE |
| A2 | Words with confidence, lines by block/par/line, original boxes, stable IDs | `_parse_data`, `_map_box` | `test_line_grouping_*`, `test_boxes_map_back_*`, `test_multiple_regions_ids_and_determinism` | COMPLETE |
| A2 | Full-image region for screenshots | `full_image_region` | `test_full_image_region` | COMPLETE |
| A2 | Empty valid vs failure vs partial | `ocr` | `test_empty_valid_output_is_ok`, `test_partial_failure_keeps_successful_regions`, `test_malformed_output_is_error` | COMPLETE |
| A2 | No raw text in logs | warnings carry ids and reasons only | `test_warnings_do_not_contain_ocr_text` | COMPLETE |
| A2 | Exact cumulative modes, explicit RGB conversion, odd block ≥ 3, tiny-crop policy | `preprocess`, `effective_block` | `test_preprocess_cumulative_*`, `test_explicit_rgb_to_gray_conversion`, `test_tiny_crops` | COMPLETE |
| A2 | Actual scale tracking, inverse mapping with crop offset, clamp once, input unchanged | `preprocess` returns (sx, sy) | `test_odd_dimensions_actual_scale_and_round_trip`, `test_box_at_image_boundary` | COMPLETE |
| A2 | Unicode, confidence filtering | `_parse_data` | `test_confidence_filter_and_unicode` | COMPLETE |
| A2 | Val-only tuning, frozen before test, no per-image mode choice | `e2.tune`, `--tune` val-only, test needs frozen file | `test_e2_tune_freezes_config`, `test_e2_test_split_requires_frozen_config` | IMPLEMENTED (needs data) |
| A2 | Real CPU smoke on a fictional sample | `test_real_tesseract_smoke` (4 modes) + manual run above | 4 passed with real Tesseract 5.4.0 | COMPLETE |
| A2/A3 | Reusable CER and documented normalisation | `text_metrics.py` | `test_edit_distance_and_cer`, `test_cer_empty_output_and_mode_identity` | COMPLETE |
| A3 | Same annotated crops in all 4 modes; photo and screenshot counts | `evaluate_lines`, `counts.verified_by_kind` | `test_e2_val_run_writes_artifacts` | IMPLEMENTED (needs data) |
| A3 | CER > 1, empty reference excluded, empty output = 1, failures unavailable, coverage | `text_metrics.cer`, `summarize` | `test_ocr_failures_are_unavailable_not_zero` | COMPLETE |
| A3 | Mean/median per mode, numerator/count, comparable cohort, per-line paired change, char-weighted separately | `summarize`, `paired_cohort`, `add_deltas` | `test_per_line_delta_vs_raw` | COMPLETE |
| A3 | Qualitative before/after and regressions | `write_figures`, `regressions` | figures written in mock run | IMPLEMENTED (needs data) |
| A3 | CLI, metrics, CSV, charts, run metadata, no test tuning | `eval/e2.py` | `test_e2_*`; real run BLOCKED (ground truth) | BLOCKED |
| A4 | Only original 8-bit RGB PNG; unsupported otherwise | `check_png_header`, `decode_png_rgb` | `test_unsupported_inputs_are_never_clean`, `test_corrupt_png_*` | COMPLETE |
| A4 | Exact formula, int64 signed, count validation, [0, 1] | `score_array` | `test_score_array_hand_computed`, `test_balanced_counts_score_zero_and_constant_score_one`, `test_channel_averaging_and_signed_arithmetic`, matches reference scorer | COMPLETE |
| A4 | `not_calibrated` with score; `flagged` None until calibrated | `score_png` | `test_status_rules` | COMPLETE |
| A4 | BA threshold, unique scores + endpoint, lowest on ties, pooled clean once, provenance | `select_threshold`, `select_from_manifest` | `test_select_threshold_rules`, `test_select_cli_writes_schema_record` | COMPLETE (code) |
| A4 | Missing classes → blocked; no test access | `select_from_manifest` | `test_select_blocked_on_missing_condition`, `test_select_never_reads_test_fixtures` | COMPLETE |
| A4 | Exact UI labels | `ui_label` | `test_ui_labels_exact` | COMPLETE |
| A4 | Deterministic score | — | `test_score_is_deterministic` | COMPLETE |
| A4 | Real smoke on Oğuz's verified val pair; frozen threshold | CLI `score` / `select` | needs fixtures | BLOCKED |
| A5 | Report method, limitations, citations | `docs/caglar/METHOD.md` | draft, placeholders only | IMPLEMENTED (results pending) |
| A5 | Cross-review of Berra | [review](../reviews/2026-12-15_berra_cross_review.md) | 182 tests on Berra's branch, 191 with Cemre merged | COMPLETE |
| A5 | Backup for OCR/redaction; review E4 with Oğuz | [integration review](../reviews/2026-12-13_integration_review.md) | E4 code path reviewed; real run needs fixtures | IMPLEMENTED (needs data) |

## Proposed commit and PR description

Commit message:

```
BG-C1 G1 (caglar): OCR wrapper + cumulative preprocessing, shared CER, E2 runner, E4 histogram score + val threshold selection

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```

PR description: the scope and gate table above. 151 tests pass, including real Tesseract 5.4.0 smoke tests. The official E2 and E4 threshold runs are BLOCKED on target-line ground truth and val fixtures. No measured results are included.
