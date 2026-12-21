# Technical Handoff — Cemre (YOLO11n, Annotation QA & E1)

- **Owner:** Cemre (`https://github.com/cemrekarabulut`)
- **Contract version:** `BG-C1` (SHA-256 UTF-8: `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5`)
- **Repository:** `https://github.com/berramiynat-debug/StegaSnap`
- **Branch:** `feature/cemre-yolo-e1`
- **Base commit (Oğuz G1):** `2888b8e` (`origin/feature/oguz-data-e4`)
- **Prior Cemre head commit:** `106ee13` (current working tree has BG-C1 upgrades uncommitted until team review/approval)
- **Date:** 2026-12-12
- **Authorization status:** Written instructor approval (Proposal V6 p. 9) is **not** evidenced in the repository; implementation authorization confirmation remains pending team verification.

---

## Current delivery status

| Work | Evidence | Status |
|---|---|---|
| C1 · Labels and QA | [172 label checks, 20 sampled reviews and follow-up notes](../cemre/e1-validation/README.md) | COMPLETE |
| C2 · Training and CPU validation | [Threshold](../../configs/validation-selected/yolo_threshold.json) and [Python 3.11 repeat](../cemre/e1-validation/cpu_311.json) | COMPLETE |
| C3 · E1 evaluation | [24 test photos and error analysis](../cemre/e1-test/README.md) | COMPLETE |
| C4 · Report and presentation contribution | [Report text](../cemre/report-e1.md), [speaker notes](../cemre/sunum.md), [offline demo](../cemre/demo.html) | IMPLEMENTED_INTEGRATION_PENDING |
| G4 · Team packaging | Merge, model distribution, final report and presentation assembly | MANUAL_ACTION_REQUIRED |

The model is distributed separately. Verify the checksum in the E1 run manifest before loading it. The report text is in English and the presenter notes are in Turkish. The demo uses recorded measurements and requires no photo access. The real E1 test was run once.

### Merge rehearsal

An isolated integration preview started from Oğuz `f3aa1e5` (including Çağlar), then considered Cemre `93dbc8f`, Deniz `81735d5` and Berra `2352913`. For the selected tests it retained Cemre's detection and E1 files, Deniz's classical detector, Berra's E2 cohort integration and E2 tests, and the longer `target_ids.py` from Oğuz's branch with the converter. Keep Çağlar's additional regression cases when reconciling the E2 test files. The preview did not test the union of both E2 suites.

Two E3 tests still read the historical manifest location. A separate proposed reader update passed the selected E1, classical, E2, target ID and E3 checks in the preview (144 passed, one real OCR test skipped because Tesseract 5 with Turkish and English was unavailable). The proposal has not been applied to Berra's branch. This was not a full test of a merged main branch.

## 21 December 2026 — E1 delivery

The [official test report](../cemre/e1-test/README.md) and [validation report](../cemre/e1-validation/README.md) supersede the preliminary results below. E1 ran once on 24 test photos with Cemre's `6b5f48b` and Deniz's `81735d5` detector and loader. No paper ground truth was present. Keep the validation-selected settings fixed. Use the LF label blobs from each owner and check the weight digest before inference.

The [portable run record](../cemre/e1-test/run_manifest.json) contains the exact detector settings, input hashes and command with portable paths. The [CPU compatibility record](../cemre/e1-validation/cpu_311.json) verifies the separate validation repeat against Oğuz's `6592c60` lock. The GPU training environment remains separate.

Tests on the Cemre branch passed (40 E1, 137 total). The separate combined E1, classical and E3 suite had 114 passes, two legacy manifest path failures and one Tesseract language-pack skip. Berra's two test readers still need the path and key changes listed in the validation report. The real E3 freeze was unavailable when E1 ran. Cross-check the detector hashes before E3.

## 20 December 2026 integration follow-up

- Cemre verified 28 validation and 32 test lines across 12 photos. The files in
  `data/annotations/cemre/` use original template line IDs under D-G2-2. They cover
  Cemre's share only. Preserve the annotator and human reviewer when merging.
- The [QA and Deniz review](../cemre/2026-12-18_QA_ve_Deniz_incelemesi.md) covers
  the screen policy and December 20 follow-up. Displayed documents remain screens.
- E1 now exports `per_owner.csv` and JSON `by_owner` metrics. Include the
  [split limitations](../cemre/COLAB_TRAINING.md#5-reading-e1-results) in the report.

## 18 December 2026 integration follow-up

- Full annotation QA uses all manifest photo stems. Use `--check-labels --member cemre` for
  a partial check and rerun `--check-labels` without a filter before training.
- YOLO and classical detection use the same count-based macro F1. The YOLO sweep selects
  the threshold before rounding. Recompute any thresholds selected with the older formula.
- Use `configs/validation-selected/yolo_threshold.json` for E1, Deniz's UI and Berra's E3.
  The classical file is `configs/validation-selected/classical_detection.json`.
  E1 verifies the manifest and detector inputs before test and blocks mixed runs containing test photos.
- Windows CPU checks on Python 3.13 passed all 34 E1 tests and all 131 branch tests.
  Against the 172 manifest photos, the 36 labels from Deniz's `a4fdc25` snapshot passed
  the `caglar` member check. Full QA reported 136 missing files. The 24 screenshots
  required no labels.
- A separate synthetic run used Deniz's tuner and disposable YOLO11n weights. Both
  detectors completed E1. Changing one validation label then blocked test evaluation.
  Official metrics still require the real photos, verified labels, trained weights and
  both validation-selected files on the integrated branch.

## 16 December 2026 review follow-up

- The E1 branch includes Oğuz's `9f4e863`, with split v1 and the frozen manifest hashes intact.
- The canonical loader supports HEIC for detection and label overlays. YOLO dataset preparation
  writes oriented RGB PNG derivatives and records each pair of SHA-256 hashes in `dataset_info.json`.
- E1 passes canonical RGB to YOLO and Deniz's classical detector. Each enabled backend needs a
  validation-selected config for the test split. E1 uses the shared run directory and manifest helpers.
- Cemre's BG-C1/1 and D-G0-14 approvals are in [the decision record](../decisions.md).
  The [current commands and dependency pins](../cemre/COLAB_TRAINING.md) supersede the initial
  handoff commands below. Official E1 still needs the raw photos, verified labels, trained weights,
  Deniz's module on the integration branch, and both validation-selected config files.
- On Windows with Python 3.13, the branch passed all 107 tests including the oriented HEIC fixture.
  A separate CPU check ran both Deniz's `a4fdc25` detector and Ultralytics 8.4.240 through E1 on a
  fictional HEIC photo with temporary model weights. The test preflight blocked missing validation
  settings. This check produced no official E1 measurements.

---

<details>
<summary>Historical handoff of 12 December 2026, including superseded blockers</summary>

Sections 1–7 below record the initial state. The dated follow-ups above supersede
the original test counts, dataset estimates, blockers and setup instructions.

## 1. Scope & Ownership Boundaries

**Owned and modified by Cemre:**
- `blackglass/detection/__init__.py`
- `blackglass/detection/types.py` — canonical BG-C1 `Box` (`floor`/`ceil`/clip, half-open integer xyxy), `Region`, backward-compatible `Detection` alias
- `blackglass/detection/labels.py` — YOLO↔canonical round-trip conversion, strict syntax/duplicate/mismatch/leakage QA (`qa_annotations`), overlay renderer, CLI
- `blackglass/detection/yolo.py` — local lazy-loading `YoloDetector` (CPU default, no hidden downloads, RGB→BGR conversion at Ultralytics boundary, deterministic sort & stable IDs, no double-unletterbox), `detect(image_rgb, *, backend="yolo", config=None)`
- `blackglass/detection/dataset.py` — builds `data/yolo_dataset/{images,labels}/{train,val,test}` from manifest (`kind == "photo"` only) + writes `dataset_info.json` with manifest SHA-256
- `blackglass/detection/train_yolo.py` — Colab GPU YOLO11n training wrapper + reproducibility metadata + validation-only **macro F1** confidence threshold selection (`higher_overall_precision_then_higher_conf` tie-break)
- `blackglass/eval/e1.py` — E1 evaluator (`python -m blackglass.eval e1`): highest-IoU greedy matching with deterministic `(pred.id, gt.id)` tie-break, `IoU >= 0.5`, same class, error-coverage tracking (`incomplete: true`, never silently dropping failed images), unique output directories, `metrics.json`, `per_sample.csv`, `per_class.csv`, `matches.csv`, `run_manifest.json`, comparison plot, qualitative overlays
- `configs/yolo_dataset.yaml`, `configs/yolo_train.yaml`
- `docs/cemre/ANNOTATION_GUIDE.md`, `docs/cemre/COLAB_TRAINING.md`, `docs/handoffs/cemre.md`
- `tests/test_e1.py`
- `README.md` (only the 3 `TODO(Cemre)` lines, already committed in `106ee13`)

**Not modified (teammate-owned):**
- `blackglass/data/`, `blackglass/stego/`, `blackglass/eval/e4.py`, `blackglass/eval/__main__.py`, `tools/templates/`, `docs/oguz/`, `manifests/`, `tests/test_manifest.py`, `tests/test_split.py`, `tests/test_fixtures.py`, `tests/test_e4.py`, `tests/test_smoke.py`, `requirements.txt`.

---

## 2. Environment, Commands & Actual Test Evidence

**Actual local environment observed:**
- Python `3.13.5` (`C:\Python313\python.exe`) — **note:** Python `3.11` (required by Proposal V6 / README) is not installed on this machine.
- `ultralytics`, `torch`, `pyyaml`, `scikit-learn`, `pandas`, `faker` are **not** installed in global Python 3.13.

### Executed commands and real outputs

1. **Cemre unit & CPU smoke suite:**
   ```powershell
   python -m pytest tests/test_e1.py -v
   ```
   **Result:** `9 passed in 1.40s` (exit code `0`).
   - `test_canonical_box_floor_ceil_clip_and_invalid` PASSED
   - `test_load_canonical_rgb_rejects_alpha_and_bad_dtype` PASSED
   - `test_mocked_ultralytics_parsing_nonsquare_and_deterministic_ids` PASSED
   - `test_yolo_detector_errors_and_backend_validation` PASSED
   - `test_round_trip_yolo_and_canonical_box` PASSED
   - `test_matching_exact_threshold_wrong_class_duplicates_and_ties` PASSED
   - `test_label_qa_checks_all_c1_rules` PASSED
   - `test_e1_end_to_end_outputs_and_error_coverage` PASSED
   - `test_prepare_yolo_dataset_and_macro_f1_threshold` PASSED

2. **Regression check against Oğuz's non-sklearn tests:**
   ```powershell
   python -m pytest tests/test_e1.py tests/test_smoke.py tests/test_manifest.py tests/test_split.py tests/test_fixtures.py -q
   ```
   **Result:** `1 failed, 38 passed, 1 skipped in 7.02s` (exit code `1`).
   - The **only** failure is `tests/test_smoke.py::test_dispatcher_missing_experiment_is_reported` (line 25, Oğuz's file, **not modified**): it assumes `blackglass/eval/e1.py` does not exist yet and asserts `"Cemre"` in stderr. Now that `e1.py` exists, it runs and prints `E1 error: No annotated photos found for split='test' in manifests\dataset_manifest.csv`.

3. **Not executed / blocked:**
   - `tests/test_e4.py`: not re-run in this turn (previously failed due to missing `sklearn` / `pandas` in global Python 3.13).
   - Real YOLO11n training (`train_yolo.py train`): `BLOCKED` (no `ultralytics`, no frozen `train`/`val` dataset & labels, no GPU locally).
   - Real YOLO11n CPU inference smoke with trained checkpoint: `BLOCKED` (no `weights/yolo11n_blackglass.pt`).
   - Official E1 evaluation on frozen `test` split: `BLOCKED` (no frozen `split_v1.json`, no verified test labels, no trained YOLO weights, no Deniz classical detector).

---

## 3. Inputs, Outputs & Schema Versions

- **Class map (proposed, confirm at G0):** `0: screen`, `1: paper_document`.
- **Canonical input image:** `H x W x 3 uint8 RGB` array (EXIF-transposed once). Alpha/palette modes (`RGBA`, `LA`, `P`) and non-`uint8` arrays raise `ValueError`.
- **Public detect signature:**
  ```python
  from blackglass.detection.yolo import detect
  regions: list[Region] = detect(image_rgb, backend="yolo", config={"weights": ..., "conf": ..., "iou": 0.50, "device": "cpu"})
  # Region = {id: str, box: tuple[int,int,int,int], label: "screen"|"paper_document", confidence: float|None}
  ```
- **E1 CLI (`python -m blackglass.eval e1`):**
  - Options include `--root`, `--manifest`, `--split {train,val,test,all}`, `--config`, `--classical-config`, `--out`, `--labels-dir`, `--weights`, `--conf`, `--classical module:func`, `--detector {both,yolo,classical}`, `--allow-overwrite`, `--check-labels` and `--member`.
  - Outputs (unique directory unless `--allow-overwrite`): `metrics.json`, `per_sample.csv`, `per_class.csv`, `matches.csv`, `run_manifest.json`, `figures/detector_comparison.png`, `figures/overlays/*.png`.
- **Validation threshold file** at `configs/validation-selected/yolo_threshold.json` contains `conf`, `selected_on=val`, `criterion=macro_f1`, `tie_break=higher_overall_precision_then_higher_conf`, `iou_threshold=0.5`, `val_metrics`, `sweep`, `weights_sha256`, `manifest_sha256` and `created_utc`.

---

## 4. Known Issues & Integration Notes

1. **`tests/test_smoke.py:25` (Oğuz):** Needs update once `feature/cemre-yolo-e1` is merged (check `e2` or `e3` as unimplemented instead of `e1`).
2. **Deniz (classical detector & UI):**
   - Integrate YOLO via `blackglass.detection.yolo:detect(image_rgb, backend="yolo", config=...)`.
   - E1 calls `blackglass.detection.classical:detect` as `detect(image_rgb, backend="classical", config=params)`. Classical `confidence` may be `None`.
3. **Berra (E3):** Receives canonical `Region` boxes from detection (`screen` / `paper_document`) in EXIF-oriented original-image pixel space.
4. **Oğuz (shared dependencies):** Pin tested `ultralytics`, `torch`, `pyyaml` versions in `requirements.txt` after Colab training verification; Cemre did not edit `requirements.txt` because exact tested versions are not yet installed.
5. **No real measurements:** Zero real E1 or YOLO metrics exist yet. Do **not** cite mock/smoke outputs in `report.pdf` or slides.

---

## 5. Gate-by-Gate Readiness

| Gate | Status | Notes |
|---|---|---|
| **G0 — Contract freeze** | `IMPLEMENTED_INTEGRATION_PENDING` | Annotation guide, class map (`0: screen, 1: paper_document`), canonical `Region`/`Box` contract, and QA checks implemented. Awaiting written instructor approval confirmation & all-team sign-off on `docs/decisions.md`. |
| **G1 — Parallel implementation** | `COMPLETE` (local CPU dev) | `blackglass/detection/` and `blackglass/eval/e1.py` implemented with 9/9 passing CPU tests and explicit error handling. Awaiting `ultralytics` / Python 3.11 env check. |
| **G2 — Data/config freeze & training** | `BLOCKED` | Blocked on: (1) Cemre + team 192 photos (deadline Dec 13 evening), (2) Oğuz QA + frozen `split_v1.json`, (3) verified YOLO `.txt` labels, (4) Colab GPU training & validation threshold freeze. |
| **G3 — Official E1 test** | `BLOCKED` | Blocked on G2 freeze + Deniz's classical detector backend. |
| **G4 — Delivery / report / slides** | `BLOCKED` | AI/ML methodology, E1 results, figures, and slides depend on G3 outputs. |

---

## 6. Requirements Traceability Table (BG-C1 / C1–C4)

| Source Section | Requirement | Implementation / Artifact | Test / Evidence | Status |
|---|---|---|---|---|
| **BG-C1 §1** | Confirm written instructor approval before implementation | Noted in handoff §0; no approval file in repo | Manual inspection of `docs/` | `MANUAL_ACTION_REQUIRED` |
| **BG-C1 §3** | Canonical `Box` (int half-open xyxy, `floor`/`ceil`, clip) & `Region` | `blackglass/detection/types.py` | `test_canonical_box_floor_ceil_clip_and_invalid` (PASS) | `COMPLETE` |
| **BG-C1 §3** | Canonical RGB uint8 input, reject alpha/non-uint8, explicit errors | `blackglass/detection/yolo.py:load_canonical_rgb` | `test_load_canonical_rgb_rejects_alpha_and_bad_dtype` (PASS) | `COMPLETE` |
| **BG-C1 §3** | `detect(image_rgb, *, backend, config) -> list[Region]` | `blackglass/detection/yolo.py:detect` | `test_yolo_detector_errors_and_backend_validation` (PASS) | `IMPLEMENTED_INTEGRATION_PENDING` (awaits Deniz UI & trained weights) |
| **C1** | Visual/technical annotation guide & class map (`0 screen`, `1 paper_document`) | `docs/cemre/ANNOTATION_GUIDE.md` | Reviewed against BG-C1 & Proposal V6 | `COMPLETE` |
| **C1** | QA script (missing, class, malformed, bounds, dup, mismatch, leakage, round-trip) | `blackglass/detection/labels.py` | `test_label_qa_checks_all_c1_rules`, `test_round_trip_yolo_and_canonical_box` (PASS) | `COMPLETE` |
| **C1** | Capture 40 assigned real photos (10 templates × 4 conditions, GPS off) | Manual camera capture | Not yet uploaded | `MANUAL_ACTION_REQUIRED` |
| **C1** | Team annotation sample QA + val/test target-line transcriptions | `docs/cemre/ANNOTATION_GUIDE.md` §4 | Awaits collected photos & split | `BLOCKED` |
| **C2** | Dataset builder from manifest (`kind=photo` only) + SHA-256 metadata | `blackglass/detection/dataset.py` | `test_prepare_yolo_dataset_and_macro_f1_threshold` (PASS) | `COMPLETE` |
| **C2** | YOLO11n config (CIoU/BCE/DFL, `patience=20`, Colab GPU, CPU inference) | `configs/yolo_train.yaml`, `configs/yolo_dataset.yaml`, `docs/cemre/COLAB_TRAINING.md` | Validated by design & tests | `COMPLETE` |
| **C2** | Validation threshold selection (macro F1, deterministic tie-break) | `blackglass/detection/train_yolo.py` | `test_prepare_yolo_dataset_and_macro_f1_threshold` (PASS) | `COMPLETE` |
| **C2** | Actual YOLO11n training, frozen `best.pt`, weight SHA-256, real CPU smoke | `weights/yolo11n_blackglass.pt` (missing) | Not executed | `BLOCKED` |
| **C2** | Mocked Ultralytics parsing, non-square, deterministic sort/IDs, no hidden download | `blackglass/detection/yolo.py` | `test_mocked_ultralytics_parsing_nonsquare_and_deterministic_ids`, `test_yolo_detector_errors_and_backend_validation` (PASS) | `COMPLETE` |
| **C3** | E1 evaluator (greedy highest-IoU, tie by ID, `IoU>=0.5`, same class, screenshots excluded) | `blackglass/eval/e1.py` | `test_matching_exact_threshold_wrong_class_duplicates_and_ties` (PASS) | `COMPLETE` |
| **C3** | Error coverage (`incomplete: true`, never drop errors) & unique run dir + full CSV/JSON outputs | `blackglass/eval/e1.py` | `test_e1_end_to_end_outputs_and_error_coverage` (PASS) | `COMPLETE` |
| **C3** | Official E1 test run (classical vs YOLO11n) + qualitative failure analysis | `outputs/e1/test/` (not yet generated) | Blocked on G2 freeze & Deniz classical detector | `BLOCKED` |
| **C4** | Technical handoff document | `docs/handoffs/cemre.md` (this file) | Present | `COMPLETE` |
| **C4** | Report sections (AI/ML method, E1 results) & demo slides | `report/`, `presentation/` (not yet created) | Blocked on G3 | `BLOCKED` |

---

## 7. Blockers, Next Owners & Resume Instructions

| Blocker | Owner | Resume Action |
|---|---|---|
| 40 assigned photos + team photo upload (due Dec 13 evening) | Cemre + All | Shoot & upload to Drive `Photos` (GPS off, no subfolders) |
| QA + frozen `manifests/split_v1.json` + Python 3.11/pinned env check | Oğuz | Run `manifest build --strict`, `split freeze --version v1 --seed 42` |
| Update `tests/test_smoke.py:25` after merging `feature/cemre-yolo-e1` | Oğuz | Switch assertion from `e1` to `e2` or `e3` |
| Classical DIP detector adapter (`blackglass.detection.classical:detect`) | Deniz | Return `list[Region]` in canonical pixel space |
| YOLO11n Colab GPU training + `weights/yolo11n_blackglass.pt` | Cemre | Follow `docs/cemre/COLAB_TRAINING.md`, then run `select-threshold` & `eval e1` |

---

## 8. Proposed Commit & PR Description

**Proposed commit message:**
`BG-C1(cemre): align detection types, label QA, YOLO adapter, and E1 evaluator with contract; add handoff`

**Proposed PR description:**
- Upgrades `blackglass/detection/` to BG-C1 canonical half-open integer `Box` (`floor`/`ceil`/clip) and `Region` (`id, box, label, confidence`).
- Expands `blackglass/detection/labels.py` with full C1 QA checks and round-trip conversion.
- Upgrades `blackglass/detection/yolo.py` with RGB uint8 validation, explicit RGB→BGR conversion at Ultralytics boundary, deterministic IDs/sorting, and no hidden weight downloads.
- Upgrades `blackglass/detection/train_yolo.py` with macro-F1 validation threshold selection (deterministic tie-break) and reproducibility metadata.
- Upgrades `blackglass/eval/e1.py` with highest-IoU greedy matching, error coverage (`incomplete: true`), unique run directories, `per_sample.csv`, `per_class.csv`, `matches.csv`, and `run_manifest.json`.
- Adds `docs/handoffs/cemre.md` with full traceability table and gate readiness.
- Test evidence: `python -m pytest tests/test_e1.py -v` → **9 passed in 1.40s**. Note: Oğuz's `tests/test_smoke.py:25` fails only because `e1` now exists.

</details>
