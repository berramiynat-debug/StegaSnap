# BLACKGLASS technical handoff — Berra

21 December 2026 · COMP 4360 · integration/v1 · redaction, export, verification, RQ3

## Scope and gate decision

**The E3 implementation is integrated and the validation inputs are staged. E3 margin selection is blocked by an OCR timeout.** No validation margin or official E3 test rate is available. The [combined report draft](../berra/REPORT_DRAFT.md), [report PDF](../berra/report.pdf) and [presentation PDF](../berra/presentation.pdf) cover the published E1, E2 and E4 results and mark E3 as pending.

Reviewed the Berra work package, BG-C1, integration runbook, Proposal V6 (7 Dec, pp. 1–9), capture guide (10 Dec, pp. 1–4), team decisions, handoffs and integration reviews. BG-C1/1 matches the common text in the five packages and runbook, SHA-256 `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5`. Oğuz corrected the earlier instructor approval entry. The instructor gave verbal approval and written evidence remains unavailable. See [Oğuz's updated D-G0-1 record](https://github.com/berramiynat-debug/StegaSnap/blob/f3aa1e5d5828d8c27f25ff8ba748fd03e04bba16/docs/decisions.md#d-g0-1--instructor-approval-proposal-v6-p-9).

- Base `e70ae6836ea3ce01f232a7d4b0eebe7d6244ea4e` includes Çağlar `c7ff83f` and Oğuz `59947b9`. Code revision `107ea669049127a1458ffdc54488f67b9ad14b46`. Use `git rev-parse HEAD` for the enclosing documentation revision.
- Integration base `f2490c1`. This branch incorporates Cemre's E1, YOLO and supporting files from `a798bc3` and Deniz's classical detector, imaging and tests from `feature/deniz-dip-ui`. The E2 coverage check matches Çağlar's `5b9f364`. Commit `bcf5db7` contains the 20 active labels. The integration is ready for owner review on `feature/berra-redaction-e3`.
- [Method and B-1 field definitions](../berra/METHOD.md), [offline demo](../berra/offline_demo.py) and [decision record](../decisions.md). Local photos, real outputs and weights stay out of Git.

## B1 capture and review

Ten groups × four actual camera images, suffix `__berra__01.jpg` through `__berra__04.jpg`. Shot 03 was intended to be distant. The five active 03 shots do not establish that condition. See the [20 December data and E3 audit](../berra/QA_2026-12-20.md) for the comparison with Oğuz's split v1, the D-G2-3 exclusion decision and the 72 target lines.

| Assigned media | Template IDs | Disposition |
|---|---|---|
| Five screens | email_view_002, email_view_007, hr_table_004, profile_settings_001, profile_settings_006 | 20 camera files |
| Five printed targets | student_form_003 (p.3), student_form_008 (p.8), invoice_005 (p.13), employee_badge_002 and employee_badge_007 (p.17) | 20 camera files show a laptop display. D-G2-3 keeps these files outside v1. No reshoot is required. |

Raw archive preserved. GPS was removed from separate copies without changing decoded pixels. Oğuz's [D-G2-3 decision](../decisions.md#d-g2-3--capture-decision-for-screen-displayed-documents) keeps the split unchanged. Label a document displayed on a laptop as a screen. The [method section](../berra/METHOD.md#capture-conditions) records the resulting limits on evaluation.

From the repository root, `python -m blackglass.data.qa --photos ../BLACKGLASS_Berra_40_GPS_Temiz --out ../Berra_QA --strict` exited 0. Local `../Berra_QA/20261214T143016Z/qa_summary.json` (`bg-photo-qa/1`) reports Berra 40 expected, 40 present, zero missing or extra, zero errors or warnings and an empty GPS quarantine. The subset excludes the other owners. This is not the official manifest.

The 15 December QA hashes match all 40 separate local files. D-G2-1 confirms Oğuz already excluded the exact duplicate of `email_view_002__berra__01.jpg` and the 20 screen captures of paper templates. The active 20 consist of 16 train and four test photos. No live assignments changed during this review.

The 20 active screen labels were published in [bcf5db7](https://github.com/berramiynat-debug/StegaSnap/commit/bcf5db736badf1523ad78fbc48fd02158118070a). Member QA passed for all 20. Cemre's [sample review](../reviews/2026-12-20_cemre_cross_review.md) still requires a second human reviewer. The [v1 assignments](../../manifests/transcription_assignments.csv) give Berra four test photos of `email_view_002` and no validation photos. Berra Mıynat verified all 72 lines in [the test JSONL](../../data/annotations/berra/targets_test.jsonl). The [audit](../berra/QA_2026-12-20.md#berras-test-targets) records the file checksum and checks.

## B2/B3 integration for Deniz and Çağlar

[21 December integration checks](../berra/INTEGRATION_2026-12-21.md) reproduce and repair a mismatch between the E3 freeze and Deniz's UI reader. Use the patch there on the integrated UI tree. The opt-in tests cover both frozen detector backends and real Tesseract verification of line, region and manual selections through Deniz's controller.

Use immutable, oriented H×W×3 uint8 RGB and current BG-C1 records. Reset IDs and downloads whenever the upload or inference configuration changes. Construct manual choices on the server for the current run. Convert display rectangles with `map_box(coords, (W,H), scale=(sx,sy), padding=(px,py), offset=(ox,oy))`. Normalized boxes use scale `(1/W,1/H)`. OCR and detector boxes already use canonical pixels. Reject invalid choices and stale manual events before rendering a download.

```python
from blackglass import redaction as r
from blackglass.contracts import Selection

# All inputs below belong to a single UI session. Use the actual frozen margin at G2.
choices = r.resolve_selections(
    submitted, run_id=event_run_id, current_run_id=active_run_id,
    regions=regions, lines=lines, size=(rgb.shape[1], rgb.shape[0]))
masked = r.redact(rgb, choices, margin_px=margin, color_rgb=(0, 0, 0))
if not choices:
    raise ValueError("Select an area before exporting")
payload = r.export_png(masked.image_rgb)
lookup = {line.id: line for line in lines}
targets = [lookup[c.id] if c.kind == "line" else c for c in choices]
check = r.verify_redaction(rgb, payload, targets, config=ocr_params)
```

Return `rgb`, `masked.image_rgb`, `masked.mask`, `masked.expanded_boxes`, `masked.warnings`, `check` and the unchanged `payload`. Keep preview overlays separate. Use a new neutral download name and never overwrite the source. The score branch still receives the original bytes. A `ValueError` invalidates the pending download. Empty selection returns a copy plus `no_selection`.

Verification reopens the bytes and uses Çağlar's `ocr.ocr` in raw and cumulative adaptive modes, with `full_image_region` and line PSM 7. Supply the selected OCR **params** mapping. A selected TextLine supplies its original OCR text, otherwise the original crop is read. The reference source is `original_ocr`. Never log user text. Show `per_target` flags for readable evidence. Status `ok` means checks ran, including a possible positive finding. `partial` or `error` requires review. Only report “no remaining target detected by these OCR checks” when all observations are available and negative. These results cannot establish that other text is absent.

## B4 dependencies and exact resume procedure

1. D-G0-14 is confirmed in the team decision record. The 21 December final-round brief lists D-G0-15 and the secondary B-1 diagnostic as approved. The local E3 policy records Berra's earlier 21 December authorization for the E3 run and a 180-second OCR execution limit.
2. The v1 manifest, split and assignments are checked in. Supply the referenced camera and screenshot files with matching hashes. Each photo and designated screenshot in the evaluated split needs a record for every template line carrying a target.
3. Owners deliver human-verified `data/annotations/targets_val.jsonl` and separately `targets_test.jsonl` (`bg-c1-target-line/1`). Keep test references away from runtime selection. Çağlar's E2 validation run and the detector owner's validation run must produce the records below.
4. Use [the E3 policy](../../configs/e3_policy.json). It specifies Cemre's YOLO11n checkpoint at 0.70 confidence, 0.50 NMS IoU on CPU and margin candidates of 0, 2, 4 and 8 px. The loader confirmed the detector settings against the E1 validation record. Berra approved a 180-second limit per Tesseract call for E3 after full-frame adaptive OCR reached the 60-second limit. E3 records the override and uses the same limit on validation and test. The published E2 OCR record remains the source for all recognition settings and E2 provenance.
5. Run `python -m blackglass.eval e3 --split val --tune`. Inspect every trial. Selection requires complete observations and positive denominators. Freeze `configs/validation-selected/e3.json` with trials, margin, validation target digest, shared input hashes and detector settings. The runner refuses to overwrite this file. Publish the config and run hashes before test. Record any protocol changes as a new decision and version.
6. Once G3 is authorized, run `python -m blackglass.eval e3 --split test` with no tuning. Preserve unique `outputs/e3/<split>/<run_id>/` folders. Inspect `metrics.json`, per-line `per_sample.csv`, `condition_summary.csv`, `failure_cases.csv`, `run_manifest.json`, `figures/conditions.png` and per-image comparison PNGs. Orange boxes show expanded reference crops and blue boxes show recognized lines. Review partial exposure and repeated matches manually. Keep fictional examples only. Use the [E3 report section](../berra/REPORT_DRAFT.md#e3--residual-readability-after-redaction) to publish counts and limitations even for incomplete runs. A technical rerun requires a documented reason and version, with no test-driven adjustments.

### Readiness after checking `integration/v1` at `d63ee24`

- The merged [validation](../../data/annotations/targets_val.jsonl) and [test](../../data/annotations/targets_test.jsonl) annotations from `1940d73` each cover 262 lines across 27 images. They include 13 and 33 illegible lines respectively. Both files match the published Git bytes, and the shared E2/E3 checker accepted their coverage and line geometry. The [published OCR record](../../configs/validation-selected/ocr_preprocessing.json) from `aa89279` passed the E3 loader's OCR provenance checks for the manifest, split, validation targets, templates and cohort.
- The six cohort screenshots were reproduced using the date-pinned generator from `4258453`. The 44 missing photos were downloaded from the team Drive. Both local cohorts now contain 27 images, including 24 photos each. The shared E2/E3 loader verified all source file hashes and both cohort digests. The E3 environment includes PyTorch 2.16.0, torchvision 0.29.2 and Ultralytics 8.4.240. The trained detector returned one region on the validation photo `student_form_007__oguz__01.JPG` on CPU, and Tesseract reported readiness with `tur+eng`.
- The validation CLI accepted the checked inputs and the published E2 validation record. The current blocker is execution of full-frame adaptive OCR.
- Validation attempts `20261221T134124Z_31cebf9` and `20261221T135210Z_31cebf9` used the 60-second limit and have retained partial outputs. Independent probes on `student_form_007__oguz__01.JPG` reproduced the full-frame adaptive OCR timeout with three and four OpenMP threads. The initial timing probe with two threads succeeded. Berra authorized the E3-only 180-second limit for the replacement validation and test runs. Margin selection requires complete observations.
- The replacement attempt `20261221T140004Z_31cebf9` used the 180-second limit and stopped before finishing its first margin. A Tesseract subprocess exited with code 1 at 180.02 seconds while evaluating `invoice_002__caglar__04.HEIC`. A separate diagnostic adaptive read of the original 4284 × 5712 image timed out after 600 seconds in Tesseract (610.78 seconds including preparation). The diagnostic ran only on validation and did not alter the E3 policy. The three partial runs have no complete metrics. There is no selected margin or official test run.
- A repeat validation-only probe set `OMP_THREAD_LIMIT=1` and `OMP_NUM_THREADS=1`. The same 4284 × 5712 photo returned `OCRStatus.ERROR` with `Tesseract process timeout` after 192.31 seconds including preparation. The local checkpoint's SHA-256 is `1bcfb826171a2085e5bd81af9052b932dda2ef12f259beb84a7d0ded84743e33`. Tesseract reported `5.4.0.20240606` and both required languages were available.

### Validation inputs and comparisons

All paths in this table are under `configs/validation-selected/`. E3 reads the selected backend and OCR. E1 uses both detectors by default. Missing or incompatible records stop evaluation with `BLOCKED`. No production records are supplied by the synthetic tests.

| Producer | File | What is checked |
|---|---|---|
| Cemre, `python -m blackglass.detection.train_yolo select-threshold` | `yolo_threshold.json` | Validation winner by macro F1, precision and confidence, matching IoU, manifest and weight SHA-256. New records include the split digest. Both runners use CPU and NMS IoU 0.50. The old `configs/yolo_threshold.json` location is unused by E1/E3. |
| Deniz, `python -m blackglass.detection.classical tune --split val` | `classical_detection.json` | Schema, complete resolved parameters, parameter digest, selected trial, score, mean IoU, box count, manifest and split hashes. The last lexicographic tie-break stays with the producer because the file stores only digests for other candidates. |
| Çağlar, `python -m blackglass.eval e2 --split val --tune` | `ocr_preprocessing.json` | Full-record checksum, OCR version, PSM 7, crop padding, fixed options, grid, line count and hashes for manifest, split and validation inputs. For the team E2 layout the local loader checks templates and rebuilds the validation cohort digest. |
| Berra after D-G0-15 | `e3.json` | Candidate trials, selected margin, effective detector and OCR settings, validation targets and cohort. `frozen_inputs` binds the exact manifest, split, detector config and OCR config files plus weights for YOLO. |

The E3 policy's detector fields assert expected values. The shared loader supplies the effective parameters. YOLO needs a repository-relative `weights` path. E1 checks an existing E3 freeze for its shared backend on test. Compare E1 `run_manifest.json → validation_selected` with E3 `frozen_inputs`. A changed file, even a whitespace edit, invalidates a frozen digest.

Both runners use `e2.check_cohort(targets, images, split, root)` before excluding illegible rows. In this checkout the implementation lives in `blackglass/eval/_cohort.py`. Both block incomplete coverage before OCR. The `cohort` field in each metrics file counts required images by kind and required and covered lines. The sorted `cohort_sha256` covers split, image identities and digests, target IDs, references, boxes, region IDs and statuses. E2's paired successful subset and E3's readable baseline can differ after OCR.

For a specific E2 run, add `--e2-metrics <path-to-E2-metrics.json>` to E3. It checks split, cohort and OCR settings before inference and records the file hash. If the E2 metrics omit `cohort_sha256`, keep the corresponding `run_manifest.json` beside them. E3 compares the file hashes of the manifest, split and targets as well as the coverage report and settings. Without that argument E3 checks the E2 validation record and publishes the current input digest.

E2 reuses the frozen `crop_pad_px` and rejects a different `--pad`. E3 records `e2_crop_pad_px` and `line_psm` for comparison. Its own `margin_px` determines the mask and reference crop expansion.

One run owns one lazy `YoloDetector` and an in-memory cache of immutable region tuples keyed by image ID, verified image SHA-256, backend, detector file SHA-256 and optional weight digest. A valid empty result is reusable. Failures remain unavailable. Each margin recomputes selection OCR, reference crops, masks, PNG encoding, decoding and post-export OCR. Screenshots bypass photo detection.

## Test evidence and reproduction

### D-G4-1 E2 review

Reviewed `blackglass/eval/_cohort.py` and `blackglass/eval/e2.py` on the integration code. The loader checks split membership, canonical target IDs, bounding boxes, image digests and target coverage. The frozen E2 record binds the validation targets, templates, group split and OCR runtime. E2 uses only lines with successful results in all four modes for the paired comparison. An OCR result with an empty hypothesis contributes to CER, while an unavailable call is tracked separately.

The local validation cohort check accepted 27 images, all 262 required targets and 249 verified lines. The published frozen record matched the installed OCR versions and the validation cohort SHA-256 `d70b3ac43c047047c0ce9e08d78d6b6f156d36a7416a1adc5229b518a48f8a7f`. The test artifacts contain 229 paired verified lines and 33 illegible annotations. The official E2 test was not rerun for the review. No blocking E2 issue was found. On a fresh `integration/v1` checkout based on `7b15c21`, with the E3 policy and timeout handling from this delivery, `python -m pytest -q tests tests/ui_e3.py` passed all 417 tests using the local Gradio dependencies on `PYTHONPATH`.

The 21 December run passed all 270 branch tests and all 30 tests in the isolated patched Gradio UI run. See the [integration audit](../berra/INTEGRATION_2026-12-21.md#denizs-ui-and-the-e3-validation-record) for provenance and reproduction.

### 20 December feedback

All 269 tests passed with zero skips in 158.32 s on the serial CPU setup below. The [audit](../berra/QA_2026-12-20.md) records expected line counts by source, checksum tests, overlap counts and the limits of the capture conditions. The older preflight notes below predate the v1 manifest sync in `d50bd46`.

### 17 December integration checks

The serial CPU run of `python -m pytest -q -rs --tb=short` in the environment below passed **245 tests in 65.16 s**, with zero skips and one AnyIO warning about pytest's deprecated `CallSpec2` alias. Using an absolute tessdata path containing `ü` had made language discovery fail during the first focused run. The relative path below enabled both real OCR tests.

| Check | Result |
|---|---|
| Fictional two-line page with real Tesseract 5.4.0, `tur+eng` | Raw and adaptive each gave crop CER 0 before masking. After the PNG round trip, CER was 1.0. The only matched token was `No:`, with `repeated=False`, `readable=True`, `outside_only=True` and `regional_readable=False`. The original pixels were unchanged. |
| Reproduction geometry | White 1050 × 360 RGB, Arial 62 px. Draw `T.C. No: 12345` at (48,35) and `Personel No: 123` at (48,215) using Pillow. Redact (35,32,655,125) with an illustrative 4 px margin. Read the expanded crop and page before and after export. |
| Detection and caching | Real `YoloDetector` with a fake Ultralytics model on one synthetic photo and two margins gave one load, one prediction, eight new exports and 24 verification OCR calls. Separate runs created fresh models. Classical tuning and prediction ran on synthetic images. |
| E2/E3 cohort | Synthetic validation and test input digests, target counts and illegible exclusions agreed. Changing a reference under the same target ID was blocked against the supplied E2 test metrics. |
| Failure handling | Missing or changed records, wrong weights, mismatched threshold, losing classical candidate, invalid target rows and mid-run changes blocked. The suite covers PNG metadata, pixel identity, OCR unknowns and all four conditions. |
| Workspace preflight | E1 test exited 2. E3 validation tuning and test both exited 1. All reported `BLOCKED` at missing `manifests/split_v1.json`. The target JSONL files, validation records, E3 approval file and model weights are absent. Ultralytics was unavailable in this environment. |

These are regression checks. No official photo cohort, trained YOLO inference, selected margin or test rate has been verified. The historical runs below describe the earlier implementation.

### Environment and 15 December baseline

Windows, Python 3.11.9, CPU. From the repository root, create a clean environment using `py -3.11 -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` on a machine with sufficient space. Supply Tesseract 5 and tessdata_fast English and Turkish language files. For this workstation, the tested PowerShell settings and commands were as follows.

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:OMP_THREAD_LIMIT='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TESSDATA_PREFIX='.venv/tessdata'
$env:MPLCONFIGDIR=Join-Path (Resolve-Path .venv).Path 'mplconfig'
$env:TESSERACT_CMD='D:\BLACKGLASS_Berra_OCR_5_4\tesseract.exe'
.\.venv\Scripts\python.exe -m pytest -q -rs --tb=short tests/test_redaction.py tests/test_e3.py
.\.venv\Scripts\python.exe -m pytest -q -rs --tb=short
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe docs/berra/offline_demo.py
.\.venv\Scripts\python.exe -m blackglass.eval e3 --split val --tune
.\.venv\Scripts\python.exe -m blackglass.eval e3 --split test
```

Replace the local Tesseract path for other machines. Tesseract 5.4.0.20240606 reported ready for tur+eng, OEM 1 and PSM 3. No system installation is needed for this portable setup. Tesseract and pytesseract use Apache-2.0, Pillow uses the HPND licence and NumPy uses BSD-3-Clause. Keep dependency notices with any redistributed binaries.

After a disk-space failure, packages were installed in smaller batches. This workstation uses a system-site-packages venv with a project-only `blackglass_berra_local.pth` pointing at `D:\BLACKGLASS_Berra_Python311_v1\packages` and `D:\BLACKGLASS_Berra_Python311_v1\locked`. The active interpreter matched all 35 entries across requirements.txt and requirements-lock.txt, including overlaps, via importlib.metadata. It imported OpenCV, pandas, matplotlib, scikit-learn and Faker. Oğuz still owns independent clean-environment verification. No shared pins changed.

The initial run used some older packages and passed 182 tests. After pin alignment, a concurrent full run recorded 181 passed and 1 failed in 115.74s (`test_real_four_conditions_on_fictional_screen`). One concurrent demo returned partial for manual/raw. This is an unknown observation. The cause was not established. With the commands run sequentially and OMP_THREAD_LIMIT=1, the failing test passed alone in 13.43s and all three demo cases completed. No thresholds, assertions or OCR logic changed. Use serial execution for reproduction on this machine.

| Execution | Observed output | Interpretation |
|---|---|---|
| Owned tests with pinned versions | 31 passed, 1 warning in 62.59s | Both real CPU tests and HEIC decoding executed. No skips. |
| Whole branch with pinned versions, serial | 182 passed, 1 warning in 75.95s | Includes the 31 above. Both pytest runs emitted the same AnyIO CallSpec2 deprecation warning. |
| Offline demo | `line`, `region`, `manual` each returned `ok` and readable False for raw and adaptive | Fictional “DEMO 42816”, illustrative 2 px only. Serial export and comparison files in `outputs/berra-demo/fictional-2/`. Subsequent runs use new numbered folders. |
| E3 val tuning and test preflight | Both stopped with `BLOCKED: missing .../manifests/split_v1.json` | No validation choice, test access, official plots, rates or failure analysis. Do not repeat test before G3. |
| Shared QA | 40/40 local names, no errors or warnings | Subset evidence only, see B1. |

## Acceptance and requirements traceability audit

| Source | Implementation | Test or other evidence | Status |
|---|---|---|---|
| BG-C1 §§1, 5 and proposal p.9 | D-G0-1 and sign-off board | Oğuz reports approval, document and all-member freeze outstanding | MANUAL_ACTION_REQUIRED |
| BG-C1 §§3–4, D-G0-14 | Berra's technical sign-off | Shared normalization, matching and failure behavior checked at `107ea66`. See decisions.md. D-G0-15 remains a proposal. | COMPLETE |
| BG-C1 §§2–3 | Shared types, branch and package layout | Contract digest, `tests/test_contracts.py`, full regression | COMPLETE |
| B1, guide pp.1–4 | Separate GPS-clean camera copies and shared QA | 40 present locally, original pixels preserved | COMPLETE |
| B1, BG-C1 §7 | Shared folder filename check | 40 of 40 canonical names visible, one extra name flagged for ingestion QA | COMPLETE |
| B1, BG-C1 §7 | Printed media and shared file contents | Hashes and duplicate resolved. D-G2-3 keeps the 20 additional screen captures outside v1. | COMPLETE |
| B1, D-G0-6/8 and D-G2-2 | Personal labels and test references | 20/20 labels passed member QA. 72/72 human-verified lines passed the shared check. See `tests/test_berra_delivery.py`. | COMPLETE |
| B1, BG-C1 §2 | Team visual sample | [Cemre's QA sheet](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/QA.csv) records 20/20 human approvals. The two geometry observations are retained for the report. | COMPLETE |
| B2, V6 §§3.1, 3.7 | `map_box`, `resolve_selections` | `test_current_run_and_geometry`, `test_invalid_before_margin` cover stale ID, padding, offset, scaling, malformed and outside boxes | COMPLETE |
| B2, V6 §§3.4, 3.8 | `redact`, `expand_box`, `union_mask` | `test_union_clip_rgb_and_immutability`, `test_invalid_options` verify exact inside and outside, original, overlap, clipping, no-op and RGB | COMPLETE |
| B2, V6 §3.4 | `export_png`, `decode_export` | `test_clean_export_crc_and_trailing_bytes` covers metadata, RGB8, integrity, bounds and pixel equality | COMPLETE |
| B3, V6 §§3.3–3.4 | `verify_redaction`, original OCR proxy | `test_verify_decodes_export_and_handles_partial`, `test_missing_baseline`, `test_real_cpu_tesseract` and three demo variants | COMPLETE |
| B3, V6 §3.7 | UI controller and download invalidation | Real Tesseract in the controller, E3 freeze compatibility checked for both backends. Integrated browser rehearsal pending. | IMPLEMENTED_INTEGRATION_PENDING |
| B4, V6 §5 RQ3 | `evaluate_image`, `_readings`, `_pipeline` | `test_all_conditions_and_miss_use_export_and_same_crop`, `test_real_four_conditions_on_fictional_screen` | COMPLETE |
| B4, D-G0-14 | Shared CER, exact token evidence and repeated hits | `test_readability_or_boundary_normalization_and_collisions` covers 0.2, >1, OR, NFC, punctuation and failures | COMPLETE |
| B4, V6 §5 | `summarize` and failure rows | `test_failures_bounds_and_zero_denominator` and unchanged missed targets | COMPLETE |
| B4, BG-C1 §4 | Frozen group checks, loader, validation-only selection and unique run files | `test_bad_inputs_block_before_ocr`, `test_missing_photo_cannot_silently_shrink_cohort`, `test_heic_loader`, `test_cli_tuning_freeze_and_outputs` with injected OCR | COMPLETE |
| B4, G2 | Actual detector, policy and margin selection | Cemre's YOLO settings and checkpoint match E1 provenance. Needs final D-G0-15, 38 reviewed validation screenshot lines, merged targets, matching image files and selected OCR record | BLOCKED |
| B4, G3 | Official test E3 and qualitative review | Needs the E3 validation freeze, 38 reviewed test screenshot lines, merged test targets and matching image files | BLOCKED |
| B5, BG-C1 §6 | Handoff, method, references, CPU fallback and slide text | This document, METHOD.md and executed offline_demo.py | COMPLETE |
| B5, D-G0-12 | Technical review of Cemre's E1 and integration guidance | [Review and reproducible threshold example](../reviews/2026-12-20_cemre_cross_review.md). The E3 reader reproduced the correct synthetic winner. B-1 diagnostic and B-3 model reuse tested. | COMPLETE |
| B5, G4 | Joint abstract, discussion, full report consistency review and rehearsal | [Editorial draft](../berra/REPORT_DRAFT.md) ready for integration. Need official E1–E4 artifacts, joint review and presentation rehearsal. | BLOCKED |
| D-G0-13 | Berra workstation dependency versions | 35 version entries checked, zero mismatches. No changes to Oğuz's files | COMPLETE |
| G4 | Clean archive reproduction | Separate machine or clean environment required for Oğuz's release check | BLOCKED |

## Cross-review and proposed PR

The integration uses the [count-based F1 and common threshold path](../reviews/2026-12-20_cemre_cross_review.md). Verify the production detector on all camera formats, especially HEIC. Compare the reviewed E2 and E3 inputs with Çağlar and agree on the secondary denominator. Oğuz and the team still need to record D-G0-15.

**Owner handoff** — Use `data/annotations/berra/targets_test.jsonl` in the test merge only. Preserve each row's original annotator and human verifier.

**Proposed PR** — Integrate redaction and E3 against the shared contracts and Çağlar's OCR. Review pixel replacement, PNG structure and paired accounting with the supplied CPU tests. Coordinate the prerequisite OCR branch with Oğuz before integration. Keep the detector choice and tuning proposal open until the team records its decision. The branch contains the frozen manifest, assignments, labels and reviewed owner references. Camera files, model weights, approved margins and experimental results remain outside this handoff.

**Resume** — Re-read this handoff, the work package, current decisions and owners' updates. Recheck actual input hashes. Complete newly unblocked G2 work first, then G3 once frozen, then G4 with Deniz and Oğuz. Keep previous run artifacts intact.
