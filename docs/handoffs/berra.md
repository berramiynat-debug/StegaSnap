# BLACKGLASS technical handoff — Berra

15 December 2026 · COMP 4360 · feature/berra-redaction-e3 · redaction, export, verification, RQ3

## Scope and gate decision

**G1 implementation is available for integration. G0 is still open at team level. G2 and G3 are blocked.** No margin was selected, no official test measurements were obtained and no model was trained here. The project is a local prototype. A clean PNG structure and a negative OCR observation cannot establish privacy.

Reviewed the complete Berra work package, common BG-C1, integration runbook, Proposal V6 (7 Dec, pp. 1–9), capture guide (10 Dec, pp. 1–4), decisions, status board, Oğuz, Cemre and Çağlar handoffs and the 13 Dec cross-review. BG-C1/1 matches the common text in all five packages and runbook, SHA-256 `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5`. D-G0-1 records Oğuz's 12 Dec report of written instructor approval. Oğuz still needs to file the evidence. Development follows the available G0 interfaces and the integration review. It does not close team sign-off.

- Base `e70ae6836ea3ce01f232a7d4b0eebe7d6244ea4e` includes Çağlar `c7ff83f` and Oğuz `59947b9`. Code revision `107ea669049127a1458ffdc54488f67b9ad14b46`. Use `git rev-parse HEAD` for the enclosing documentation revision.
- New code and tests in `blackglass/redaction.py`, `blackglass/eval/e3.py`, `tests/test_redaction.py` and `tests/test_e3.py`. [Report and slides](../berra/METHOD.md), [offline demo](../berra/offline_demo.py), this handoff, Berra's status row and [decision record](../decisions.md) accompany the code. No change to common contracts, pins, loaders, detector, UI, OCR, E1/E2/E4 or other owners' modules.
- No Deniz branch or real integrated detector in this checkout. Cemre's `a798bc3` was inspected separately. No other branch was rewritten. Local photos, QA, generated examples, binaries and real outputs stay out of Git.

## B1 capture and review

Ten groups × four actual camera images, suffix `__berra__01.jpg` through `__berra__04.jpg`. The capture guide specifies straight, oblique, distant and challenging conditions respectively.

| Assigned media | Template IDs | Disposition |
|---|---|---|
| Five screens | email_view_002, email_view_007, hr_table_004, profile_settings_001, profile_settings_006 | 20 camera files |
| Five printed targets | student_form_003 (p.3), student_form_008 (p.8), invoice_005 (p.13), employee_badge_002 and employee_badge_007 (p.17) | 20 camera files show a laptop display. Physical paper requirement unresolved. |

Raw archive preserved. GPS was removed from separate copies without changing decoded pixels. Berra relayed Oğuz's permission to process and upload. Oğuz and Cemre must confirm the capture deviation or request 20 replacement shots at 100% print scale. Use actual visible classes. Do not label a display as paper based on the template name. Human framing, personal-data and angle review remains necessary.

From the repository root, `python -m blackglass.data.qa --photos ../BLACKGLASS_Berra_40_GPS_Temiz --out ../Berra_QA --strict` exited 0. Local `../Berra_QA/20261214T143016Z/qa_summary.json` (`bg-photo-qa/1`) reports Berra 40 expected, 40 present, zero missing or extra, zero errors or warnings and an empty GPS quarantine. The subset excludes the other owners. This is not the official manifest.

The shared Photos listing showed 32 expected filenames plus `email_view_002__berra__01 (1).jpg` alongside the canonical 01. Browser access ended before the eight student_form entries could be checked. No duplicate upload or remote deletion was attempted. Oğuz should compare hashes on ingestion, check the two student_form groups, quarantine any duplicate and verify GPS again on the actual shared copies. The visible filenames do not establish byte equality.

Cemre supplies the reviewed class map and labeling workflow. Berra must review each canonical photo in CVAT/Label Studio, mark visible regions, export one normalized YOLO label file per accepted photo and submit for review. After Oğuz freezes groups, Berra and a second reviewer verify assigned validation/test line boxes and fictional transcriptions per D-G0-8. Mark illegible lines with empty text and status `illegible`. No generated photos or inferred labels were substituted.

## B2/B3 integration for Deniz and Çağlar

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

1. Team confirms D-G0-14 and D-G0-15, including token policy, candidate list, objective, backend and detector config. Oğuz records the final decision. No proposed settings are preinstalled.
2. Oğuz delivers `manifests/dataset_manifest.csv` (`bg-c1-manifest/2`, canonical orientation, real file hashes and licensed relative paths), `manifests/split_v1.json` (v1, grouped by template) and the referenced files. Agree the designated screenshot subset with Çağlar. Each photo in the evaluated split needs target records. Only designated screenshots with target records enter E3.
3. Owners deliver human-verified `data/annotations/targets_val.jsonl` and separately `targets_test.jsonl` (`bg-c1-target-line/1`). Check the same cohort as E2, including all designated screenshots and all illegible exclusions. Keep test references away from runtime selection. Çağlar supplies `configs/validation-selected/ocr_preprocessing.json` selected on val. Deniz or Cemre supplies the agreed `blackglass.detection.<backend>.detect(rgb, backend=..., config=...)` and frozen settings, including relative `weights` for YOLO.
4. After approval, place `configs/e3_policy.json` with fields `policy` = `bg-c1-e3/1`, `decision` = actual recorded approval reference, `backend` = `classical` or `yolo`, `detector` = approved config object, `candidates` = agreed distinct nonnegative integer margins. The reference is a manual governance check. The CLI checks format and presence, not authority.
5. Run `python -m blackglass.eval e3 --split val --tune`. Inspect every trial. Selection requires complete observations and positive denominators. Freeze `configs/validation-selected/e3.json` with trials, margin, validation target digest, shared input hashes and detector settings. The runner refuses to overwrite this file. Publish the config and run hashes before test. Record any protocol changes as a new decision and version.
6. Once G3 is authorized, run `python -m blackglass.eval e3 --split test` with no tuning. Preserve unique `outputs/e3/<split>/<run_id>/` folders. Inspect `metrics.json`, per-line `per_sample.csv`, `condition_summary.csv`, `failure_cases.csv`, `run_manifest.json`, `figures/conditions.png` and per-image comparison PNGs. Orange boxes show expanded reference crops and blue boxes show recognized lines. Review partial exposure and repeated matches manually. Keep fictional examples only. Publish counts and limitations even for incomplete runs. A technical rerun requires a documented reason and version, with no test-driven adjustments.

[Method and interpretation](../berra/METHOD.md) defines the four conditions, union-area cost, exact OR rule, failures, bounds, selection misses and collision handling. Pipeline choices do not use target annotations. Screenshot bypass and synthetic adapters do not demonstrate a trained photo detector.

## Test evidence and reproduction

Windows, Python 3.11.9, CPU. From the repository root, create a clean environment using `py -3.11 -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` on a machine with sufficient space. Supply Tesseract 5 and tessdata_fast English and Turkish language files. For this workstation, the tested PowerShell settings and commands were as follows.

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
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

Replace the local Tesseract path for other machines. This run used a system-site-packages venv. The full requirements installation failed with errno 28 (disk space). Verified available versions were NumPy 2.4.6, Pillow 13.0.0, pillow-heif 1.9.0, pytesseract 0.3.13, pytest 9.2.0, opencv-python-headless 4.10.0.84, matplotlib 3.10.8, pandas 3.0.2 and scikit-learn 1.9.0. The last four differ from the pins and Faker distribution metadata was unavailable. Tesseract 5.4.0.20240606 reported ready for tur+eng, OEM 1 and PSM 3. No system installation is needed for this portable setup. Oğuz must verify the clean pinned environment before the official run. No new dependencies requested. Tesseract and pytesseract use Apache-2.0, Pillow uses the HPND licence and NumPy uses BSD-3-Clause. Keep dependency notices with any redistributed binaries.

| Execution | Observed output | Interpretation |
|---|---|---|
| Owned tests | 31 passed, 1 warning in 44.85s | Both real CPU tests and HEIC decoding executed. No skips. |
| Whole branch | 182 passed, 1 warning in 145.05s | Includes the 31 above. Both pytest runs emitted the same AnyIO CallSpec2 deprecation warning. |
| Offline demo | `line`, `region`, `manual` each returned `ok` and readable False for raw and adaptive | Fictional “DEMO 42816”, illustrative 2 px only. Export and side-by-side files in `outputs/berra-demo/fictional/`. Subsequent runs use new numbered folders. |
| E3 val tuning and test preflight | Both stopped with `BLOCKED: missing .../manifests/split_v1.json` | No validation choice, test access, official plots, rates or failure analysis. Do not repeat test before G3. |
| Shared QA | 40/40 local names, no errors or warnings | Subset evidence only, see B1. |

## Acceptance and requirements traceability audit

| Source | Implementation | Test or other evidence | Status |
|---|---|---|---|
| BG-C1 §§1, 5 and proposal p.9 | D-G0-1 and sign-off board | Oğuz reports approval, document and all-member freeze outstanding | MANUAL_ACTION_REQUIRED |
| BG-C1 §§2–3 | Shared types, branch and package layout | Contract digest, `tests/test_contracts.py`, full regression | COMPLETE |
| B1, guide pp.1–4 | Separate GPS-clean camera copies and shared QA | 40 present locally, original pixels preserved | COMPLETE |
| B1, BG-C1 §7 | Printed media and shared upload consistency | Check actual media, remote copies and additional filename with Oğuz and Cemre | MANUAL_ACTION_REQUIRED |
| B1, D-G0-6/8 | Physical-region labels and paired line GT | Human review, transcription and second check still required | MANUAL_ACTION_REQUIRED |
| B2, V6 §§3.1, 3.7 | `map_box`, `resolve_selections` | `test_current_run_and_geometry`, `test_invalid_before_margin` cover stale ID, padding, offset, scaling, malformed and outside boxes | COMPLETE |
| B2, V6 §§3.4, 3.8 | `redact`, `expand_box`, `union_mask` | `test_union_clip_rgb_and_immutability`, `test_invalid_options` verify exact inside and outside, original, overlap, clipping, no-op and RGB | COMPLETE |
| B2, V6 §3.4 | `export_png`, `decode_export` | `test_clean_export_crc_and_trailing_bytes` covers metadata, RGB8, integrity, bounds and pixel equality | COMPLETE |
| B3, V6 §§3.3–3.4 | `verify_redaction`, original OCR proxy | `test_verify_decodes_export_and_handles_partial`, `test_missing_baseline`, `test_real_cpu_tesseract` and three demo variants | COMPLETE |
| B3, V6 §3.7 | Actual UI validation, download invalidation | Integration example provided, Deniz's app required | IMPLEMENTED_INTEGRATION_PENDING |
| B4, V6 §5 RQ3 | `evaluate_image`, `_readings`, `_pipeline` | `test_all_conditions_and_miss_use_export_and_same_crop`, `test_real_four_conditions_on_fictional_screen` | COMPLETE |
| B4, D-G0-14 | Shared CER, exact token evidence and repeated hits | `test_readability_or_boundary_normalization_and_collisions` covers 0.2, >1, OR, NFC, punctuation and failures | COMPLETE |
| B4, V6 §5 | `summarize` and failure rows | `test_failures_bounds_and_zero_denominator` and unchanged missed targets | COMPLETE |
| B4, BG-C1 §4 | Frozen group checks, loader, validation-only selection and unique run files | `test_bad_inputs_block_before_ocr`, `test_missing_photo_cannot_silently_shrink_cohort`, `test_heic_loader`, `test_cli_tuning_freeze_and_outputs` with injected OCR | COMPLETE |
| B4, G2 | Actual detector, policy and margin selection | Requires agreed D-G0-15, split, verified validation GT, detector settings and validation-selected OCR | BLOCKED |
| B4, G3 | Official test E3 and qualitative review | Freeze and test cohort missing | BLOCKED |
| B5, BG-C1 §6 | Handoff, method, references, CPU fallback and slide text | This document, METHOD.md and executed offline_demo.py | COMPLETE |
| B5, D-G0-12 | Review of Cemre and integration guidance | Findings below. Çağlar's review of this branch still due | IMPLEMENTED_INTEGRATION_PENDING |
| B5, G4 | Joint abstract, discussion, full report consistency review and rehearsal | Need E1–E4 evidence, team draft, confirmed IDs, deck and integrated UI | BLOCKED |
| D-G0-13 | Clean pinned installation | Local installation failed for lack of disk space. Working environment described above | FAILED |

## Cross-review and proposed PR

Cemre `a798bc3` has the compatible screen/paper class mapping. The E1 path-based detector call needs coordination with the BG-C1 RGB adapter. Check the plain Pillow/HEIC path, canonical orientation and copied training inputs before training. Freeze confidence settings on validation. The old standalone snapshot also had a dispatcher test assuming E1 was missing (46 passed, 1 failed, 1 skipped on the previous snapshot). The integrated shared test now uses a deliberately missing name and passed here. Cemre owns those detector changes. No current E1 run is claimed. Çağlar should review the OCR evidence and failure propagation here. Berra can reproduce OCR issues with the real-engine tests and relay cases to Çağlar without forking his wrapper.

**Proposed commit** — Implement BG-C1 opaque redaction, verified PNG export and paired E3 evaluation.

**Proposed PR** — Integrate redaction and E3 against the shared contracts and Çağlar's OCR. Review pixel replacement, PNG structure and paired accounting with the supplied CPU tests. Coordinate the prerequisite OCR branch with Oğuz before integration. Keep the detector choice and tuning proposal open until the team records its decision. No datasets, model weights, approved margin or experimental results are bundled.

**Resume** — Re-read this handoff, the work package, current decisions and owners' updates. Recheck capture disposition and actual input hashes. Complete newly unblocked G2 work first, then G3 once frozen, then G4 with Deniz and Oğuz. Keep previous run artifacts intact.
