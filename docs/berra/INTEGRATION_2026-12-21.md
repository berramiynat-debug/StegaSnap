# BLACKGLASS integration checks · 21 December 2026

The checks below use the frozen v1 manifest from Oğuz’s branch. Berra’s [20 labels](https://github.com/berramiynat-debug/StegaSnap/commit/bcf5db736badf1523ad78fbc48fd02158118070a) and [72 reviewed lines](https://github.com/berramiynat-debug/StegaSnap/commit/e8907c4d39371c24e0589160f6526b2acd9b0409) are ready to integrate. The latter commit contains only the owner’s test JSONL. Keep its original IDs, text and reviewer.

## Label coverage

Cemre’s `qa_annotations` from `dff75e5` passed on all 172 photo labels for split v1. There were zero missing, orphan, empty or invalid files. The labels contain 156 screen boxes and 16 printed-document boxes. In a temporary directory we selected each owner’s `data/labels/*__<owner>__*.txt` from the pinned trees and supplied that directory and the v1 manifest to the checker. No raw camera files were used for this team-wide structure and coverage check.

| Owner | Source revision | Label files |
|---|---|---:|
| Berra | `b4a105f5e92cca8b113a710eb3b07b8842198150` | 20 |
| Cemre | `dff75e5c5723e88b4c6a15377c13f73925e71145` | 40 |
| Çağlar | `5b9f364812b1782becd16cd7cc4bd638983a56cd` | 36 |
| Deniz | `f478a576c28aae13b14e6ae06ab35a8966753e43` | 36 |
| Oğuz | `00a70853b9787b66fa8826f097a5f2b2354d4b39` | 40 |

The human review is complete for the 20 team samples. See the [signed QA sheet](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/QA.csv) and the [20 December audit](QA_2026-12-20.md). D-G2-3 keeps the 20 captures of paper templates displayed on a laptop outside v1.

## Target coverage

We read the owner JSONLs from the revisions above with `e2.read_targets`, then passed each split’s combined records to `e2.check_cohort` without an image root. The checker validated the available target IDs and boxes against the frozen manifest and template definitions. This did not read the other owners’ camera files or run inference on the test set.

| Split | Reviewed photo lines | Official cohort | Remaining screenshot lines |
|---|---:|---:|---|
| Validation | 224, including 13 illegible | 262 | 18 email_view_001, 13 hr_table_008, 7 profile_settings_007 |
| Test | 224, including 33 illegible | 262 | 18 email_view_002, 13 hr_table_001, 7 profile_settings_005 |

Use the [validation form](screenshot_review_val.csv) and [test form](screenshot_review_test.csv) to review the six PNGs from the v1 manifest. The forms contain the original template line IDs and canonical boxes. Match the actual PNG to the manifest hash, inspect each visible line and correct the box if needed. Enter the visible reference, mark it `verified` and record the actual annotator and verifier. For `illegible`, leave `reference_text` empty. The forms are staging aids. Copy only reviewed entries into `bg-c1-target-line/1` records with `box_xyxy` and `region_id: null`, then merge them with the matching split’s owner files. Verify coverage and source-file hashes with the shared checker and real dataset root before E2/E3 runs.

## Deniz’s UI and the E3 validation record

### Cemre’s E1 handoff

Cemre's [completed human QA sheet](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/QA.csv) covers exactly the 20 sample IDs in the review package. Oğuz Çetin approved 16 and Cemre Karabulut approved Oğuz’s four. Deniz’s [second review](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/QA_deniz.csv) also records 20 approvals. The small hinge overlap in Berra’s `email_view_002__berra__03` and the dark frame edge in Oğuz’s `student_form_002__oguz__04` remain limitations. The official E1 labels stay frozen.

The checkpoint from the team package is stored locally at `weights/yolo11n_blackglass.pt`. The published `configs/validation-selected/yolo_threshold.json` is in this tree with its original bytes. Both file digests agree with the [official E1 run manifest](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-test/run_manifest.json). E3's detector reader also accepted the v1 manifest, split, sweep winner, and the following settings.

| Input | Value |
|---|---|
| Model | YOLO11n · SHA-256 `1bcfb826171a2085e5bd81af9052b932dda2ef12f259beb84a7d0ded84743e33` |
| Validation threshold record | SHA-256 `9dd7cd0e2af5d134dde833c159a0614a856c4da76621018b2526acce3a6ccf7c` |
| Runtime | Confidence 0.70, NMS IoU 0.50, CPU |
| Validation, 24 labelled photos | YOLO 24 matched, 0 false positives, 0 misses. Classical 8 matched, 4 false positives, 16 misses. |
| Official test, 24 screen photos | YOLO 24 matched, 0 false positives, 0 misses. Classical 9 matched, 6 false positives, 15 misses. |

Propose YOLO for E3 based on the validation comparison. The final team decision and OCR freeze are still pending. E1 test contains no printed documents. Its results do not measure residual readability after redaction.

Both E1 log formats are covered by the E3 parity tests. The current format puts detector parameters under `config` and SHA-256 values under `inputs` in `outputs/e1/test/<run_id>/run_manifest.json`. The LF rule for `data/labels/*.txt` preserves the original Git label bytes across checkouts.

The isolated run with Cemre's `93dbc8f` E1 and detection modules passed all 101 E1/E3 tests, with an AnyIO pytest deprecation warning. The E3 validation command stopped at the missing merged `data/annotations/targets_val.jsonl`. A fresh CPU inference run on Berra's machine was unavailable because the pinned PyTorch installation ran out of disk space. Cemre's [CPU reproduction record](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/cpu_311.json) is the source for model runtime verification.

Deniz published the [classical configuration selected on v1 validation](https://github.com/berramiynat-debug/StegaSnap/blob/81735d535509f83bea4963b2ff29b3a416e58bda/configs/validation-selected/classical_detection.json). The shared E1/E3 reader accepted it against the frozen manifest and split. The record covers 24 validation photos and 28 candidates. It reports macro F1 0.2581, mean IoU 0.7878 and 12 predicted boxes for the selected trial. These are validation observations.

The original app at `f478a576` rejected the exact `e3.json` generated in fixture validation for both detector backends. The UI’s list of frozen inputs omitted `detector_config`. On Windows the YOLO weight comparison also treated two spellings of the same default path as different.

Apply [the tested patch](deniz_e3.patch) on an integrated tree that includes Deniz’s `blackglass/app.py` and `tests/test_app.py` from `f478a576`. The patch validates the detector record against the E3 file hash, accepts the split provenance field in the YOLO record and compares weight paths consistently. It keeps the E3 producer’s record intact. The patch belongs on the integrated UI tree. Berra’s branch carries it with the regression checks for review.

```powershell
git apply --check docs/berra/deniz_e3.patch
git apply docs/berra/deniz_e3.patch
python -m pytest -q tests/ui_e3.py
```

The validation tests generate the frozen records using the real E3 writer and synthetic inputs with fixture OCR and weights. They exercise both backends’ config paths and reject missing or changed detector files. The download test uses the actual UI controller and Tesseract 5.4 with Turkish and English language data. It checks selected lines, regions and manual boxes, unchanged pixels outside the mask, the fresh PNG, both OCR modes and removal of stale downloads after edits, new uploads and a backend change. Browser interaction and trained YOLO inference still need the integrated presentation environment.

The Berra branch regression suite passed 270 tests with zero skips in 100.64 s and reported an AnyIO pytest deprecation warning. The isolated UI run with Gradio 6.33.0 and Oğuz's published E4 threshold passed all 30 tests in 40.51 s. It combines the patched Deniz suite with the three opt-in UI and E3 tests above.

## Shared work that remains

- Oğuz and Çağlar coordinate review of the six screenshots, separate merges and hash checks. Cemre completed official E1 with the frozen YOLO and classical records above.
- The team records D-G0-15 and the primary backend. E3 uses that backend, frozen OCR and the complete validation cohort to select the margin before the official test. See [the exact run order](../handoffs/berra.md#b4-dependencies-and-exact-resume-procedure).
- Incorporate the [abstract, discussion and conclusion draft](REPORT_DRAFT.md) and [E3 methods and limitations](METHOD.md) into the team report. The E4 result is available for editorial integration. Add the E1–E3 results when they are published and rehearse the UI on the presentation machine.
