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

Cemre documented four of Berra’s photos. Oğuz reports reviewing 16 of the 20 team samples, with his own four awaiting another reviewer and entries in `QA.csv`. See [Oğuz's handoff](https://github.com/berramiynat-debug/StegaSnap/blob/f3aa1e5d5828d8c27f25ff8ba748fd03e04bba16/docs/handoffs/oguz.md) and the [20 December audit](QA_2026-12-20.md). Berra’s local sample and sign-off sheet are in `../Berra_QA/20261220/YOLO/`. D-G2-3 keeps the 20 captures of paper templates displayed on a laptop outside v1.

## Target coverage

We read the owner JSONLs from the revisions above with `e2.read_targets`, then passed each split’s combined records to `e2.check_cohort` without an image root. The checker validated the available target IDs and boxes against the frozen manifest and template definitions. This did not read the other owners’ camera files or run inference on the test set.

| Split | Reviewed photo lines | Official cohort | Remaining screenshot lines |
|---|---:|---:|---|
| Validation | 224, including 13 illegible | 262 | 18 email_view_001, 13 hr_table_008, 7 profile_settings_007 |
| Test | 224, including 33 illegible | 262 | 18 email_view_002, 13 hr_table_001, 7 profile_settings_005 |

Use the [validation form](screenshot_review_val.csv) and [test form](screenshot_review_test.csv) to review the six PNGs from the v1 manifest. The forms contain the original template line IDs and canonical boxes. Match the actual PNG to the manifest hash, inspect each visible line and correct the box if needed. Enter the visible reference, mark it `verified` and record the actual annotator and verifier. For `illegible`, leave `reference_text` empty. The forms are staging aids. Copy only reviewed entries into `bg-c1-target-line/1` records with `box_xyxy` and `region_id: null`, then merge them with the matching split’s owner files. Verify coverage and source-file hashes with the shared checker and real dataset root before E2/E3 runs.

## Deniz’s UI and the E3 validation record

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

- The team records the four outstanding visual review rows from Oğuz’s sample. Oğuz reports that Cemre trained YOLO in Colab. The shared E1/E3 workflow still needs the versioned checkpoint and validation confidence record.
- Oğuz and Çağlar coordinate review of the six screenshots, separate merges and hash checks. The classical validation record is available for Cemre’s E1 comparison.
- The team records D-G0-15 and the primary backend. E3 uses that backend, frozen OCR and the complete validation cohort to select the margin before the official test. See [the exact run order](../handoffs/berra.md#b4-dependencies-and-exact-resume-procedure).
- Incorporate the [abstract, discussion and conclusion draft](REPORT_DRAFT.md) and [E3 methods and limitations](METHOD.md) into the team report. The E4 result is available for editorial integration. Add the E1–E3 results when they are published and rehearse the UI on the presentation machine.
