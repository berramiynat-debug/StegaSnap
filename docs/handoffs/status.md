# BLACKGLASS status board

The [current validation and delivery notes](../solo/README.md) supersede the historical task list below.
E1, E2, E3 and E4 have archived test evidence. The original checkpoint is absent from the available
share. A separate rebuild cannot substantiate those E1 numbers. E3 ran once with
that rebuild under its own protocol, see [E3](../solo/E3.md).

## Integration record, 21 December 2026

Final round, 21 December 2026. Oğuz updates all rows from the members' handoff files and the commits on
`integration/v1` (D-G4-2). Last update: 2026-12-21, up to `5478818`.

| Role | Status | Evidence | Open |
|---|---|---|---|
| Oğuz: data, environment, E4 | G0–G3 complete, G4 in progress | manifest `284e7cda…`, split v1 `d9879d24…`, [E4 text](../oguz/E4_METHOD.md), [E4 results](../oguz/e4_results/), [slides](../oguz/SLIDES.md), [archive steps](../oguz/DELIVERY.md), [handoff](oguz.md) | final archive after the PDFs, check with Deniz, then `main` and `v1.0` |
| Cemre: YOLO, E1 | G0–G3 complete, report text complete | [E1 test](../cemre/e1-test/README.md): YOLO 24/24, classical 9/24; [method text](../cemre/METHOD.md); weights `1bcfb826…3e33` shared on Drive; [handoff](cemre.md) | slides (YOLO, E1) are not in the repository |
| Çağlar: OCR, E2, E4 score | G0–G3 complete | [frozen OCR settings](../../configs/validation-selected/ocr_preprocessing.json), [E2 validation](../caglar/e2-validation/), [E2 test](../caglar/e2-test/), [E4 threshold](../../configs/validation-selected/e4_threshold.json), [handoff](caglar.md) | E2 numbers in [METHOD.md](../caglar/METHOD.md); slides (OCR, E2) are not in the repository |
| Deniz: classical detector, UI | G0–G3 complete, UI merge checked, demo and slides delivered | [method text](../deniz/METHOD.md), [slides](../deniz/SLIDES.md), [demo record](../deniz/demo/demo_summary.json), D-G0-15 confirmed, [handoff](deniz.md) | wording of the screenshot demo on slide 4; demo with the frozen E3 margin; archive check with Oğuz |
| Berra: redaction, E3, report | code complete, E3 inputs and approvals available | [method text](../berra/METHOD.md), [report draft](../berra/REPORT_DRAFT.md), [72 verified lines](../../data/annotations/berra/targets_test.jsonl), [handoff](berra.md) (written before the approvals and the E2 freeze) | `configs/e3_policy.json`, margin on validation, single E3 test run, E2 merge check, `report.pdf`, `presentation.pdf` |

**Critical path:** E3 validation → E3 test → report and slides as PDF → final archive → `main`.

**Tests:** 419 passed, none skipped (`python -m pytest -q tests tests/ui_e3.py`, Oğuz, Tesseract 5.4.0, 2026-12-21, on `5478818` plus this documentation change).
