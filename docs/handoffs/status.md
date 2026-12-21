# BLACKGLASS status board (Integration Runbook)

Update after every gate. Each owner edits only their own row; values must point to real evidence.
Last update: 2026-12-12 by Oğuz.

| Role | Gate | Branch / commit | Contract | Artifacts (path / hash) | Test evidence | Blockers | Next action (owner) |
|---|---|---|---|---|---|---|---|
| Oğuz – data, env, E4 | G0 pending sign-off · G1 complete | `feature/oguz-data-e4` (see `docs/handoffs/oguz.md`) | BG-C1/1 `ffca0d1a…10b5` | `docs/contracts/BG-C1.md`, `schemas/`, `manifests/dataset_manifest.csv`, `outputs/qa/20261212T141718Z/` | `pytest`: 87 passed | team photos; Çağlar score/threshold | QA + split freeze after 13 Dec (Oğuz) |
| Cemre – YOLO, E1 | per `docs/handoffs/cemre.md` | `feature/cemre-yolo-e1` @ `a798bc3` | BG-C1 | see her handoff | her handoff: `tests/test_e1.py` 9 passed | photos, labels, training | sign off decisions.md (Cemre) |
| Çağlar – OCR, E2, E4 score | G1 complete (code + real Tesseract 5.4.0 smoke) · G2/G3 blocked | `feature/caglar-ocr-score` (see `docs/handoffs/caglar.md`) | BG-C1/1 | `blackglass/ocr.py`, `text_metrics.py`, `steganalysis.py`, `eval/e2.py` | `pytest`: 150 passed, 0 skipped | target-line GT; val E4 fixtures; G0 sign-off | sign off; transcribe val/test lines (Çağlar) |
| Berra – redaction, E3 | G1 tested · G2/G3 pending | `feature/berra-redaction-e3` | BG-C1/1 | [72 verified lines](../../data/annotations/berra/targets_test.jsonl), [handoff](berra.md), [E1 and E3 integration audit](../berra/INTEGRATION_2026-12-21.md), [report draft](../berra/REPORT_DRAFT.md) | 20/20 human QA confirmed. YOLO checkpoint and threshold match the E1 run. | 76 screenshot lines, merged targets, matching images, D-G0-15 and OCR validation record | Confirm YOLO on validation evidence, complete E2 inputs and freeze the E3 margin on validation |
| Deniz – classical, UI | not reported | – | – | – | – | – | publish branch + handoff; sign off (Deniz) |
