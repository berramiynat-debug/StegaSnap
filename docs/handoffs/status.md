# BLACKGLASS status board (Integration Runbook)

Update after every gate. Each owner edits only their own row; values must point to real evidence.
Last update: 2026-12-12 by Oğuz.

| Role | Gate | Branch / commit | Contract | Artifacts (path / hash) | Test evidence | Blockers | Next action (owner) |
|---|---|---|---|---|---|---|---|
| Oğuz – data, env, E4 | G0 pending sign-off · G1 complete | `feature/oguz-data-e4` (see `docs/handoffs/oguz.md`) | BG-C1/1 `ffca0d1a…10b5` | `docs/contracts/BG-C1.md`, `schemas/`, `manifests/dataset_manifest.csv`, `outputs/qa/20261212T141718Z/` | `pytest`: 87 passed | team photos; Çağlar score/threshold | QA + split freeze after 13 Dec (Oğuz) |
| Cemre – YOLO, E1 | per `docs/handoffs/cemre.md` | `feature/cemre-yolo-e1` @ `a798bc3` | BG-C1 | see her handoff | her handoff: `tests/test_e1.py` 9 passed | photos, labels, training | sign off decisions.md (Cemre) |
| Çağlar – OCR, E2, E4 score | G1 complete (code + real Tesseract 5.4.0 smoke) · G2/G3 blocked | `feature/caglar-ocr-score` (see `docs/handoffs/caglar.md`) | BG-C1/1 | `blackglass/ocr.py`, `text_metrics.py`, `steganalysis.py`, `eval/e2.py` | `pytest`: 200 passed, 0 skipped | target-line GT (all val/test owners); original photos to rebuild E4 val fixtures | transcribe 8 photos (invoice_002 val, hr_table_001 test); select E4 threshold (Çağlar) |
| Berra – redaction, E3 | not reported | – | – | – | – | – | publish branch + handoff; sign off (Berra) |
| Deniz – classical, UI | G0 sign-off recorded · G1 complete (code/tests) · G2/G3/G4 blocked | `feature/deniz-dip-ui` @ commit adding `docs/handoffs/deniz.md` (see handoff) | BG-C1/1 `ffca0d1a…10b5` | `blackglass/imaging.py`, `blackglass/detection/classical.py`, `blackglass/app.py`, `docs/deniz/METHOD.md`, `docs/deniz/figures/classical_stages.png`, `docs/reviews/2026-12-15_oguz_cross_review.md`, `docs/decisions.md` D-G0-16 | branch `pytest`: **137 passed**; merged scratch worktree: **231 passed** + real CPU integrated smoke log `docs/deniz/integration_smoke_2026-12-15.log` | D1 36 photos manual; frozen val split/photos/labels for tuning; YOLO weights, frozen OCR/margin/E4 threshold for G2/G4 | capture/upload 36 assigned photos + annotate/transcribe (Deniz); tune classical on val after split freeze (Deniz); merge branches for real app integration (Oğuz/Deniz) |
