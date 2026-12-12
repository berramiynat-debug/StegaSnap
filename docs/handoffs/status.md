# BLACKGLASS status board (Integration Runbook)

Update after every gate. Each owner edits only their own row; values must point to real evidence.
Last update: 2026-12-12 by Oğuz.

| Role | Gate | Branch / commit | Contract | Artifacts (path / hash) | Test evidence | Blockers | Next action (owner) |
|---|---|---|---|---|---|---|---|
| Oğuz – data, env, E4 | G0 pending sign-off · G1 complete | `feature/oguz-data-e4` (see `docs/handoffs/oguz.md`) | BG-C1/1 `ffca0d1a…10b5` | `docs/contracts/BG-C1.md`, `schemas/`, `manifests/dataset_manifest.csv`, `outputs/qa/20261212T141718Z/` | `pytest`: 87 passed | team photos; Çağlar score/threshold | QA + split freeze after 13 Dec (Oğuz) |
| Cemre – YOLO, E1 | per `docs/handoffs/cemre.md` | `feature/cemre-yolo-e1` @ `a798bc3` | BG-C1 | see her handoff | her handoff: `tests/test_e1.py` 9 passed | photos, labels, training | sign off decisions.md (Cemre) |
| Çağlar – OCR, E2, E4 score | not reported | – | – | – | – | – | publish branch + handoff; sign off (Çağlar) |
| Berra – redaction, E3 | not reported | – | – | – | – | – | publish branch + handoff; sign off (Berra) |
| Deniz – classical, UI | not reported | – | – | – | – | – | publish branch + handoff; sign off (Deniz) |
