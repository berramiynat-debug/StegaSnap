# Cross-review: Oğuz (data, environment, E4) — by Deniz, 2026-12-15

**Reviewed:** `feature/oguz-data-e4` @ `59947b9` (base of `feature/deniz-dip-ui`, merged with
Cemre's shared detection types at `3b100d4`). Per D-G0-12 rotation, Deniz reviews Oğuz.
Reviewed against BG-C1/1 (`docs/contracts/BG-C1.md`, SHA-256
`ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5`), Proposal V6, and the
G0 decisions. **No file on Oğuz's branch was edited.** All commands below were run on CPU in the
Linux workspace.

## 1. What was checked

| Check | Observed result |
|---|---|
| Contract digest | `sha256sum docs/contracts/BG-C1.md` = `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5` |
| Full test suite on branch + shared types | `python -m pytest -q` → **137 passed** (includes Oğuz's contract/manifest/split/QA/fixture/E4 tests) |
| Merged integration worktree (all five branches, scratch) | `TESSDATA_PREFIX=… python -m pytest -q` → **231 passed** (Cemre + Oğuz + Çağlar + Berra + Deniz) |
| E4 CLI preflight with no fixtures/scorer | `python -m blackglass.eval e4 --split val` → `error: BLOCKED: Caglar's real scorer blackglass.steganalysis.score:score_png is unavailable …` exit 1 (no fabricated result) |
| Telemetry/dependency check | `package_versions(["opencv-python"])` → `None`; `package_versions(["opencv-python-headless"])` → `5.1.0.95` |
| Tesseract lookup (O-1 retest) | `_common.tesseract_version()` → `tesseract 5.5.5` (PATH/Linux); code also uses `blackglass.ocr.tesseract_cmd()` when present |

## 2. Confirmed compatible / correct by reading and tests

- **Shared contract and schemas:** contract text/hash pinned, `contracts.py` records and
  `ScoreResult` status rules match BG-C1 §3; manifest row, target-line, E4 fixture/threshold and
  run-manifest schemas with fictional examples validate; `Fake`/real data never contain GPS
  coordinates in reports.
- **Manifest schema 2:** content-derived `image_id`, orientation-aware width/height, MPO→JPEG,
  legacy `path`/`member` aliases keep Cemre's E1 and Deniz's tuner readable; duplicate SHA and
  GPS warnings; relative path/traversal validation; HEIC handled via `pillow-heif` with explicit
  unsupported warning when the optional package is absent.
- **Read-only photo QA:** names, owner/template/NN, magic vs extension, decode, EXIF orientation,
  GPS yes/no only, exact duplicates, advisory dHash near-duplicates, missing/extra coverage;
  outputs are written only under the chosen report directory (outside photos).
- **Split:** capture-group (`template_id`) grouping, stratification by template type, seed 42,
  deterministic; `check_leakage` catches missing/invalid splits, group leakage and duplicate
  hashes; freeze refuses overwrite and requires a new version; summary/export-assignment counts
  and hashes are consistent; `apply --assign-new` uses a recorded deterministic hash rule.
- **E4 fixtures:** ISO/IHDR inspection (8-bit RGB, no tEXt/eXIf/icc/tRNS, only
  IHDR/IDAT/IEND), `floor(Fraction(rate)·N)` selected count, documented seeded PCG64 positions
  then bits, higher-7-bit and untouched-value verification, explicit frozen recipe needed for
  test fixtures, dry-run tagging when screenshot/limit used, atomic publication without
  overwriting unless `--overwrite`.
- **E4 evaluation:** real scorer discovery (`blackglass.steganalysis:score_png`, alternate path
  supported), `ScoreResult` handling with error/unsupported never counted as clean, pooled
  clean controls reused once, per-rate comparisons, confusion matrices, BA/FPR/recall/ROC-AUC,
  paired deltas, changed-fraction check, fixture hash/verified checks, unique run dirs and
  `run_manifest.json` via `_common`, test split refused without a validation threshold file,
  reference scorer tagged dry-run. The real scorer handshake was exercised in the merged
  scratch worktree; no official E4 metrics exist because no verified fixtures/frozen threshold
  exist yet.
- **O-1 from the 2026-12-13 integration review:** fixed in `59947b9` and confirmed.

## 3. Findings for Oğuz (no changes made by reviewer)

### O-3 (minor, defense before official E4) — threshold file is not validated against its schema

- `blackglass/eval/e4.py:ThresholdConfig.read` checks `threshold` finite, `selected_on ==
  "val"`, `decision_rule == "score <= threshold"` and type-checks optional fields if present,
  but does not require the schema's `criterion == "balanced_accuracy"` or `scorer`, nor reject
  a wrong `criterion` const. Reproduced: a JSON with only
  `{"threshold": 0.2, "selected_on": "val", "decision_rule": "score <= threshold"}` is accepted
  by `ThresholdConfig.read`.
- Impact: no current wrong result because Çağlar's `steganalysis select` writes all required
  fields; risk is a future/edited threshold file bypassing the schema contract (BG-C1 §4
  "Validate files/hashes/schema before official run").
- Suggested fix (Oğuz's file): require/validate the schema-required fields (at minimum
  `criterion == "balanced_accuracy"` and string `scorer`) or run the existing lightweight
  schema validation in `test_contracts.py`-style against `schemas/e4_threshold.schema.json`.

### O-4 (minor, reproducibility) — run manifest records `opencv-python`, not the pinned headless package

- `blackglass/eval/_common.py:PACKAGES` lists `"opencv-python"` while the team pin (D-G0-13 and
  `requirements.txt`) is `opencv-python-headless==5.1.0.95`. In the tested environment
  `package_versions(PACKAGES)` records `"opencv-python": null` and omits the actual OpenCV
  version; E2/E3 add a separate `extra.packages` entry, E4's main `packages` block does not.
- Suggested fix: include `opencv-python-headless` in `PACKAGES` (keep `opencv-python` only if a
  non-headless environment is ever supported) and record the version. No shared pin change.

### O-5 (minor, robustness) — `fixtures verify` can crash on a malformed condition instead of reporting failure

- In `blackglass/stego/fixtures.py:_verify`, `rate != CONDITIONS[row["condition"]]` is evaluated
  inside a `try` that catches `IMAGE_ERRORS` (does not include `KeyError`/`TypeError`). A
  tampered/invalid `condition` value in `manifests/e4_fixtures.csv` raises an uncaught `KeyError`
  instead of appending a verification failure; the command should report it and exit non-zero
  cleanly. Suggested fix: validate `condition in CONDITIONS` first and add `KeyError`,
  `TypeError` to the caught errors (report as failure row).

### O-6 (minor, defense before official E4) — `eval e4` does not re-check fixture inheritance against the dataset manifest

- `blackglass/stego/fixtures.py:_verify` checks each fixture's cover ID, SHA-256, split and capture
  group against `manifests/dataset_manifest.csv`. `blackglass/eval/e4.py:run` checks fixture
  manifest structure, verified flag, path traversal, file existence and SHA-256, but does not
  cross-check `cover_sha256`/`split`/`capture_group`/`cover_id` against the current dataset
  manifest. A hand-edited fixture manifest with matching hashes could pass the check even if
  inheritance/identity drifted.
- Suggested fix: have `e4._split_rows`/`run` validate rows against `read_manifest(dataset_manifest)`
  (or require a fresh `fixtures verify` record/hash) before scoring test fixtures. Not blocking
  current build/verify path, which already checks.

## 4. Manual/team actions noted (not code findings)

- **D-G0-1 approval evidence:** written instructor approval is reported by Oğuz (2026-12-12) but
  the evidence file is still missing under `docs/`; owner Oğuz to add it (MANUAL_ACTION_REQUIRED).
- **G0 sign-off board:** Cemre/Deniz rows are pending on the base branch; Deniz records technical
  sign-off in `docs/decisions.md` on `feature/deniz-dip-ui` (to be merged). Cemre's sign-off and
  approval evidence still due. Berra/Çağlar confirmations are on their own branches.
- **G2 data freeze:** photos must be ingested/QA'd; split freeze and validation fixtures cannot
  run until then. No fabricated counts or results were used in this review.

## 5. Verdict

Oğuz's G0/G1 deliverables are compatible with BG-C1/1 and the other branches; the merged suite
passes 231 tests on CPU. O-1 is resolved. O-3…O-6 are non-blocking defensive/robustness
suggestions for Oğuz to address before the official frozen test runs (prefer before G3 E4).
No functional defect was found in manifest/split/fixture generation on the current repository
state; official data-dependent gates remain **BLOCKED** on photo collection/split freeze and
Çağlar's frozen threshold.
