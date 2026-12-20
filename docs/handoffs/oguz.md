# Technical handoff — Oğuz (data, reproducibility, E4)

- **Contract:** BG-C1/1, `docs/contracts/BG-C1.md`, SHA-256
  `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5` (verified by test).
- **Branch:** `feature/oguz-data-e4` · **base commit:** `2888b8e` (pre-BG-C1 phases 0–4) ·
  **current commit:** the commit that adds this file (see `git log -1`).
- **Date:** 2026-12-12 · **Environment:** Windows 11, Python 3.11.9 `.venv`, CPU only.
- **Authorization:** verbal instructor approval reported by Oğuz (corrected 2026-12-20); written evidence not
  yet in the repo (decision D-G0-1, MANUAL_ACTION_REQUIRED). Team sign-off of BG-C1/1 pending for
  Cemre, Çağlar, Berra, Deniz (`docs/decisions.md`, sign-off board).

## 1. Scope

Owned (BG-C1 §2, package O1–O6): shared bootstrap/config/environment/README, shared contract
module and schemas, eval CLI dispatcher + shared run helpers, official templates, photo QA,
manifest and capture-group split, E4 fixture generation, E4 evaluation and plots, data provenance
and archive check.
Not owned and not touched: `blackglass/detection/*`, `eval/e1.py` (Cemre), classical detector and
app (Deniz), OCR, E2 and **the E4 score + threshold** (Çağlar), redaction and E3 (Berra).

## 2. Changed files (this handoff)

| File | Change |
|---|---|
| `blackglass/contracts.py` | new: BG-C1 records (`Word`, `TextLine`, `OCRResult`, `Selection`, `RedactionResult`, `ScoreResult` with status rules, `VerificationResult`, `ImageInfo`), Protocol signatures, `is_flagged` (`score <= threshold`), contract id/hash |
| `docs/contracts/BG-C1.md`, `.gitattributes` | verbatim contract text; line endings pinned so the hash survives checkout |
| `docs/decisions.md` | new: G0 decision record D-G0-1…13 + sign-off board |
| `schemas/*.schema.json`, `schemas/examples/*` | new: manifest row, target-line GT (JSONL), E4 fixture row, E4 threshold, run manifest + fictional examples |
| `blackglass/data/manifest.py` | schema `bg-c1-manifest/2` (`schema_version, relative_path, owner, format, exif_orientation, orientation_policy`…); legacy `path`/`member` kept as aliases; `read_manifest`; MPO→JPEG |
| `blackglass/data/qa.py` | new (Codex, reviewed): read-only photo QA vs `data/assignments.csv` |
| `data/assignments.csv` | new: 48 templates → owner, print page, 4 photos each (Çekim Talimatı p. 1–2) |
| `blackglass/data/split.py` | `summary` and `export-assignments` subcommands; freeze/apply write `manifests/split_summary.json` |
| `blackglass/stego/fixtures.py` | (Codex, reviewed) `floor`, `freeze-recipe`, test build needs frozen recipe, new columns, chunk/IHDR + higher-bit verification |
| `blackglass/eval/_common.py` | new (Codex, reviewed): unique run dirs, `run_manifest.json`, git dirty flag, versions, Tesseract, hardware, standard options |
| `blackglass/eval/e4.py`, `_reference_score.py` | (Codex, reviewed) BG-C1 `score_png(raw_bytes, threshold)` → `ScoreResult`; pooled/per-rate metrics, invalid bucket, coverage, unique run dirs, 9 figures |
| `tests/test_contracts.py`, `test_qa.py`, `test_common.py` | new; `test_fixtures.py`, `test_e4.py`, `test_split.py`, `test_manifest.py`, `test_smoke.py` updated |
| `manifests/dataset_manifest.csv`, `manifests/split_summary.json` | regenerated from the real files (schema 2, no split yet) |
| `README.md`, `docs/oguz/E4_METHOD.md`, `docs/oguz/HANDOFF.md`, `.gitignore` | updated commands, Tesseract/offline notes, method wording, superseded notice, ignore weights/secrets/raw JPEGs |

`tests/test_smoke.py` no longer assumes `e1` is missing (Cemre's branch ships it; see her handoff §4).

## 3. Commands and real outputs (executed 2026-12-12)

Setup: `py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt`.
`pip freeze` equals `requirements-lock.txt` exactly; `pip check`: "No broken requirements found."

```text
> python -m pytest -q
87 passed in 15.08s            (0 skipped, 0 failed)

> python -m blackglass.data.qa
Owner        Expected  Present  Missing  Extra
berra              40        0       40      0
caglar             36        0       36      0
cemre              40        0       40      0
deniz              36        0       36      0
oguz               40        4       36      1
Total             192        4      188      1
Nominal photos: 192 | Errors: 0 | Warnings: 1 | GPS: 0
QA reports: outputs\qa\20261212T141718Z
  (the warning: email_view_001__oguz__05.JPG = extra_sequence; kept, not deleted)

> python -m blackglass.data.manifest build
Wrote 29 rows (24 screenshots, 5 photos) to manifests\dataset_manifest.csv

> python -m blackglass.data.split check
error: data/raw/photos/email_view_001__oguz__01.JPG: missing split   (expected: split not frozen yet)
```

Pipeline dry-run (scratch copy, template **screenshots**, not photos; non-reportable, not committed):

```text
fixtures build --splits test (no recipe)  -> error: test fixtures need a frozen recipe (exit 1)
fixtures freeze-recipe --seed 42 --max-side 2048 -> recipe written
fixtures build --splits val,test --kinds screenshot --limit 6
  DRY-RUN (not reportable); 18/18 verified; mean changed fraction lsb010 0.049991 (exp. 0.05),
  lsb050 0.249967 (exp. 0.25); exit 0
fixtures verify -> Verified 18/18 fixtures, exit 0
eval e4 --split val --scorer reference -> threshold-free metrics + 4 figures, 9/9 usable, exit 0
eval e4 --split test (no threshold file) -> error: --split test requires a validation threshold file (exit 1)
eval e4 --split val (real scorer)        -> error: BLOCKED: Caglar's real scorer ... unavailable (exit 1)
eval e4 --split test --scorer reference with a scratch placeholder threshold -> all 9 figures
```

These dry-run numbers prove the code path only. They are not E4 results.

## 4. Interfaces for teammates

- **Everyone:** `from blackglass.contracts import ScoreResult, OCRResult, Selection, ...`;
  `Box`/`Region` come from Cemre's `blackglass.detection.types` (D-G0-4).
  Manifest: read with `blackglass.data.manifest.read_manifest` (BG-C1 names) — `COLUMNS` /
  `row["path"]` keep working. Run outputs: `blackglass.eval._common.unique_run_dir`,
  `write_run_manifest`.
- **Çağlar (E4 score):** implement `score_png(raw_bytes: bytes, *, threshold: float | None = None)
  -> ScoreResult` in `blackglass/steganalysis.py` (or `blackglass/steganalysis/score.py`). Status
  `unsupported` for anything but 8-bit RGB PNG (colour type 2, no tRNS/APNG); `not_calibrated` with
  a score when `threshold is None`; with a threshold `ok` and `flagged = score <= threshold`.
  Write `configs/validation-selected/e4_threshold.json` per `schemas/e4_threshold.schema.json`.
  Validation fixtures: `data/fixtures/e4/val/*.png` + `manifests/e4_fixtures.csv` (after the split
  freeze). A development reference of the formula is in `blackglass/eval/_reference_score.py`;
  it is not your implementation and is never used for reported results.
- **Deniz (UI demo pair):** use a verified val clean/lsb050 pair from `manifests/e4_fixtures.csv`.
- **All (transcription):** `manifests/transcription_assignments.csv` after the split freeze;
  ground truth format `schemas/target_line.schema.json`.

## 5. Gate readiness (reported separately)

| Gate | Oğuz status | Evidence / missing |
|---|---|---|
| G0 contract | IMPLEMENTED_INTEGRATION_PENDING | contract file + hash test, contracts.py, schemas, decisions.md, CLI; waiting for 4 sign-offs and approval evidence file |
| G1 tools | COMPLETE (real CPU evidence) | QA, manifest, split, fixtures, E4 with 87 passing tests; real QA run; dry-run pipeline |
| G2 data/config freeze | BLOCKED | needs team photos (188 of 192 missing; deadline 13 Dec evening), then QA → split freeze → val fixtures → recipe freeze |
| G3 E4 official | BLOCKED | needs Çağlar's `score_png` + frozen threshold and verified test fixtures |
| G4 delivery | BLOCKED | needs G3 + all modules; clean-install archive check with Deniz |

## 6. Requirements traceability

| Source | Requirement | Implementation | Test / evidence | Status |
|---|---|---|---|---|
| Proposal p. 9, BG-C1 §1 | written instructor approval before implementation | D-G0-1 | verbal only (Oğuz, corrected 2026-12-20); no written file | MANUAL_ACTION_REQUIRED |
| BG-C1 §3, O1 | shared typed contract, versioned + tested | `blackglass/contracts.py`, `docs/contracts/BG-C1.md` | `test_contracts.py` (hash, ScoreResult rules, decision rule) | IMPLEMENTED_INTEGRATION_PENDING (sign-off) |
| O1 | schemas, fictional examples, class map with Cemre | `schemas/`, D-G0-6 | `test_schema_examples_validate`, class-map test | IMPLEMENTED_INTEGRATION_PENDING |
| O1, BG-C1 §4 | CLI dispatcher + per-experiment registration, standard options, run manifest | `eval/__main__.py`, `eval/_common.py` | `test_common.py`, `test_smoke.py` | COMPLETE |
| O1 | Python 3.11 venv, pinned deps, lock | `requirements*.txt` | freeze == lock, `pip check` clean | COMPLETE (own pins); others' pins pending |
| O1 | Tesseract 5 install/check notes Win/Linux, Colab, offline | README §1 | documentation; Tesseract not installed on this PC | COMPLETE (docs) |
| O1 | gitignore raw data, secrets, outputs, caches | `.gitignore` | `git status` | COMPLETE |
| O2 | QA: names, owner/template/NN, magic, decode, dup, near-dup, GPS yes/no, size/orientation, traversal, counts | `blackglass/data/qa.py` | `test_qa.py` (18); real run above | COMPLETE (tool); official run BLOCKED on photos |
| O2, BG-C1 §4 | versioned manifest with BG-C1 fields, no GPS coordinates | `manifest.py` schema 2 | `test_manifest.py`, manifest rows validate against schema | COMPLETE |
| O2 | capture 40 own photos (10 templates × 4) | manual | 4 of 40 present (+1 extra) | MANUAL_ACTION_REQUIRED (Oğuz) |
| O3 | ~70/15/15 by capture group, deterministic, no leakage, frozen once, counts | `split.py` | `test_split.py` (6) | COMPLETE (tool); freeze BLOCKED on photos |
| O3 | val/test assignment export, summary with hashes | `split summary`, `export-assignments` | `test_summary_and_transcription_assignments` | COMPLETE |
| O4 / Proposal §3.5 | clean + 0.10/0.50 variants, floor, seeded positions w/o replacement, same encoder, verify, recipe freeze | `stego/fixtures.py` | `test_fixtures.py`; dry-run 18/18 verified | COMPLETE (tool); val/test fixtures BLOCKED on split |
| O5 / Proposal E4 | pooled + per-rate, same clean controls, BA, clean FPR, recall, confusion, invalid bucket, figures, no test refit | `eval/e4.py` | `test_e4.py`; dry-run outputs | IMPLEMENTED_INTEGRATION_PENDING (real scorer) |
| O5 | CPU fixture round-trip + score smoke with Çağlar's component | – | – | BLOCKED (Çağlar) |
| O6 | handoff, traceability, README, method text | this file, README, `E4_METHOD.md` | – | COMPLETE for G1 |
| O6 | report sections (setup, E4 results), slides, archive check | – | – | BLOCKED (G3/G4) |

## 7. Known issues

- `docs/decisions.md` D-G0-4: `contracts.py` should re-export `Region` after Cemre's branch merges.
- Near-duplicate flags compare all photos pairwise; the four photos of one template may trigger
  advisory flags by design (`manual_confirmation_required`), never errors.
- Template-screenshot dry runs give clean scores near 1.0 (flat graphics); expect much more
  overlap on real photos, especially at 0.10.
- Nobody has pinned OpenCV / Ultralytics / pytesseract / Gradio yet (D-G0-13).

## 8. Blockers, next owner, resume

| Blocker | Who | Resume |
|---|---|---|
| Team photos (deadline 13 Dec evening) | all members | Oğuz downloads Drive `Photos` into `data/raw/photos`, runs `python -m blackglass.data.qa --strict`, reports issues to owners |
| Split freeze | Oğuz | `manifest build --strict` → `split freeze --version v1 --seed 42` → `split summary --version v1` → `split export-assignments` → commit manifests |
| Val fixtures + recipe | Oğuz | `fixtures freeze-recipe --seed 42 --max-side 2048` → `fixtures build --splits val` → `fixtures verify` → hand to Çağlar |
| Score + threshold | Çağlar | deliver `score_png` + `configs/validation-selected/e4_threshold.json` |
| Official E4 | Oğuz | `fixtures build --splits test` → `fixtures verify` → `python -m blackglass.eval e4 --split val` (check) → `python -m blackglass.eval e4 --split test` once |
| Sign-offs / approval evidence | all / Oğuz | fill the board in `docs/decisions.md` |

Resume prompt: read the work package, `docs/decisions.md`, `docs/handoffs/*.md`; re-run
`python -m pytest -q`; continue from the first BLOCKED row whose dependency has arrived.

## 9. Proposed commit and PR

Commit: `BG-C1 G0/G1 (oguz): shared contract + schemas, BG-C1 manifest, photo QA, split summary, floor/recipe fixtures, ScoreResult-based E4, handoff`

PR (`feature/oguz-data-e4` → team integration branch): implements Oğuz's G0/G1 deliverables
against BG-C1/1 (hash-verified contract text, typed records, JSON schemas, decision record),
upgrades manifest to schema 2 without breaking `COLUMNS` readers, adds read-only photo QA,
split summaries/assignment export, floor-based fixtures with recipe freeze, and an E4 evaluator
that consumes `score_png(raw_bytes, threshold) -> ScoreResult`. 87 tests pass on CPU. No real
experimental results exist yet; dry-run outputs are labelled and not committed.
