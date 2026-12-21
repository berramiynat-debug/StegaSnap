# BLACKGLASS – shared decision record

BG-C1 §1 requires material shared decisions to be recorded here. Each entry states who proposed it,
its status and what evidence exists. **"Proposed" means not yet confirmed by all five members.**
Nothing here is an approved change to Proposal V6 (rev. 6, 7 Dec 2026).

## Sign-off board (G0)

| Member | BG-C1/1 contract + decisions D-G0-1…12 | Evidence |
|---|---|---|
| Oğuz | confirmed (author) | this file, commit on `feature/oguz-data-e4` |
| Cemre | pending | her handoff (`feature/cemre-yolo-e1`, `docs/handoffs/cemre.md`) already implements the same Box/Region/class map, but no explicit sign-off yet |
| Çağlar | confirmed 2026-12-13 (BG-C1/1 + D-G0-1…13; proposes D-G0-14) | recorded by Claude on Çağlar's explicit instruction in Çağlar's working session; branch `feature/caglar-ocr-score`, base commit `5a87124` |
| Berra | confirmed 2026-12-15 (BG-C1/1 and D-G0-1…14) | Technical sign-off recorded by Codex for Berra on her instruction to complete the outstanding review actions. See `feature/berra-redaction-e3` at `107ea66` and the [acceptance evidence](handoffs/berra.md). |
| Deniz | pending | – |

To sign off: add your name, date and commit hash in the row above (via PR), or reply in the team
chat and Oğuz records the message date here.

## Decisions

### D-G0-1 · Instructor approval (Proposal V6 p. 9)
- **Status:** written approval from Dr. Suphi Uçar **reported by Oğuz on 2026-12-12** (in his working
  session). The approval document itself is **not yet in the repository**.
- **Action (MANUAL_ACTION_REQUIRED, owner Oğuz):** add the approval evidence (scan/screenshot or
  e-mail date + sender) under `docs/approval/` and update this entry.

### D-G0-2 · Contract identity
- Contract text: `docs/contracts/BG-C1.md` (verbatim common section of the work packages).
- SHA-256 (UTF-8 bytes of that file): `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5`
  – equal to the hash published in the package README; checked by `tests/test_contracts.py`.
- `.gitattributes` keeps the file's line endings unchanged so the hash survives `core.autocrlf`.
- Version tag in code: `blackglass.contracts.CONTRACT_VERSION = "BG-C1/1"`.

### D-G0-3 · Repository layout mapping (BG-C1 §2 "adapt once")
| BG-C1 suggested path | This repository | Owner |
|---|---|---|
| `src/blackglass/` | `blackglass/` (package already existed at repo root) | – |
| `contracts.py` | `blackglass/contracts.py` | Oğuz |
| `dataset/` | `blackglass/data/` (manifest, split, qa) | Oğuz |
| E4 fixtures | `blackglass/stego/fixtures.py` | Oğuz |
| `detection/yolo.py`, types | `blackglass/detection/` (`types.py`, `yolo.py`, …) | Cemre |
| `detection/classical.py` | `blackglass/detection/classical.py` (expected by Cemre's E1) | Deniz |
| `ocr.py` | `blackglass/ocr.py` (proposed) | Çağlar |
| `steganalysis.py` | `blackglass/steganalysis.py` **or** `blackglass/steganalysis/score.py`; E4 tries both (in that order) | Çağlar |
| `redaction.py` | `blackglass/redaction.py` (proposed) | Berra |
| `app.py` | `blackglass/app.py` (proposed) | Deniz |
| `eval/{__main__,e1..e4}.py` | `blackglass/eval/` – dispatcher + `_common.py` by Oğuz, `eN.py` by each owner | each |
| `outputs/` | `outputs/<experiment>/<split>/<run_id>/` (unique per run, git-ignored except what a PR adds deliberately) | each |
| `configs/validation-selected/` | `configs/validation-selected/` | each owner writes its own frozen file |

### D-G0-4 · Single shared type module
`Box`/`Region`/`canonicalize_box` and the class map are implemented by Cemre in
`blackglass/detection/types.py`. `blackglass/contracts.py` does **not** redefine `Region`; it holds
the remaining BG-C1 records (`Word`, `TextLine`, `OCRResult`, `Selection`, `RedactionResult`,
`ScoreResult`, `VerificationResult`, `ImageInfo`) and Protocol signatures. **Proposed:** after
Cemre's branch is merged, `contracts.py` re-exports `Region` and `canonicalize_box` from
`blackglass.detection.types` so every module imports from one place.

### D-G0-5 · Dataset manifest schema `bg-c1-manifest/2`
Columns: `schema_version, image_id, relative_path, sha256, source, licence, owner, template_id,
template_type, capture_group, split, kind, width, height, format, exif_orientation,
orientation_policy, gt_path, path, member`.
- `path` = `relative_path`, `member` = `owner`: kept as **aliases** because Cemre's
  `blackglass/detection/*` and `eval/e1.py` read `COLUMNS` / `row["path"]`. New code should use the
  BG-C1 names. Removing the aliases needs a schema-3 decision.
- `image_id = <kind>_<sha256[:12]>` (stable, content-derived, not the display file name).
- `width/height` are after EXIF orientation; `orientation_policy = exif_transpose_once`.
- `format` is the decoded container: iPhone "MPO" (multi-picture JPEG) is recorded as `JPEG`.
- No GPS coordinates are ever written; the QA tool records only a GPS yes/no flag.
- JSON Schema: `schemas/dataset_manifest_row.schema.json`.

### D-G0-6 · Class map (proposed, owner Cemre)
`0 = screen`, `1 = paper_document` (Cemre's `ANNOTATION_GUIDE.md` and `configs/yolo_dataset.yaml`).

### D-G0-7 · Split policy
Capture group = `template_id` (all photos of a template and its screenshot stay together);
~70/15/15 by group, stratified by template type, seed 42, frozen once in `manifests/split_v1.json`
after the 13 Dec photo deadline; later photos only via `split apply --assign-new`, existing groups
never move; a new version needs a recorded decision here.

### D-G0-8 · Target-line ground truth (val/test)
JSONL, one object per target line: `schema_version, image_id, target_id, box_xyxy, reference_text,
region_id, status ∈ {verified, illegible}`, optional `annotator`, `verified_by`. Illegible lines are
recorded with empty text and excluded from CER, never guessed. Schema:
`schemas/target_line.schema.json`. Proposed location: `data/annotations/targets_<split>.jsonl`.

### D-G0-9 · E4 fixture recipe (decided by Oğuz 2026-12-12, frozen before test fixtures)
- Covers: val/test camera photos only; Pillow `exif_transpose` → 8-bit RGB → LANCZOS downscale to a
  long side of **2048 px** if larger. **Deviation from a literal reading of Proposal §3.5:** the
  clean PNG is a documented derived cover, not the full-resolution file (keeps ~60 covers × 3 PNGs
  at a manageable size). Same cover array for all three conditions.
- Conditions `clean`, `lsb010` (0.10), `lsb050` (0.50) bits per RGB channel value.
- Selected count `k = floor(rate · N)`, `N = H·W·3` (was `round`; changed to BG-C1's floor).
- Positions sampled without replacement and payload bits drawn from `numpy.random.default_rng(seed)`
  (positions first, then bits). The bit pattern is fixed and fully reproducible from the recorded
  per-fixture seed; it is pseudo-random rather than repeating (models an encrypted payload). Report
  wording: "a fixed, seeded pseudo-random synthetic bit pattern".
- Per-fixture seed `int(sha256(f"{base_seed}:{image_id}:{condition}")[:16], 16)`, base seed 42.
- Encoder: Pillow PNG, `compress_level=6`, no text/EXIF/ICC chunks, identical for all variants.
- Recipe frozen in `configs/validation-selected/e4_fixture_recipe.json`; test fixtures cannot be
  built without it.

### D-G0-10 · E4 decision rule and threshold (proposed by Çağlar's package, confirm at G0)
- Flag when `score <= threshold` (equality flags). Threshold chosen on validation by maximum
  balanced accuracy over unique validation scores plus a below-minimum endpoint; ties → lowest
  threshold. One threshold for pooled and both per-rate test comparisons.
- File `configs/validation-selected/e4_threshold.json`, schema `schemas/e4_threshold.schema.json`
  (keys `threshold, selected_on="val", decision_rule="score <= threshold", criterion, scorer, …`).
- E4 calls `score_png(raw_bytes, threshold=…)` on the fixture's original bytes and checks that the
  returned `flagged` agrees with the rule; `unsupported`/`error` are never counted as clean.

### D-G0-11 · Experiment CLI conventions
`python -m blackglass.eval eN --split {val,test} [--manifest] [--config] [--out]`; each run writes a
new directory with `metrics.json`, `per_sample.csv`, `run_manifest.json`, `figures/`. Helpers in
`blackglass/eval/_common.py` (unique run dir, git commit + dirty flag, versions, Tesseract version,
hardware). Schema of `run_manifest.json`: `schemas/run_manifest.schema.json`.

### D-G0-12 · Cross-review rotation (BG-C1 §2, proposed direction reviewer → reviewed)
Çağlar reviews Berra, Berra reviews Cemre, Cemre reviews Deniz, Deniz reviews Oğuz, Oğuz reviews
Çağlar. Independently Çağlar + Oğuz cross-review the E4 procedure (Proposal §8).

### D-G0-13 · Dependencies
One shared `requirements.txt` (pins `==`) managed by Oğuz; owners send their tested versions
(Ultralytics/torch/PyYAML – Cemre; OpenCV/pytesseract – Çağlar/Deniz; Gradio – Deniz). Versions are
never guessed. Full freeze of a working environment: `requirements-lock.txt`.

### D-G0-14 · OCR, CER normalisation and E2 tuning policy (proposed by Çağlar, confirm at G0)
- **OCR:** Tesseract 5 (`--oem 1`), `lang=tur+eng` (templates contain Turkish; with `eng` alone a
  fictional Turkish line lost every Turkish character, CER 0.222 vs 0.000). `psm 3` for regions,
  `psm 7` for E2 line crops. Word confidence on Tesseract's 0..100 scale; `conf < 0`, NaN and empty
  text excluded. Language data variant: `tessdata_fast`.
- **Modes:** `raw`, `gray_scale2x`, `clahe`, `adaptive` (cumulative), as in BG-C1. Tiny-crop policy:
  adaptive block = largest odd value <= shorter (upscaled) side, minimum 3; shorter side < 3 px skips
  thresholding.
- **Normalisation (E2 and E3):** Unicode NFC, case-sensitive, whitespace collapsed and trimmed,
  punctuation kept (`blackglass/text_metrics.py`). Empty reference: excluded with reason. Empty
  successful OCR: CER 1. OCR failure: unavailable, never CER 0.
- **E2 comparison basis:** paired cohort (lines read successfully in all four modes); all-ok numbers and
  coverage reported separately.
- **E2 tuning (val only):** stage 1 CLAHE clip x tile by mean CER of `clahe`; stage 2 block x C by
  mean CER of `adaptive`; tie-break median CER, then grid order. Frozen in
  `configs/validation-selected/ocr_preprocessing.json` before test.
- **Status:** Çağlar and Berra confirmed. Other confirmations remain pending. Berra's E3 uses the shared `text_metrics` implementation, tested in `107ea66`.

### D-G0-15 · E3 proposal for team review (Berra, 2026-12-15)

- **Detector proposal, 21 December.** Use Cemre's YOLO11n checkpoint and validation-selected confidence of 0.70 with NMS IoU 0.50 on CPU. The common validation run matched 24/24 objects with YOLO and 8/24 with classical detection. Their macro F1 values were 1.0000 and 0.2581. Use these validation observations to justify the proposed pipeline. Keep the E1 test results in the results section. Cemre supports the proposal. Record the team's final choice and remaining policy details before tuning the E3 margin. See [Cemre's validation evidence](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/README.md).

- **Status** Proposed, pending team confirmation before validation. No primary backend,
  detector settings or margin have been frozen. Implementation reference `107ea66`.
- **Policy** `bg-c1-e3/1`. Agree one detector with its owner. Select all OCR lines
  from its regions, independently per raw/adaptive mode, without using annotations.
  Designated screenshots use the full screen. Evaluate the same references in both
  strategies, including selection misses. Keep secondary backends separate.
- **Readability** Use D-G0-14 normalization. Crop CER ≤ 0.2 OR an exact nonempty
  whitespace token from the reference in full-image OCR. Retain punctuation and
  repeated tokens, flag collisions. Use the same expanded GT crop on each side of
  the export. Any unavailable reading is unknown. Report counts and bounds.
- **B-1 diagnostic, pending team approval (17 December)**. Çağlar's
  [cross-review](https://github.com/berramiynat-debug/StegaSnap/blob/feature/caglar-ocr-score/docs/reviews/2026-12-15_berra_cross_review.md)
  found a unique matching label elsewhere can survive complete coverage. For a secondary
  measure, require positive-area intersection of the full-page OCR word with the expanded
  target crop. Keep the CER branch. Report inside, outside, both and outside-only evidence
  separately. The prototype writes diagnostics without affecting eligibility, the primary
  rate, margin selection or UI decisions. Agree the overlap rule, secondary denominator
  and UI wording before reporting a secondary result.
- **Validation only** Proposed margins 0, 2, 4 and 8 original pixels. Minimize mean
  residual fraction over four complete conditions, then total extra union area,
  then margin. No selection with a missing denominator. Record the decision and
  backend before supplying `configs/e3_policy.json`. See [Berra's handoff](handoffs/berra.md).

### D-G2-3 · Capture decision for screen-displayed documents

Oğuz recorded the [20 December decision](https://github.com/berramiynat-debug/StegaSnap/blob/00a70853b9787b66fa8826f097a5f2b2354d4b39/docs/decisions.md). Split v1 remains frozen. Berra's 20 excluded shots stay outside the dataset and require no reshoot. Use class 0 for a document shown on a display and class 1 for actual printed paper. The [report limitations](berra/METHOD.md#capture-conditions) cover the 60 comparable included screen photos and the absence of printed paper from test.

## Earlier decisions
Implementation decisions D1–D13 from the pre-BG-C1 phases are in `docs/oguz/HANDOFF.md` §5.
D-G0-9 supersedes D1 (wording) and the `round` rule used before.
