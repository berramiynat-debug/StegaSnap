# BLACKGLASS – shared decision record

BG-C1 §1 requires material shared decisions to be recorded here. Each entry states who proposed it,
its status and what evidence exists. **"Proposed" means not yet confirmed by all five members.**
Nothing here is an approved change to Proposal V6 (rev. 6, 7 Dec 2026).

## Sign-off board (G0)

| Member | BG-C1/1 contract + decisions D-G0-1…12 | Evidence |
|---|---|---|
| Oğuz | confirmed (author); **D-G0-14 confirmed 2026-12-16** as written on `feature/caglar-ocr-score` @ `62e0941` | this file, commit on `feature/oguz-data-e4`. D-G0-15 (YOLO, 0.70) and D-G4-2 confirmed 2026-12-21. |
| Cemre | BG-C1/1 and D-G0-14 confirmed 2026-12-16. D-G2-2, D-G0-15 and D-G0-16 confirmed 2026-12-20. | Cemre Karabulut explicitly approved the three proposals in her working session. Reviewed versions are Çağlar `5b9f364` (target IDs), Berra `bcf5db7` (E3) and Deniz `bbe5e1c` (loader, detector and UI). Earlier record on `feature/cemre-yolo-e1` at `d560815`. |
| Çağlar | BG-C1/1 and D-G0-1…13 confirmed 2026-12-13. Proposed D-G0-14, D-G2-2 and D-G4-2. D-G0-15 (YOLO, 0.70) confirmed 2026-12-21. | Existing sign-off in `docs/decisions.md` on `feature/caglar-ocr-score` at `5b9f364`; team messages of 2026-12-21. |
| Berra | BG-C1/1 and D-G0-1…14 confirmed 2026-12-15. Proposed D-G0-15 and B-1. | Existing sign-off in `docs/decisions.md` on `feature/berra-redaction-e3` at `bcf5db7`. |
| Deniz | BG-C1/1 and D-G0-1…14 confirmed 2026-12-15. Proposed D-G0-16. D-G0-15 confirmed 2026-12-21. | Existing sign-off in `docs/decisions.md` on `feature/deniz-dip-ui` at `bbe5e1c`; `docs/handoffs/deniz.md` at `240a190`. |

This board collects explicit confirmations only. Since 21 December the open proposals count as approved
under the team rule D-G4-2:

| Decision | Explicitly confirmed or proposed by | Approved for the others by |
|---|---|---|
| D-G0-15, YOLO11n with confidence 0.70 and NMS IoU 0.50 | all five members | not needed |
| D-G0-15 B-1, secondary diagnostic only | Berra (proposer) | rule D-G4-2 |
| D-G0-16 | Deniz (proposer), Cemre | rule D-G4-2 |
| D-G2-2 | Çağlar (proposer), Cemre | rule D-G4-2 |
| D-G4-1 | Oğuz (author), Çağlar (E2), Deniz (UI) | rule D-G4-2; Berra's E2 check is not reported yet |

To sign off: add your name, date and commit hash in the row above (via PR), or reply in the team
chat and Oğuz records the message date here.

## Decisions

### D-G0-1 · Instructor approval (Proposal V6 p. 9)
- **Status:** **verbal** approval from Dr. Suphi Uçar, reported by Oğuz on 2026-12-20. This corrects the
  2026-12-12 entry, which called it written. There is **no written evidence** in the repository.
- **Open (owner Oğuz):** Proposal V6 asks for written approval. If a written confirmation is obtained
  (e.g. an e-mail reply), add it under `docs/approval/` and update this entry.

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

- **E1 adapter (C-2):** E1 decodes each photo to canonical RGB once for detection and
  calls Deniz's classical detector with `detect(image_rgb, backend="classical", config=params)`.
  This follows `blackglass.detection.classical:detect` on Deniz's branch (`a4fdc25`, D-G0-16).
  E1 reuses one `YoloDetector` and passes the same canonical RGB to `predict_regions`.
  For test, E1 requires validation-selected settings for each enabled backend.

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
- **Status:** confirmed by Çağlar (2026-12-13), Berra and Deniz (2026-12-15), Oğuz and Cemre (2026-12-16).
  Berra's E3 uses the shared `text_metrics` implementation, tested in `107ea66`.

### D-G0-15 · E3 proposal for team review (Berra, 2026-12-15)

- **Detector proposal, 21 December.** Use Cemre's YOLO11n checkpoint and validation-selected confidence of 0.70 with NMS IoU 0.50 on CPU. The common validation run matched 24/24 objects with YOLO and 8/24 with classical detection. Their macro F1 values were 1.0000 and 0.2581. Use these validation observations to justify the proposed pipeline. Keep the E1 test results in the results section. Cemre and Oğuz approved YOLO with 0.70 on 21 December. Berra proposed it. Çağlar and Deniz approved it on 21 December, so all five members agree. The report must say that the evidence for `paper_document` is only 4 validation photos (YOLO 4/4, classical 0/4) and that the E1 test has no `paper_document` label (Çağlar's note). See [Cemre's validation evidence](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-validation/README.md).

- **Status** Approved 2026-12-21: detector by all five members, the policy below under D-G4-2. The margin
  is not frozen yet; it is selected on validation. Implementation reference `107ea66`.
- **Policy** `bg-c1-e3/1`. Agree one detector with its owner. Select all OCR lines
  from its regions, independently per raw/adaptive mode, without using annotations.
  Designated screenshots use the full screen. Evaluate the same references in both
  strategies, including selection misses. Keep secondary backends separate.
- **Readability** Use D-G0-14 normalization. Crop CER ≤ 0.2 OR an exact nonempty
  whitespace token from the reference in full-image OCR. Retain punctuation and
  repeated tokens, flag collisions. Use the same expanded GT crop on each side of
  the export. Any unavailable reading is unknown. Report counts and bounds.
- **B-1 diagnostic, approved under D-G4-2 as a secondary diagnostic only (proposed 17 December)**. Çağlar's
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

### D-G0-16 · Shared canonical visible loader, classical detector interface and UI boundary (Deniz, 2026-12-15)
- **Status:** Proposed by Deniz, approved 2026-12-21 under D-G4-2; implementation reference `blackglass/imaging.py`,
  `blackglass/detection/classical.py`, `blackglass/app.py`. Not an approved change to Proposal V6.
- **Canonical visible loader (`blackglass/imaging.py`):** public `load_visible(raw_bytes)` accepts
  PNG/JPEG only (Pillow `MPO` recorded as `JPEG`), applies `ImageOps.exif_transpose` once (original
  tag recorded in `ImageInfo.exif_orientation`), composites alpha on opaque white `(255,255,255)`
  (same policy as E2 loader), rejects animated PNG, corrupt/unsupported data with explicit
  `ImageLoadError`/`UnsupportedImageError`. `load_visible_file(..., allow_heif=True)` is the
  dataset/photo-path adapter for raw team HEIC photos (team review C-1); UI upload remains
  PNG/JPEG. The PNG score branch never uses this loader (it inspects original stored PNG bytes).
- **Classical detector:** `blackglass.detection.classical:detect(image_rgb, *, backend="classical",
  config=None) -> list[Region]` takes canonical RGB arrays (a `str|Path` adapter exists for
  current E1 `Callable[[Path], list[Region]]` compatibility; Cemre's C-2 migration to array calls
  is still recommended). `Region.confidence=None`; deterministic dedup/order/IDs; HSV rule on
  OpenCV uint8 scales H 0..179/S 0..255/V 0..255. Validation-only `tune` writes
  `configs/validation-selected/classical_detection.json` (`schema_version
  bg-c1-classical-config/1`) using E1 matching and macro-F1 objective with deterministic tie
  rule; test split refused; existing file never overwritten. Untuned defaults in code are not
  validation-frozen.
- **UI boundary:** `blackglass/app.py` keeps original upload bytes for the score branch, decodes
  visible branch once through the shared loader, keeps canonical RGB read-only, validates
  selection tokens against the current run id, uses owners' modules through injectable
  `Components`, labels uncalibrated/unsupported/error score states explicitly, and only exposes
  exact export bytes from the owner PNG encoder for download. Local loopback bind, no share, no
  analytics, no remote calls.

### D-G2-1 · Photo ingest, exclusions and split v1 freeze (decided by Oğuz 2026-12-16)
- **Source:** Drive folder "Photos(çekilen fotoğraflar)", downloaded as one zip on 2026-12-15 22:38 UTC
  (194 files = 192 assigned + 2 extra). Copied byte-for-byte into `data/raw/photos/` (git-ignored).
  Drive turned 37 HEIC names that ended in a space into `.HEIC_`; they are stored as `.HEIC`
  (name change only, bytes untouched).
- **Photo QA** on all 192 assigned photos: `outputs/qa/20261215T224018Z/` – 192/192 present,
  0 errors, 0 warnings, **0 photos with GPS**; 22 advisory near-duplicate flags (same template, by design).
- **Excluded (kept outside `data/raw/photos/`, under `data/raw/excluded/`, not deleted):**
  | File | SHA-256 | Reason |
  |---|---|---|
  | `email_view_001__oguz__05.JPG` | `8f737c114afd22d5cab3624e7f89a0d933fb9bbba9680804de5b0c4ed5719270` | 5th shot, only 01–04 are assigned |
  | `email_view_002__berra__01 (1).jpg` | `d3c3cc60f7637fb82f6927d3c214f78bca2df0c57f3129af3053e86a48a57631` | exact duplicate of `email_view_002__berra__01.jpg` |
  | Berra's 20 paper photos: `employee_badge_002`, `employee_badge_007`, `invoice_005`, `student_form_003`, `student_form_008` (`__berra__01…04`) | – | shot from a laptop screen, not from paper; class `paper_document` would be wrong |
- **Berra's paper templates:** not in split v1. When re-shot from paper they join via
  `split apply --version v1 --assign-new` (recorded hash rule); existing groups never move (D-G0-7),
  so no new split version is needed.
- **Manifest:** `manifests/dataset_manifest.csv` (172 photos + 24 screenshots = 196 rows),
  SHA-256 `284e7cdaaf0de6bbb8f1074d41d8a679030a8871b534cc21fb5d0fe141c3f8d2`.
- **Split v1:** `manifests/split_v1.json` (seed 42, 70/15/15 by capture group, stratified by template
  type), SHA-256 `d9879d248cc5d40c7f362b0343735088224bc1bc93f83ea42c4700d1811af0f6`. Groups 31/6/6; images train 142, val 27, test 27; photos
  val 24 and test 24 (one template per type in each). `split check --version v1`: no leakage.
  Val/test transcription list: `manifests/transcription_assignments.csv`.
- **E4 recipe frozen:** `configs/validation-selected/e4_fixture_recipe.json` (base seed 42, max side
  2048, D-G0-9), SHA-256 `e3ff54fb3c4f3979b5094bf07c577079d50807518c74ddc4cf54e7454ee3bb25`.
- **E4 validation fixtures:** 24 covers × {clean, lsb010, lsb050} = 72, `fixtures verify` 72/72;
  mean changed fraction lsb010 0.050007 (exp. 0.05), lsb050 0.249971 (exp. 0.25).
  `manifests/e4_fixtures.csv` SHA-256 `cd82e13972109bedd798bef4cb14b35591b7795bb18c8046d28c15404fab2735`. The PNGs are git-ignored; they are
  rebuilt bit-identically with `python -m blackglass.stego.fixtures build --splits val` from the same
  photos, manifest and recipe, and `fixtures verify` checks every hash. The test fixtures were built later (72/72 verified, `0229023`).

### D-G2-2 · Canonical target_id for val/test target lines (proposed by Çağlar, 2026-12-20)
- **Status:** Approved 2026-12-21 under D-G4-2. Implemented on `feature/caglar-ocr-score`
  (`blackglass/eval/target_ids.py`, `blackglass/eval/e2.py::check_cohort`, `tests/test_target_ids.py`).
- **Problem:** two conventions share the spelling `<template_id>/tNN`. Cemre's files (16 Dec) use NN =
  position among the template's target lines; the 18 Dec E2 check and Codex drafts use NN = original
  `line_id`. For `hr_table_*` 7 of 13 positions are also valid line ids (`t07`..`t13`), for `student_form_*`
  5 of 10, `email_view_*` 3 of 18, `employee_badge_*` 1 of 3, so a string alone cannot say which line it is.
  Measured on Cemre's 60 records: 56 fail the line_id reading, 4 would bind to the wrong line
  (`employee_badge_008/t02` = line 4, not line 2).
- **Rule:** official files `data/annotations/targets_<split>.jsonl` use only
  `target_id = <template_id>/L<line_id:02d>` with the original template `line_id`. E2 (and E3 through the
  same files) rejects any other spelling, including `tNN`.
- **Legacy files** are converted, never edited in place:
  `python -m blackglass.eval.target_ids convert --scheme {ordinal,line_id} --input <file> --output <new>`.
  The scheme is named explicitly (no auto-detection); an image in the file must list each of its target lines
  exactly once; duplicates, out-of-range numbers, missing template prefixes and mixed spellings are refused;
  a mapping CSV records the source SHA-256 and every source → canonical id. Verified lines whose
  reference text differs from the template line are listed for review only; template text is never copied
  into `reference_text`.
- **Not changed:** schema `bg-c1-target-line/1` (target_id stays a free string), `status`, D-G0-8.
  Conversion does not make a record human-verified: `annotator`/`verified_by` keep their meaning.

### D-G2-3 · Paper templates photographed from screens: no re-shoot (decided by Oğuz 2026-12-20)
- **Decision:** option A of Çağlar's 20 Dec audit (section 2, `docs/reviews/2026-12-20_caglar_data_audit.md` on
  `feature/caglar-ocr-score`). No new printed-paper photos are taken. Manifest, split v1, the E4 recipe,
  the val fixtures and the E4 threshold stay unchanged.
- **Label rule:** label what is visible. A paper template shown on a laptop screen is class 0 `screen`;
  `paper_document` is only for printed paper.
- **Consequence for E1:** printed paper appears in 16 photos, all by Çağlar (12 train, 4 val, **0 test**).
  `paper_document` is therefore **not evaluated on test**, and the report must state this as a limitation.
- **Berra's 20 excluded photos (D-G2-1):** they stay excluded, so the frozen data does not change. Their
  exclusion reason also applies to 60 photos that are in split v1; the report should say so.

### D-G4-1 · Integration branch `integration/v1` (Oğuz, 2026-12-21)
- **Status:** done on Oğuz's side; Çağlar checked the E2 merge on 2026-12-21 and found no problem; Deniz checked the UI merge the same day and found no problem (`docs/handoffs/deniz.md`). Approved under D-G4-2; Berra's E2 check is not reported yet.
- **Contents:** all five member branches. Cemre's is included up to `2c1a5f7`.
- **Shared files:** `requirements.txt` and the lock from `6592c60`; `.gitattributes` is the union of all
  branches and stores `data/labels/*.txt` with LF, because the frozen label hashes refer to LF bytes.
- **E1 and detection:** Cemre's versions. The E1 validation run was repeated on the merged code with the
  same result (YOLO 24/24, classical 8/24). The test split was not run again.
- **E2 (check: Berra):** Çağlar's runner and freeze checks with Berra's shared cohort module
  `blackglass/eval/_cohort.py`. `verified_by` is mandatory; an incomplete cohort stops with `BLOCKED:`.
- **UI (checked by Deniz):** Berra's E3 record patch (`docs/berra/deniz_e3.patch`) is applied to `blackglass/app.py`.
- **Target lines:** Çağlar's merged `data/annotations/targets_val.jsonl` and `targets_test.jsonl` (`1940d73`),
  262/262 each, equal to the members' own files.
- **OCR settings:** Çağlar's frozen `ocr_preprocessing.json` (`aa89279`). It hashes the template ground truth
  with CRLF, so `.gitattributes` now keeps CRLF for those files; an LF copy (archive, Linux) was refused before.
- **Templates:** `make_templates.py` used the current date for birth dates (found by Çağlar). It now uses
  2026-12-08 by default; all 48 templates equal the frozen set again, images and ground truth.
- **Tests:** 419 passed with Tesseract 5.4.0 and `tur+eng`, none skipped.
- **Unchanged:** manifest, split v1, E4 recipe and threshold, detector settings, official E1, E2 and E4 results.

### D-G4-2 · Approval rule for the final round (proposed by Çağlar, 2026-12-21)
- **Status:** in force from 2026-12-21. Proposed by Çağlar in the team chat, confirmed by Oğuz.
- **Rule:** a piece of work is approved when an AI review found no open problem and the tests pass. Nobody
  waits for another member's review. A problem in someone else's file is reported to its owner, who fixes it.
- **Open proposals:** D-G0-15 with B-1, D-G0-16, D-G2-2 and D-G4-1 count as approved. Members could object
  until the end of 21 December; no objection had reached Oğuz when this entry was written. Silence is recorded
  as approval by this rule, not as a personal confirmation.
- **Shared files:** only Oğuz edits `docs/decisions.md`, `docs/handoffs/status.md`, `README.md`,
  `requirements*.txt`, `.gitattributes` and `tools/make_delivery.py`. Members push their own files directly to
  `integration/v1` after a rebase and a passing test run.
- **Unchanged:** frozen files stay frozen, nothing is tuned on test data, and each official test runs once.
  E1, E2 and E4 are done; E3 is left.

### D-S-1 · Rebuilt detector and separate E3 v2 protocol (Çağlar, 2026-12-23)
- **Reason:** the original checkpoint (SHA-256 `1bcfb826…4743e33`) was not found. E3 v1 names that file, so
  it cannot be run.
- **Rule:** the rebuilt checkpoint `weights/yolo11n_solo_v2.pt` has its own validation record
  (`yolo_solo_v2.json`), policy (`e3_solo_v2_policy.json`, `bg-c1-e3/2`), selection file and output folder.
  The backend, thresholds, 180 s limit, margins and readability rule equal v1.
- **Unchanged:** v1 policy, `yolo_threshold.json`, and the official E1, E2 and E4 results. The rebuilt
  checkpoint has no official E1 test and does not support the E1 numbers.
- **Test:** only after a complete validation with a frozen margin, and only once.
- **Outcome:** validation stopped at the first image, `photo_211c434f1e0a`. Adaptive OCR of its detected screen
  did not finish within 180 s. No margin was selected and no test was run.

### D-S-2 · E3 v3 with a longer OCR time limit (Çağlar, 2026-12-23)
- **Reason:** `docs/solo/validation-timing.json` times 51 adaptive OCR calls on validation images only. All of
  them finished, 49 within 180 s. The two others, both on `photo_211c434f1e0a`, needed 185 s and 540 s.
- **Rule:** `bg-c1-e3/3` (`configs/e3_solo_v3_policy.json`) raises the limit per Tesseract call from 180 s to
  900 s. Checkpoint, thresholds, OCR settings, margins, cohort and readability rule equal v2.
- **Execution:** images may be evaluated in parallel. This changes the running time, not the calls or the scoring.
- **Order:** the limit was fixed before any E3 validation or test rate was available.
- **Test:** as in D-S-1, once, and only after a complete validation with a frozen margin.
- **Outcome:** validation was complete and selected 8 px. The single test run is complete, see `docs/solo/E3.md`.

### D-S-3 · New review page (Çağlar, 2026-12-23)
- **Change:** the Gradio form is replaced by one photo-first page (`blackglass/view.py`, `blackglass/static/`).
  The entry points, the controller and the pinned Gradio version stay.
- **Unchanged:** no method, setting, threshold, margin or recorded result changed, and no E1–E4 split was run.
- **Reporting:** Tesseract reads on with the remaining language when one language file is missing. The page
  therefore records whether OCR was ready during each check, and never calls a mark covered when it was not.
- **Suggestions:** fixed patterns offer ID numbers, phone numbers, e-mail addresses and IBANs for marking. The
  reviewer still selects, and no learned sensitivity model is used (Proposal V6 section 2). No experiment uses them.

## Earlier decisions
Implementation decisions D1–D13 from the pre-BG-C1 phases are in `docs/oguz/HANDOFF.md` §5.
D-G0-9 supersedes D1 (wording) and the `round` rule used before.
