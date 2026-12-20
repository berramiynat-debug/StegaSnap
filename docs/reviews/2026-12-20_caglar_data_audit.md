# Data and integration audit — 20 Dec 2026 (Çağlar)

Reviewer: Çağlar (with Claude). Branch `feature/caglar-ocr-score` @ `7361569`; other branches read at their
18 Dec heads (`git fetch` found nothing newer). Nothing in another member's code, the frozen split, the
dataset manifest or the original photos was changed. Test-split photos were opened only for data and label QA,
never for parameter selection.

**Method.** All 194 files of the local photo folder (`final-foto/tüm fotolar`, outside the repo) plus the other local
copies were hashed (SHA-256), decoded with Pillow + pillow-heif, EXIF-transposed and compared with
`manifests/dataset_manifest.csv` (`284e7cda…`) and `manifests/split_v1.json` (`d9879d24…`, both unchanged).
Every photo was then reviewed on numbered contact sheets with the YOLO labels drawn on top, and ambiguous
regions were checked at full resolution.

## 1. Integrity (all OK)

| Check | Result |
|---|---|
| Active photos present and SHA-256 equal to the manifest | 172 / 172 (train 124, val 24, test 24) |
| Decoding, canonical size vs manifest | 0 failures, 0 size mismatches |
| Real format | 76 HEIF (39 `.HEIC`, 37 `.HEIC_` — Drive renaming, bytes are HEIF) + 96 JPEG (40 of them MPO containers named `.JPG`) |
| GPS present | 0 files (flag only; no coordinates recorded) |
| Exact duplicates | `email_view_002__berra__01 (1).jpg` = `email_view_002__berra__01.jpg` (already excluded in D-G2-1) |
| Outside the manifest | `email_view_001__oguz__05.JPG` and Berra's 20 paper-template photos (identical bytes to the 15 Dec QA run, so **no re-shoot exists yet**) |
| EXIF orientation | Deniz's 36 JPEGs carry tag value 0 (invalid, treated as 1); manifest records an empty value. Harmless. |
| Screenshots (`data/templates/screens/`, git-ignored) | only 5 / 24 available locally (in `final-foto/`); see §3 |

## 2. P0 — paper templates photographed from laptop screens

The D-G2-1 reason for excluding Berra's 20 photos ("shot from a laptop screen, not from paper") applies to
60 photos that are in split v1. Only Çağlar's paper templates were photographed on printed paper.

| Owner | Paper templates (split) | What the photos show |
|---|---|---|
| Çağlar | employee_badge_004 (train), invoice_002 (val), invoice_007 (train), student_form_005 (train) | printed paper |
| Oğuz | employee_badge_001 (val), employee_badge_006 (train), invoice_004 (train), student_form_002 (test), student_form_007 (val) | laptop screen (e.g. `student_form_007__oguz__01` and `student_form_002__oguz__01`: same black screen surround and the same dust speck) |
| Cemre | employee_badge_003 (train), employee_badge_008 (test), invoice_001 (train), invoice_006 (test), student_form_004 (train) | laptop screen; labelled class 0 `screen` |
| Deniz | employee_badge_005, invoice_003, invoice_008, student_form_001, student_form_006 (all train) | laptop screen |
| Berra | employee_badge_002, employee_badge_007, invoice_005, student_form_003, student_form_008 (excluded) | laptop screen |

Consequences: real printed paper appears in 16 photos only — 12 train, 4 val (invoice_002), **0 test**. E1 cannot report per-class precision /
recall for `paper_document` on test (Proposal §5 E1, RQ1), and the D-G2-1 exclusion is inconsistent.
E2 is not invalid (the text lines exist), but no test line comes from a printed page.

Options for a team decision (owner of the data decision: Oğuz; E1: Cemre). Nothing has been changed:

- **A — document the rule.** Label what is visible (a paper template on a screen is `screen`, as Cemre already
  does). For consistency Berra's 20 photos could then join through `split apply --version v1 --assign-new`
  (hash rule: invoice_005 → test, the other four → train). E1 must then state that `paper_document` is not
  evaluated on test.
- **B — recommended: A + real paper photos.** Print and photograph the val/test paper templates
  (employee_badge_001, student_form_007, employee_badge_008, invoice_006, student_form_002) and add the photos to
  their existing groups. `blackglass/data/split.py::_apply_groups` (lines 139–151) gives new rows the split of
  their existing group, so no group moves (D-G0-7), and `paper_document` gets test samples. This adds rows to
  `dataset_manifest.csv` (new hash, new decision entry) and transcription work, and must be decided **before**
  any test result exists. Berra's printed re-shoots join as in A.

## 3. Screenshots

`tools/templates/make_templates.py --per-template 8` reproduces the 8 `hr_table_*` screenshots byte for byte in
this environment, but not `email_view_*` or `profile_settings_*` (different bytes and ground truth; probably
different Faker/font versions). 13 screenshots must come from the original generator output (Oğuz): val
`email_view_001`, `profile_settings_007`; test `email_view_002`, `profile_settings_005`; train the other nine.
Without the two val screenshots the E2 validation cohort cannot be complete.

For screenshots the rendered template text *is* the ground truth (no camera in between), so their 76 target lines
can be written from `data/templates/ground_truth/*.json` with the template bbox, `annotator: generator` and a human
spot check. Proposal for the team; not done.

## 4. Capture conditions (01 near/flat/good light, 02 30–45°, 03 far ~1/3 frame, 04 difficult)

Reported per group; nothing renamed or moved.

- Oğuz, Deniz: consistent with the rule (Deniz's 03 shots also show a switched-off TV — a second screen — and the
  photographer's legs; the labelling rule for background screens must be decided).
- Cemre: in 03 the screen fills about half the frame rather than a third.
- Berra (active groups): 03 is not far.
- Çağlar: all screen templates (email_view_004, hr_table_001, hr_table_006, profile_settings_003, profile_settings_008)
  were shot in a dark room and the distance order is reversed (01 far, 04 close); invoice_002_02 is far and dim
  rather than angled; student_form_005 02/03 look swapped.
- Oğuz's 04 shots are very dark (mean grey 9.5–20.7 of 255): hr_table_008, student_form_007, employee_badge_001 (val),
  profile_settings_005, student_form_002 (test) and three train groups. Expect `illegible` lines there; they must not
  be dropped to improve results.

## 5. Scene and device shared across splits (P1, report limitation)

Groups are templates, but each member shot all of their templates in one place with one device. A 64-bit dHash
(Hamming distance ≤ 10) finds 49 look-alike pairs between different templates; 20 of them cross a split boundary,
each between two photos of the same member, e.g. email_view_004 (train) ↔ hr_table_001 (test), hr_table_005 (train) ↔
profile_settings_007 (val), student_form_002 (test) ↔ student_form_007 (val). No file leaks, but the detector sees
the same laptops and desks in train and test. Proposal §4 asks to keep "the same scene" together; the report
should state this and, if possible, show E1 per owner.

## 6. Target lines (D-G2-2)

- Cemre's 60 records (`data/annotations/cemre/targets_{val,test}.jsonl` on `feature/cemre-yolo-e1`) use position
  numbers. They convert cleanly with `python -m blackglass.eval.target_ids convert --scheme ordinal` (60/60), but
  they are not human-verified: `annotator: "Codex (visual review)"`, no `verified_by`, all 60 references equal the
  template text and none is `illegible`, including the dark and far shots. They need a human check on the photos
  before they can enter `data/annotations/targets_*.jsonl`.
- Çağlar's 72 lines: draft only (see `docs/handoffs/caglar.md`, A1 row).
- No other val/test target file exists on any branch (Oğuz 244, Berra 72, screenshots 76).

## 7. E4

- Threshold frozen on val (`configs/validation-selected/e4_threshold.json`, 0.028731875949435767; val BA 0.719).
- `blackglass/eval/e4.py` (Oğuz), lines 189–192: `complete = usable == len(rows)` counts only rows present in
  `e4_fixtures.csv`; `_split_rows` (lines 530–554) checks duplicates but not that every expected cover has all three
  conditions. A cover whose rows are all missing, or a missing condition, still gives `complete: true`.
  Suggested fix for Oğuz: derive the expected covers from the dataset manifest (val/test photos of the split), as
  `steganalysis._val_fixture_rows` now does, and require clean/lsb010/lsb050 for each.
- `blackglass/stego/fixtures.py` line 456: `verify` always rewrites `manifests/e4_fixtures.csv`. Run it only with
  all PNGs present; otherwise every row becomes `verified=False` and the frozen hash changes.
- `fixtures.py` line 60 enables HEIF decoding only for a `.heic` suffix; originals must be stored under their
  manifest names (Drive's `.HEIC_` names fail).

## 8. Smaller items

- `e2._read_selected` (used by E3 and the UI) reads the frozen OCR config without the new `record_sha256` check.
  Kept for the E3/UI contract; E3 should check the digest or call `_read_frozen` once the config exists.
- G0 sign-offs exist for all five members but on five different branches; one merged record is needed.
  D-G0-15 (E3) and D-G0-16 (loader/UI) are still proposed.
- Instructor approval (D-G0-1): no evidence on any branch. The course brief says an unapproved custom project is
  not graded.
- AABB target boxes on angled photos include neighbouring lines (Çağlar's drafts: 51 of 72). E2 crops then contain
  extra text (higher CER from insertions), and an E3 mask built from the same box also covers part of the
  neighbouring lines (to be checked with Berra). Recommendation: keep the primary protocol (axis-aligned boxes, no rectification), report the overlap rate and
  examples; a quad-mask analysis may be added only as a secondary analysis agreed before any val/test OCR run.
