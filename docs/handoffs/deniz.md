# Technical handoff — Deniz (classical DIP, canonical visible loader, Gradio UI)

## 2026-12-21 Final Integration Update (`integration/v1`)

- **Status:** **READY FOR FINAL DELIVERY** (D1–D5 complete; G2/G3 unblocked and completed).
  - **D1 (Photos & Labels):** All 36 Deniz photos (`train` split) verified against frozen `manifests/dataset_manifest.csv` (`284e7cdaaf0d`), all 36 YOLO `.txt` screen labels delivered (`f478a57`), passed Cemre's member QA (36/36) and full 172/172 dataset QA. Completed 2nd-reviewer visual QA of 20-sample control package + 9 `deniz03` closed-TV frames (`QA.csv`, 20/20 `pass`).
  - **D2 (Classical DIP & E1):** Validation-only tuning completed on 24 `val` photos (`extended` grid, 28 candidates) → frozen `configs/validation-selected/classical_detection.json` (`81735d5`, val Macro F1 `0.2581`, mean IoU `0.7878`). Official E1 test evaluation completed by Cemre (`docs/cemre/e1-test/metrics.json`: classical precision `0.6000`, recall `0.3750`, F1 `0.4615`, mean IoU `0.7856`, 9/24 TP vs YOLO11n 24/24).
  - **D3/D4 (Gradio UI & D-G4-1 review):** Reviewed Berra's E3 record patch (`d5acaed`) in `blackglass/app.py` — no issues found. Full integrated test suite `TESSDATA_PREFIX="$PWD/.venv/tessdata" python -m pytest -q tests tests/ui_e3.py` passed **416/416**. Local Gradio launch (`127.0.0.1:7869`, `share=False`) verified HTTP 200.
  - **D-G0-15 approval:** Approved by Deniz (`2026-12-21`).
  - **D5 (Figures, Demo, Method & Slides):**
    - Replaced synthetic figures with real validation DIP pipeline figures (`docs/deniz/figures/classical_stages.png`, `docs/deniz/figures/overlay_val_real.png` from `student_form_007__oguz__01.JPG`, IoU `0.817`) and updated `docs/deniz/METHOD.md`.
    - Captured end-to-end demo walkthroughs under `docs/deniz/demo/` (`demo_val_photo_yolo_chain.png` with Cemre's verified `weights/yolo11n_blackglass.pt` SHA-256 `1bcfb826…3e33` + frozen `yolo_threshold.json` `conf=0.70`, `demo_val_photo_chain.png`, `demo_val_screenshot_chain.png`, redacted PNGs, `demo_summary.json`) using frozen `yolo_threshold.json`, `classical_detection.json`, `ocr_preprocessing.json`, and `e4_threshold.json`.
    - Prepared Deniz slide deck text in `docs/deniz/SLIDES.md` for Berra to merge into `presentation.pdf`.
  - **Pending external inputs (non-blocking for Deniz's push):**
    - `configs/validation-selected/e3.json` (from Berra after E3 val tuning) — once delivered, final E3-margin demo check can be re-run, and Deniz will co-verify the final delivery archive (`FinalProject_BLACKGLASS.zip`) with Oğuz in a clean environment.

---

### Original 2026-12-15 Development Handoff (superseded by 2026-12-21 update above)

- **Contract:** BG-C1/1, `docs/contracts/BG-C1.md`, SHA-256
  `ffca0d1a203ac1816e86d3f5b35d4099acd69f0db7abfaaf0f0e28b6d06910b5` (rechecked 2026-12-15).
- **Branch:** `feature/deniz-dip-ui` (not pushed) · **base:** `59947b9` (`origin/feature/oguz-data-e4`)
  plus a local merge of `origin/feature/cemre-yolo-e1` @ `a798bc3` at merge commit `3b100d4`
  solely to obtain the shared `blackglass/detection/types.py` (`Region`/`Box`/class map per
  D-G0-4; Cemre's work preserved untouched; README merge conflict resolved to one line).
  **Implementation commit:** `48dcd3d`; documentation/evidence commit adds this file (use
  `git log -1 -- docs/handoffs/deniz.md` for the exact head).
- **Date:** 2026-12-15 · **Environment:** Linux workspace, `.venv` Python **3.11.14**, CPU only.
- **Authorization:** D-G0-1 reports written instructor approval from Oğuz on 2026-12-12, but the
  evidence file is still missing from the repo (Oğuz MANUAL_ACTION_REQUIRED). Deniz's G0
  sign-off (BG-C1/1 + D-G0-1…13, and confirms D-G0-14 as written on Çağlar's branch) is recorded
  in `docs/decisions.md`; D-G0-16 (loader/classical/UI boundary) is proposed by Deniz and pending
  team confirmation. Implementation proceeded on the available G0 interfaces; this handoff does
  not invent approval or team sign-off for anyone else.

## 1. Scope and ownership

**Implemented / owned (D2, D3, D4, D5 + cross-review):**

- `blackglass/detection/classical.py` — deterministic classical DIP detector per Proposal V6
  §3.2 and BG-C1 §3 (`detect`, `detect_with_intermediates`, `resolve_config`, `hsv_features`,
  `classify_hsv`, `deduplicate_candidates`, validation-only `tune` CLI).
- `blackglass/imaging.py` — proposed shared canonical visible loader (`load_visible`,
  `load_visible_file`, upload magic gate); policy D-G0-16.
- `blackglass/app.py` — local single-page Gradio application, pure `ReviewSession` state machine,
  injectable `Components`, score/OCR/verification formatters, overlay renderer, local-only
  `launch_app`/CLI.
- Tests: `tests/test_imaging.py` (8), `tests/test_classical.py` (16), `tests/test_app.py` (16)
  = 40 new tests; existing suite 97 → total **137 passed** on this branch.
- Method/report draft + synthetic figures: `docs/deniz/METHOD.md`,
  `docs/deniz/make_method_figure.py`, `docs/deniz/figures/classical_stages.png`,
  `docs/deniz/figures/overlay_synthetic.png`.
- Oğuz cross-review (D-G0-12 rotation Deniz → Oğuz):
  `docs/reviews/2026-12-15_oguz_cross_review.md`.
- Docs updates: `docs/decisions.md` (Deniz sign-off row + proposed D-G0-16),
  `docs/handoffs/status.md` (Deniz row only), `README.md` (Application section + Deniz team row;
  plus the one-line merge-conflict resolution), `requirements.txt` (tested pins appended:
  `opencv-python-headless==5.1.0.95`, `pytesseract==0.3.13`, `gradio==6.33.0`).
- **Not edited:** Cemre's `blackglass/detection/*` (only merged her branch), Çağlar's
  `ocr.py`/`steganalysis.py`/`eval/e2.py`, Berra's `redaction.py`/`eval/e3.py`, Oğuz's
  `data/`, `stego/`, `eval/e4.py`, `contracts.py`, schemas, `manifests/`. No push performed.

## 2. Setup / run / test commands and actual outputs (2026-12-15)

```bash
# Environment (uv uses CPython 3.11.14 installed under ~/.local/share/uv/python)
uv venv --python /home/laptop/.local/share/uv/python/cpython-3.11.14-linux-x86_64-gnu/bin/python3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python opencv-python-headless==5.1.0.95 pytesseract==0.3.13 gradio
# Local Tesseract smoke data (not committed; .venv is ignored): tessdata_fast eng.traineddata +
# tur.traineddata from tesseract-ocr/tessdata_fast plus system osd.traineddata in .venv/tessdata;
# export TESSDATA_PREFIX="$PWD/.venv/tessdata" for real OCR smoke only.
```

Observed versions: Python 3.11.14, numpy 2.4.6, pillow 13.0.0, pandas 3.1.2, matplotlib 3.11.2,
scikit-learn 1.9.1, Faker 40.69.0, pytest 9.2.0, pillow-heif 1.9.0, opencv-python-headless 5.1.0.95,
pytesseract 0.3.13, gradio 6.33.0; system Tesseract binary 5.5.5 (project smoke used staged
`eng`/`tur` tessdata_fast files; `tur`/`eng` are **not** system-installed on this machine).
`requirements-lock.txt` was not regenerated (Oğuz owns it); Oğuz should refresh the lock for
the three appended pins and their transitive Gradio packages.

```text
$ .venv/bin/python -m pytest -q
137 passed in 10.76s

$ .venv/bin/python -m pytest -q tests/test_imaging.py tests/test_classical.py tests/test_app.py
40 passed in 3.33s

$ .venv/bin/python docs/deniz/make_method_figure.py
wrote …/docs/deniz/figures/classical_stages.png
regions [('classical_000', (70, 40, 331, 261), 'screen'), ('classical_001', (385, 150, 606, 386), 'paper_document')]
```

**Gradio local launch CPU smoke (branch, no network, no model download):** `build_app` + launch
on `127.0.0.1:7867` with `share=False`, `prevent_thread_lock=True`, `analytics_enabled=False`;
HTTP `/` returned `200` (92,247 bytes HTML); `demo.close()` reported closed. Server callback flow
was also exercised with `gradio_client` on `127.0.0.1:7871` using stub components:
upload -> detect (`classical`) -> OCR (`raw`) -> select region+line+manual rectangle -> redact
returned a redacted image, download path `…/blackglass_redacted_run0003_e272a9a3_001.png`,
verification status `ok` and status “Masked 3 selection(s), margin 4 px … exported 637 bytes”.
This is UI wiring/stub evidence only — not a real-model success claim.

**Merged scratch-worktree development smoke (not committed; not official results):** a temporary
worktree `/tmp/opencode/bg-integration` (branch `temp-integration`, since removed) merged
`origin/feature/caglar-ocr-score` and `origin/feature/berra-redaction-e3` on top of our branch.
It ran:

```text
TESSDATA_PREFIX=.../ .venv/bin/python -m pytest -q         -> 231 passed in 21.17s
TESSDATA_PREFIX=.../ .venv/bin/python /tmp/opencode/run_integration_smoke.py
```

Actual results (saved in `docs/deniz/integration_smoke_2026-12-15.log`):

- Upload synthetic 900×260 fictional PNG: score branch ran on original bytes first; real
  `blackglass.steganalysis.score_png` returned `not_calibrated` score `0.989556` (no frozen
  threshold) and the UI displayed “LSB check not calibrated (no validation threshold)”, never
  clean.
- Screenshot mode bypass: full-image `screenshot_000` screen region, detector not called.
- Real Tesseract 5 OCR raw (`tur+eng`) read two fictional lines (`DEMO 42816`,
  `Invoice No: INV-2026-0042`); line ids `screenshot_000/l000`, `l001`.
- Real Berra `redact`/`export_png`/`verify_redaction`: masked line, margin 4 px (no frozen E3
  config so clearly labelled development default), export PNG 8,788 bytes with chunks exactly
  `['IHDR', 'IDAT', 'IEND']`, decoded pixels equal redacted image, NO EXIF orientation; re-OCR
  raw + adaptive both `readable=no (cer=1.0)`, verification status `ok`; original raw bytes
  and score unchanged.
- Real YOLO backend with missing `weights/yolo11n_blackglass.pt`: explicit
  `Detector unavailable/error: FileNotFoundError: YOLO weights not found…`,
  zero regions (no mock success/download).
- Real classical detector on a synthetic photo-like scene returned
  `[('classical_000', (30,30,230,150), 'screen', None), ('classical_001', (290,170,500,330), 'paper_document', None)]`;
  region+manual redaction exported 1,289 bytes; verification `partial (missing_baseline)`
  because the synthetic geometric scene had no OCR-readable text — correct honest state.
- Temporary test threshold file in a scratch cwd (not committed): real `score_png` returned
  `ok`, `threshold=1.0`, `flagged=True`, UI label `LSB signal flagged`. This proves the label
  handshake only; no threshold was tuned or frozen.
- Cemre E1 compatibility check with our `detect(path)` adapter on a synthetic manifest/label:
  E1 classical `n_total=1`, `n_errors=0`, `coverage=1.0`, overall TP=2 FP=0 FN=0 precision=1.0
  recall=1.0 mean IoU 0.9945 (synthetic development check, **not** E1 results).

## 3. Inputs, outputs, interface and config versions

### 3.1 Classical detector (`blackglass/detection/classical.py`)

```python
from blackglass.detection.classical import detect, resolve_config, config_sha256
from blackglass.detection.classical import detect_with_intermediates, tune
regions: list[Region] = detect(image_rgb, backend="classical", config=None)
```

- Input: canonical `H×W×3` uint8 RGB array (EXIF-oriented original pixels); `str|Path` adapter
  decodes once via `blackglass.imaging.load_visible_file` for E1 compatibility. `Image.Image`
  accepted without alpha/palette modes (otherwise ValueError).
- Output: list of `blackglass.detection.types.Region(id="classical_NNN", box=(x1,y1,x2,y2),
  label=screen|paper_document, confidence=None)`, deterministic top-to-bottom/left-to-right
  order `(y1,x1,y2,x2,label)`; `confidence` always `None`.
- Pipeline: RGB2GRAY → GaussianBlur → Canny → morphological close → external contours →
  approxPolyDP convex quadrilaterals ≥ max(min_area_fraction·W·H, min_area_px) → canonical
  half-open boxes via `canonicalize_box` → IoU dedup (larger area first; suppress `>= dedup_iou`)
  → HSV box statistics/rule (OpenCV uint8 HSV H 0..179/S 0..255/V 0..255).
- Config keys/defaults (all strict-validated; untuned defaults, not frozen): see
  `docs/deniz/METHOD.md` §2.2 and `DEFAULT_CONFIG`. Config mapping may be params-only or a
  frozen record (`{"schema_version":"bg-c1-classical-config/1","params":{...},...}`); unknown
  keys/invalid ranges raise `ValueError`.
- Intermediate visualization: `detect_with_intermediates(rgb, config=None) -> (regions, stages,
  candidates)` with `gray`, `smoothed`, `edges`, `closed`, `contours`, `candidates` arrays and
  per-candidate HSV features; input never mutated.
- **Validation tuning CLI (G2 blocked):**

  ```bash
  python -m blackglass.detection.classical tune --split val \
    --out configs/validation-selected/classical_detection.json [--preset compact|extended]
  ```

  Reads `manifests/dataset_manifest.csv` (`bg-c1-manifest/2`), `manifests/split_v1.json`,
  `data/labels/<photo_stem>.txt` (YOLO class map 0=screen, 1=paper_document, Cemre's owner
  format). Validates split-file group membership, image SHA-256/dimensions, label files; only
  `split == val` + `kind == photo` rows are opened (test refused; no test files read). Objective:
  macro F1 using Cemre's `blackglass.eval.e1.match_detections` (same class, IoU ≥ 0.5,
  highest-IoU greedy deterministic tie-break); tie rule documented in `TIE_RULE` (macro F1,
  mean IoU, fewer boxes, lexicographic params JSON). Writes a new record
  (`schema_version=bg-c1-classical-config/1`, `config_sha256`, `selected_on="val"`, metrics,
  counts, trials, input hashes, timestamp); refuses to overwrite. **Not run on real data; no
  frozen file exists yet.**

### 3.2 Shared canonical visible loader (`blackglass/imaging.py`)

- `load_visible(raw_bytes) -> (RGBImage, ImageInfo)` — PNG/JPEG strict (MPO→JPEG, animated PNG
  rejected), EXIF transpose once with original orientation recorded (1..8 or None), alpha
  composited on white `(255,255,255)`, palette→RGB, fresh copy, explicit
  `ImageLoadError`/`UnsupportedImageError`. `ImageInfo(image_id=None, width, height, format,
  exif_orientation)`.
- `load_visible_file(path, *, allow_heif=True, max_bytes=None, max_pixels=None)` — dataset/photo
  adapter supporting raw HEIC via optional `pillow-heif`; rejects missing/oversized/corrupt.
- `raw_bytes_are_supported_upload(raw, max_bytes=None)` — UI PNG/JPEG magic gate.
- The PNG score branch never calls this loader; it inspects original stored PNG bytes in
  `blackglass.steganalysis.score_png`.

### 3.3 Gradio application (`blackglass/app.py`)

- Start: `python -m blackglass.app` (default `127.0.0.1:7860`; `--port` allowed; non-loopback
  `--host` rejected). `launch_app` passes `share=False`, `analytics_enabled=False`
  (`gr.Blocks`), `inbrowser=False`, `allowed_paths=[<session export root>]`.
  `build_app(components=None, settings=None)` builds blocks without importing model engines/
  launching a server; module import does not import Gradio.
- `ReviewSession(components: Components, settings: AppSettings)` pure controller:
  - `upload_bytes(raw_bytes)` / `upload_file(path)` — validates type/size/pixel bounds
    (`AppSettings.max_upload_bytes=25 MiB`, `max_pixels=40 MP`), calls `components.score_original`
    **before** `components.load_visible`, stores raw bytes/SHA, read-only canonical RGB,
    `ImageInfo`, score/provenance, fresh `run_id`, clears all dependent state/output files.
  - `set_mode("photo"|"screenshot")`, `set_backend("classical"|"yolo")`,
    `set_ocr_mode(raw|gray_scale2x|clahe|adaptive)` — invalidate dependent outputs/files and
    change run id as appropriate.
  - `detect()` — screenshot bypass constructs full-image `Region("screenshot_000", (0,0,W,H),
    "screen", None)` without calling detector; photo calls `components.detect(rgb, backend)`;
    validates bounds/IDs; 0 regions = valid empty with manual-rectangle hint; detector error is
    explicit error with zero regions.
  - `run_ocr()` — readiness check first (missing Tesseract/languages/module ≠ empty success);
    calls `components.ocr(rgb, regions, preprocessing)`; `OCRStatus.ERROR` shown separately
    from valid empty lines; line/word boxes validated canonical; overlay updated.
  - `redact_and_verify(region_ids, line_ids, manual_box)` — values are run-bound tokens from
    `region_choices()`/`line_choices()` (`"<run_id>|kind|id"`); stale/unknown/duplicate values
    rejected before masking; manual rectangle is canonical pixels `(x1,y1,x2,y2)` via
    `canonicalize_box` (clipped once, rejects partial/degenerate/outside); empty selection is an
    error and clears pending download. Calls Berra's `resolve_selections` → `redact` →
    `export_png`; verifies exact export bytes decode to masked pixels; writes neutral per-session
    filename `blackglass_redacted_<run_id>_NNN.png`; calls `verify_redaction` with selected
    lines/regions/manual targets; surfaces `ok/partial/error`, warnings, per-target readable
    flags; verification failure is explicit (export remains available but status partial and
    no privacy claim).
  - `cleanup()` removes session temp directory; old export files removed on new upload/config
    change/invalidation; total files are at most current export. No transcripts/filenames logged.
- `Components` fields (all injectable for tests; defaults lazily import owners' modules):
  `load_visible`, `detect(rgb, backend) -> (regions, provenance)`, `ocr_check`,
  `ocr(rgb, regions, preprocessing)`, `ocr_config`, `ocr_config_source`,
  `score_original(raw_bytes) -> (ScoreResult, provenance)`, `margin() -> (margin_px, source)`,
  `resolve_selections`, `redact`, `export_png`, `verify_redaction`.
- Config files consumed when present (relative to process CWD, run from repo root):
  `configs/validation-selected/classical_detection.json`, `configs/yolo_threshold.json`,
  `configs/validation-selected/ocr_preprocessing.json` (fallback `e3.json["ocr"]`),
  `configs/validation-selected/e3.json` (`margin_px`), `configs/validation-selected/e4_threshold.json`.
  Missing files → explicitly labelled untuned defaults (classical/OCR), margin 4 px development
  default, score `not_calibrated` with score/no flag; malformed present files → explicit errors.
- Score display labels exactly follow BG-C1/Proposal: `LSB signal flagged`,
  `No LSB signal flagged` only for `status=ok`; `not_calibrated`, `unsupported`, `error` have
  distinct non-clean labels. Scope disclaimer and original-bytes association always shown.
- UI layout: upload, original-bytes score panel, photo/screenshot mode, classical/YOLO backend,
  cumulative OCR mode dropdown, Detect/Run OCR buttons, original+overlay / redacted preview
  side by side, region/line checkbox groups, canonical-pixel manual rectangle fields,
  redact+verify button, DownloadButton (exact export bytes), verification Markdown, status line.

## 4. Known issues, limitations and open coordination

1. **G2 tuning/freeze not executed:** no photos/split/labels in workspace; classical config is
   untuned defaults; `configs/validation-selected/classical_detection.json` does not exist.
   Frozen config must be produced by Deniz on validation only and delivered to Cemre/Berra.
2. **Cemre's E1 integration (review C-2/C-3/C-4/C-1 still open on her branch):** current E1
   passes a `Path` to `blackglass.detection.classical:detect` and cannot pass a frozen config
   mapping. Our detector accepts the Path adapter so E1 classical runs, but E1 should migrate
   to canonical RGB array calls through the shared loader and pass/read the frozen classical
   config; HEIC in E1 `_load_records`/overlay/`yolo.load_canonical_rgb` still fails until Cemre
   applies C-1. Do not duplicate her changes; coordinate through her owner.
3. **D-G0-15 (Berra's E3 policy proposal) not confirmed by Deniz:** not present on this branch
   base; team must settle it before E3 validation tuning. D-G0-14 confirmed by Deniz.
4. **Real G2 UI integration with actual photos/weights not run:** development smoke used
   synthetic fictional images; real photos, YOLO checkpoint, frozen OCR/margin/E4 threshold and
   verified fixtures are missing. Missing components/paths do show explicit error states on
   this standalone branch (verified by tests); merged scratch worktree verified real classical +
   OCR + redaction + score development flow.
5. **Browser automation/screenshot not captured:** HTTP launch + Gradio client callback flow
   with stub components passed; full browser-level screenshot/demo recording due at G4 with
   real components and frozen configs.
6. **`requirements-lock.txt` not refreshed** (Oğuz owns); our tested pins appended to
   `requirements.txt`.
7. **Gradio 6.33.0** is pinned and tested; any downgrade/upgrade needs re-run of UI tests
   (`delete_callback`, `gr.update`, `.change` wiring, DownloadButton behavior).
8. **Re-OCR warning wording follows Berra's current rule (review B-1):** `verify_redaction`
   marks a target readable when its masked crop has CER <= 0.2 **or** any reference token
   appears anywhere in full-image OCR (for example `No:` on another unmasked line). The UI
   warning, per-target rows (`matched_tokens`, `repeated`) and interpretation note state this
   rule explicitly; if Berra changes the rule, update `READABILITY_RULE_NOTE` and the warning
   text in `blackglass/app.py` together with the tests.

## 5. Blocker matrix — who must deliver what and how to resume

| Needed | Who must deliver | Resume action |
|---|---|---|
| D1: 36 assigned photos (see §6) + GPS-off | **Deniz (manual)** | Capture 4 conditions per template following guide, upload to shared Drive `Photos` root with canonical names; inform Oğuz if GPS appears; Oğuz runs `python -m blackglass.data.qa --strict` |
| Annotations / val-test transcriptions | **Deniz + Cemre second check** | After Oğuz freezes split, annotate Deniz's photos in CVAT/Label Studio; transcribe assigned val/test target lines to `data/annotations/targets_<split>.jsonl` per `schemas/target_line.schema.json`; human verify, mark illegible empty |
| Official manifest/split (`bg-c1-manifest/2`, `split_v1.json`) + QA | **Oğuz** | Ingest Drive photos, QA, `manifest build --strict` → `split freeze --version v1 --seed 42` → `split summary`/`export-assignments` → commit manifests |
| Verified val labels for tuning | **Cemre / all label owners** | Place verified YOLO `.txt` labels in `data/labels/<photo_stem>.txt`; Cemre label QA passes; then Deniz runs `python -m blackglass.detection.classical tune --split val …` on CPU and commits frozen config + hash |
| Frozen OCR params (`configs/validation-selected/ocr_preprocessing.json`) | **Çağlar** | Run `python -m blackglass.eval e2 --split val --tune` once target lines verified; UI/verification consume it |
| YOLO CPU weights + threshold (`weights/yolo11n_blackglass.pt`, `configs/yolo_threshold.json`) | **Cemre** | Colab train on train split only; select macro-F1 threshold on val; place local weights; UI default YOLO backend then works offline |
| Frozen E4 threshold + verified fixtures (`configs/validation-selected/e4_threshold.json`, `manifests/e4_fixtures.csv`) | **Oğuz + Çağlar** | Freeze recipe → build val fixtures → Çağlar `steganalysis select` → UI calibrated labels/demo pair become available |
| Frozen E3 policy/margin (`configs/e3_policy.json`, `configs/validation-selected/e3.json`) | **Team + Berra** | Confirm D-G0-15 and backend/detector; Berra tunes margin on val with real OCR/detector; UI loads `margin_px` automatically |
| Approval evidence file + final README/env lock/integration | **Oğuz** | Add `docs/approval/` evidence (D-G0-1), refresh `requirements-lock.txt`, serialize merges; confirm D-G0-16 |
| Cross-review of Deniz's branch | **Cemre** (per D-G0-12 rotation) | Review `feature/deniz-dip-ui @ 48dcd3d` / handoff; run `pytest`; confirm interfaces and report findings before merge |
| G4 clean-environment full app demo/archive | **Oğuz + Deniz** | After G2/G3 freeze, run real full-app CPU smoke/screenshots with frozen configs/weights/fixtures, verify archive contents/hashes, supply report/demo evidence to Berra |

Resume prompt (per BG-C1 §6): read this handoff + Deniz work package + `docs/decisions.md` +
current handoffs; re-run `python -m pytest -q`; first complete D1 manual photo/annotation items
and, once Oğuz publishes the frozen split/QA/photos, run the validation tuning command; re-check
Cemre/Berra/Çağlar component updates and rerun the merged real-component smoke; do not restart
completed D2/D3 work or fabricate final results.

## 6. Deniz D1 manual data contribution (outstanding)

Nine templates × four actual camera photos = **36 photos** (all `__deniz__`, NN 01–04):

| Template | Kind | Print page / notes |
|---|---|---|
| `email_view_005` | screen | full-screen PNG on varied display |
| `hr_table_002` | screen | |
| `hr_table_007` | screen | |
| `profile_settings_004` | screen | |
| `student_form_001` | paper | PDF page 1 |
| `student_form_006` | paper | PDF page 6 |
| `invoice_003` | paper | PDF page 11 |
| `invoice_008` | paper | PDF page 16 |
| `employee_badge_005` | paper | PDF page 17, cut card 005 (row 3 left if 001..008 laid 2×4) |

Conditions NN: `01` straight close good light; `02` 30–45°; `03` distant (template ≈ one-third
of frame); `04` difficult lighting/reflection/curled paper/clutter. Entire screen/paper visible;
GPS off, flash off, clean lens; paper printed at 100% actual size (not fit-to-page); screen PNG
fullscreen; raw camera files unchanged; filenames
`<template_id>__deniz__<NN>.<jpg|jpeg|png|heic>`; upload directly into shared Drive `Photos`
root with no subfolders after human/GPS check. If GPS is present, do not upload; tell Oğuz for
coordinated metadata removal without changing image content. **Status:** no Deniz photos exist
in this local workspace/repository and none were fabricated (MANUAL_ACTION_REQUIRED). After
Oğuz's split freeze: annotate the 36 photos' visible screen/paper boxes with Cemre's guide/QA
and human-verify the assigned validation/test target line transcriptions (D-G0-8).

## 7. Gate readiness (reported separately, no single percentage)

| Gate | Deniz status | Evidence / missing |
|---|---|---|
| G0 contract freeze | Deniz sign-off recorded; team pending | `docs/decisions.md`: Deniz confirmed BG-C1/1 + D-G0-1…13 + D-G0-14; D-G0-1 evidence file MANUAL_ACTION_REQUIRED (Oğuz); D-G0-16 proposed; Cemre sign-off and final team freeze outstanding |
| G1 parallel implementation | **COMPLETE (real CPU synthetic evidence)** for D2/D3 code, loader, tests, method draft, cross-review | 137 branch tests passed; 40 new tests; method figure/logs; no official results |
| G1/D1 data & annotations | **MANUAL_ACTION_REQUIRED** (Deniz) | 36 photos not captured/uploaded here; annotations/transcriptions wait for photos + split |
| G2 data/config freeze & real integration | **BLOCKED** | Needs Oğuz QA/split + all photos, verified val labels/transcripts, Deniz classical val tuning freeze, Cemre YOLO/HEIC/E1 config, Çağlar OCR config/E4 threshold, Berra E3 policy/margin. Development merged-component smoke on synthetic data passed, but not real photo integration |
| G3 official E1–E4 | **BLOCKED** | Frozen test cohort/configs/weights/threshold missing; nothing official run |
| G4 delivery | **BLOCKED** | Needs G2/G3, real full-app CPU smoke/screenshots, clean archive check, report/presentation sections and rehearsals; method draft/figures ready |

## 8. Requirements traceability (work package / BG-C1 → implementation → evidence)

| Source | Requirement | Implementation | Test / evidence | Status |
|---|---|---|---|---|
| BG-C1 §1, D-G0-1 | written instructor approval + team sign-off | `docs/decisions.md` Deniz row | Oğuz report 2026-12-12; evidence file missing | MANUAL_ACTION_REQUIRED (Oğuz) / Deniz sign-off COMPLETE |
| BG-C1 §2, D-G0-12 | Deniz reviews Oğuz; no teammate modules edited | `docs/reviews/2026-12-15_oguz_cross_review.md` | 137 branch + 231 merged tests; findings O-3…O-6 documented | COMPLETE |
| D1 | 36 assigned photos, annotations, val/test transcriptions | §6 list | none in repo; no fabricated data | MANUAL_ACTION_REQUIRED (Deniz) / BLOCKED on split |
| D2, Proposal §3.2 | classical detector on canonical RGB: gray, Gaussian, Canny, closing, external contours, approxPolyDP convex quads, min area, canonical boxes | `blackglass/detection/classical.py` | `test_classical.py`: known quad, rotated quad, min area, convexity, bounds, no detections, malformed inputs, determinism | COMPLETE |
| D2 | HSV classification using explicit RGB→HSV, OpenCV scales, deterministic features/rule | `hsv_features`, `classify_hsv`, `HSV_SCALES` | `test_hsv_features_and_rule_scales_and_determinism` | COMPLETE |
| D2 | configurable Gaussian/Canny/closing/epsilon/area/dedup/HSV + validation; clip boxes; stable IDs/order | `resolve_config`, `deduplicate_candidates`, config record | config validation tests, dedup tests, order/determinism tests | COMPLETE |
| D2 | confidence None (no fake probabilities), no AI model | `Region(... confidence=None)` | tests assert None; no learned imports | COMPLETE |
| D2 | optional intermediate visualization for report | `detect_with_intermediates`, `make_method_figure.py` | `test_cpu_smoke_intermediates_and_metadata`; `docs/deniz/figures/classical_stages.png` | COMPLETE |
| D2 | tune validation only with E1 matching macro F1/tie rule, freeze before test, no test tuning | `tune_classical`, CLI `tune` | `test_tune_classical_validation_only…`, `test_tune_prefers_detecting_candidate`; test split refused | IMPLEMENTED (real config BLOCKED on split/labels) |
| D2 | deliver same detect interface + frozen config to Cemre/Berra | `detect` signature + path adapter; config consumer in app/E3 | synthetic E1 classical check mean IoU 0.9945; frozen config not yet exists | IMPLEMENTED_INTEGRATION_PENDING |
| BG-C1 §3 | shared canonical visible loader (EXIF once, alpha policy, explicit errors, HEIC data path) | `blackglass/imaging.py` | `test_imaging.py` 11 tests incl EXIF 6, RGBA white compose, corrupt/BMP/GIF, HEIC round-trip, limits | COMPLETE (D-G0-16 pending team confirm) |
| D3, Proposal §3.7 | single local Gradio page; upload PNG/JPEG retains original bytes; score branch before transforms | `build_app`, `upload_bytes` | `test_upload_scores_original_bytes_before_visible_decode…`; integration smoke log | COMPLETE (tested; real photo G2 pending) |
| D3 | photo/screenshot mode, screenshot bypass whole-image screen no YOLO call, backend selector | `detect`, `set_mode`, `set_backend` | `test_screenshot_bypass_never_calls_detector`, `test_photo_backends…` | COMPLETE |
| D3 | cumulative OCR preprocessing modes + overlays + explicit OCR unavailable/error/empty states | `run_ocr`, `format_ocr`, `render_overlay` | `test_ocr_modes_empty_error_unavailable_and_overlay`, `test_render_overlay…` | COMPLETE (real OCR via owner module in merged smoke) |
| D3 | reviewer region/line/manual rectangle; validate against current run; non-square/resized; boundaries | run-bound tokens, `canonicalize_box`, `region_choices`/`line_choices` | `test_region_line_manual…`, `test_manual_invalid_empty_and_boundary_validation`, non-square 320×180 fixture | COMPLETE |
| D3 | opaque mask via Berra encoder, side-by-side, exact download decode, re-OCR result | `redact_and_verify`, `format_verification` | `test_region_line_manual…`; merged smoke real export chunks/equality/re-OCR | IMPLEMENTED_INTEGRATION_PENDING (real integration G2) |
| D3 | original bytes immutability, session isolation, stale invalidation/new upload/config | `_reset_assignment`, `_remove_export_file`, run ids/tokens | `test_two_sessions_isolated…`, `test_configuration_changes…`, `test_no_detections_and_stale…` | COMPLETE |
| D3, Proposal §3.6 | PNG score preview with exact calibrated labels; unsupported/not_calibrated/error never clean; original bytes only; scope note; no tuning/embed | `_default_score_original`, `_score_label`, `format_score` | `test_score_and_verification_formatting_labels`; merged smoke real score not_calibrated + temp-threshold calibration | IMPLEMENTED_INTEGRATION_PENDING (frozen threshold/demo pair G2) |
| D3 | local-only default bind, no share/remote/analytics; temp cleanup; size/type/decode bounds; safe names; no PII logs | `AppSettings`, `launch_app`, `main`, `ReviewSession.temp_dir` | `test_build_app_is_local…`, `test_upload_errors…`, `test_two_sessions…`; HTTP/API smoke | COMPLETE |
| D4 G1 | adapter smoke fixture upload→detect→OCR→selection→redact→export; stubbed tests clearly marked | `tests/test_app.py` `StubComponents` | 16 UI tests; Gradio client callback flow with stubs | COMPLETE (stub tests labelled) |
| D4 G2 | real components integration, real photo both detectors, actual metadata-free PNG, score stable, missing model/Tesseract, sessions | `blackglass/app.py` default adapters | merged scratch worktree real classical+OCR+redaction+score smoke; YOLO missing-weight error; **real photo/weights/frozen configs missing** | BLOCKED (G2) |
| D4 G4 | full regression, clean local CPU demo, screenshots/logs, report failures | – | locked behind G2/G3; only synthetic logs now | BLOCKED |
| D5 | English classical DIP method + interface section, validation choices, failure cases, real intermediate images | `docs/deniz/METHOD.md`, `docs/deniz/figures/*.png` | method doc + generator + synthetic figures (labelled, not results) | COMPLETE (draft section; results placeholders pending G3) |
| D5 | E4 preview + prepared pair integration, G4 demo/rehearsal/backup | `blackglass/app.py` preview; README demo flow | no verified fixtures/threshold yet | BLOCKED (G2/G4) |
| BG-C1 §6 | handoff with traceability, blockers, resume, proposed commit/PR | this file, status row | see below | COMPLETE for current gate |

## 9. Proposed commit and PR description

**Proposed commit (implementation, already local `48dcd3d`):**
`BG-C1 G1 (deniz): classical DIP detector, shared canonical loader, local Gradio app with injectable components and tests`

**Documentation commit subject:** `BG-C1 G1 (deniz): method draft, figures, Oğuz cross-review, sign-off/D-G0-16, handoff`

**Proposed PR (`feature/deniz-dip-ui` → team integration branch):**
Implements Deniz's G1 deliverables against BG-C1/1: deterministic classical detector with
HSV class rule/config validation/validation-only tuning CLI, shared canonical visible loader
(EXIF once/alpha white/HEIC path adapter), local Gradio app with immutable original bytes +
PNG score preview first, screenshot bypass, OCR modes, run-bound region/line/manual selection,
Berra masking/export verification, exact download bytes, session isolation/temp cleanup and
explicit unavailable/error states; 137 branch tests pass (40 new); merged scratch worktree
passed 231 tests and real-component synthetic smoke. Merges Cemre's shared `Region` types
locally (no push). No real photos, labels, frozen configs, weights or official experimental
results are included; D1 photos and G2 validation tuning/integration remain blocked/manual as
documented.
