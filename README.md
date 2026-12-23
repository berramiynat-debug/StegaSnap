# BLACKGLASS – Image Privacy Review Before Publication

COMP 4360 Image Processing · Final project · Dr. Suphi Uçar
Group: BLACKGLASS – Berra Senem Mıynat · Cemre Karabulut · Çağlar Mesci · Deniz Şafak · Hüseyin Oğuz Çetin

BLACKGLASS is a local tool that finds screens and paper documents in photos, reads their visible text
with OCR, lets a reviewer redact selected text with opaque masks, and re-runs OCR to check that the
masked text is no longer readable. A separate experiment (E4) checks PNG images for a synthetic
LSB-replacement payload with an even/odd histogram-pair score.

| Research question | Experiment | Command |
|---|---|---|
| RQ1 Detection: classical DIP vs fine-tuned YOLO11n | E1 | `python -m blackglass.eval e1` |
| RQ2 OCR: effect of preprocessing on CER | E2 | `python -m blackglass.eval e2` |
| RQ3 Redaction: target text still readable after masking | E3 | `python -m blackglass.eval e3` |
| RQ4 Steganalysis: clean vs LSB PNGs at 0.10 / 0.50 | E4 | `python -m blackglass.eval e4` |

Scope and methods: [`docs/BLACKGLASS_Project_Proposal_COMP4360_v6.pdf`](docs/BLACKGLASS_Project_Proposal_COMP4360_v6.pdf).
All data in this project is fictional. No real personal data is used.

---

## 1. Setup

Python **3.11** is required. Use a virtual environment named `.venv`; do not install into a
conda base environment.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest
```

If activation is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest
```

- `requirements.txt` pins every direct dependency with `==`.
- `requirements-lock.txt` is the full `pip freeze` of a working environment (including transitive
  packages). Use it to reproduce the exact environment: `pip install -r requirements-lock.txt`.
- `pillow-heif` is optional. Without it, HEIC photos are reported as unsupported; nothing crashes.

### Tesseract OCR (needed for E2, E3 and the app; not for data/E4)

Tesseract 5 is a system program, not a pip package. Install it, then check the version and the
language data:

**Windows:** install the 64-bit Tesseract 5 build from the UB Mannheim project
(<https://github.com/UB-Mannheim/tesseract/wiki>), default path
`C:\Program Files\Tesseract-OCR\`. The OCR module finds that path by itself; for another
location set `$env:TESSERACT_CMD` to the full path of `tesseract.exe`.

The OCR settings use `tur+eng`, and the Windows build ships only `eng` and `osd`. Put these three
files into one folder outside `AppData`, for example `C:\Users\<you>\tessdata`:

- `tur.traineddata` from <https://github.com/tesseract-ocr/tessdata_fast> (SHA-256
  `7393381111e1152420fc4092cb44eef4237580d21b92bf30d7d221aad192c6b7`)
- `eng.traineddata` and `osd.traineddata`, copied from `C:\Program Files\Tesseract-OCR\tessdata`

Then point Tesseract to the folder and open a new terminal:

```powershell
setx TESSDATA_PREFIX "$env:USERPROFILE\tessdata"
```

**Linux (Debian/Ubuntu/Colab):** `sudo apt-get install -y tesseract-ocr tesseract-ocr-eng tesseract-ocr-tur`
(the packaged `tur` file may differ from the one above, which can change OCR results)

Check (both platforms):

```powershell
python -c "from blackglass import ocr; print(ocr.readiness())"   # must show 'ready': True
```

Every experiment run records the detected Tesseract version in `run_manifest.json`
(`null` if it is not installed). Tested version: 5.4.0.20240606 (UB Mannheim)
with `--oem 1`; page segmentation is PSM 3 for full images and PSM 7 for single target lines.

### Offline use and GPU training

- After `pip install` and staging the model weights, every command runs **offline on a CPU**.
  Nothing calls a remote service.
- YOLO training runs on a Colab GPU ([`docs/cemre/COLAB_TRAINING.md`](docs/cemre/COLAB_TRAINING.md)); inference
  and all experiments run on a laptop CPU. Retraining on a different GPU can change results
  slightly; record the hardware (`run_manifest.json` does this automatically).

---

## 2. Data layout

```
data/
  templates/                 generated fictional templates (images git-ignored)
    screens/<id>.png         screen templates, shown full-screen and photographed
    papers/<id>.png          paper templates
    print/papers_for_print.pdf
    ground_truth/<id>.json   text lines, boxes and sensitive targets (committed)
    templates_manifest.csv   one row per template (committed)
  raw/photos/                team photos (git-ignored)
  raw/supplementary.csv      optional open images with source + licence
  fixtures/e4/<split>/       generated E4 PNG fixtures (git-ignored)
manifests/
  dataset_manifest.csv       every image: kind, template, capture group, member, size, sha256, split
  split_v1.json              frozen capture-group split
  e4_fixtures.csv            every E4 fixture: seed, rate, change counts, verification, sha256
outputs/e<N>/<split>/<run>/  metrics.json, per_sample.csv, run_manifest.json, figures/
configs/validation-selected/ frozen, validation-selected settings (E4 recipe + threshold, ...)
```

Images, fixtures and `.venv` are never committed. Manifests (CSV/JSON), ground truth and results are.

### Photo naming convention

```
data/raw/photos/<template_id>__<member>__<NN>.<jpg|jpeg|png|heic>
e.g. data/raw/photos/invoice_003__cemre__02.jpg
```

- `template_id` is printed at the bottom of every template (`ID: invoice_003`).
- `member` ∈ `berra, cemre, caglar, deniz, oguz` (ASCII, lower case). `NN` is two digits.
- All photos of one template variant are one **capture group** and always land in the same split.
- Supplementary open images: any file name, listed in `data/raw/supplementary.csv` with columns
  `file,capture_group,source_url,licence,member`.
- **Turn off camera location before shooting.** `manifest build` warns about photos whose EXIF still
  contains GPS coordinates (`--strict` makes it an error).

---

## 3. Templates

Fictional screen and paper templates with full ground truth (see
[`tools/templates/README.md`](tools/templates/README.md)).

```powershell
python tools/templates/make_templates.py --out data/templates --per-template 8 --debug-overlay --overwrite
```

6 types × 8 variants = 48 templates (24 screens, 24 papers), seed 42. The same command always
produces byte-identical images, because birth dates use the fixed day 2026-12-08 (`--today`); their sha256 values are in `data/templates/templates_manifest.csv`.

Photographing: open screen PNGs full-screen (Windows Photos → F11); print
`data/templates/print/papers_for_print.pdf` at **100 % scale** (no "fit to page"). Vary angle,
distance, lighting, reflections, background and device.

---

## 4. Photo QA, dataset manifest and split

Split v1 is already frozen. Use `python -m blackglass.data.split check` to inspect it. The build and freeze commands below describe how the data were prepared. [D-G2-3](docs/decisions.md#d-g2-3--capture-decision-for-screen-displayed-documents) keeps the 20 excluded photos outside v1. Berra's [20 active labels](data/labels/) and [72 reviewed test lines](data/annotations/berra/targets_test.jsonl) cover her assignments. Lines of the other owners are in the same folder; E2 and E3 read the merged files `data/annotations/targets_<split>.jsonl`.

```powershell
# 0. Read-only QA of uploaded photos against the official assignments (data/assignments.csv,
#    48 templates x 4 conditions = 192 nominal photos). Never moves, renames or edits a photo.
#    Writes outputs/qa/<UTC run>/qa_report.csv, qa_missing.csv, qa_summary.json, gps_quarantine.txt
python -m blackglass.data.qa                      # add --strict to fail on warnings (e.g. GPS),
                                                  # --require-complete to fail on missing photos

# 1. Scan templates + photos, validate, write manifests/dataset_manifest.csv (schema bg-c1-manifest/2)
python -m blackglass.data.manifest build --strict

# 2. Freeze the split ONCE, when photo collection is complete (~70/15/15 by capture group,
#    stratified by template type). Also writes manifests/split_summary.json (actual counts).
python -m blackglass.data.split freeze --version v1 --seed 42

# 3. After every later manifest rebuild: re-apply the frozen split (new groups are added
#    deterministically; existing groups never move)
python -m blackglass.data.split apply --version v1 --assign-new

# 4. Leakage check: no capture group in two splits, no duplicate sha256, every row has a split
python -m blackglass.data.split check

# 5. Counts by split x kind x class / owner / group, with manifest + split file hashes
python -m blackglass.data.split summary --version v1

# 6. Val/test images each member must transcribe (manifests/transcription_assignments.csv)
python -m blackglass.data.split export-assignments --splits val,test
```

`manifest build` reports bad file names, unknown templates or members, exact duplicates,
unreadable images and GPS metadata (yes/no only; coordinates are never written anywhere). Sizes
are recorded after EXIF orientation. `split freeze` refuses to overwrite an existing
`split_v1.json`; a new split needs an explicit `--version v2` and a recorded decision in
`docs/decisions.md`. Schemas: `schemas/*.schema.json` (manifest row, target-line ground truth,
E4 fixture row, E4 threshold, run manifest), with fictional examples in `schemas/examples/`.

---

## 5. E4 fixtures (synthetic LSB payloads)

```powershell
# Freeze the recipe once (before any test fixture exists)
python -m blackglass.stego.fixtures freeze-recipe --seed 42 --max-side 2048
# Build validation fixtures (for Çağlar's threshold selection), later the test fixtures
python -m blackglass.stego.fixtures build --splits val
python -m blackglass.stego.fixtures build --splits test       # refused without the frozen recipe
python -m blackglass.stego.fixtures verify                   # read-only; --write records the results
```

For every photo in the validation and test splits, three 8-bit RGB PNGs are written to
`data/fixtures/e4/<split>/<image_id>__<condition>.png`:

| Condition | Rate (share of channel values selected) | Expected share of values changed |
|---|---|---|
| `clean` | 0 | 0 |
| `lsb010` | 0.10 | ≈ 0.05 |
| `lsb050` | 0.50 | ≈ 0.25 |

Selected count `k = floor(rate · H·W·3)`. Each fixture has its own recorded seed. All PNGs use
the same encoder settings and carry only IHDR/IDAT/IEND chunks. Every fixture is verified
(payload bits, untouched values, unchanged higher 7 bits, sha256) right after writing; failures
are listed and make the command exit non-zero. Recipe: `configs/validation-selected/e4_fixture_recipe.json`.
Details: [`docs/oguz/E4_METHOD.md`](docs/oguz/E4_METHOD.md), decisions D-G0-9/10 in
[`docs/decisions.md`](docs/decisions.md).

`--kinds screenshot` and `--limit N` exist only for pipeline dry-runs; their output is marked
`dry_run=True` and is not reportable.

---

## 6. Experiments

| Experiment | Evidence status | Result |
|---|---|---|
| E1 | official test done, 24 photos | [`docs/cemre/e1-test/README.md`](docs/cemre/e1-test/README.md) |
| E2 | official test done, 229 verified lines, 33 illegible | [Test](docs/caglar/e2-test/) and [validation](docs/caglar/e2-validation/) |
| E3 | official test done with the rebuilt checkpoint (protocol v3, 8 px margin), 229 verified lines | [`docs/solo/E3.md`](docs/solo/E3.md) |
| E4 | official test done, 72 PNGs | [`docs/oguz/E4_METHOD.md`](docs/oguz/E4_METHOD.md), [`docs/oguz/e4_results/`](docs/oguz/e4_results/) |

The official test runs of E1, E2, E3 and E4 are finished. Do not tune anything on their results or replace
them; use `--split val` to check an installation.

```powershell
python -m blackglass.data.split check
python -m pytest -q tests
python -m pytest -q tests/ui_e3.py
```

Shared conventions (BG-C1 §4): options `--manifest --split --config --out`; every run writes a
**new** directory `outputs/<experiment>/<split>/<UTC time>_<git sha>/` with `metrics.json`,
`per_sample.csv`, `run_manifest.json` (command, git commit + dirty flag, versions, Tesseract,
hardware, input hashes) and `figures/`. Helpers: `blackglass/eval/_common.py`.

### E1–E3 prerequisites

Use the frozen split and the validation records under `configs/validation-selected/`.
E1 and E3 share the selected detector settings in `yolo_threshold.json` and
`classical_detection.json`. E3 requires the file for its chosen backend. E2 and E3
use `e2.check_cohort` to require every target line from each photo and designated
screenshot in the requested manifest split. Both verify `record_sha256` in
`ocr_preprocessing.json` and require line PSM 7. E2 reuses the frozen `crop_pad_px`.
E3 records that value and expands its crops using its own margin. Reviewed targets require a
nonblank `verified_by`, original template IDs such as `email_view_002/L10` and
empty text for `illegible`. See the [20 December audit](docs/berra/QA_2026-12-20.md)
for draft handling and the standalone box overlap check. E1 writes its detector hashes
to `results/e1/<split>/run_manifest.json` by default. E3 verifies the frozen hashes
before test. Pass `--e2-metrics <path-to-E2-metrics.json>` to E3 to verify the same
split and cohort against a specific run. Keep the adjacent E2 `run_manifest.json`
with metrics files that omit `cohort_sha256`.

See [Berra's handoff](docs/handoffs/berra.md) for the validation sequence and
[B-1 interpretation](docs/berra/METHOD.md). D-G0-15 specifies CPU YOLO at 0.70,
NMS IoU 0.50 and a 180 s timeout per OCR call. The UI compares selections with
OCR references at 60 s per call. The original model is
unavailable, so E3 ran as a separate follow-up with the rebuilt checkpoint and a 900 s limit.
The app uses its validation-selected 8 px margin. See [local reproduction](docs/solo/README.md).

### E4

- Scores every verified fixture by passing its **original PNG bytes** to Çağlar's
  `score_png(raw_bytes, threshold=...)` (`blackglass.steganalysis:score_png`, or
  `blackglass.steganalysis.score:score_png`). Without that module the command stops with
  `BLOCKED` – it never falls back to another scorer.
- `--split val` runs without a threshold (score distributions, ROC-AUC, paired analysis).
- `--split test` refuses to run unless `configs/validation-selected/e4_threshold.json` exists with
  `"selected_on": "val"` and `"decision_rule": "score <= threshold"`.
- Pooled comparison counts every clean fixture once; the per-rate comparisons use the same clean
  controls. `unsupported`/`error` scores are reported separately (never as clean) and mark the run
  incomplete with its coverage.
- Figures: score distribution, paired scores, confusion matrices (pooled, 0.10, 0.50), example
  histograms, near-threshold cases, rate comparison, observed changed fractions.
- `--scorer reference` uses a development re-implementation of the proposal formula for pipeline
  dry-runs. Its output is tagged `reference (dry-run, not reportable)` everywhere.

### Application

Start the local review page (loopback only, no public share, no analytics, no outside requests):

```bash
python -m blackglass.app                    # 127.0.0.1:7860
python -m blackglass.app --port 7861        # loopback ports only
```

Open an image, mark the text that should disappear, black it out, and see whether OCR can still
read it in the new PNG. `blackglass/app.py` holds the controller and the Gradio wiring,
`blackglass/view.py` turns the state into one JSON view, and `blackglass/static/` holds the page,
its styles, its script and the two bundled fonts (SIL Open Font License, texts beside the files).

The page uses the shared BG-C1 components when their modules are present: canonical loader
(`blackglass/imaging.py`, PNG/JPEG upload; EXIF transposed once; alpha composited on white),
classical detector (`blackglass/detection/classical.py`) or YOLO11n
(`blackglass/detection/yolo.py`), Tesseract OCR (`blackglass/ocr.py`), opaque masking /
metadata-free PNG export / runtime verification (`blackglass/redaction.py`) and the original-bytes
PNG score (`blackglass/steganalysis.py`). Missing modules, YOLO weights, Tesseract language data,
validation configs or score threshold are shown as explicit error/unavailable states — never as
clean or success. Validation-frozen files consumed when present:
`configs/validation-selected/classical_detection.json`,
`configs/validation-selected/yolo_threshold.json`,
`configs/validation-selected/ocr_preprocessing.json`,
`configs/validation-selected/e3_solo_v3.json` (`margin_px`; an `e3.json` for the original model is also accepted) and
`configs/validation-selected/e4_threshold.json`. Before those files exist the UI labels the
source as untuned development defaults (margin 4 px; score `not_calibrated` with score only).

Team photos are not part of the repository or the course archive. To try the app without them, create
the fictional screens with the command in [section 3](#3-templates). The start screen then offers
**Try the fictional sample** (`data/templates/screens/hr_table_008.png`), read as a screenshot.

Demo flow (prepared fictional samples only; no runtime embed feature):

1. Choose **Photo of a screen or paper** or **Screenshot**, then drop a PNG or JPEG or press
   **Choose a file**. Reading starts at once. A photo goes through the detector first
   (`yolo-solo`, `classical` or the original `yolo` model); a screenshot is read as one whole region.
2. For the PNG score, open a verified Oğuz E4 fixture
   (`data/fixtures/e4/<split>/<image_id>__<condition>.png`, once built after the split freeze) and
   its paired condition. The **original bytes** are scored; **Hidden data** in the toolbar shows the
   label, score and threshold. JPEG and unsupported PNGs show “not available”, never clean.
3. Mark lines on the photo or in the list. Search finds a name, number or domain, and
   **Mark all** takes every match. **Draw a box** covers anything OCR missed. **Reading settings**
   changes the detector or the clean-up and reads again, which clears the marks.
   **Looks personal** offers ID numbers (11 digits), phone numbers, e-mail addresses and IBANs found
   by fixed patterns. It marks nothing by itself and does not find names, addresses or birth dates.
4. Press **Black out**. OCR reads the new PNG again and each mark is reported as covered, still
   readable (at the mask, or as the same word on another line) or not checked. **Save PNG** gives the
   exact exported bytes, and **Details** holds the evidence rows, settings and both SHA-256 values.
   Changing a mark deletes the old PNG. If Tesseract or a language file is missing, a box can
   still be covered, but the result says that it could not be checked.
5. Scope reminder: re-OCR is an OCR proxy for the selected targets; a negative result cannot
   prove all sensitive content is gone. The PNG score applies only to the tested synthetic
   LSB-replacement protocol on supported 8-bit RGB PNG pixels.

Validation-only tuning for the classical detector (requires the frozen split, validation photos
and verified YOLO labels; test split is refused):

```bash
python -m blackglass.detection.classical tune --split val --out configs/validation-selected/classical_detection.json
```

YOLO11n training config: [`configs/yolo_train.yaml`](configs/yolo_train.yaml) and [`configs/yolo_dataset.yaml`](configs/yolo_dataset.yaml); Colab guide: [`docs/cemre/COLAB_TRAINING.md`](docs/cemre/COLAB_TRAINING.md) Weights: `weights/yolo11n_blackglass.pt`, git-ignored, included in the course archive and shared by Cemre within the team. SHA-256 `1bcfb826171a2085e5bd81af9052b932dda2ef12f259beb84a7d0ded84743e33`; E1, E3 and the app compare it with `yolo_threshold.json`.

---

## 7. Reproducibility

- **Seeds:** templates `--seed 42`; split `--seed 42` (`manifests/split_v1.json`); fixtures
  `--seed 42`, per-fixture seed `int(sha256(f"{base_seed}:{image_id}:{condition}")[:16], 16)`.
- **Hashes:** every image and fixture has its sha256 in the manifests. E4 `metrics.json` records the
  fixture manifest hash, threshold file hash, git commit, Python and package versions.
- **Environment:** Python 3.11, pinned `requirements.txt`, full `requirements-lock.txt`.
  Tesseract 5.4.0.20240606. Each `run_manifest.json` records the hardware of its run; E1 and E4
  were run on two different Windows laptops, both on the CPU.
- **Frozen decisions:** the split is frozen once; the E4 threshold is selected on validation and
  frozen before the single test run.
- **Tests:** `python -m pytest -q tests`, then `python -m pytest -q tests/ui_e3.py` (CPU only, no real photos needed). Tests that
  need Tesseract are skipped or fail without it.
- **Course archive:** `python tools/make_delivery.py --group <GroupName> --report report.pdf --slides presentation.pdf`
  packs the current commit, the verified weights and both PDFs; steps in
  [`docs/oguz/DELIVERY.md`](docs/oguz/DELIVERY.md).

---

## 8. Team and ownership

| Member | Technical deliverable | Code |
|---|---|---|
| Cemre | YOLO fine-tuning, annotation guide and QA, E1 | `blackglass/detection/`, `blackglass/eval/e1.py`, `docs/cemre/` |
| Deniz | Classical detector, Gradio interface, PNG score preview | `blackglass/detection/classical.py`, `blackglass/imaging.py`, `blackglass/app.py`, `docs/deniz/` |
| Çağlar | Tesseract wrapper, preprocessing, E2; E4 score and threshold selection | `blackglass/ocr.py`, `blackglass/text_metrics.py`, `blackglass/steganalysis.py`, `blackglass/eval/e2.py`, `docs/caglar/` |
| Berra | Opaque masking, metadata-free PNG export, E3 and report editing | `blackglass/redaction.py`, `blackglass/eval/e3.py`, `docs/berra/`, [handoff](docs/handoffs/berra.md) |
| Oğuz | Templates, manifest and split, LSB fixtures, E4 evaluation and plots, README, environment | `tools/templates/`, `blackglass/data/`, `blackglass/stego/`, `blackglass/eval/e4.py` |

Interface notes and open items: [`docs/oguz/HANDOFF.md`](docs/oguz/HANDOFF.md).
