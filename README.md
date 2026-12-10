# BLACKGLASS – Image Privacy Review Before Publication

COMP 4360 Image Processing · Final project · Dr. Suphi Uçar
Team: Çağlar · Berra · Cemre · Deniz · Oğuz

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

### Tesseract OCR

TODO(Çağlar): Tesseract 5 install steps for Windows / macOS / Linux, the tested version
(`tesseract --version`), and how pytesseract finds the binary.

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
results/e<N>/<split>/        metrics.json, per-image CSVs, figures/
configs/                     e.g. e4_threshold.json (selected on validation)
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
produces byte-identical images; their sha256 values are in `data/templates/templates_manifest.csv`.

Photographing: open screen PNGs full-screen (Windows Photos → F11); print
`data/templates/print/papers_for_print.pdf` at **100 % scale** (no "fit to page"). Vary angle,
distance, lighting, reflections, background and device.

---

## 4. Dataset manifest and split

```powershell
# 1. Scan templates + photos, validate, write manifests/dataset_manifest.csv
python -m blackglass.data.manifest build --strict

# 2. Freeze the split ONCE, when photo collection is complete (~70/15/15 by capture group,
#    stratified by template type)
python -m blackglass.data.split freeze --version v1 --seed 42

# 3. After every later manifest rebuild: re-apply the frozen split (new groups are added
#    deterministically; existing groups never move)
python -m blackglass.data.split apply --version v1 --assign-new

# 4. Leakage check: no capture group in two splits, no duplicate sha256, every row has a split
python -m blackglass.data.split check
```

`manifest build` reports bad file names, unknown templates or members, exact duplicates,
unreadable images and GPS metadata. Sizes are recorded after EXIF orientation. `split freeze`
refuses to overwrite an existing `split_v1.json`; a new split needs an explicit `--version v2`.

---

## 5. E4 fixtures (synthetic LSB payloads)

```powershell
python -m blackglass.stego.fixtures build --splits val,test --seed 42 --max-side 2048
python -m blackglass.stego.fixtures verify
```

For every photo in the validation and test splits, three 8-bit RGB PNGs are written to
`data/fixtures/e4/<split>/<image_id>__<condition>.png`:

| Condition | Rate (share of channel values selected) | Expected share of values changed |
|---|---|---|
| `clean` | 0 | 0 |
| `lsb010` | 0.10 | ≈ 0.05 |
| `lsb050` | 0.50 | ≈ 0.25 |

Each fixture has its own recorded seed. All PNGs use the same encoder settings and carry no
metadata. Every fixture is verified against its seed right after writing; failures are listed and
make the command exit non-zero. Details: [`docs/oguz/E4_METHOD.md`](docs/oguz/E4_METHOD.md).

`--kinds screenshot` and `--limit N` exist only for pipeline dry-runs; their output is marked
`dry_run=True` and is not reportable.

---

## 6. Experiments

```powershell
python -m blackglass.eval e1 --split test   # Classical vs YOLO11n (--labels-dir, --weights, --conf, --check-labels)
python -m blackglass.eval e2   # TODO(Çağlar): options, inputs, outputs
python -m blackglass.eval e3   # TODO(Berra): options, inputs, outputs
python -m blackglass.eval e4 --split val  --scorer real
python -m blackglass.eval e4 --split test --scorer real --threshold-file configs/e4_threshold.json
```

### E4

- Scores every verified fixture with `blackglass.steganalysis.score:score_png` (Çağlar).
- `--split val` runs without a threshold (score distributions, ROC-AUC, paired analysis) so the
  threshold can be selected on validation.
- `--split test` refuses to run unless `configs/e4_threshold.json` exists with `"selected_on": "val"`.
- Prediction: stego if `score < threshold` (`"direction": "lower_is_stego"`).
- Writes `results/e4/<split>/metrics.json`, `per_image_scores.csv` and `figures/`
  (score distribution, paired scores, confusion matrices, example histograms, near-threshold cases).
- `--scorer reference` uses a re-implementation of the proposal formula for pipeline dry-runs.
  Its output is tagged `reference (dry-run, not reportable)` in metrics and every figure title.

### Application

TODO(Deniz): how to start the Gradio app, and the demo flow.

YOLO11n training config: [`configs/yolo_train.yaml`](configs/yolo_train.yaml) and [`configs/yolo_dataset.yaml`](configs/yolo_dataset.yaml); Colab guide: [`docs/cemre/COLAB_TRAINING.md`](docs/cemre/COLAB_TRAINING.md) (weights `weights/yolo11n_blackglass.pt` to be added after Colab GPU training).

---

## 7. Reproducibility

- **Seeds:** templates `--seed 42`; split `--seed 42` (`manifests/split_v1.json`); fixtures
  `--seed 42`, per-fixture seed `int(sha256(f"{base_seed}:{image_id}:{condition}")[:16], 16)`.
- **Hashes:** every image and fixture has its sha256 in the manifests. E4 `metrics.json` records the
  fixture manifest hash, threshold file hash, git commit, Python and package versions.
- **Environment:** Python 3.11, pinned `requirements.txt`, full `requirements-lock.txt`.
  TODO(Çağlar): Tesseract version. TODO(team): hardware used for each experiment.
- **Frozen decisions:** the split is frozen once; the E4 threshold is selected on validation and
  frozen before the single test run.
- **Tests:** `python -m pytest` (CPU only, no real photos needed).

---

## 8. Team and ownership

| Member | Technical deliverable | Code |
|---|---|---|
| Cemre | YOLO fine-tuning, annotation guide and QA, E1 | `blackglass/detection/`, `blackglass/eval/e1.py`, `docs/cemre/` |
| Deniz | Classical detector, Gradio interface, PNG score preview | TODO(Deniz) |
| Çağlar | Tesseract wrapper, preprocessing, E2; E4 score and threshold selection | `blackglass/steganalysis/` · TODO(Çağlar) |
| Berra | Opaque masking, metadata-free PNG export, E3; report editing | TODO(Berra) |
| Oğuz | Templates, manifest and split, LSB fixtures, E4 evaluation and plots, README, environment | `tools/templates/`, `blackglass/data/`, `blackglass/stego/`, `blackglass/eval/e4.py` |

Interface notes and open items: [`docs/oguz/HANDOFF.md`](docs/oguz/HANDOFF.md).
