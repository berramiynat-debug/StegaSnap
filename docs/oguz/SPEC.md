# BLACKGLASS – Oğuz's work package: technical specification

Owner: Oğuz · Course: COMP 4360 Image Processing (Dr. Suphi Uçar) · Proposal: Rev. 6 (7 Dec 2026)
This file is the source of truth for the coding agent. If the proposal PDF is in the repo, it wins on
scope questions; this spec wins on implementation details.

---

## 0. Project context (short)

BLACKGLASS = "Image Privacy Review Before Publication". A local Gradio app detects screens and paper
documents in photos (classical DIP vs fine-tuned YOLO11n), OCRs them (Tesseract 5), lets a reviewer
redact text with opaque masks, and re-runs OCR to verify. A separate **experiment (E4)** checks PNGs for
a synthetic LSB-replacement payload using an even/odd histogram-pair score.

| Experiment | Owner | What |
|---|---|---|
| E1 detection | Cemre | classical vs YOLO, P/R, IoU |
| E2 OCR preprocessing | Çağlar | CER per preprocessing step |
| E3 redaction | Berra | share of target text still readable after masking |
| **E4 steganalysis** | **Çağlar (score + threshold), Oğuz (fixtures + evaluation + plots)** | clean vs LSB PNGs |

**Oğuz owns:** fictional templates, dataset manifest + capture-group split, synthetic LSB fixtures,
E4 evaluation and plots, README and pinned environment.
**Oğuz does NOT own:** detectors, OCR, redaction, the Gradio UI, the histogram score function, threshold
selection. Never edit those modules; if an interface is missing, write a note in
`docs/oguz/HANDOFF.md` instead.

Deadline: submission **23 Dec 2026**. Platform: Windows 10/11, PowerShell, Python 3.11.

---

## 1. Repository layout (only the paths marked ★ belong to Oğuz)

```
blackglass/                      # python package
  __init__.py
  data/            ★ manifest.py, split.py
  stego/           ★ fixtures.py         (LSB fixture generation + verification)
  steganalysis/      score.py            (Çağlar – score_png, threshold selection)
  eval/
    __main__.py    ★ dispatcher: python -m blackglass.eval e1|e2|e3|e4  (create only if missing)
    e4.py          ★
    _reference_score.py ★ (pipeline dry-run only, see §5.2)
tools/templates/   ★ make_templates.py + README.md (already written, do not rewrite)
data/              (git-ignored except *.csv / *.json manifests)
  templates/       ★ generated templates (output of make_templates.py)
  raw/photos/        team photos (naming convention §2.1)
  raw/supplementary.csv  optional open images with licence
  fixtures/e4/     ★ generated PNG fixtures (git-ignored)
manifests/         ★ dataset_manifest.csv, split_v1.json, e4_fixtures.csv
results/e4/        ★ metrics.json, per_image_scores.csv, figures/*.png
configs/e4_threshold.json        (written by Çağlar's threshold selection; E4 only reads it)
tests/             ★ test_manifest.py, test_split.py, test_fixtures.py, test_e4.py
docs/oguz/         ★ SPEC.md (this), HANDOFF.md, E4_METHOD.md
README.md          ★
requirements.txt   ★ (pinned)
.gitignore         ★ (add data/raw, data/fixtures, data/templates images, .venv)
```

If the shared repo already has a different layout, **adapt to it** and record the mapping in
`docs/oguz/HANDOFF.md`. Never move or rename other members' files.

---

## 2. Dataset manifest

### 2.1 Photo naming convention (share with the team)

```
data/raw/photos/<template_id>__<member>__<NN>.<jpg|jpeg|png|heic>
e.g.  data/raw/photos/invoice_003__cemre__02.jpg
```

- `template_id` is printed at the bottom of every template (`ID: invoice_003`).
- `member` ∈ {berra, cemre, caglar, deniz, oguz} (ASCII, lower case).
- Supplementary open images: any file name, listed in `data/raw/supplementary.csv` with columns
  `file,capture_group,source_url,licence,member`.
- HEIC: support if `pillow-heif` is installed, otherwise report the file as unsupported (never crash).

### 2.2 `python -m blackglass.data.manifest build`

Scans `data/templates/screens/*.png` (kind=`screenshot`), `data/raw/photos/*` (kind=`photo`) and
`supplementary.csv` (kind=`photo`, source=`supplementary`). Writes `manifests/dataset_manifest.csv`:

| column | meaning |
|---|---|
| image_id | stable id: `<kind>_<sha256[:12]>` |
| path | repo-relative POSIX path |
| kind | photo / screenshot |
| template_id | from file name, or empty for supplementary |
| template_type | e.g. invoice (from template manifest), or `supplementary` |
| capture_group | `template_id` for templates and their photos; from csv for supplementary |
| member | photographer, `generator` for screenshots |
| source / licence | `team-own` + `team-own` for team photos; `generated` for screenshots |
| width, height | after EXIF orientation |
| sha256 | of the file bytes |
| gt_path | `data/templates/ground_truth/<template_id>.json` if it exists |
| split | empty until frozen split is applied |

Validation (fail loudly with a clear list): bad file names, unknown template ids, unknown members,
duplicate sha256 (exact duplicates), unreadable images. `--strict` turns warnings into errors.
Also print a summary table: counts per member × template_type × kind.

### 2.3 `python -m blackglass.data.split freeze --version v1 --seed 42`

- Group-level split by `capture_group`: ~70/15/15 train/val/test.
- **Stratify by template_type** so every type appears in val and test when it has ≥ 3 groups.
- Screenshots and photos of the same template share the group → always the same split.
- Writes `manifests/split_v1.json` = `{version, seed, created_utc, ratios, groups: {capture_group: split}}`
  and fills the `split` column of the manifest.
- **Freezing is one-way:** if `split_v1.json` exists, refuse to overwrite. New groups added later are
  assigned with `split apply --assign-new` (deterministic hash of group id + seed), existing groups
  never move. A new version (`v2`) requires `--version v2` explicitly.
- Print achieved counts per split × kind × template_type, and image-level ratios.

### 2.4 Leakage check (also a pytest): no capture_group appears in more than one split; no sha256
appears twice; every manifest row has a split after freezing.

---

## 3. LSB fixtures (proposal §3.5)

`python -m blackglass.stego.fixtures build --splits val,test --seed 42 [--max-side 2048]`

**Covers:** photos (kind=photo) in the val and test splits only, after the split is frozen.

**Cover preparation (once per cover, shared by all three conditions):**
1. Open with Pillow, apply `ImageOps.exif_transpose`, convert to 8-bit RGB.
2. If `--max-side` is set and the long side is larger, resize with LANCZOS (record it). Default 2048.
3. This array is the cover. Never modify the original photo file.

**Conditions:** `clean`, `lsb010` (rate 0.10), `lsb050` (rate 0.50).

**Embedding (LSB replacement):**
- N = H·W·3 channel values (flattened, C-order).
- `k = round(rate · N)` positions chosen uniformly **without replacement**.
- Payload bits: seeded **pseudo-random** bits (models an encrypted payload). NOT a fixed/repeating pattern.
- `value = (value & 0xFE) | bit` at selected positions; all other values unchanged.
- Per-fixture seed = `int(sha256(f"{base_seed}:{image_id}:{condition}").hexdigest()[:16], 16)`;
  use `numpy.random.default_rng(seed)` for positions then bits (always in that order).

**Encoding:** every PNG (clean included) written with the same settings: Pillow `save(..., "PNG",
compress_level=6)`, no `pnginfo`, no EXIF, no ICC profile. Output:
`data/fixtures/e4/<split>/<image_id>__<condition>.png`.

**Verification (per fixture, before any scoring):**
- Decode the written PNG; regenerate positions + bits from the seed; all selected LSBs must equal the bits.
- Values outside the selected positions must equal the clean cover exactly.
- Clean fixture must equal the cover array exactly.
- Record `n_selected = k`, `n_changed` (values whose LSB actually flipped), `observed_change_fraction
  = n_changed / N` (expected ≈ rate/2).

**Manifest `manifests/e4_fixtures.csv`:** fixture_id, image_id, capture_group, template_type, split,
condition, rate, seed, base_seed, width, height, resized(bool), n_values, n_selected, n_changed,
observed_change_fraction, verified(bool), verify_error, sha256, path.
A failed verification is reported (non-zero exit + table), never silently dropped.

`python -m blackglass.stego.fixtures verify` re-verifies all rows from disk (read-only; `--write` updates the manifest).

---

## 4. Interface with Çağlar

```python
# blackglass/steganalysis/score.py  (Çağlar)
def score_png(path: str | Path) -> float | None:
    """Even/odd histogram-pair imbalance. Lower = more LSB-like. None = unsupported input."""
```

```json
// configs/e4_threshold.json  (written by Çağlar's validation threshold selection)
{"threshold": 0.0123, "direction": "lower_is_stego", "selected_on": "val",
 "criterion": "balanced_accuracy", "scorer": "blackglass.steganalysis.score:score_png",
 "scorer_version": "x.y", "created_utc": "..."}
```

Write this contract into `docs/oguz/HANDOFF.md` so Çağlar can confirm it. If the real module does not
exist yet, E4 must still be runnable with `--scorer reference` (§5.2).

---

## 5. E4 evaluation (proposal E4, §5)

`python -m blackglass.eval e4 --split test [--scorer real|reference] [--threshold-file configs/e4_threshold.json]`

### 5.1 Rules
- `--split test` **requires** the threshold file and `selected_on == "val"`; refuses otherwise.
- `--split val` is allowed without a threshold (scores + distributions only, for Çağlar's tuning).
- Only `verified == True` fixtures are scored; unverified ones are listed in the report.
- `None` scores are reported as "unavailable" and excluded from metrics (counted separately).
- Prediction: stego if `score < threshold` when direction is `lower_is_stego`.

### 5.2 Reference scorer
`blackglass/eval/_reference_score.py` implements the proposal §3.6 formula so the pipeline can be
dry-run before Çağlar's module exists: per RGB channel, 256-bin histogram; sum over pairs (2i, 2i+1)
of |h[2i] − h[2i+1]|; divide by the channel's value count; mean over channels.
Every output produced with it is tagged `"scorer": "reference (dry-run, not reportable)"` in metrics
and figure titles. Final results must use `--scorer real`.

### 5.3 Metrics → `results/e4/<split>/metrics.json`
- Pooled (clean vs both rates) and per rate (clean vs lsb010; clean vs lsb050, same clean controls):
  balanced accuracy, confusion matrix (TN, FP, FN, TP), clean false-positive rate, recall.
- Supplementary, threshold-free: ROC-AUC per rate (scikit-learn).
- Counts per split × condition, number of covers, unverified / unavailable counts.
- Paired analysis: per cover, `score(lsb) − score(clean)`; share of covers where the score dropped.
- Provenance: scorer id/version, threshold file hash, fixture manifest hash, git commit (if available),
  python + package versions, timestamp.

`results/e4/<split>/per_image_scores.csv`: fixture_id, image_id, condition, rate, score, prediction, correct.

### 5.4 Figures → `results/e4/<split>/figures/`
1. `score_distribution.png` – score histograms/KDE-free histograms per condition + threshold line.
2. `paired_scores.png` – one line per cover: clean → lsb010 → lsb050.
3. `confusion_pooled.png`, `confusion_lsb010.png`, `confusion_lsb050.png`.
4. `example_histograms.png` – for one cover: clean vs lsb050 channel histogram zoom (e.g. values 100–140)
   showing even/odd pairs flattening.
5. `near_threshold.png` – the misclassified fixtures, or if none, the 4 closest to the threshold.
Matplotlib only, readable at slide size (≥ 12 pt), titles include split + scorer tag.

---

## 6. README + environment

- `README.md` sections: overview, setup (Windows PowerShell + macOS/Linux), Tesseract install note,
  data layout + photo naming convention, templates, manifest/split, fixtures, `python -m blackglass.eval e1..e4`,
  reproducibility (seeds, manifests, hashes), team/ownership table. Sections owned by others get a
  clearly marked `TODO(<name>)` placeholder — do not invent their commands.
- `requirements.txt` pinned with `==` for Oğuz's dependencies (numpy, pillow, pandas, matplotlib,
  scikit-learn, faker, pytest; pillow-heif optional). Keep others' existing pins untouched; if
  they are unpinned, list them in HANDOFF.md instead of guessing versions.
- Record python version and how to recreate the venv.

---

## 7. Tests (pytest, CPU only, < 60 s, no real photos needed – use tiny synthetic images in tmp_path)

- manifest: name parsing, unknown template/member errors, duplicate sha256 detection, EXIF orientation.
- split: no group leakage, determinism with same seed, refuse overwrite of frozen split,
  `--assign-new` never moves existing groups, stratification keeps each type in val/test.
- fixtures: round-trip verify passes; tampering one value makes verify fail; clean == cover;
  observed change fraction ≈ rate/2 (tolerance); PNG has no text/EXIF chunks; seeds deterministic.
- e4: on a toy set where the scorer is a fake function, metrics match hand-computed values;
  test split without threshold is refused; reference scorer is tagged non-reportable.

---

## 8. Definition of done (per phase)

| Phase | Done when |
|---|---|
| 0 setup | venv works, package importable, pytest runs, repo layout + HANDOFF.md written |
| 1 data | manifest build + split freeze/apply + leakage tests pass on synthetic data |
| 2 fixtures | build + verify + tests pass; dry run on a few template screenshots works |
| 3 E4 | `e4 --split val --scorer reference` produces metrics + all figures on dry-run fixtures |
| 4 docs | README, pinned requirements, E4_METHOD.md (method text for the report) |

No fabricated numbers anywhere. If something cannot run (missing photos, missing Çağlar module),
say so in HANDOFF.md and in the summary.
