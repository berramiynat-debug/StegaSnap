> **Superseded (12 Dec 2026).** The current handoff is [docs/handoffs/oguz.md](../handoffs/oguz.md) and the shared decisions are in [docs/decisions.md](../decisions.md). In particular the E4 scorer interface in section 2 below (`score_png(path) -> float | None`, `score < threshold`, `configs/e4_threshold.json`) is replaced by BG-C1 `score_png(raw_bytes, *, threshold) -> ScoreResult`, `score <= threshold` and `configs/validation-selected/e4_threshold.json`. Decisions D1-D13 below remain as history.

# HANDOFF – Oğuz ↔ team

Notes, interface contracts and open decisions from Oğuz's work package (data, fixtures, E4, README,
environment). Spec: `docs/oguz/SPEC.md`. Scope questions: `docs/BLACKGLASS_Project_Proposal_COMP4360_v6.pdf`.

## 1. Repository state (8 Dec 2026)

- Shared repo `berramiynat-debug/StegaSnap` was **empty** (no commits) when Oğuz started, so the
  SPEC §1 layout is used as-is. Python package name: `blackglass` (repo name StegaSnap is kept).
- Oğuz works on branch `feature/oguz-data-e4` (pushed). `main` is still empty; the team should decide who
  initialises it.
- Folders reserved for others and **not created by Oğuz**: `blackglass/steganalysis/` (Çağlar),
  detection / OCR / redaction / Gradio UI modules (Cemre, Deniz, Çağlar, Berra). Pick your own module
  names; `python -m blackglass.eval eN` looks for `blackglass/eval/eN.py` with `main(argv) -> int`.
- `pytest.ini` sets `pythonpath = .` and `testpaths = tests`; run tests with `python -m pytest`.
- `requirements.txt` has Oğuz's pins only. **Others: add your own `==` pins** in the marked section
  (OpenCV, Ultralytics, pytesseract, Gradio …). Oğuz will not guess versions.

## 2. Interface contract with Çağlar (E4) – please confirm

```python
# blackglass/steganalysis/score.py  (Çağlar)
def score_png(path: str | Path) -> float | None:
    """Even/odd histogram-pair imbalance. Lower = more LSB-like. None = unsupported input."""
```

```json
// configs/e4_threshold.json  (written by Çağlar's validation threshold selection; E4 only reads it)
{"threshold": 0.0123, "direction": "lower_is_stego", "selected_on": "val",
 "criterion": "balanced_accuracy", "scorer": "blackglass.steganalysis.score:score_png",
 "scorer_version": "x.y", "created_utc": "..."}
```

What E4 does with it:
- `python -m blackglass.eval e4 --split val` runs without a threshold file (scores + distributions
  only) so Çağlar can tune on validation fixtures in `data/fixtures/e4/val/`.
- `--split test` refuses to run unless the threshold file exists and `selected_on == "val"`.
- Prediction: stego if `score < threshold` (direction `lower_is_stego`). `None` → "unavailable",
  excluded from metrics and counted separately.
- Until `score_png` exists, E4 runs with `--scorer reference` (proposal §3.6 formula re-implemented in
  `blackglass/eval/_reference_score.py`). Those outputs are tagged
  `"reference (dry-run, not reportable)"`. Final numbers must use `--scorer real`.

Fixture inputs Çağlar can rely on: 8-bit RGB PNG, written by Pillow with `compress_level=6`, no
text/EXIF/ICC chunks; names `data/fixtures/e4/<split>/<image_id>__<condition>.png`, condition ∈
{clean, lsb010, lsb050}; metadata in `manifests/e4_fixtures.csv`.

**Status:** waiting for Çağlar's confirmation (signature, `None` semantics, threshold file keys).

## 3. Photo naming convention (for everyone)

```
data/raw/photos/<template_id>__<member>__<NN>.<jpg|jpeg|png|heic>
e.g. data/raw/photos/invoice_003__cemre__02.jpg
```
- `template_id` is printed at the bottom of every template (`ID: invoice_003`).
- `member` ∈ {berra, cemre, caglar, deniz, oguz} (ASCII, lower case).
- All photos of one template variant form one **capture group** and always land in the same split.
- Supplementary open images: any name, listed in `data/raw/supplementary.csv` with columns
  `file,capture_group,source_url,licence,member`.

## 4. Templates

Generated with the unchanged `tools/templates/make_templates.py`:
`python tools/templates/make_templates.py --out data/templates --per-template 8 --debug-overlay --overwrite`
→ 48 templates (6 types × 8, seed 42): 24 screens, 24 papers, print PDF, ground truth JSON,
`data/templates/templates_manifest.csv`. Images and the PDF are git-ignored (regenerate with the
command above; sha256 values in the template manifest are deterministic). Ground-truth JSON and the
template manifest are small and committed.

## 5. Decisions taken (small, reversible)

| # | Decision | Why |
|---|---|---|
| D1 | Proposal §3.5 says "a fixed, synthetic bit pattern"; SPEC §3 requires seeded pseudo-random bits. Implemented as SPEC: bits are fixed per fixture (reproducible from the recorded seed) but not a repeating pattern. Report wording: "a fixed, seeded pseudo-random bit sequence". | A repeating pattern would not model an encrypted payload; both documents agree it is fixed and recorded. |
| D2 | `blackglass/eval/__main__.py` created by Oğuz (did not exist). It imports `blackglass.eval.eN` lazily and prints the owner when a module is missing. | SPEC §1: create only if missing. |
| D3 | `pytest.ini` added at repo root (pythonpath + testpaths). | Repo had no test config. |
| D4 | E4 `results/e4/**/figures/*.png` are **not** git-ignored. | Needed for the report/slides; small files. Change if the team prefers. |

| D5 | Split freeze allocates groups **per template_type** by largest remainder of 70/15/15, then moves groups so every type with ≥ 3 groups has ≥ 1 val and ≥ 1 test group. Shuffle uses `random.Random(seed)` over sorted group ids, so it is independent of manifest row order. | SPEC §2.3 stratification. |
| D6 | `--assign-new` maps a group to a split with `sha256(f"{group}:{seed}")` → [0,1) against the ratios (not stratified). Existing groups never move. | SPEC §2.3. |
| D7 | A `data/raw/supplementary.csv` entry wins over file-name parsing for files it lists inside `data/raw/photos/`. A capture group with conflicting template types is an error at freeze. | Avoids double-counting / ambiguous strata. |
| D8 | `fixtures build --kinds screenshot` and `--limit N` exist only for pipeline dry-runs before real photos exist. Any such run sets `dry_run=True` on every row of `manifests/e4_fixtures.csv` and prints "DRY-RUN (not reportable)". Real E4 fixtures: `--kinds photo` (default), no `--limit`. | SPEC §8 phase 2 asks for a dry run on template screenshots. |
| D9 | `e4_fixtures.csv` has two extra columns beyond SPEC §3: `max_side` (so `verify` can rebuild the exact cover) and `dry_run`. `verify` also checks the PNG's sha256 against the manifest. | Re-verification from disk needs the cover recipe. |
| D10 | `manifest build` warns when a photo's EXIF still holds GPS latitude/longitude (`--strict` makes it an error). The row is kept; remove the location before sharing photos. Team: set phone camera location to "Never" before shooting. | First team photos (iPhone) carried GPS; the project is about privacy. |
| D11 | `e4 --split val` runs without a threshold if `configs/e4_threshold.json` is absent (scores, ROC-AUC, paired analysis, 3 figures). With a threshold it also writes confusion matrices + `near_threshold.png`. An explicitly passed `--threshold-file` that is missing is an error. | SPEC §5.1. |
| D12 | E4 output is non-reportable (`reportable: false`, tag in scorer string and every figure title) if the scorer is `reference` **or** any scored fixture has `dry_run=True`. A threshold file may name the reference scorer as `reference`. | SPEC §5.2; prevents dry-run numbers reaching the report. |
| D13 | Undefined metrics (e.g. recall with 0 stego fixtures, ROC-AUC with one class) are JSON `null`. Unverified / unavailable fixtures stay in `per_image_scores.csv` with empty score/prediction. | SPEC §5.1. |

## 5b. Data workflow (manifest + split)

```powershell
python -m blackglass.data.manifest build --strict      # rebuild after adding photos; split column is reset
python -m blackglass.data.split freeze --version v1 --seed 42   # ONCE, when photo collection is complete (end of Week 2)
python -m blackglass.data.split apply --version v1 --assign-new # after every later rebuild
python -m blackglass.data.split check                  # leakage check
```
`manifest build` always writes an empty `split` column, so run `split apply` after every rebuild.
`split_v1.json` is the frozen record; it is committed and never edited by hand.

## 6. Open items / blocked

- No team photos yet → manifest/split are developed and tested on synthetic images and template
  screenshots only. No real numbers exist.
- `blackglass/steganalysis/score.py` (Çağlar) not present → E4 final run blocked; `--scorer real` exits with a clear error. Dry-run only (`--scorer reference`).
- Dry-run note: template screenshots are flat synthetic graphics, so clean and LSB scores separate perfectly there. Real photos are noisier; expect overlap, especially at 0.10.
- Other members' pins missing from `requirements.txt` (see §1).
