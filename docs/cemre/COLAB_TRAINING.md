# BLACKGLASS – YOLO11n Training & E1 Workflow (Cemre)

Owner: Cemre (`https://github.com/cemrekarabulut`)  
Reference: `docs/BLACKGLASS_Project_Proposal_COMP4360_v6.pdf` (§3.2, §5, §6)

---

## 1. Prerequisites (after team photos & split are frozen)

1. All team photos are in `data/raw/photos/` and `manifests/split_v1.json` is frozen by Oğuz.
2. YOLO `.txt` bounding-box labels are in `data/labels/<photo_stem>.txt` (`0: screen`, `1: paper_document`).
3. Validate labels (QA):
   ```powershell
   python -m blackglass.eval e1 --check-labels
   ```
4. Build the Ultralytics YOLO directory layout (`data/yolo_dataset/`):
   ```powershell
   python -m blackglass.detection.dataset --overwrite
   ```
   The builder exports HEIC photos as EXIF-oriented RGB PNGs and records the source and
   derived paths and SHA-256 hashes in `dataset_info.json`. Labels keep the same stems.

---

## 2. Fine-tune YOLO11n on Colab GPU

Per Proposal §3.2:
- Base model: `yolo11n.pt` (COCO-pretrained)
- Classes: `screen`, `paper_document`
- Loss: Standard Ultralytics detection loss (`CIoU`, `BCE`, `DFL`)
- Early stopping: `patience=20` on validation split (`configs/yolo_train.yaml`)

In Google Colab (with GPU runtime enabled):

```bash
python -m pip install -r requirements.txt
python -m blackglass.detection.train_yolo train --config configs/yolo_train.yaml --device 0
```

Copy the resulting `runs/detect/blackglass_yolo11n/weights/best.pt` to:
```
weights/yolo11n_blackglass.pt
```
(Note: `weights/` should not be committed if large; record the versioned download link in `README.md` per Proposal §6/§9.)
The requirements pin the official `ultralytics-opencv-headless` distribution. It exposes the
`ultralytics` Python module and uses the team's `opencv-python-headless` package.

---

## 3. Select Confidence Threshold on Validation Split (CPU)

The published E1 threshold is already frozen. For a new training run, use a separate
output path. The selector refuses to overwrite an existing record. Relative weights,
labels and output paths resolve under `--root`. Keep the original split and manifest.

```powershell
python -m blackglass.detection.train_yolo select-threshold --weights weights/yolo11n_blackglass.pt --out outputs/e1/candidate/yolo_threshold.json
```
This sweeps confidence thresholds on `val` photos and writes a candidate. E1, UI and E3
use the approved file `configs/validation-selected/yolo_threshold.json`. Each class contributes
`2*TP / (2*TP + FP + FN)` to macro F1 unless the denominator is zero. Selection ranks
unrounded macro F1, overall precision and confidence in descending order. Only the
reported metrics are rounded.

---

## 4. Run E1 Evaluation (Classical vs YOLO11n on CPU)

```powershell
# Validation run
python -m blackglass.eval e1 --split val --config configs/validation-selected/yolo_threshold.json --classical-config configs/validation-selected/classical_detection.json

```

The [official test](e1-test/README.md) is complete. Its [record](e1-test/run_manifest.json)
contains the command. Use the validation command above for compatibility checks.
For test, each enabled detector needs `selected_on=val` and the current `manifest_sha256`.
YOLO requires numeric `conf` in [0, 1] and a matching `weights_sha256`. Classical detection
requires the resolved `params` and their canonical `config_sha256`. E1 also verifies the
split and validation label hashes when supplied by Deniz's tuner. A failed check prints
`E1 BLOCKED` and exits with code 2 before scoring.

Run test separately. E1 rejects `--split all` when the manifest includes test photos and
rejects manual `--conf` on test. `--out` sets the base directory for split and run subdirectories.

Outputs under `outputs/e1/<split>/<UTC>_<git SHA>/`:
- `metrics.json` (overall & per-class Precision, Recall, mean IoU at `IoU >= 0.5`)
- `per_sample.csv` (includes capture owner), `per_owner.csv`, `per_class.csv`, `matches.csv`, and `run_manifest.json`
- `figures/detector_comparison.png`
- `figures/overlays/*.png` (qualitative overlays prioritizing miss / false-alarm cases)

## 5. Reading E1 results

`metrics.json` stores the same per-owner results under `detectors.<backend>.by_owner`.
Each row pools TP, FP and FN over that owner's successfully evaluated photos. Mean
IoU uses all matched pairs. Compare coverage and errors alongside precision, recall
and F1. Undefined metrics are null in JSON and blank in CSV. The owner breakdown
is descriptive and does not affect threshold selection.

The [20 December audit](https://github.com/berramiynat-debug/StegaSnap/blob/5b9f364812b1782becd16cd7cc4bd638983a56cd/docs/reviews/2026-12-20_caglar_data_audit.md)
found 20 similar pairs across split boundaries (64-bit dHash distance ≤ 10).
For example, Cemre's hr_table_005 (train) and profile_settings_007 (val) share the
same device and setting. Split v1 separates templates but devices and backgrounds
recur. Performance on unfamiliar devices and scenes remains unmeasured.

Split v1 has 12 printed-paper photos in train, four in validation and zero in test.
An invoice on a laptop counts as a screen. Report `paper_document` test performance
as **not evaluated (zero ground-truth instances)**. Count any false alarms separately.
Overall test scores cannot demonstrate detection of printed documents.
