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

```powershell
python -m blackglass.detection.train_yolo select-threshold --weights weights/yolo11n_blackglass.pt
```
This sweeps confidence thresholds on `val` photos and writes
`configs/validation-selected/yolo_threshold.json`.

---

## 4. Run E1 Evaluation (Classical vs YOLO11n on CPU)

```powershell
# Validation run
python -m blackglass.eval e1 --split val --conf <VAL_CONF>

# Final test run (once Deniz's detector and both frozen validation files are available)
python -m blackglass.eval e1 --split test --config configs/validation-selected/yolo_threshold.json --classical-config configs/validation-selected/classical_detection.json
```

Each test backend needs its own config with `selected_on` set to `val`. `--conf` is available
for development runs. `--out` sets the base directory for the split and run subdirectories.

Outputs under `outputs/e1/<split>/<UTC>_<git SHA>/`:
- `metrics.json` (overall & per-class Precision, Recall, mean IoU at `IoU >= 0.5`)
- `per_sample.csv`, `per_class.csv`, `matches.csv`, and `run_manifest.json`
- `figures/detector_comparison.png`
- `figures/overlays/*.png` (qualitative overlays prioritizing miss / false-alarm cases)
