# BLACKGLASS – Annotation Guide & QA Protocol

Owner: Cemre (`https://github.com/cemrekarabulut`)  
Reference: `docs/BLACKGLASS_Project_Proposal_COMP4360_v6.pdf` (§2, §3.2, §3.7, §4, §6)

---

## 1. Scope & Classes

All team photos (`kind=photo`) are annotated with bounding boxes in **YOLO format** using **CVAT** or **Label Studio**.  
Screenshots (`kind=screenshot`) are treated as a single full-image `screen` region in the application and are **excluded from E1** detection training and evaluation.

| Class ID | Class Name | Description |
|---:|---|---|
| `0` | `screen` | Any digital display showing a template (laptop, external monitor, tablet, or phone screen). |
| `1` | `paper_document` | Any printed paper template (`student_form`, `invoice`, or cut-out `employee_badge`). |

Classify the visible medium. A laptop displaying an invoice, form or badge gets one
`screen` box. The document shown inside it gets no extra box. Exclude switched-off
background TVs and monitors, including those in Deniz's 03 shots. A separate active
display showing a target template gets its own box.

---

## 2. Bounding-Box Rules (BG-C1 Canonical Geometry)

1. **Tight enclosure:** Draw the axis-aligned bounding box tightly around the entire visible **screen display/bezel** (for `screen`) or the entire **paper sheet / badge** (for `paper_document`).
2. **Canonical integer coordinates:** After conversion from normalized YOLO `(cx, cy, w, h)` to pixel space on the EXIF-transposed image (`W, H`), lower edges `(x1, y1)` use `floor`, upper edges `(x2, y2)` use `ceil`, clipped once to `[0, W] x [0, H]` with half-open bounds `0 <= x1 < x2 <= W` and `0 <= y1 < y2 <= H`.
3. **Perspective / angled shots (30–45°):** Enclose all four corners of the tilted screen or sheet tightly without cutting off corners.
4. **Curled or partially occluded paper/screens:** Include the full visible extent of the target. If a corner is slightly curled, cover the outermost visible paper boundary. If occluded by a hand/object, cover the full visible silhouette without guessing hidden areas.
5. **Cropped / partially cut-off objects:** If a screen or sheet accidentally touches the frame edge (to be avoided during capture), annotate only the visible portion clipped to `[0, W] x [0, H]`.
6. **Distant shots (~1/3 of frame):** Annotate tightly around the screen or paper only—do **not** include surrounding desk, keyboard, or carpet.
7. **Reflections / low light:** Include the visible bezel. When darkness hides the bezel, follow the illuminated panel only. Do not infer a hidden edge. Keep the keyboard and stand outside the box.
8. **Nested displays (e.g., phone screen inside a laptop photo):** Annotate each clearly visible target screen separately with `screen` (`0`); do **not** invent labels for UI elements inside a screenshot.
9. **Multiple objects:** Annotate each visible screen or paper template separately with its corresponding class.
10. **Coordinate & format standard (YOLO `.txt`):**
    - One `.txt` file per image, matching the image stem (e.g. `invoice_006__cemre__02.txt`).
    - One object per line: `<class_id> <x_center> <y_center> <width> <height>`, normalized to `[0.0, 1.0]` relative to EXIF-transposed image width and height.
    - Empty `.txt` files are permitted **only** if intentionally verified to contain no target `screen` or `paper_document`.

### Automated QA Command
```powershell
python -m blackglass.detection.labels --labels-dir data/labels --photos-dir data/raw/photos --manifest manifests/dataset_manifest.csv
# or via E1 CLI:
python -m blackglass.eval e1 --check-labels --labels-dir data/labels --manifest manifests/dataset_manifest.csv
# Optional review of one member's labels
python -m blackglass.eval e1 --check-labels --member cemre
```
Full QA compares all `kind=photo` stems in the manifest with the label files across every
split. It works without the raw photos. Missing and orphan labels fail the check.
The JSON report includes `scope`, `member`, `n_expected`, `n_label_files`, `n_missing`,
`missing_stems`, `n_orphan` and `orphan_stems`. With 172 photos and only 36 matching labels,
the command reports 136 missing labels and exits with code 1.

`--member` limits label checks to the selected member's manifest stems and reports
`scope=member`. Files outside that scope are ignored. Use full QA before training to catch
all missing and orphan labels. Both modes validate class IDs, finite coordinates, bounds,
box sizes and duplicate boxes. Duplicate SHA-256 and capture-group leakage checks always
cover the full manifest.

---

## 3. Validation & Test Target-Line Annotation (Shared Work)

Use `<template_id>/L<line_id:02d>` with the original template line ID (D-G2-2).
For example, the first sensitive line on employee_badge_008 is `employee_badge_008/L02`.
Check each transcription against the photo and record the human reviewer in `verified_by`.
Keep unreadable lines with `status=illegible` and empty `reference_text`.

Per Proposal §4 & §6:
- **All photos:** Label `screen` and `paper_document` bounding boxes.
- **Validation and test photos:** Additionally label and transcribe each sensitive target text line for E2 and E3. Use `data/templates/ground_truth/<template_id>.json` to locate the intended lines. Never fill unreadable text from the template.

---

## 4. Quality Assurance (QA) Protocol

Per Proposal §6 (*Shared work*):
> *"Everyone captures and annotates a similar share of photos and transcribes their validation/test target lines. Cemre and one other member review an annotation sample from each person."*

### Per-Member Sample Review Checklist
For each team member (`Oğuz`, `Berra`, `Cemre`, `Çağlar`, `Deniz`), Cemre + 1 reviewer inspect a random sample (at least 4 photos, covering both `screen` and `paper_document` and varying conditions):

- [ ] **Class ID accuracy:** `0` used only for `screen`, `1` used only for `paper_document`.
- [ ] **Tightness:** Box edges hug the screen/paper boundary (no excessive desk/background padding, no clipped corners).
- [ ] **EXIF orientation consistency:** Coordinates match the EXIF-transposed orientation (`ImageOps.exif_transpose`), not raw rotated sensor pixels.
- [ ] **Format validity:** Values are finite floats in `[0.0, 1.0]`, `width > 0`, `height > 0`, valid class IDs `{0, 1}`.
- [ ] **Privacy check:** No real personal data (faces, real IDs, real emails, GPS EXIF) in the frame.
- [ ] **Capture-group integrity:** Annotations are not leaked across splits; split assignment follows `manifests/split_v1.json`.

### Automated Label Validation
Use `python -m blackglass.eval e1 --check-labels` (or `blackglass.detection.labels.validate_yolo_label_file`) to verify label syntax, class IDs, and `[0, 1]` bounds before training YOLO11n.
