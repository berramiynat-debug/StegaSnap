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

---

## 2. Bounding-Box Rules

1. **Tight enclosure:** Draw the axis-aligned bounding box tightly around the entire visible **screen display/bezel** (for `screen`) or the entire **paper sheet / badge** (for `paper_document`).
2. **Perspective / angled shots (30–45°):** Because YOLO uses axis-aligned boxes `[x1, y1, x2, y2]`, enclose all four corners of the tilted screen or sheet tightly without cutting off corners.
3. **Curled or partially occluded paper/screens:** Include the full visible extent of the document/screen. If a corner is slightly curled, cover the outermost visible paper boundary.
4. **Distant shots (~1/3 of frame):** Still annotate tightly around the screen or paper only—do **not** include surrounding desk, keyboard, or carpet.
5. **Reflections / low light:** Annotate the full screen or paper boundary even if part of the surface has glare or dim lighting.
6. **Multiple objects:** If more than one screen or paper template is visible in the frame, annotate each visible target object separately with its corresponding class.
7. **Coordinate & format standard (YOLO `.txt`):**
   - One `.txt` file per image, matching the image stem (e.g. `invoice_006__cemre__02.txt`).
   - One object per line: `<class_id> <x_center> <y_center> <width> <height>`, normalized to `[0.0, 1.0]` relative to EXIF-transposed image width and height.
   - Images with no visible `screen` or `paper_document` (if any) have an empty `.txt` file.

---

## 3. Validation & Test Target-Line Annotation (Shared Work)

Per Proposal §4 & §6:
- **All photos:** Label `screen` and `paper_document` bounding boxes.
- **Validation and test photos:** Additionally label and transcribe each sensitive target text line (for E2 OCR and E3 Redaction). Template ground-truth text lines live in `data/templates/ground_truth/<template_id>.json` (`lines[].text` and `lines[].targets[]`), which can be reused directly for transcription since the fictional text matches the photographed template.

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
