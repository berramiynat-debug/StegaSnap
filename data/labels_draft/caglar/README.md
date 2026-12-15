# Draft YOLO labels for Çağlar's 36 photos — NOT YET HUMAN-VERIFIED

**Status:** draft, proposed by Claude on 2026-12-15 from the photos. **Do not train or evaluate on these** until Çağlar
has checked every box and the files have been moved to `data/labels/`.

- Format: `docs/cemre/ANNOTATION_GUIDE.md` (Cemre's branch), `0 = screen`, `1 = paper_document`,
  normalised `cx cy w h` on the EXIF-oriented image. One box per photo: 20 screen, 16 paper.
- `python -m blackglass.detection.labels` (Cemre, `a798bc3`) reports `passed`, 36 files, no errors or warnings.
  This checks the format only, not whether the boxes are right.
- Source pixels: 960×1280 and 1200×1600 copies of the photos. The framing matches the Drive originals, and the
  aspect ratio is also 3:4, so the normalised values carry over.

Rules applied where the guide leaves room:

- **Screen:** the laptop lid including the bezel, without the keyboard. In five dark photos the bezel cannot be seen,
  so the box follows the lit panel: `email_view_004__02`, `hr_table_001__01`, `hr_table_006__01`,
  `profile_settings_003__01`, `profile_settings_008__01`. To be confirmed with Cemre.
- **Handwritten sheet on the wall** behind the laptop: not labelled, because it is not a template.
- **`invoice_002__03`:** the lower-left corner of the sheet touches the frame edge; the box covers the visible part.
