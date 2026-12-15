# Draft YOLO labels for Çağlar's 20 screen photos — NOT YET HUMAN-VERIFIED

**Status:** draft, proposed by Claude on 2026-12-15 from the photos. **Do not train or evaluate on these** until Çağlar
has confirmed them and the files have been moved to `data/labels/`. The 16 `paper_document` labels were redrawn,
approved by Çağlar on 2026-12-15 and moved to `data/labels/`.

- Format: `docs/cemre/ANNOTATION_GUIDE.md` (Cemre's branch), `0 = screen`, normalised `cx cy w h` on the
  EXIF-oriented image, one box per photo. Cemre's `blackglass.detection.labels` check reports no errors; it checks the
  format only, not whether the boxes are right.
- Drawn on 960×1280 and 1200×1600 copies with the same framing and 3:4 aspect ratio as the Drive originals, so the
  normalised values carry over.
- The box covers the laptop lid including the bezel, without the keyboard. In five dark photos the bezel cannot be
  seen, so the box follows the lit panel: `email_view_004__02`, `hr_table_001__01`, `hr_table_006__01`,
  `profile_settings_003__01`, `profile_settings_008__01`. To be confirmed with Cemre.
- The handwritten sheet on the wall behind the laptop is not labelled, because it is not a template.
