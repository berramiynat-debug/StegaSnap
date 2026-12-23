# OCR preprocessing, E2 and the E4 statistical score (Çağlar)

The numbers below come from the archived [validation](e2-validation/) and [test](e2-test/) runs.

## 4.1 DIP: OCR preprocessing (switchable, cumulative)

Each detected region, or the full image for screenshots, is cropped from the canonical EXIF-oriented RGB image. Three steps can then be added in a fixed order:

1. **Grayscale conversion and bicubic upscaling.**
   - What it does: converts the crop with OpenCV `cvtColor(RGB2GRAY)`, which uses the BT.601 luma weights, then resizes it with `INTER_CUBIC` by a factor of 2.0.
   - Why it was chosen: Upscaling increases the sampled height of small letters in photographs of distant screens.
   - Geometry: the actual per-axis scale factors (output size / input size) are stored. Every word box is mapped back through these factors and the crop offset, then floored or ceiled and clipped once.
2. **CLAHE** (Zuiderveld, 1994).
   - What it does: contrast-limited adaptive histogram equalisation with clip limit 1.0 and a 4 × 4 tile grid.
   - Why it was chosen: it raises local contrast under uneven lighting, such as screen glare or shadows on paper, without the noise amplification of global equalisation.
3. **Adaptive Gaussian thresholding.**
   - What it does: each pixel is compared with a Gaussian-weighted mean of its 31 × 31 neighbourhood minus 15. This produces a binary text/background image under locally varying backgrounds.
   - Tiny-crop policy: the block is reduced to the largest odd value that does not exceed the crop's shorter side, and never below 3. Crops shorter than 3 px skip this step.

**Parameter selection.** CLAHE (clip, tile) and threshold (block, C) were selected on validation lines only.
- Target lines are identified as `<template_id>/L<line_id:02d>` with the template's own line id (D-G2-2), so the same line is compared across all four modes and across members' files.
- Stage 1 grid: clip ∈ {1, 2, 3, 4}, tile ∈ {4, 8, 16}, scored by the `clahe` mode.
- Stage 2 grid: block ∈ {15, 21, 31, 41, 51}, C ∈ {2, 5, 10, 15}, with the CLAHE values fixed, scored by the `adaptive` mode.
- Objective: lowest mean CER. Ties go to the lowest median CER, then to the earliest grid entry.
- The selected values are frozen in `configs/validation-selected/ocr_preprocessing.json` before any test run. No mode is chosen per test image.

## 4.2 AI/ML: OCR engine

**Engine.** Tesseract 5.4.0.20240606 (Smith, 2007), called through pytesseract.
- LSTM engine (`--oem 1`).
- Languages `tur+eng`, because the fictional templates contain Turkish characters.
- Page segmentation `--psm 3` for regions and `--psm 7` for the single-line crops in E2.

**Pretrained models.** The `tessdata` LSTM models are used as distributed. No OCR training is done.

**Output policy.**
- Word confidences are on Tesseract's 0–100 scale.
- Entries with negative confidence (layout rows) or empty text are discarded.
- Lines are grouped by Tesseract's block/paragraph/line identifiers.

**Failure handling.** A failed OCR call is reported as unavailable, never as an empty reading.

## E2 protocol and metric

**Lines evaluated.**
- The same annotated target-line boxes are used for all modes, not detector boxes. Each box is padded by 4 px.
- They come from the val/test splits: 211/191 photo lines and 38/38 screenshot lines.
- Lines marked `illegible` are excluded from CER but counted in coverage (13 validation, 33 test).

**Normalisation.** Reference and OCR text are both normalised: Unicode NFC, case-sensitive, whitespace collapsed, punctuation kept.

**Metric.** CER = (S + D + I) / N_ref, using the Levenshtein distance. CER can exceed 1, and an empty successful OCR output scores 1.

**Reported values.**
- Mean and median per-line CER for each mode on the paired cohort, meaning lines that were read successfully in all four modes.
- Coverage and the number of unavailable lines.
- Character-weighted CER, reported separately.
- The per-line change relative to raw.

### Test results

| Mode | Paired n | Mean CER | Median CER | Character-weighted CER | Worse than raw | Unavailable |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 229 | 29.20% | 0% | 42.53% | — | 0 |
| Grayscale ×2 | 229 | 28.50% | 0% | 38.19% | 36 | 0 |
| + CLAHE | 229 | 29.08% | 0% | 38.37% | 42 | 0 |
| + Adaptive | 229 | 61.48% | 76.92% | 68.76% | 142 | 0 |

On photo_1d3f74857678, employee_badge_008/L02, raw recognized “Akver Erdoğan”.
Scaling lost the breve (“Akver Erdogan”), CLAHE restored it and adaptive returned
an empty string. [Paired observations](e2-test/per_sample.csv) and [figure](e2-test/figures/examples_before_after.png).

## E4 statistical score

The [archived test](../oguz/e4_results/metrics_test.json) verified 72 fixtures. At the
frozen cutoff, 0/24 clean controls, 4/24 low-rate and 14/24 high-rate variants
were flagged. The 30 missed positives limit the use of the preview.

**Background.** LSB replacement moves sample values only within their even/odd pair (2k ↔ 2k+1). Embedding therefore pulls the two counts of each pair towards each other. This is the observation behind the pairs-of-values chi-square attack (Westfeld & Pfitzmann, 2000); see also Fridrich, Goljan and Du (2001).

**Score.** We use a simple, threshold-based variant:

> s = (1/3) Σ_c Σ_{k=0}^{127} |h_c(2k) − h_c(2k+1)| / (H·W)

- h_c is the 256-bin histogram of channel c of the decoded original 8-bit RGB PNG.
- The range is [0, 1]. A lower score is the tested signal.

**Accepted inputs.**
- Only PNGs with IHDR bit depth 8 and colour type 2, with no `tRNS` and no animation.
- Any other input is reported as "unavailable", never as clean.
- No metadata or file size is used.

**Threshold.**
- One threshold t is chosen on the validation fixtures: each clean cover once, against both embedding rates pooled.
- Rule: maximise balanced accuracy, flagging an image when s ≤ t.
- Candidates are the unique validation scores plus one value below the minimum. Ties go to the lowest t.
- t is frozen with the fixture manifest hash and code revision, and reused unchanged for the pooled and per-rate test comparisons.
- Frozen value (validation only, 2026-12-20, code `7626e19`): t = 0.028731875949435767 from 24 val covers × {clean, 0.10, 0.50}; validation balanced accuracy 0.719 pooled (0.583 at 0.10, 0.854 at 0.50). These are selection-set numbers, not results; test numbers come only from E4.

**Limitations to state in the report.**
- The score only moves if the cover's pair counts are imbalanced to begin with. Smooth or noisy histograms are already near-balanced: clean scores are low and embedding barely changes them. This is shown in the unit test `test_balanced_cover_limits_signal`. LANCZOS downscaling of covers smooths histograms, so overlap, especially at 0.10 bits per channel value, is expected.
- The flag applies only to this synthetic LSB-replacement protocol. It is not a general hidden-data detector. In particular it does not cover LSB matching (±1 embedding), which preserves the pair structure, or JPEG-domain methods.
- Both error types are possible. No false positives occurred among these 24 clean controls.

**UI wording.** For a calibrated, supported input the preview shows exactly "LSB signal flagged" or "No LSB signal flagged". Otherwise it says "not calibrated", "unavailable" or "error".

## References

- Fridrich, J., Goljan, M., & Du, R. (2001). Reliable detection of LSB steganography in color and grayscale images. In *Proceedings of the 2001 Workshop on Multimedia and Security: New Challenges* (pp. 27–30). ACM. https://doi.org/10.1145/1232454.1232466
- Smith, R. (2007). An overview of the Tesseract OCR engine. In *Ninth International Conference on Document Analysis and Recognition (ICDAR 2007)* (Vol. 2, pp. 629–633). IEEE. https://doi.org/10.1109/ICDAR.2007.4376991
- Westfeld, A., & Pfitzmann, A. (2000). Attacks on steganographic systems. In A. Pfitzmann (Ed.), *Information Hiding* (Lecture Notes in Computer Science, Vol. 1768, pp. 61–76). Springer. https://doi.org/10.1007/10719724_5
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics Gems IV* (pp. 474–485). Academic Press.
- Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*, 25(11), 120–125.
- Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8), 707–710.

Software licences: Tesseract (Apache-2.0), pytesseract (Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), Pillow (MIT-CMU).
