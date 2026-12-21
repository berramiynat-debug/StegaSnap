# Redaction and residual readability

Report contribution for RQ3 · Berra · BG-C1/1 · 20 December 2026

## 4.1 Digital image processing

The user selects detected regions, OCR lines or manual rectangles on a single upload. We map display coordinates back to the orientation-corrected RGB raster using the inverse scale, padding and crop origin. We round lower edges down and upper edges up. For a box [x₁,x₂) × [y₁,y₂), a nonnegative integer margin m produces [x₁−m,x₂+m) × [y₁−m,y₂+m), intersected with the raster. This is binary dilation by a square of side 2m+1. We take the union once and assign one opaque RGB value to each selected pixel in a copy. Overlap counts once. A larger margin can cover stray strokes and can also remove adjacent information. We measure this cost as the increase in union area in pixels.

The export starts from this RGB array. We encode a fresh eight-bit truecolour PNG, check the signature, chunk lengths, order and CRCs, accept only IHDR, IDAT and IEND, require the file to end at IEND, and compare the decoded raster with the masked array (World Wide Web Consortium, 2025). This excludes source metadata and previews from the export. The original remains unchanged. Visible content outside the mask and information inferred from context can still reveal private details.

## 4.2 Recognition and selection

We use the shared Tesseract 5 wrapper (see Smith, 2007 for the OCR engine). The interactive check compares the export with available original OCR. A missing baseline, partial observation or engine failure requires review. In the experiment, human-verified fictional text supplies the reference independently of the runtime OCR.

## Experimental setup and analysis plan

E2 and E3 require one reviewed record for each target line in every photo and designated screenshot in the manifest split. A line with multiple sensitive fields counts once. We check the original template line number, image hash and box bounds. Screenshots retain the original dimensions and each box must overlap its template line by positive area. Camera perspective changes the coordinates of photos. We count reviewed illegible lines in the coverage report and exclude them from OCR scoring. Both experiments use page segmentation mode 7 for individual lines. E2 freezes its crop padding during validation. E3 expands the reference crops and masks by the E3 margin alone.

Policy `bg-c1-e3/1` awaits team confirmation. Each eligible line enters four paired conditions formed by crossing annotated or pipeline boxes with raw or cumulative adaptive preprocessing. For the pipeline we select all returned lines in the primary detector's regions, or in a full-image region for designated screenshots. No target annotation guides the pipeline. A missed selection leaves those pixels unchanged unless another box covers them. This automated strategy may conceal more content than a person would choose.

In each condition we compare the identical expanded reference crop before masking and after decoding the PNG. We also read both full images. Text is case-sensitive, normalized to Unicode NFC with whitespace collapsed and punctuation retained. A line is readable when crop character error rate (Levenshtein edit distance divided by reference length) is at most 0.2 or an exact reference token occurs anywhere in the full-image OCR. Tokens are separated by whitespace. A common token elsewhere can make the rule positive even with complete local coverage.

### B-1 diagnostic pending D-G0-15

The full-page OCR already returns canonical word boxes. A word belongs to the crop when their half-open rectangles share positive area. Contact along an edge alone places the word outside. The same token can occur in both locations. We retain the original full-page token test and record the following evidence for each target before and after masking.

| Field | Interpretation |
|---|---|
| `matched_tokens`, `full_match` | Exact matches anywhere in the full-page text |
| `regional_tokens`, `regional_match` | Matching words intersecting the expanded target |
| `outside_tokens`, `outside_match` | Matching words elsewhere, including mixed cases |
| `outside_only` | At least one match outside and none inside |
| `mixed_match` | Matching words both inside and outside |
| `repeated`, `ambiguous` | Repetition on the page, then repetition on the page or in the references |
| `collision` | Review flag for ambiguity or an outside match |
| `regional_readable` | Crop CER ≤ 0.2 or a regional match, subject to complete evidence |

For example, masking `T.C. No: 12345` can leave one `No:` in `Personel No: 123`. With an empty successful crop reading the CER is 1.0. This gives a primary positive and a regional negative even though `repeated` is false. Missing or inconsistent word locations leave the spatial flags unknown. An OCR error leaves readability unknown.

The per-condition summary counts matches across all targets for each phase. The candidate `regional_rate` uses its own regionally readable baseline and is unavailable with incomplete observations or an empty baseline. Since the two baselines can differ, `residual_from_outside_only` counts primary residuals explained solely by outside words on the **primary** baseline. A difference between the two rates alone cannot give that count. These diagnostics have no role in tuning, primary completeness or the primary plot. Runtime verification uses the supplied selection box, since it receives no experiment margin. Its primary warning is unchanged.

### Primary analysis

For each condition let B count initially readable lines, R count those still readable, and U count initially readable lines with unavailable post-mask observations. We report R/B for complete observations with B positive. If data are incomplete we show bounds R/B to (R+U)/B conditional on known baseline readability, and count unknown baselines separately. Zero B has no rate. We report unreadable baselines, illegible exclusions, misses, collisions, kind counts, coverage, area and errors. The proposed validation objective minimizes mean residual share across four conditions, then total additional masked area, then margin. A test run uses the frozen margin and settings.

## Results and limitations

### Camera angle and collateral masking

The axis-aligned rectangle around an oblique text line can contain letters from adjacent lines. In E2 those letters may cause extra OCR insertions. In E3 the annotated strategy fills the entire rectangle, so even a zero-margin mask can remove adjacent text. Measuring the area added by the margin alone misses this loss. The pipeline uses its own detected lines and may produce different overlaps.

We counted a target once when its unexpanded rectangle shared positive area with at least one other target rectangle in the same image. Touching edges do not count. The [annotation audit](QA_2026-12-20.md) found the following counts before any OCR evaluation.

| Annotation set | Boxes intersecting another target | Scope |
|---|---:|---|
| Çağlar, all | 51/72 (70.8%) | Validation and test, including 13 illegible rows |
| Çağlar, verified only | 38/59 (64.4%) | Same files after excluding illegible rows |
| Berra, verified | 10/72 (13.9%) | Four test photos of one email template. All ten occur in shot 02. |

These fractions measure rectangle geometry. Two boxes may overlap only in blank space. Conversely, unannotated text can be lost even when no two target boxes touch. In the oblique `email_view_002__berra__02.jpg`, masking only the sender name `L10` cut into the subject directly below it (`L11`), which has no target box. Masking `L35` also obscured part of the recipient line `L36`. Both examples used the original photo and the redaction routine with zero extra pixels. These inspections establish a failure mode, without estimating its frequency across the dataset or its effect on CER. The primary protocol keeps axis-aligned boxes without rectification.

### Capture conditions

Berra's five active `03` photographs do not consistently meet the intended distant framing of roughly one third of the frame. The suffix records capture order. These shots provide no controlled evidence of distance robustness.

Under [D-G2-3](https://github.com/berramiynat-debug/StegaSnap/blob/00a70853b9787b66fa8826f097a5f2b2354d4b39/docs/decisions.md), split v1 excludes Berra's 20 photos of paper templates shown on a screen. The remaining dataset contains 60 photos taken under the same condition. This inconsistent inclusion limits comparisons between contributors. We label the visible display as `screen`. All 16 photographs of actual printed paper come from a single contributor, with 12 in training, 4 in validation and none in test. E1 cannot estimate test performance on `paper_document`. The E3 test data likewise give no estimate for photographs of printed documents.

### Evaluation status

Official validation and test results are pending the frozen inputs listed in [the handoff](../handoffs/berra.md). The CPU checks use fictional fixtures and carry no dataset-level performance claim. At G3 insert the four rows from the test `condition_summary.csv` with B, R, U, bounds and missingness. Cite the manifest hash and selected validation run. Use the condition plot and one observed failure overlay if available. Check missed regions, uncovered strokes and repeated-token collisions against the per-line file before attributing a cause. Restrict the interpretation to this dataset, backend and Tesseract configuration. Successful OCR verification cannot guarantee privacy.

## Slide copy and offline demonstration

1. **From selection to pixels.** Show a fictional line, a region and a manual rectangle. Explain the margin and highlight the exact union on a separate preview. Keep the original beside the export.
2. **What the download contains.** Download the new PNG and reopen it. Explain that the selected pixels have been replaced. The original file still exists. Show the two OCR modes on the downloaded pixels.
3. **How we check for readable text.** Explain the crop and full-image rule, and why missing OCR needs review. After G3 add the measured four-condition figure with denominators. Avoid a privacy guarantee.

Deniz can use the interactive example in the handoff. For a CPU-only fallback, run the two real-engine fixture tests listed there offline and show the fictional comparison. The demo must label any example margin as illustrative.

## G4 editorial check

The [report draft](REPORT_DRAFT.md) includes text for the joint abstract, discussion and conclusion, with an evidence checklist for the final E1–E4 report. The [21 December integration audit](INTEGRATION_2026-12-21.md) gives current label and transcription coverage and the UI check.

Confirm group name and IDs with the team. Verify at least five pages, title, joint 150–200 word abstract, introduction, §4.1 DIP, §4.2 AI/ML, experimental setup, results, joint discussion, conclusion and future work, and APA references. Reconcile E1–E4 numbers with each owner's manifests, denominators and plots. Preserve the reported precision and unavailable values. Check screen and paper_document labels, figure and table numbering, cross-references, licences, slide consistency and CPU rehearsal before Oğuz packages the archive.

## References

Smith, R. (2007). An overview of the Tesseract OCR engine. *Ninth International Conference on Document Analysis and Recognition*, 629–633. https://research.google/pubs/an-overview-of-the-tesseract-ocr-engine/

World Wide Web Consortium. (2025, June 24). *Portable Network Graphics (PNG) specification (Third Edition).* https://www.w3.org/TR/2025/REC-png-3-20250624/
