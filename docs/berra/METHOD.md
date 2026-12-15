# Redaction and residual readability

Report contribution for RQ3 · Berra · BG-C1/1 · 15 December 2026

## 4.1 Digital image processing

The user selects detected regions, OCR lines or manual rectangles on a single upload. We map display coordinates back to the orientation-corrected RGB raster using the inverse scale, padding and crop origin. We round lower edges down and upper edges up. For a box [x₁,x₂) × [y₁,y₂), a nonnegative integer margin m produces [x₁−m,x₂+m) × [y₁−m,y₂+m), intersected with the raster. This is binary dilation by a square of side 2m+1. We take the union once and assign one opaque RGB value to each selected pixel in a copy. Overlap counts once. A larger margin can cover stray strokes and can also remove adjacent information. We measure this cost as the increase in union area in pixels.

The export starts from this RGB array. We encode a fresh eight-bit truecolour PNG, check the signature, chunk lengths, order and CRCs, accept only IHDR, IDAT and IEND, require the file to end at IEND, and compare the decoded raster with the masked array (World Wide Web Consortium, 2025). This excludes source metadata and previews from the export. The original remains unchanged. Visible content outside the mask and information inferred from context can still reveal private details.

## 4.2 Recognition and selection

We use the shared Tesseract 5 wrapper (see Smith, 2007 for the OCR engine). The interactive check compares the export with available original OCR. A missing baseline, partial observation or engine failure requires review. In the experiment, human-verified fictional text supplies the reference independently of the runtime OCR.

## Experimental setup and analysis plan

Policy `bg-c1-e3/1` awaits team confirmation. Each eligible line enters four paired conditions formed by crossing annotated or pipeline boxes with raw or cumulative adaptive preprocessing. For the pipeline we select all returned lines in the primary detector's regions, or in a full-image region for designated screenshots. No target annotation guides the pipeline. A missed selection leaves those pixels unchanged unless another box covers them. This automated strategy may conceal more content than a person would choose.

In each condition we compare the identical expanded reference crop before masking and after decoding the PNG. We also read both full images. Text is case-sensitive, normalized to Unicode NFC with whitespace collapsed and punctuation retained. A line is readable when crop character error rate (Levenshtein edit distance divided by reference length) is at most 0.2 or an exact reference token occurs anywhere in the full-image OCR. Tokens are separated by whitespace. A common token elsewhere can make the rule positive even with complete local coverage. We flag repeated matches for inspection and retain the original rule.

For each condition let B count initially readable lines, R count those still readable, and U count initially readable lines with unavailable post-mask observations. We report R/B for complete observations with B positive. If data are incomplete we show bounds R/B to (R+U)/B conditional on known baseline readability, and count unknown baselines separately. Zero B has no rate. We report unreadable baselines, illegible exclusions, misses, collisions, kind counts, coverage, area and errors. The proposed validation objective minimizes mean residual share across four conditions, then total additional masked area, then margin. A test run uses the frozen margin and settings.

## Results and limitations

Official validation and test results are pending the frozen inputs listed in [the handoff](../handoffs/berra.md). The CPU checks use fictional fixtures and carry no dataset-level performance claim. At G3 insert the four rows from the test `condition_summary.csv` with B, R, U, bounds and missingness. Cite the manifest hash and selected validation run. Use the condition plot and one observed failure overlay if available. Check missed regions, uncovered strokes and repeated-token collisions against the per-line file before attributing a cause. Restrict the interpretation to this dataset, backend and Tesseract configuration. Successful OCR verification cannot guarantee privacy.

## Slide copy and offline demonstration

1. **From selection to pixels.** Show a fictional line, a region and a manual rectangle. Explain the margin and highlight the exact union on a separate preview. Keep the original beside the export.
2. **What the download contains.** Download the new PNG and reopen it. Explain that the selected pixels have been replaced. The original file still exists. Show the two OCR modes on the downloaded pixels.
3. **How we check for readable text.** Explain the crop and full-image rule, and why missing OCR needs review. After G3 add the measured four-condition figure with denominators. Avoid a privacy guarantee.

Deniz can use the interactive example in the handoff. For a CPU-only fallback, run the two real-engine fixture tests listed there offline and show the fictional comparison. The demo must label any example margin as illustrative.

## G4 editorial check

Confirm group name and IDs with the team. Verify at least five pages, title, joint 150–200 word abstract, introduction, §4.1 DIP, §4.2 AI/ML, experimental setup, results, joint discussion, conclusion and future work, and APA references. Reconcile E1–E4 numbers with each owner's manifests, denominators and plots. Preserve the reported precision and unavailable values. Check screen and paper_document labels, figure and table numbering, cross-references, licences, slide consistency and CPU rehearsal before Oğuz packages the archive.

## References

Smith, R. (2007). An overview of the Tesseract OCR engine. *Ninth International Conference on Document Analysis and Recognition*, 629–633. https://research.google/pubs/an-overview-of-the-tesseract-ocr-engine/

World Wide Web Consortium. (2025, June 24). *Portable Network Graphics (PNG) specification (Third Edition).* https://www.w3.org/TR/2025/REC-png-3-20250624/
