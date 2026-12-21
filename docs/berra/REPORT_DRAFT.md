# BLACKGLASS · Image Privacy Review Before Publication

COMP 4360 · Draft for joint editing · 21 December 2026

## Abstract

A photograph of a desk can expose names, addresses and identifiers on a screen or sheet of paper. BLACKGLASS helps a reviewer locate text, select what to hide and inspect a new PNG before sharing it. The local application combines object detection, optical character recognition (OCR), opaque pixel replacement and OCR on the exported image. Our dataset contains 172 camera photographs and 24 screenshots of fictional documents. We keep capture groups within a single partition and select experiment settings on validation data. YOLO11n matched all 24 annotated test screens, while the classical detector matched nine. Across 229 paired test lines, grayscale conversion and twofold scaling reduced mean character error rate from 29.20% to 28.50%, while cumulative adaptive thresholding raised it to 61.48%. The redaction evaluation compares annotated boxes with automatic OCR selections. Full-frame adaptive OCR reached its time limit on validation, leaving the official redaction outcome pending. The separate PNG experiment flagged 18 of 48 images with synthetic least significant bit replacement and zero of 24 clean images. The test photo split contains no physical paper documents, and repeated text outside a masked region can trigger a verification warning.

## Data, application and experimental controls

The 172 photographs came from 43 capture groups and include 124 training, 24 validation and 24 test photos. The team generated 48 fictional templates, covering three screen layouts and three paper layouts with eight variants each. The 24 generated screenshots retain the underlying template text and geometry. The OCR and redaction cohorts each designate three of these screenshots alongside 24 camera photos per evaluation split. The photo labels refer to the visible surface, so a printed form shown on a laptop is labelled as a screen. Physical paper support was 12 training photos, four validation photos and zero test photos. EXIF orientation is applied before comparing pixels with boxes. Ground truth, group allocation, target annotations and the relevant validation records are bound to the runs by content hashes.

The local Gradio application uses a detected region for a photo and the whole image for a screenshot. The reviewer chooses a line, a region or a manually drawn rectangle. BLACKGLASS clips the selection to the image, replaces pixels within the mask with an opaque colour and writes a new RGB PNG. Verification reopens this PNG and runs OCR on the exported pixels. The independent PNG histogram check scores the original upload when its format is supported.

## E1 · Region detection

The CPU classical baseline converts the image to grayscale, blurs it, detects edges with Canny and connects nearby edges with morphological closing. It extracts convex quadrilaterals and uses HSV statistics to classify the visible surface. It can localize a rectangular screen closely when its corners are distinct. Glare, an oblique view or an edge cropped out of the frame can prevent a suitable quadrilateral from being found. The baseline configuration was chosen from 28 candidates on validation data.

The learned detector fine-tunes a COCO-pretrained YOLO11n checkpoint for screen and paper-document classes. The documented training run used a Windows laptop with an NVIDIA RTX 3060 Laptop GPU, 640-pixel inputs, a batch size of 16, seed 42 and 100 epochs. Confidence was selected from 12 validation candidates by class-macro F1, precision and higher confidence, in that order. The selected confidence was 0.70 and non-maximum suppression used IoU 0.50. The test compared both frozen detectors on the same images. A prediction matched at most one annotation of the same class at IoU ≥ 0.50.

| Detector | TP | FP | FN | Precision | Recall | Pooled F1 | Matched mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classical DIP | 9 | 6 | 15 | 0.6000 | 0.3750 | 0.4615 | 0.7856 |
| YOLO11n | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9654 |

On these photographs, YOLO11n matched 24 of 24 screens and the classical baseline matched 9 of 24. The classical detector emitted no box on nine images. On six more, it returned a box that failed to match, including one prediction of the wrong class. Mean IoU is conditional on a match and therefore uses different denominators for the two detectors. Printed-document recall is undefined on this test split.

## E2 · OCR preprocessing and character error rate

E2 reads human-verified line crops with four cumulative modes. The raw RGB crop is the reference condition. The next mode converts to grayscale and scales by 2× with bicubic interpolation. CLAHE then improves local contrast, and the fourth mode adds adaptive Gaussian thresholding. Tesseract 5.4.0.20240606 reads the crops with Turkish and English language data, OEM 1 and line PSM 7. A 4 px padding surrounds each annotation. Character error rate (CER) divides substitutions, deletions and insertions by the length of the normalized reference. Normalization applies NFC and collapses whitespace.

Validation used 249 verified lines and excluded 13 illegible annotations. The two-stage search minimized the mean CER of CLAHE, then the mean CER of the adaptive stage with CLAHE parameters held fixed. The selected values were CLAHE clip 1.0 with a 4 × 4 grid, followed by adaptive block 31 and C = 15. Test applied those same parameter values. Of 262 annotated test lines, 33 were illegible. The remaining 229 lines had a comparable OCR result in every mode, comprising 191 photo lines and 38 screenshot lines. OCR had no unavailable calls on this paired cohort.

| Preprocessing | Validation mean CER | Test mean CER | Test median CER | Test lines worse than raw |
|---|---:|---:|---:|---:|
| Raw | 35.81% | 29.20% | 0.00% | — |
| Grayscale + 2× | 35.79% | 28.50% | 0.00% | 36 |
| + CLAHE | 36.50% | 29.08% | 0.00% | 42 |
| + Adaptive threshold | 52.70% | 61.48% | 76.92% | 142 |

Grayscale plus 2× scaling had the lowest mean CER among the four test modes, improving on raw OCR by about 0.70 percentage points. Its 36 regressions show that the mean improvement did not hold for every line. The adaptive mode had the largest mean and median error. The fixed preprocessing modes therefore remain visible as separate conditions when evaluating redaction.

## E3 · Residual readability after redaction

E3 measures how much initially readable target text remains readable after masking and exporting to PNG. The four paired conditions cross annotated boxes and automatic OCR selections with raw and cumulative adaptive preprocessing. All conditions use the same reviewed target lines. We count illegible annotations in cohort coverage and exclude them from readability scoring. The [E3 method](METHOD.md#experimental-setup-and-analysis-plan) defines the crop CER and full-image token rule.

### Validation and provenance

The initial validation attempt stopped after a full-frame adaptive OCR call reached the 60-second limit. The local E3 policy records approval for a 180-second limit per Tesseract call in E3 validation and test. The E2 record and recognition settings retain their published values. The 180-second attempt also stopped during the first candidate, on `invoice_002__caglar__04.HEIC` (4284 × 5712 pixels). A timing probe on the original image reached a 600-second limit without a complete adaptive reading. A repeat probe using one OpenMP thread and the 180-second limit also timed out, taking 192.31 seconds with image preparation. The timing probes were confined to validation and did not enter margin selection. No candidate was selected.

Under D-G0-15 the experiment uses CPU YOLO11n at confidence 0.70 and NMS IoU 0.50, with the E2 recognition parameters for raw and adaptive OCR. The validation cohort contains 24 photos, three screenshots and 262 annotated target lines. Thirteen of those lines are illegible. The experiment tests margins of 0, 2, 4 and 8 original-image pixels. The intended selection minimizes the mean residual-readable share across four conditions, with extra masked union area and then the smaller margin breaking ties. A complete set of observations is required to select a margin.

### Official test results

The official test awaits a frozen validation margin. The primary rule marks a target readable if the crop CER is at most 0.20 or full-image OCR finds any exact normalized reference token. For each condition the planned rate is `R/B`, where `B` is the number readable before masking and `R` is the number among those still readable after reopening the PNG. If `U` of these baseline-positive lines have unknown post-mask observations, the planned bounds are `R/B` to `(R + U)/B`, with unknown baselines counted separately. An empty denominator makes the rate unavailable. Mask union area, extra masked area and missed selections describe the cost of each condition.

### Failure analysis

Deniz’s validation demos used the development margin of 4 px. In the YOLO11n photo demo, the app found one screen, read 83 lines and masked three selected lines. Re-OCR found no remaining evidence of those targets in that run. In the screenshot demo, full-image token matches triggered warnings even where a masked crop had high CER. A match can point to another line on the page. B-1 tracks overlap between the recognized boxes and the target region as a secondary diagnostic. The development demos establish that the workflow can run end to end on those inputs. The official E3 rate awaits a completed evaluation.

## E4 · Synthetic PNG classification

E4 measures a global histogram-pair statistic on original supported RGB PNG files. The evaluation builds three variants for each of 24 test covers, using one clean PNG and two PNGs under the synthetic LSB-replacement protocol. The two embedding rates are 0.10 and 0.50 bits per channel value. A separate validation set of 24 covers supplied the threshold 0.028731875949435767 by maximizing balanced accuracy. The PNG fixtures are deliberately controlled so the comparison addresses a specific mechanism under its documented conditions.

| Test condition | Flagged | Available | Share flagged |
|---|---:|---:|---:|
| Clean | 0 | 24 | 0.00% |
| Embedded, 0.10 | 4 | 24 | 16.67% |
| Embedded, 0.50 | 14 | 24 | 58.33% |
| Embedded, pooled | 18 | 48 | 37.50% |

The pooled ROC AUC was 0.7170 and balanced accuracy at the frozen threshold was 68.75%. The test had 30 misses among 48 embedded variants. The two rates share the same test cover pool, so these variants are related observations. The results support the use of a narrow indicator for these fixtures. They give no basis for concluding that a PNG is free from hidden data after a negative flag.

## Discussion

A reviewer needs to know where the remaining text appears. A full-page match for a common label can come from an unselected part of the document. Conversely, OCR can miss a readable identifier even before the reviewer applies a mask. The interactive check should point the reviewer to the original and the exported image when the evidence is incomplete. The experimental comparison uses human transcriptions so that recognition failures remain visible in the accounting.

We found overlapping target rectangles in 10 of Berra’s 72 reviewed lines. All ten came from the oblique view of the same email template. Çağlar’s sample contained 51 affected lines out of 72, including illegible lines in its denominator. These samples differ in subject matter and legibility. We therefore report them separately. Intersection counts tell us where to inspect the masks. They cannot tell us how much neighbouring text disappeared. A comparison of oriented polygons with rectangular masks could measure that loss directly by tracing the neighbouring text as well as the target.

The test photos contain no printed paper. A document displayed on a monitor belongs to the screen class, even when the template was designed for print. The evaluation can describe screen detection on this split. It cannot establish performance on photographs of printed documents. The five active Berra shots labelled 03 also lack a controlled camera distance. We would need a capture protocol with a measured frame fraction to isolate the effect of distance.

## Conclusion and future work

The export check addresses whether the saved PNG contains the intended replacement pixels. A reviewer must also assess readable text outside the mask, neighbouring content lost inside it and information that can be inferred from context. A follow-up study could include printed material in a separately frozen test set and pair OCR evidence with blinded human readability judgments. The PNG payload experiment addresses a separate question about a specific synthetic embedding process. Its scores cannot establish whether a document is safe to publish.

---

## Editing notes for the team

Keep the final abstract within 150–200 words. Incorporate E2 and E3 findings when their official test artifacts arrive. The draft uses [Cemre's E1 test run](https://github.com/berramiynat-debug/StegaSnap/blob/93dbc8f8d68a946d28ab5548bf2ffd1cbb5d7af9/docs/cemre/e1-test/README.md), [Oğuz's E4 test run](https://github.com/berramiynat-debug/StegaSnap/blob/f3aa1e5d5828d8c27f25ff8ba748fd03e04bba16/docs/oguz/e4_results/metrics_test.json), the [capture and overlap checks](QA_2026-12-20.md) and the [RQ3 methods and references](METHOD.md).

| Section | Check before publication |
|---|---|
| E1 | Report paired detector results on the same photo IDs. Show class support. Mark a paper recall estimate as unavailable when there are no positive examples. |
| E2 | Compare the same verified lines across preprocessing modes. Include missing OCR and illegible counts separately. Report mean and median CER. |
| E3 | Show the four paired conditions, baseline readable count, residual count, unknowns, bounds and area cost. Cite the validation run that chose the margin. Separate repeated words from evidence inside the target crop. |
| E4 | Name the clean source set, embedding rates and validation threshold. State the unit of evaluation. Keep the claim specific to the tested embedding procedure. |
| Report and slides | Check group names and IDs, figure references, source licences, section numbering, rounding and limitations against the owners’ files. Rehearse the download on the presentation machine. |

The E2 test is incorporated from its published artifacts. The official E3 test and its result tables remain open.
