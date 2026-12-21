# BLACKGLASS · Image Privacy Review Before Publication

COMP 4360 · Draft for joint editing · 21 December 2026

## Abstract

A photograph of a desk can expose names, addresses and identifiers on a screen or sheet of paper. BLACKGLASS helps a reviewer locate this text, select what to hide and inspect the exported image before sharing it. We combine classical image processing and object detection with optical character recognition (OCR). The application replaces selected pixels with an opaque colour, writes a new PNG and reads the exported pixels again. Our dataset contains 172 camera photographs and 24 screenshots of fictional documents. We keep each template in a single partition to prevent reuse across training, validation and testing. Four experiments examine region detection, the effect of preprocessing on character error rate, residual readability after masking and detection of synthetic least significant bit replacement in PNG files. YOLO11n matched all 24 test screens, while the classical detector matched nine. The redaction experiment compares annotated boxes with automatic selections under two OCR settings. Oblique photographs can place neighbouring text inside a rectangular mask. Repeated words elsewhere on a page can trigger a warning after correct coverage. At the validation-selected threshold, the PNG experiment flagged 18 of 48 embedded test images and zero of 24 clean test images.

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

The shared manuscript, E2 and E3 test results, joint approval and presentation rehearsal remain open.
