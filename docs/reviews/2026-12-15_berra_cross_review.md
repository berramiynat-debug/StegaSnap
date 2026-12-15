# Cross-review: Berra (redaction, export, E3) — by Çağlar, 2026-12-15

**Reviewed:** `feature/berra-redaction-e3` @ `f2490c1` (code revision `107ea66`), per the D-G0-12 rotation.
**Prepared with Claude in Çağlar's working session.** Berra's branch was not changed.
**Verdict:** the code is compatible and can be integrated. One measurement question (B-1) must be settled in
D-G0-15 **before** E3 validation tuning. No pixel-replacement defect was found.

## 1. What was run (Windows 11, Python 3.13.14, Tesseract 5.4.0, `tur+eng`)

| Check | Result |
|---|---|
| `pytest -q -rs` on `f2490c1` | **182 passed**, 0 skipped |
| Same, with `origin/feature/cemre-yolo-e1` (`a798bc3`) merged in | **191 passed**; only `README.md` conflicts |
| `eval e3 --split val --tune` | `BLOCKED: missing …/manifests/split_v1.json`, exit 1 (correct) |
| Fictional page, one line redacted, margin 4, export, decode | 0 original pixels left inside the box |
| Çağlar's `ocr.py`, `text_metrics.py`, `steganalysis.py`, `eval/e2.py` and their tests | unchanged on Berra's branch |

## 2. Confirmed by reading the code

- `redact` fills the union of once-expanded, clipped boxes with an opaque colour on a copy; the original is untouched.
- `export_png` writes pixels only, and `decode_export` rejects every chunk except IHDR/IDAT/IEND, plus trailing bytes.
- OCR failure stays *unknown* (`readable=None`). It never becomes "not readable", and incomplete runs cannot select a margin.
- E3 uses the D-G0-14 normalisation through `text_metrics`, and line PSM 7, the same as E2.
- Tuning is val-only, the frozen file is never overwritten, and test checks the frozen input hashes.
- Pipeline selections do not read the annotations.

## 3. Findings

### B-1 (decide before validation) — the token test also matches text that was never meant to be hidden

The rule comes from Proposal V6 §5 (RQ3), not from Berra: a line is readable if its crop has CER ≤ 0.2 *"or a target
token appears in the full-image OCR output"*. `redaction.evidence` implements it literally with **every** token
of the line, anywhere on the page. A label such as `No:` in another line is then enough.

Reproduced on a fictional page: `T.C. No: 93316574468` fully covered, crop CER 1.0, but
`matched_tokens=['No:'] → readable=True`, because `Personel No:` and `Form No:` are still visible.

Size of the effect, counted from the 48 template ground-truth files (445 target lines; template text only, no photos
and no OCR, so this is an analysis of the rule and **not an E3 result**):

| Situation with perfect masking | Lines still flagged |
|---|---|
| All target lines masked (the `annotated` strategy) | 36 / 445 (8.1 %): invoice 18/40, student_form 16/77, email_view 2/144, others 0 |
| Same, using only the tokens of the sensitive value (template `targets[].text`) | 20 / 445 (4.5 %) |
| Only that one line masked (typical single selection in the UI) | 302 / 445 (67.9 %) |

Consequences: the residual share has a floor that no margin can lower, its size depends on which templates land in
the split, and `verify_redaction` would usually warn in the UI after a correct single-line redaction. The `collision`
columns record repeated tokens, but the rate is not separated by them.

**Proposal for D-G0-15:**
1. Keep the proposal's rule as the primary E3 number, so there is no deviation.
2. Add one secondary number, declared before validation: count a token only when the **OCR word's box overlaps the
   target's expanded box**. `OCRResult.words` already carries canonical boxes in the same pixel frame.
   Report both, and explain the difference as collisions.
3. In the UI, show the position-based result, and describe a match elsewhere as "the same word also appears
   elsewhere on the page".

With these two additions Çağlar supports D-G0-15 (`bg-c1-e3/1`, margins 0/2/4/8, val-only selection).

### B-2 (team decision) — 20 paper-template photos show a laptop display

Reported openly in `docs/handoffs/berra.md` (student_form_003/008, invoice_005, employee_badge_002/007). These must be
labelled `screen`, never `paper_document`. Paper examples then drop from 96 to 76 of 192 photos, and the five template
groups no longer add paper to whichever split they land in. Recommendation: re-shoot the 20 photos on paper at 100 %
before Oğuz freezes the split. If that is not possible, record the deviation in `docs/decisions.md`.

### B-3 (minor) — detector is rebuilt for every photo

`_run_margin` calls `detect(...)` per image, and Cemre's `detect` creates a new `YoloDetector` each time, so the weights
are reloaded for every photo and every margin. The results are correct, only slower. Suggestion for Cemre: cache
the loaded model by weights path.

### B-4 (housekeeping) — duplicate upload

Drive still contains `email_view_002__berra__01 (1).jpg`. Its name does not match the required pattern. Oğuz or Berra should
compare it with the canonical 01 and remove it from the dataset folder before the manifest build.

## 4. Not verified

No official split, labels, target lines, detector weights or photos were used. Behaviour on real E3 data, run time on
24 MP photos and the UI integration are still open.
