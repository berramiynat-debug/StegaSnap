# E1 inputs used by E3

Berra integration branch · 20 December 2026 · technical review by Codex

This review compares the [Cemre branch at dff75e5](https://github.com/berramiynat-debug/StegaSnap/tree/dff75e5c5723e88b4c6a15377c13f73925e71145) with the E3 integration at `052e2ca`. It covers code, synthetic detector outputs and member-level label checks. The two-person visual annotation review remains separate.

## Threshold selection

Cemre's [E1 calculation](https://github.com/berramiynat-debug/StegaSnap/blob/dff75e5c5723e88b4c6a15377c13f73925e71145/blackglass/eval/e1.py) uses 2TP / (2TP + FP + FN). The older integration omitted a class from the mean when a detector missed every instance. That made a threshold that kept only the easy class look better. This branch now follows Cemre's count-based rule. Only a class absent from both the labels and the predictions is omitted.

The regression fixture contains one screen and one document. A detector returns the screen at confidence 0.90, the document at 0.35 and one false screen at 0.35.

| Threshold | Screen F1 | Document F1 | Correct macro F1 |
|---|---:|---:|---:|
| 0.30 | 2/3 | 1 | 5/6 |
| 0.70 | 1 | 0 | 1/2 |

The older integration picked 0.70. The corrected fixture picks 0.30 and the E3 reader reproduces that choice after JSON serialization. These values apply only to the fixture.

Cemre's [threshold writer](https://github.com/berramiynat-debug/StegaSnap/blob/dff75e5c5723e88b4c6a15377c13f73925e71145/blackglass/detection/train_yolo.py) chooses the winner before rounding. Rounding the saved sweep to four places can create an artificial tie during E3 replay. The integration writer preserves full precision for macro F1 and precision. Preserve those keys during integration and recompute any earlier thresholds on validation data alone.

## Data and replay

- The 20 active Berra labels passed Cemre's member check against split v1. All were screens. The four test photos match the transcription assignments. No Berra validation photos are assigned.
- The [20 December visual notes](https://github.com/berramiynat-debug/StegaSnap/blob/dff75e5c5723e88b4c6a15377c13f73925e71145/docs/cemre/2026-12-18_QA_ve_Deniz_incelemesi.md) cover four Berra examples. They identify a second human review as outstanding.
- The shared test threshold path is `configs/validation-selected/yolo_threshold.json`. E3 checks the weights, manifest, selected confidence and the frozen configuration. Actual detector evaluation still needs training outputs and the team validation records.

Run the synthetic checks from the repository root.

```powershell
python -m pytest -q tests/test_e1.py tests/test_e3.py -k "macro_f1_threshold or threshold_sweep or threshold_writer or yolo_cache"
```
