# Solo completion record

Çağlar Mesci completed the project from commit `ccd0be5` on branch `codex/caglar-final`.
Earlier authorship and experiment records are unchanged.

## What is official and what is not

| Item | Checkpoint | Evidence | Status |
|---|---|---|---|
| E1 test | original `yolo11n_blackglass.pt` | [e1-test](../cemre/e1-test/README.md) | official, not repeated |
| E2 test | none | [e2-test](../caglar/e2-test/) | official, not repeated |
| E4 test | none | [e4_results](../oguz/e4_results/) | official, not repeated |
| E3 v1 (`bg-c1-e3/1`) | original | [policy](../../configs/e3_policy.json) | blocked, checkpoint unavailable |
| E3 v2 (`bg-c1-e3/2`) | rebuilt `yolo11n_solo_v2.pt` | [policy](../../configs/e3_solo_v2_policy.json) | blocked in validation, see [E3.md](E3.md) |
| E3 v3 (`bg-c1-e3/3`) | rebuilt `yolo11n_solo_v2.pt` | [policy](../../configs/e3_solo_v3_policy.json) | official, run once, see [E3.md](E3.md) |
| App demo | rebuilt | `demo_*.json`, [figures](figures/) | validation images only |

The original checkpoint (SHA-256 `1bcfb826…4743e33`) was not found in the repository, the local
folders or the shared drive. The rebuilt checkpoint has its own name, its own
[validation record](../../configs/validation-selected/yolo_solo_v2.json) and no official E1 test.
It cannot support the original E1 numbers.

## Rebuilt detector

`python -m tools.retrain` used the frozen split, labels and settings. The first attempt stopped at
epoch 21 and gave 51 false positives on validation. `--full-budget` disabled early stopping and
ran all 100 epochs. On the 24 validation photos the result has 24 matches, no false positive and no
miss at confidence 0.70, with a mean matched IoU of 0.9419.

## Rebuild the documents

```powershell
python docs/solo/build_report.py
python docs/solo/build_slides.py
```

Both need ReportLab 4.4.9 and the Windows fonts Calibri and Georgia. ReportLab is not part of the
application lock file. The scripts read the numbers and figures from this repository and stop when
text does not fit.

Title page facts come from [cover.json](cover.json). Copy it to `cover.local.json` to add the
student IDs. Git ignores that copy. Write the final PDFs to a folder
outside Git with `--out`, for example `outputs/delivery/report.pdf`.

## Build the archive

```powershell
python tools/make_delivery.py --model solo-v2 --group <GroupName> --report <report.pdf> --slides <presentation.pdf>
```
