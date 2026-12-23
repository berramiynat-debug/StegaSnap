# Final archive

Proposal V6 section 9 asks for `FinalProject_<GroupName>.zip` with `src/`, `report.pdf` and
`presentation.pdf`, submitted before the in-class presentation.

## Build

The original submission command below requires the original checkpoint. The
[current rehearsal](../solo/README.md) uses a separately labelled validation model.
Keep rehearsal archives out of the course submission.

Run in a checkout where all changes are committed and `weights/yolo11n_blackglass.pt` is present:

```powershell
python tools/make_delivery.py --group <GroupName> --report <report.pdf> --slides <presentation.pdf>
```

The script packs the files of the current commit and the weights. It stops if a PDF is missing, a
tracked file has uncommitted changes, the weights differ from `yolo_threshold.json`, or the archive
already exists. `--draft` allows a rehearsal without the PDFs. Photos and fixtures are not packed.

## Check the archive

Unpack it into an empty folder, install Tesseract as described in the README, then in `src/`:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip check
python -m pytest -q tests
python -m pytest -q tests/ui_e3.py
python -m blackglass.app
```

## Rehearsal, 21 December 2026 (Oğuz)

Draft archive from `integration/v1` `31cebf9` plus the documentation changes of the same day,
384 files, 6.1 MB, on Windows 11 with Python 3.11 and Tesseract 5.4.0 (`tur+eng`).

| Check | Result |
|---|---|
| New environment from `requirements-lock.txt` | 87 packages, all versions equal to the lock, `pip check` clean |
| Tests in the unpacked folder | 417 passed, 0 skipped, 0 failed |
| App start | page answers on 127.0.0.1 |
| Real model and score | YOLO found the screen in one validation photo; one 0.50 LSB validation PNG was flagged |
| Camera photos in the archive | none found (JPEG, HEIC) |
| Search for common key and token patterns | none found |

This was done on Oğuz's computer, not on a second one. The packages may have come from the pip cache.

## Before submission

- [x] E2 settings frozen (`aa89279`)
- [x] E2 official result committed (`caefb68`)
- [ ] E3 margin frozen and official result committed
- [x] Merged `data/annotations/targets_val.jsonl` and `targets_test.jsonl` committed
- [ ] Group name for the file name confirmed by the team
- [ ] `report.pdf` and `presentation.pdf` final
- [ ] Licences of the software and model weights listed in the report
- [ ] Final archive built and checked again, on a second computer if possible (Oğuz, Deniz)
