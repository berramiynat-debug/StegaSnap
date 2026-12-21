# Report text · YOLO11n and E1 (Cemre)

## 4.2 AI/ML methodology

We fine-tuned a COCO-pretrained YOLO11n detector for two classes, `screen` and `paper_document`. The label describes the physical surface. A document displayed on a laptop was therefore labelled as a screen. Boxes included the visible screen bezel and excluded the keyboard. When the bezel was obscured by darkness, the box followed the visible panel. We applied EXIF orientation before using box coordinates and converted 76 HEIC photos to lossless PNG copies for training. Evaluation used the original images.

The 172 photos came from 43 capture groups. We kept each group in a single split.

| Split | Screen | Printed document | Total |
|---|---:|---:|---:|
| Training | 112 | 12 | 124 |
| Validation | 20 | 4 | 24 |
| Test | 24 | 0 | 24 |

All 172 label files passed structural checks. A second team member reviewed each of 20 sampled annotations. [Annotation and training records](e1-validation/README.md)

## 5. Experimental setup

Training ran locally on a Windows laptop with an NVIDIA RTX 3060 Laptop GPU, Python 3.13.5, PyTorch 2.14.1+cu130 and Ultralytics 8.4.240. We used a 640-pixel input size, batch size 16 and seed 42. Training completed 100 epochs in 319 seconds. [Training curves](e1-validation/training.png) · [Epoch-level measurements](e1-validation/training.csv)

We selected the YOLO confidence threshold on validation data. We tested 12 values from 0.15 through 0.70 in increments of 0.05 and ranked candidates by unrounded class-macro F1, then by overall precision and then by higher confidence. A class contributed to macro F1 when `2TP + FP + FN` was greater than zero. The selected confidence threshold was **0.70**. Inference used non-maximum suppression with IoU 0.50. Deniz's classical baseline used the best of 28 candidate configurations on the same validation split. [Frozen YOLO threshold](../../configs/validation-selected/yolo_threshold.json) · [Validation measurements](e1-validation/README.md)

Both detectors were evaluated on the laptop CPU. The official E1 test used Python 3.13.5 and PyTorch 2.15.0+cpu. A compatibility check with Python 3.11.9, PyTorch 2.16.0+cpu and the project's locked dependencies reproduced the validation results, including per-image and matched-box records. [CPU compatibility record](e1-validation/cpu_311.json)

## 6. Results · E1 region detection

We evaluated the frozen detector settings once on the 24 test photographs. Predictions were matched to annotations of the same class in descending IoU order. A match required IoU of at least 0.50. Each prediction and annotation could contribute to a single match. Both detectors processed all 24 images.

| Detector | TP | FP | FN | Precision | Recall | Pooled F1 | Mean IoU of matched boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9654 |
| Classical | 9 | 6 | 15 | 0.6000 | 0.3750 | 0.4615 | 0.7856 |

![Outcomes on the 24 test photographs](e1-test/comparison.png)

The classical detector produced no box for nine images. Its single prediction on each of six other images failed to match the annotated screen. Five were screen predictions with insufficient overlap. One labelled a screen as a printed document. The classical detector's screen-only F1 was 0.4737. Its pooled F1 includes the printed-document false positive. The mean IoU uses the nine matched classical boxes and the 24 matched YOLO boxes. [Official E1 analysis](e1-test/README.md) · [Metrics](e1-test/metrics.json) · [Run record](e1-test/run_manifest.json)

### Limitations

All 24 test annotations were screens. Twelve photographs showed document templates on laptop displays, which count as screens under D-G2-3. Four physical printed documents appeared in validation and none in test, so printed-document recall is undefined on the test split. The test images came from six capture groups, and devices and backgrounds recurred across splits. Evaluation on new devices and locations would help establish how well these results generalize.
