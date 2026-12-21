# E1 contribution to the BLACKGLASS report

## 4.2 AI/ML methodology

We fine-tuned a COCO-pretrained YOLO11n detector to locate screens and printed documents in camera photographs. The class describes the physical surface. A form displayed on a laptop therefore counts as a screen. We included the visible bezel, excluded the keyboard and used the illuminated panel when darkness obscured the bezel. The pipeline applied EXIF orientation before matching boxes to pixels. We converted 76 HEIC files to lossless PNG copies for training and retained the original images for evaluation.

We kept each of the 43 capture groups in a single split. Training used 124 photos (112 screens and 12 printed documents). Validation used 24 (20 screens and four printed documents). The test set contained 24 screens from six groups. The team checked all 172 label files for structural errors. A second team member reviewed each of 20 sampled annotations. These reviews covered the same sample across reviewers.

We trained at 640 pixels with a batch size of 16 and seed 42 on a laptop RTX 3060. Training completed 100 epochs in 319 seconds. We selected the checkpoint using validation performance. For the confidence threshold, we evaluated 12 values from 0.15 to 0.70 in steps of 0.05. We maximized unrounded class-macro F1, breaking ties by overall precision and then by the larger threshold. A class with no true positives, false positives or false negatives was excluded. The selected threshold was 0.70. The classical baseline used the best of 28 validation configurations.

## E1 results

Both detectors processed all 24 test images on the same laptop CPU. We matched predictions and annotations of the same class greedily in descending order of intersection over union (IoU), requiring IoU of at least 0.50. Each annotation and prediction could contribute to at most one match.

| Detector | TP | FP | FN | Precision | Recall | Pooled F1 | Mean IoU of matched boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 24 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.9654 |
| Classical | 9 | 6 | 15 | 0.6000 | 0.3750 | 0.4615 | 0.7856 |

![Outcomes on the 24 test images](e1-test/comparison.png)

The classical pipeline returned no box on nine images. On another six, its only prediction failed to match the annotated screen. Five of these predictions were screens with insufficient overlap. The sixth was a printed-document prediction on a laptop display. This single misclassification explains the difference between the classical screen-only F1 of 0.4737 and the pooled F1 of 0.4615. Mean IoU covers only successful matches, nine for the classical method and 24 for YOLO11n.

## Discussion and limitations

YOLO11n found every screen in this sample. The result does not establish printed-document recall. All 12 test photographs of document templates showed a laptop display. The six test groups also shared devices and surroundings with training images, so the 24 observations provide limited evidence about unfamiliar settings. Two post-test review notes concerned a hinge and a dim bezel. We retained the original annotations and scores. A follow-up study should reserve physical paper, new devices and new locations for a separately defined evaluation.

## Reproducibility

The official CPU run used Python 3.13.5 and PyTorch 2.15.0+cpu. We subsequently verified the same checkpoint on Python 3.11.9 and PyTorch 2.16.0+cpu using the team lock. Both detectors reproduced all validation rows exactly. This second check used validation data only.

[Training curves](e1-validation/training.png) · [Frozen test inputs](e1-test/cohort.csv) · [Test metrics](e1-test/metrics.json) · [Validation repeat](e1-validation/cpu_311.json)
