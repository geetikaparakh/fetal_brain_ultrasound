# Fetal Brain Abnormality Detection: Work Log 2

## 1. Why we changed route

The first fine-tuning baseline (EfficientNet-B0, full preprocessed images, 12 classes, 5-fold CV) reached a macro-F1 of **0.957 ± 0.021**.

Grad-CAM showed that this score could not be trusted. The model often focused on maternal tissue, scan-sector edges and background instead of the skull and brain. It was partly learning how the images were acquired, not what the defect looks like.

The earlier ellipse-based skull crop did not solve this (macro-F1 0.927). In some images it cut off part of the skull, so the model could again learn the wrong cues.

**New route:** segment the fetal head first, then train the classifier on the segmented head.

## 2. Head segmentation

- **Training data:** HC18, 999 fetal head images with sonographer-drawn ellipses (split 793 train / 106 validation / 100 test, grouped by examination).
- **Model:** U-Net with an EfficientNet-B0 encoder, Dice + BCE loss.
- **Preprocessing:** same steps as for the classification images.

| HC18 test measure | Result |
|---|---|
| Dice | 0.976 |
| IoU | 0.954 |
| Head circumference error, mean | 2.04 mm |
| Head circumference error, median | 1.41 mm |

## 3. Masks on the classification dataset

Each mask was widened by a margin, the area outside it was blacked out, and the image was cropped to the head.

An automatic shape and confidence check passed **1673 of 1737 images (96.3%)**. A pass does not prove that a mask is correct, because these images have no ground-truth masks.

| Class | Failed / total |
|---|---|
| Encephalocele | 17 / 146 |
| Hydranencephaly | 17 / 20 |
| Mild ventriculomegaly | 9 / 246 |
| Severe ventriculomegaly | 8 / 126 |
| Arachnoid cyst | 7 / 139 |
| Colpocephaly | 3 / 90 |
| Moderate ventriculomegaly | 2 / 314 |
| Normal | 1 / 282 |
| Other five classes | 0 |

## 4. Current experiment: `exp0_baseline_unetseg_12cls`

- Hydranencephaly is excluded, leaving 12 classes.
- The 47 other images with failed masks are excluded, leaving 1670 images.
- Model, training settings and fold assignments are the same as in the earlier baseline.
- Notebook: `fetal_brain_effb0_kaggle.ipynb` (Kaggle copy of `fetal_brain_effb0_unetseg_12cls.ipynb`)

**Results** (run on Kaggle GPU, 19 minutes, 5-fold mean ± std):

| Measure | U-Net crop |
|---|---|
| Macro-F1 | 0.948 ± 0.023 |
| Balanced accuracy | 0.950 ± 0.021 |
| Accuracy | 0.952 ± 0.017 |
| Macro AUROC | 0.996 ± 0.002 |

| Input | Images | Macro-F1 |
|---|---|---|
| Full image | 1717 | 0.957 ± 0.021 |
| Ellipse skull crop | 1717 | 0.927 ± 0.015 |
| U-Net crop | 1670 | 0.948 ± 0.023 |

- Abnormal scans predicted normal: 1 of 1389. Normal scans predicted abnormal: 3 of 281.
- Weakest class: colpocephaly (F1 0.857), mostly confused with moderate ventriculomegaly.
- Fold 3 is lower than the others (macro-F1 0.907).
- Grad-CAM (fold 0, a few examples): many maps are centred inside the head, but some still fall on the skull rim or the blacked-out area. The shortcut problem is reduced by the masking of the background, not shown to be solved.

The earlier baselines used 1717 images, so the comparison is close but not exactly like-for-like.

## 5. Limitations

- HC18 contains only normal heads, so masks on abnormal or deformed skulls may be wrong.
- Some tissue around the head remains inside the margin.
- Mask shape and image texture may still carry clues about the image source.

## 6. Next checks

1. Compare Grad-CAM maps with the earlier runs.
2. Measure how much of the Grad-CAM heat falls inside the head mask.
3. Black out the head and confirm the model cannot still predict well above chance.
4. Review encephalocele masks by eye.
