# Fetal Brain Abnormality Detection in Ultrasound

Deep learning models that classify fetal brain ultrasound images as normal or as one of several brain anomalies. The project focuses on **trustworthy evaluation**: removing data leakage from near-duplicate images, checking whether models rely on shortcuts outside the brain, and comparing models fairly with grouped cross-validation.

> **Research project — not a medical device.** The models are trained on a single public dataset and have not been validated on external or clinical data.

## Dataset

[Fetal Brain Abnormalities Ultrasound](https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound) (Roboflow Universe, CC BY 4.0).

- 1,768 images, 640 × 640, 16 classes (normal + 15 anomalies)
- Strong class imbalance (largest / smallest class = 62.8)
- 579 near-duplicate image pairs, 164 of which cross Roboflow's own train / valid / test split — so the original split is discarded

Classes with too few images (vein of Galen, holoprosencephaly, intracranial tumor, hydranencephaly) are excluded, leaving **12 classes / 1,717 images**:
normal, mild / moderate / severe ventriculomegaly, arachnoid cyst, cerebellar hypoplasia, colpocephaly, encephalocele, intracranial hemorrhage, Arnold-Chiari malformation, mega cisterna magna, porencephaly.

## Pipeline

1. **EDA** — class distribution, image sizes, near-duplicate detection with perceptual hashing.
2. **Preprocessing** — grayscale → crop to the scan area → inpaint burned-in text and calipers → bilateral despeckling → CLAHE → resize and pad to 256 px.
3. **Skull cropping** — fit an ellipse to the skull and keep only the head, so models cannot learn from scan frames, text or background.
4. **Leakage-free splits** — near-duplicates grouped (pHash + connected components); `StratifiedGroupKFold` so no group crosses train / validation / test (checked with assertions).
5. **Models** — ImageNet-pretrained EfficientNet-B0 and ResNet-50 (timm), staged unfreezing, layer-wise learning rates, class-weighted loss, mixed precision, flip test-time augmentation.
6. **Evaluation** — macro-F1, balanced accuracy, AUROC, Cohen's kappa; per-class reports and confusion matrices; clinically relevant errors (abnormal predicted as normal, ventriculomegaly grade errors); Grad-CAM and border-masking checks for shortcuts.

## Results so far

| Task | Setup | EfficientNet-B0 | ResNet-50 |
|---|---|---|---|
| Normal vs abnormal | Grouped 60/20/20 split | AUROC 1.000 | AUROC 0.998 |
| 13-class | Grouped single split, 224 px | Macro-F1 0.975 | Macro-F1 0.916 |
| 12-class, skull-cropped | 5-fold grouped CV, 288 px | **Macro-F1 0.918 ± 0.023** | 0.515 ± 0.042* |

\* The ResNet-50 run under the skull-cropped setup did not train properly (training schedule issue) and is being re-run.

Performance dropped from 0.975 to 0.918 once models were restricted to the skull and evaluated with cross-validation, which suggests earlier scores were partly inflated by context outside the brain or by a favourable single split. The skull-cropped 5-fold result is used as the reference.

## Current work: EfficientNet-B0 fine-tuning study

EfficientNet-B0 was selected for fine-tuning (better results in every setup, ~5× fewer parameters than ResNet-50). Each experiment changes one factor against a fixed baseline on the same folds:

| # | Experiment | Status |
|---|---|---|
| 0 | Baseline (skull-cropped, 288 px, 5-fold CV) | Running |
| 1 | Cosine LR schedule with warmup | Planned |
| 2 | Input resolution (224 / 288 / 320) | Planned |
| 3 | Loss (label smoothing / focal loss) | Planned |
| 4 | Augmentation ablations | Planned |
| 5 | EfficientNet-B2 at 260 px | Planned |

**Future work:** skull and ventricle segmentation (U-Net with an EfficientNet encoder) for cleaner input, measurement-based ventriculomegaly grading and quantitative explainability.

## Repository structure

| Notebook | Purpose |
|---|---|
| `fetal_brain_eda.ipynb` | Exploratory data analysis and near-duplicate detection |
| `fetal_brain_preprocessing.ipynb` | Preprocessing pipeline; saves processed images and `metadata.csv` |
| `fetal_brain_normal_abnormal.ipynb` | Binary normal vs abnormal model |
| `fetal_brain_normal_abnormal_1.ipynb` | Binary model with Grad-CAM and border-masking shortcut checks |
| `fetal_brain_classification.ipynb` | 13-class classification (single grouped split) |
| `fetal_brain_cropped.ipynb` | Skull cropping, 12-class 5-fold CV, EfficientNet-B0 vs ResNet-50 |
| `fetal_brain_finetune_exp0_baseline.ipynb` | Fine-tuning study, Experiment 0 (baseline) |

## How to run

The notebooks are written for **Google Colab with a T4 GPU** and store data in Google Drive under `MyDrive/fetal_brain/`.

1. Add your Roboflow API key to Colab secrets as `ROBOFLOW_API_KEY`.
2. Run the notebooks in the order listed above; each one reads the outputs of the previous step from Drive.

Main dependencies: `torch`, `timm`, `albumentations<1.4.20`, `opencv-python`, `imagehash`, `scikit-learn`, `roboflow`.

## Acknowledgements

Dataset: Fetal Brain Abnormalities Ultrasound, Roboflow Universe (CC BY 4.0).
EfficientNet: Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
