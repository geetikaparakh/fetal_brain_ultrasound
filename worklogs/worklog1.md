# EDA, Preprocessing and Baseline Classification
 
This document summarises the first three stages of the project: exploring the dataset, preprocessing the images, and training the first classification models.
 
---
 
## 1. Exploratory Data Analysis
 
**Notebook:** `fetal_brain_eda.ipynb`
 
**Dataset:** [Fetal Brain Abnormalities Ultrasound](https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound) (Roboflow Universe, CC BY 4.0), downloaded in folder (classification) format.
 
| Property | Value |
|---|---|
| Images | 1,768 |
| Classes | 16 (normal + 15 anomalies) |
| Image size | 640 × 640, 3-channel (all images) |
| Roboflow split | 1,418 train / 174 valid / 176 test |
| Imbalance ratio (largest / smallest) | 62.8 |
 
**Class distribution**
 
| Class | Images | Class | Images |
|---|---|---|---|
| moderate-ventriculomegaly | 314 | intracranial-hemorrhage | 58 |
| normal | 282 | arnold-chiari-malformation | 50 |
| mild-ventriculomegaly | 246 | mega-cisterna-magna | 38 |
| encephalocele | 146 | hydranencephaly | 20 |
| arachnoid-cyst | 139 | intracranial-tumor | 14 |
| cerebellar-hypoplasia | 130 | holoprosencephaly | 12 |
| severe-ventriculomegaly | 126 | vein-of-galen | 5 |
| porencephaly | 98 | | |
| colpocephaly | 90 | | |
 
**Key findings**
 
- **Severe class imbalance:** vein-of-galen has only 5 images; intracranial-tumor has no validation or test images, and vein-of-galen has no test images.
- **Near-duplicates:** perceptual hashing (pHash, Hamming distance ≤ 5) found **579 near-duplicate pairs**, and **164 of them cross Roboflow's train / valid / test split**. Many filenames begin with `Copy-of-`.
- **Conclusion:** Roboflow's split leaks information between train and test, so it is discarded and new grouped splits are made later.
 
---
 
## 2. Preprocessing
 
**Notebook:** `fetal_brain_preprocessing.ipynb`
 
1. Pooled all images from Roboflow's train / valid / test folders.
2. Removed the 3 smallest classes (vein-of-galen, holoprosencephaly, intracranial-tumor) → **1,737 images, 13 classes**, labels re-indexed 0–12.
3. Applied the following steps to every image:
 
| Step | Method | Purpose |
|---|---|---|
| Grayscale | `cv2.cvtColor` | Ultrasound is single-channel |
| Crop to scan area | Largest bright contour (threshold 15) | Remove black borders and UI |
| Remove overlays | Inpaint small components with intensity ≥ 235 | Remove burned-in text, calipers, markers |
| Despeckle | Bilateral filter (d = 5, σ<sub>color</sub> = 30, σ<sub>space</sub> = 5) | Reduce speckle noise, keep edges |
| Contrast | CLAHE (clip limit 2.0, 8 × 8 tiles) | Enhance local contrast |
| Resize | Keep aspect ratio, pad to 256 × 256 | Uniform input size |
 
4. Saved processed images as lossless PNG in `processed/<class>/` and a `metadata.csv` (original path, class, original split, label, processed path).
 
---
 
## 3. Baseline Classification
 
**Notebooks:** `fetal_brain_normal_abnormal.ipynb`, `fetal_brain_normal_abnormal_1.ipynb`, `fetal_brain_classification.ipynb`
 
### Common setup
 
- **Leakage-free split:** near-duplicates grouped with pHash + connected components; new **60 / 20 / 20** train / val / test split using `StratifiedGroupKFold`, so no group crosses splits (verified with an assertion).
- **Augmentation (train only):** random resized crop, horizontal flip, shift / scale / rotate, brightness / contrast, gamma, noise or blur, coarse dropout.
- **Models:** ImageNet-pretrained **EfficientNet-B0** (~5M parameters) and **ResNet-50** (~25M) from `timm`.
- **Training:** 224 px, batch 32, AdamW, mixed precision, gradient clipping; head trained alone for 3 epochs, then full fine-tuning with separate backbone / head learning rates; ReduceLROnPlateau and early stopping.
 
### 3.1 Normal vs abnormal (binary)
 
All 12 anomaly classes merged into "abnormal" (282 normal / 1,455 abnormal). Class imbalance handled with `BCEWithLogitsLoss(pos_weight)`. Decision thresholds chosen on the validation set (Youden's J and sensitivity ≥ 0.95).
 
| Model | Threshold rule | AUROC | Sensitivity | Specificity | F1 |
|---|---|---|---|---|---|
| EfficientNet-B0 | Youden | 1.000 | 0.993 | 0.970 | 0.993 |
| EfficientNet-B0 | Sens ≥ 0.95 | 1.000 | 0.986 | 1.000 | 0.993 |
| ResNet-50 | Youden | 0.998 | 0.989 | 0.970 | 0.991 |
| ResNet-50 | Sens ≥ 0.95 | 0.998 | 0.947 | 1.000 | 0.973 |
 
**Shortcut check:** Grad-CAM showed EfficientNet-B0 placing ~44% of its attention on image borders / background for normal scans. Masking the borders barely changed AUROC (0.9997 → 0.9998), so borders alone are not the shortcut — but near-perfect scores on a single-source dataset are treated with caution.
 
### 3.2 Multi-class (13 classes)
 
Class-weighted cross-entropy loss; test set of 331 images.
 
| Model | Macro-F1 | Balanced Acc | Accuracy | Top-2 Acc | Kappa | Macro-AUROC |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | **0.975** | 0.975 | 0.973 | 0.991 | 0.970 | 1.000 |
| ResNet-50 | 0.916 | 0.913 | 0.918 | 0.946 | 0.909 | 0.994 |
 
- EfficientNet-B0's remaining errors involve the ventriculomegaly grades and porencephaly; ResNet-50 most often confused colpocephaly with moderate ventriculomegaly.
- Hydranencephaly had only **1 test image**, so its per-class score is not meaningful; it was removed in later experiments.
 
### Takeaways
 
- Removing near-duplicate leakage is essential: Roboflow's original split overlaps between train and test.
- EfficientNet-B0 outperformed ResNet-50 in both tasks with about 5× fewer parameters.
- Very high scores on a single split motivated the next stage: **skull cropping and 5-fold grouped cross-validation** (see the main README).
 
