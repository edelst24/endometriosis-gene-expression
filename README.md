# Endometriosis Gene-Expression Classification (GSE141549)

A leak-free, patient-grouped machine learning pipeline for classifying endometriosis from high-dimensional tissue gene expression data (**28,247 genes** across **385 surgical biopsy samples** and **159 patients**).

---

## Overview

Endometriosis affects ~10% of reproductive-age women yet carries an average diagnostic delay of 7–10 years, largely because definitive diagnosis relies on invasive laparoscopy. Using public microarray gene expression data from NCBI GEO (**[GSE141549](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141549)**), this project evaluates whether machine learning models can learn a patient-generalizable molecular signature of endometriosis—and whether added model complexity (Elastic Net, PCA-MLP, Random Forest) outperforms a regularized linear baseline (L2 Logistic Regression).

### Methodological Rigor
* **Strict Patient-Grouped Splitting:** Because multiple biopsy samples can originate from the same patient, all train/validation/test splits and 5-fold cross-validation folds are strictly grouped by patient ID to prevent data leakage.
* **Leak-Free Threshold Selection:** The clinical decision threshold ($t^* = 0.691$) is calibrated strictly on development out-of-fold (OOF) probabilities to target $\ge 90\%$ sensitivity before touching the held-out test set.
* **Statistical Significance Testing:** Model comparisons on the held-out test set (~32 patients, 81 samples) are evaluated using 95% patient-level bootstrap confidence intervals.

---

## Model Benchmarks

### 5-Fold Patient-Grouped Cross-Validation (Development Set)

| Model | Key Configuration | CV AUROC | CV Average Precision | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **L2 Logistic Regression** *(Baseline)* | Ridge penalty | 0.821 | 0.966 | Keeps all 28,247 genes active |
| **Neural Network (MLP)** | 50-comp PCA, `(32, 16)` layers, weight decay | 0.855 | 0.968 | Strong regularization needed for small $N$ |
| **Elastic Net** | `l1_ratio = 0.80`, `C = 0.1` | 0.862 | 0.976 | Pruned ~98.5% of genes to ~400 biomarkers |
| **Random Forest** *(Selected)* | `max_depth = 6`, `max_features = "sqrt"` | **0.869** | **0.977** | Best validation AUROC and AP |

### Held-Out Test Set (Unseen Patients, $n = 81$ samples)

| Model | Test AUROC | Test Average Precision |
| :--- | :---: | :---: |
| **L2 Logistic Regression** *(Baseline)* | 0.832 | 0.952 |
| **Random Forest** *(Selected)* | **0.843** | **0.960** |

* **Bootstrap Test ($\Delta$AUROC = RF − L2):** `+0.011`, **95% Patient-Level Bootstrap CI: `[-0.069, +0.108]`**.
* Because the confidence interval crosses zero, Random Forest's slight edge over L2 is **not statistically significant** on this test cohort.

---

## Clinical Error Analysis (Random Forest, $t^* = 0.691$)

Prioritizing high sensitivity on development data yielded $t^* = 0.691$. Applied to the 81 held-out test samples:

* **Confusion Matrix:** `TP = 52`, `FN = 12`, `TN = 8`, `FP = 9`
* **Sensitivity (TPR):** `81.2%` | **Precision (PPV):** `85.2%` | **Specificity (TNR):** `47.1%` | **NPV:** `40.0%`

### Error Breakdown by Disease Stage

| Disease Stage | Samples ($n$) | Errors | Error Rate | Mean Predicted Prob |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 1** | 13 | 2 | 15.4% | 0.840 |
| **Stage 2** | 3 | 0 | 0.0% | 0.832 |
| **Stage 3** | 16 | 5 | 31.2% | 0.813 |
| **Stage 4** | 32 | 5 | 15.6% | 0.897 |
| **Healthy** | 17 | 9 | 52.9% | 0.683 |

* **Key Insight 1:** The highest error rate occurs in **Healthy controls (52.9%)**, whose mean predicted probability (`0.683`) sits right against the `0.691` sensitivity-focused cutoff.
* **Key Insight 2:** Among endometriosis cases, the model detects **early-stage disease (Stage 1–2)** just as reliably as **Stage 4 (~15% error)**, while **Stage 3** accounts for the highest false-negative rate (`31.2%`).

Uncomment once you save your plots to a figures/ folder:
## Key Visuals
### Elastic Net Validation AUROC & Gene Sparsity
![Elastic Net Sparsity](figures/elastic_net_sparsity.png)

### Held-Out Test ROC Comparison (Random Forest vs. L2 Baseline)
![Held-Out Test ROC](figures/test_roc_comparison.png)

### Random Forest Test Confusion Matrix ($t^* = 0.691$)
![Test Confusion Matrix](figures/confusion_matrix.png)

---

## Key Takeaways & Limitations

1. **A strong, patient-generalizable molecular signal exists:** Even with strict patient-grouped splitting, both L2 (test AUROC `0.832`) and Random Forest (test AUROC `0.843`) generalized reliably to unseen patients.
2. **Filtering noise mattered more than adding model complexity:** The largest validation gains came from aggressive feature pruning (Elastic Net cutting 28,247 genes down to ~400) and strict complexity constraints. On the held-out test set, non-linear trees did not statistically outperform a simpler linear model.
3. **Translational proof-of-concept, not a finished clinical test:** Because GSE141549 relies on invasive surgical tissue biopsies, is heavily class-imbalanced (`85.5%` endometriosis), and has a small test cohort (~32 patients), low specificity (`47.1%`) prevents standalone rule-out use.

### Next Steps
* Validate the sparse ~400-gene signature in a larger, more balanced external cohort to improve specificity and test whether non-linear models truly outperform linear ones.
* Evaluate whether the top candidate biomarkers transfer to **non-invasive biospecimens** such as menstrual fluid or peripheral blood.

---

## Repository Structure & Setup

```text
├── notebooks/               # Main analysis & modeling notebook
├── figures/                 # Exported evaluation plots (ROC, sparsity, confusion matrix)
├── requirements.txt         # Python dependencies
└── README.md
```

### Getting Started
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the expression matrix and clinical metadata from **[NCBI GEO: GSE141549](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141549)** (raw data files are excluded from version control via `.gitignore`).
3. Run the notebook top-to-bottom to reproduce all cross-validation, bootstrap, and subgroup error analysis results.