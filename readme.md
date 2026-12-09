# Gallstone Classification with a Linear SVM

An educational, end-to-end machine learning workflow that predicts **Gallstone Status** (binary classification) from clinical and body-composition measurements using a **Linear Support Vector Machine (SVM)** with feature scaling and hyperparameter tuning via `GridSearchCV`.

Gallstones are small deposits that form in the gallbladder from digestive fluid, and confirming them usually requires imaging or laboratory work. The goal of this project is to show how a standard machine-learning pipeline can estimate the **Gallstone Status** of a patient from routine clinical and body-composition measurements — no imaging needed — in a way that stays transparent and interpretable.

The dataset contains **319 patient records** with **38 numerical features** (for example age, gender, body weight, muscle mass, fat content, bone mass, and blood markers) and one binary target: `Gallstone Status` (`0` = No Gallstone, `1` = Gallstone). Because this is a classic binary classification problem with many numeric inputs, a **Linear Support Vector Machine (SVM)** is a natural choice: it finds the hyperplane that best separates the two classes, and — unlike many other models — its learned coefficients tell you exactly which features push a prediction toward one class or the other.

This repository is deliberately educational. Instead of only showing the final model, it walks through every step a real project needs: loading and checking the data, exploring how the features relate to the target, splitting the data without leaking information, scaling the features, tuning hyperparameters with cross-validation, evaluating the result with several metrics, and finally interpreting what the model learned. Everything lives in a single Jupyter notebook (`code.ipynb`) that can be executed from top to bottom, so you can reproduce every number and figure yourself.

---

## Table of Contents

- [Project Summary](#Project-Summary)
- [Main Results](#Main-Results)
- [Overview](#overview)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Step-by-Step Methodology](#step-by-step-methodology)
- [Results](#results)
- [Visualizations](#visualizations)
- [Interpreting the SVM Coefficients](#interpreting-the-svm-coefficients)
- [Notes and Caveats](#notes-and-caveats)

---

## Project Summary

This project predicts whether a patient has gallstones or not based on 38 numerical input features. The target variable is binary:

- `0` = No Gallstone
- `1` = Gallstone

The dataset contains **319 patient records** and **39 columns**:

- 38 columns are input features used as `X`
- 1 column is the target variable used as `y`

The workflow uses a **Linear SVM** because it is suitable for numerical binary classification and still remains interpretable through its learned coefficients. Since SVMs are sensitive to feature scale, the model is trained inside a pipeline with `StandardScaler`.

---

## Main Results

| Item | Value |
|---|---:|
| Dataset shape | 319 rows × 39 columns |
| Number of features in `X` | 38 |
| Target column `y` | `Gallstone Status` |
| Train size | 255 samples |
| Test size | 64 samples |
| Best model | Linear SVM |
| Best `C` | 10 |
| Best `class_weight` | None |
| Best CV F1 | 0.7392 |
| Test Accuracy | 0.8281 |
| Test Precision | 0.8182 |
| Test Recall | 0.8438 |
| Test F1 | 0.8308 |
| Test ROC AUC | 0.8828 |

The model correctly classifies about **82.8%** of the unseen test samples and reaches a **ROC AUC of 0.8828**, showing good separation between the two classes on the held-out test set.

---

## Overview

This project walks through a complete, reproducible ML pipeline:

1. **Load and inspect** the dataset.
2. **Explore** the target distribution and feature correlations.
3. **Split** the data into stratified train/test sets.
4. **Train** a `Pipeline` of `StandardScaler` + `SVC(kernel="linear")` and tune it with `GridSearchCV` (5-fold stratified cross-validation, scored by F1).
5. **Evaluate** on the held-out test set with accuracy, precision, recall, F1, and ROC AUC.
6. **Interpret** the model through the learned linear coefficients.
7. **Persist** the best model to disk with `joblib`.

Everything is implemented in a single, well-commented Jupyter notebook (`code.ipynb`) so it can be run top-to-bottom.

---

## Dataset

The dataset contains 319 patient records. Each record has 38 numerical features (age, gender, body-composition measurements such as muscle mass, fat content, bone mass, blood markers, etc.) plus one binary target column.

| Property | Value | What it means |
|---|---|---|
| Samples | 319 | Number of rows (patients) in the dataset. |
| Features | 38 | Number of input variables used to make a prediction (the target column is not counted). |
| Target column | `Gallstone Status` | The variable we want to predict: `0` = No Gallstone, `1` = Gallstone. |
| Class `0` — No Gallstone | 161 | Number of patients without gallstones (about 50.5%). |
| Class `1` — Gallstone | 158 | Number of patients with gallstones (about 49.5%). |
| Missing values | 0 | No cell in the dataset is empty, so no imputation is needed. |
| Duplicate rows | 0 | Every row is unique, so no deduplication is needed. |
| Train / Test split | 255 / 64 | 80% of the data is used for training and 20% is kept aside for the final, unbiased evaluation. |

The two classes are almost perfectly balanced (161 vs 158). This is important because it means plain accuracy is a meaningful metric here — on a heavily imbalanced dataset, a model could score high accuracy just by always predicting the majority class. F1 is still used for model selection, because it balances precision and recall and is more sensitive to mistakes on either class.

---

## Requirements

- Python 3.9+
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `joblib`
- `jupyter` (to run the notebook)

Install everything with:

```bash
pip install -r requirements.txt
```

| Library | Role in this project |
|---|---|
| `pandas` | Loading the CSV and all tabular data manipulation. |
| `numpy` | Numerical operations (e.g., coloring the correlation bars by sign). |
| `matplotlib` / `seaborn` | Drawing all the figures. |
| `scikit-learn` | The ML machinery: split, scaler, SVM, grid search, and metrics. |
| `joblib` | Saving the trained model to disk. |

---

## Quick Start

1. Put the dataset in place:

   ```bash
   mkdir -p data
   ```

2. Launch the notebook:

   ```bash
   jupyter notebook code.ipynb
   ```

3. Run all cells from top to bottom. The trained model is saved as `linear_svm_gallstone.joblib`, and all figures/tables are written to `readme_assets/`.

---

## Step-by-Step Methodology

### 1. Load and Inspect
The CSV is read with `pandas` (falling back to a `;` separator if needed). Column names are stripped of whitespace, and the code validates that the target column exists. Basic sanity checks (`info()`, missing values, duplicates) confirm the data is clean.

### 2. Exploratory Data Analysis
- A **count plot** shows the target distribution (nearly 50/50).
- A **bar chart** ranks each feature by its Pearson correlation with the target.
- A **heatmap** shows the full correlation matrix to spot redundant features.

### 3. Train / Test Split
`train_test_split(..., test_size=0.2, stratify=y, random_state=42)` keeps the class ratio identical in both splits — important for a small, binary dataset.

### 4. Model: Scaled Linear SVM + Grid Search
A `Pipeline` standardizes features first (`StandardScaler`) and then fits a linear-kernel `SVC`. Scaling is essential for SVMs because the margin and the regularization term `C` are sensitive to feature magnitudes.

```python
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="linear")),
])

param_grid = {
    "svm__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "svm__class_weight": [None, "balanced"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
```

- **`C`** controls the trade-off between a wide margin (small `C`, more regularization) and fitting the training data closely (large `C`, less regularization).
- **`class_weight="balanced"`** is tested as an option to counteract any class imbalance.
- **Stratified 5-fold CV** preserves class proportions in every fold, and **F1** is used as the selection score.

### 5. Evaluation
Predictions are made on the held-out test set, and `decision_function` scores (not hard labels) are used for the ROC curve. Metrics reported: **Accuracy, Precision, Recall, F1, ROC AUC**, plus a full classification report, confusion matrix, and ROC curve.

### 6. Feature Weights
Because the kernel is linear, `svm.coef_` gives one weight per feature — a direct, interpretable measure of each feature's influence and direction (positive pushes toward "Gallstone", negative pushes toward "No Gallstone").

---

## Results

### Best hyperparameters (from GridSearchCV)

Grid search tried every combination of the `C` values and `class_weight` options above, evaluated each one with 5-fold cross-validation, and kept the combination with the highest average F1.

| Parameter | Value | What it means |
|---|---|---|
| `svm__C` | `10` | A relatively strong fit: the model is allowed to use a narrower margin to classify the training data correctly. |
| `svm__class_weight` | `None` | No class re-weighting was needed — consistent with the dataset being almost balanced. |
| Best cross-validation F1 | **0.7392** | The average F1 across the 5 validation folds for the winning configuration. |

### Test-set metrics

These metrics are computed **only once**, on the 64 samples that the model never saw during training or tuning. They estimate how the model will behave on new patients.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Linear SVM | 0.8281 | 0.8182 | 0.8438 | 0.8308 | 0.8828 |

| Metric | Definition | How to read the value |
|---|---|---|
| Accuracy | Fraction of all predictions that were correct. | 82.8% of the test patients were classified correctly. |
| Precision | Of the patients predicted to have gallstones, how many actually did. | When the model says "gallstone", it is right about 81.8% of the time. |
| Recall | Of the patients who actually had gallstones, how many the model found. | The model catches about 84.4% of true gallstone cases. |
| F1 | Harmonic mean of precision and recall. | A single balanced score for the "Gallstone" class: 83.1%. |
| ROC AUC | Area under the ROC curve, computed from the raw decision scores. | 0.88 means the model ranks a random gallstone patient above a random non-gallstone patient about 88% of the time. |

### Classification report

The report breaks precision, recall, and F1 down **per class**. `support` is the number of true samples of each class in the test set (32 + 32 = 64). The `macro avg` row is the unweighted average of the two classes, and `weighted avg` weights each class by its support — since the classes are equal-sized here, the two averages are identical.

```
              precision    recall  f1-score   support

No Gallstone     0.8387    0.8125    0.8254        32
   Gallstone     0.8182    0.8438    0.8308        32

    accuracy                         0.8281        64
   macro avg     0.8284    0.8281    0.8281        64
weighted avg     0.8284    0.8281    0.8281        64
```

The two classes perform almost symmetrically (F1 of 0.825 vs 0.831), which is exactly what you want to see on a balanced dataset: the model is not favoring one class over the other.

---

## Visualizations

### 1. Target distribution

This bar chart counts how many patients belong to each class. Use it to check for class imbalance before training: here the two bars are nearly equal (161 vs 158), so the dataset is balanced and accuracy is a trustworthy metric.

![target_distribution.png](https://github.com/user-attachments/assets/a613ae91-05aa-45f4-bf43-32e31d5614db)

### 2. Correlation of each feature with the target

Each horizontal bar is one feature, and its length is the Pearson correlation with `Gallstone Status`. Red bars (positive correlation) increase the likelihood of gallstones, teal bars (negative correlation) decrease it. This chart is a quick first look at which features the model will find most useful.

![target_correlation.png](https://github.com/user-attachments/assets/91a8d657-284f-47f9-afb9-af8ab45043da)

### 3. Full correlation matrix

The heatmap shows the correlation between every pair of variables: red means positive correlation, blue means negative, and the intensity shows the strength. Bright off-diagonal blocks reveal redundant features (two features that measure almost the same thing), which is useful to know even though a linear SVM can tolerate some redundancy.

![correlation_matrix.png](https://github.com/user-attachments/assets/32ffa9d7-7b56-439e-9d8b-fa3a55e8d83d)

### 4. Confusion matrix and ROC curve (test set)

The left panel is the confusion matrix: rows are the true classes, columns are the predicted classes, so the diagonal cells are the correct predictions and the off-diagonal cells are the two types of error (false positives and false negatives). The right panel is the ROC curve, which plots the true-positive rate against the false-positive rate at every possible decision threshold; the dashed diagonal is a random guess, and the curve's AUC (0.88) summarizes how much better than random the model ranks patients.

![04_confusion_matrix_roc_curve.png](https://github.com/user-attachments/assets/fdb0c2e5-60ad-42a1-b688-f8c7e046d4a1)

### 5. Top 15 SVM coefficients

This bar chart shows the 15 largest-magnitude weights learned by the linear SVM. The sign tells the direction (positive pushes the prediction toward "Gallstone", negative toward "No Gallstone") and the length tells the strength. Because the features were standardized before training, the coefficients are directly comparable with each other.

![top_svm_coefficients.png](https://github.com/user-attachments/assets/66c057ad-0be5-4df3-bb70-5fe818d71620)

---

## Interpreting the SVM Coefficients

A linear SVM learns one weight per feature. The **sign** tells the direction of the effect and the **magnitude** tells how strongly that feature moves the decision. The strongest features were:

| Feature | Coefficient | Direction | Interpretation |
|---|---|---|---|
| C-Reactive Protein (CRP) | +2.88 | Toward Gallstone | Higher CRP (an inflammation marker) is the strongest signal of gallstones. |
| Weight | +2.31 | Toward Gallstone | Heavier patients are more likely to be classified as having gallstones. |
| Gender | −2.29 | Toward No Gallstone | Being in the encoded female class pushes the prediction toward "No Gallstone" in this dataset. |
| Muscle Mass (MM) | −1.48 | Toward No Gallstone | More muscle mass is associated with a lower predicted risk. |
| Total Fat Content (TFC) | −1.40 | Toward No Gallstone | Higher total fat content pushes toward "No Gallstone". |
| Bone Mass (BM) | −1.17 | Toward No Gallstone | Higher bone mass pushes toward "No Gallstone". |
| Age | +1.00 | Toward Gallstone | Older patients are more likely to be classified as having gallstones. |
| Extracellular Water (ECW) | −0.95 | Toward No Gallstone | More extracellular water pushes toward "No Gallstone". |
| Body Protein Content (%) | −0.93 | Toward No Gallstone | Higher protein percentage pushes toward "No Gallstone". |
| Visceral Fat Rating (VFR) | −0.89 | Toward No Gallstone | Higher visceral fat rating pushes toward "No Gallstone". |

Remember that these are **associations learned from the data**, not proof of cause and effect — for example, the "Gender" coefficient reflects how gender was encoded and correlated with other features, so it should be interpreted with care.

---

## Notes and Caveats

- **Small dataset (n = 319):** cross-validation scores vary noticeably between folds; the test F1 (0.83) is higher than the CV F1 (0.74). Treat the exact numbers as indicative rather than definitive.
- **`decision_function` for ROC:** ROC AUC uses the raw SVM decision scores, which is the correct way to rank predictions for a classifier without a `predict_proba` by default.
- **Linear kernel chosen on purpose:** it trades a little accuracy for full coefficient interpretability.
- **Reproducibility:** `random_state=42` is fixed everywhere, so rerunning produces identical splits and results.
