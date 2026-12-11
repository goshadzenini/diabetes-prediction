# Diabetes Diagnosis Prediction (`diabetes-prediction`)

A binary classification machine learning project predicting diabetes outcome (`Outcome`: `0` = non-diabetic, `1` = diabetic) on the **Pima Indians Diabetes Database** (`768` records, `8` clinical/demographic features) using Python, `pandas`, `NumPy`, and `scikit-learn`

---

## Dataset Overview

- **Source:** Pima Indians Diabetes Dataset (`diabetes.csv`, 768 rows × 9 columns
- **Target Variable:** `Outcome` (`0`: 500 non-diabetic cases, `1`: 268 diabetic cases — ~65.1% vs. ~34.9%)
- **Features (`X`):**
  - `Pregnancies` — Number of pregnancies (integer count; `0` is a valid value
  - `Glucose` — Plasma glucose concentration
  - `BloodPressure` — Diastolic blood pressure (mm Hg)
  - `SkinThickness` — Triceps skin fold thickness (mm)
  - `Insulin` — 2-Hour serum insulin (mu U/ml)
  - `BMI` — Body mass index ($\text{weight in kg} / (\text{height in m})^2$)
  - `DiabetesPedigreeFunction` — Diabetes pedigree function
  - `Age` — Age in years

---

## Data Preprocessing & Methodology

1. **Handling Implicit Missing Values (`0` → `NaN`):**
   - In `Glucose` (5 missing), `BloodPressure` (35 missing), `SkinThickness` (227 missing), `Insulin` (374 missing), and `BMI` (11 missing), `0` values represent missing measurements rather than biological zeros, so they are replaced with `np.nan` in `df_clean` prior to splitting features (`X`) and target (`Y`). `Pregnancies` retains `0` values
2. **Stratified Train/Test Split:**
   - Split `80%` train (`614` samples) and `20%` test (`154` samples) using `train_test_split(..., test_size=0.2, stratify=Y, random_state=42)` to preserve class balance across splits
3. **Leak-Free `Pipeline` & 5-Fold Stratified Cross-Validation:**
   - Each candidate model is wrapped inside a `Pipeline` (`SimpleImputer(strategy="median")` → `StandardScaler()` → classifier) so missing-value imputation and feature scaling are fit strictly inside each training fold, avoiding data leakage and feature-name mismatches during inference
   - Evaluated via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `cross_validate` across `accuracy`, `precision`, `recall`, `f1`, and `roc_auc`.

---

## Cross-Validation Results (5-Fold CV on Training Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVC (`linear`)** | `0.7882 (+/- 0.0168)` | `0.7672 (+/- 0.0566)` | `0.5701 (+/- 0.0312)` | `0.6524 (+/- 0.0233)` | **`0.8446 (+/- 0.0158)`** |
| **SVC (`rbf`)** | `0.7801 (+/- 0.0136)` | `0.7415 (+/- 0.0644)` | `0.5842 (+/- 0.0572)` | `0.6485 (+/- 0.0187)` | `0.8333 (+/- 0.0228)` |
| **LogisticRegression** | `0.7882 (+/- 0.0191)` | `0.7638 (+/- 0.0598)` | `0.5748 (+/- 0.0227)` | **`0.6545 (+/- 0.0244)`** | `0.8434 (+/- 0.0185)` |
| **RandomForest** | `0.7736 (+/- 0.0268)` | `0.7100 (+/- 0.0679)` | **`0.6075 (+/- 0.0158)`** | `0.6528 (+/- 0.0251)` | `0.8195 (+/- 0.0220)` |

`SVC (linear)` (alongside `LogisticRegression`) achieves top cross-validation performance on `accuracy`, `precision`, `f1`, and `roc_auc`, and was selected for final training on the full training set.

---

## Final Model Evaluation (Hold-Out Test Set, `n = 154`)

- **Train Accuracy:** `0.7866`
- **Test Accuracy:** `0.7013`
- **Test ROC-AUC:** `0.8131`

**Confusion Matrix (Test):**
```text
[[82 18]
 [28 26]]
