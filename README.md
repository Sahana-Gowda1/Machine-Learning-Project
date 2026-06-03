# Machine Learning Project — Student ID 38

**Course:** Applied AI / MAI  
**Institution:** Ostbayerische Technische Hochschule Amberg-Weiden (OTH-AW)  
**Supervisor:** Prof. Dr. Patrick Levi

---

## Overview

This project solves two regression tasks on a high-dimensional anonymized dataset (`dataset_38.csv`, 10,000 samples × 273 features):

- **Task 1 — Supervised Regression:** Predict `target01` using XGBoost with feature selection and hyperparameter tuning.
- **Task 2 — Edge-Deployable Rule System:** Predict `target02` using a compact, interpretable rule-based system with no ML libraries at runtime.

---

## Repository Structure

```
.
├── task1.ipynb           # Task 1: XGBoost regression pipeline
├── task2.ipynb           # Task 2: Decision tree rule extraction
├── framework_38.py       # Final rule-based predictor (Task 2 deliverable)
├── report_38.pdf         # Full project report
└── README.md
```

> **Note:** The datasets (`dataset_38.csv`, `target_38.csv`, `EVAL_38.csv`) are not included in this repository.

---

## Task 1 — Supervised Regression (`task1.ipynb`)

**Goal:** Predict the continuous target variable `target01`.

**Pipeline:**
1. Data quality checks (no missing values found)
2. Exploratory data analysis — correlation analysis, outlier detection
3. XGBoost baseline trained on all 273 features
4. Feature importance analysis → top-10 feature subset selected
5. Hyperparameter optimization with `RandomizedSearchCV` + nested cross-validation
6. Final model retrained on full training data → predictions saved to `EVAL_target01_38.csv`

**Results:**

| Stage | RMSE | R² |
|---|---|---|
| Baseline (all features) | ~0.189 | ~0.387 |
| Top-10 features | ~0.142 | ~0.653 |
| After hyperparameter tuning | ~0.096 | ~0.843 |

---

## Task 2 — Rule-Based Predictor (`task2.ipynb` + `framework_38.py`)

**Goal:** Predict `target02` using only simple comparisons and arithmetic — no ML libraries allowed at runtime (edge device constraint).

**Approach:**
1. Pearson correlation screening to shortlist relevant features
2. Shallow `DecisionTreeRegressor` (depth=3, min leaf=200) trained to identify regime boundaries
3. Key features identified: `feat_18`, `feat_189`, `feat_208`
4. Constant leaf values replaced with piecewise linear equations (fitted per leaf region)
5. Rules implemented inside `framework_38.py`

**Performance on training data:**

| Metric | Value |
|---|---|
| MAE | ~0.2355 |
| RMSE | ~0.3029 |
| R² | ~0.9387 |

**Rule structure (simplified):**

```
if feat_18 ≤ 0.1999:
    → split further by feat_189 and feat_208 (leaves L1–L4)
elif feat_18 ≤ 0.7000:
    → split by feat_189 (leaves L5–L6)
else:
    → split by feat_208 (leaves L7–L8)
```

---

## Running the Rule-Based Predictor

```bash
python framework_38.py --eval_file_path path/to/EVAL_38.csv
```

No additional packages beyond `numpy` and `pandas` are required.

---

## Dependencies

```
python >= 3.8
numpy
pandas
scikit-learn
xgboost
```

Install with:

```bash
pip install numpy pandas scikit-learn xgboost
```

---

## References

- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016  
- Breiman et al., *Classification and Regression Trees*, 1984  
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 2011
