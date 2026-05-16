# Retail Sales Prediction and Customer-Type Classification

An end-to-end machine-learning pipeline on a real supermarket sales dataset that combines **regression** (predicting gross income and unit price) with **classification** (predicting customer type, gender, and purchase day) — covering the full ML lifecycle from EDA through model selection, regularization, evaluation, and serialization.

## Why this project?

Real retail data has the messy mix of numeric and categorical features that an ML engineer actually sees in industry. The dataset is small enough to iterate quickly but rich enough to exercise the full workflow: encoding, scaling, regularization tuning, model comparison, and pipeline serialization with `joblib`.

## What's inside

### Regression
- Multiple linear regression for **gross income** prediction, with and without **Lasso (L1)** regularization
- Multiple linear regression for **unit price** prediction, same regularization comparison
- Cross-validated tuning of the Lasso α via grid search

### Classification
- **Customer type** (Member vs. Normal) — Random Forest with hyperparameter tuning
- **Gender** prediction from the purchase record
- **Day of the week** prediction (multi-class, using logistic regression and random forest baselines)
- Categorical encoders fit on training data and serialized so test-time predictions are reproducible

### Workflow

1. Exploratory data analysis and visualization of feature distributions
2. Train / validation / test split with stratification where appropriate
3. Categorical encoding (per-column encoders saved to disk)
4. Model training with cross-validation
5. Regularization tuning (Lasso, RF depth and `n_estimators`)
6. Held-out test-set evaluation with MSE / R² for regression and accuracy / F1 for classification

## Repository Layout

```
.
├── training.ipynb               # Full training pipeline with EDA and tuning
├── test.ipynb                   # Loads saved models and reproduces test metrics
├── Project-Notebook.ipynb       # Original development notebook
├── supermarket_sales.csv        # Source dataset
├── train_data.csv / test_data.csv / sales_test.csv  # Pre-split data
├── *.joblib / *.pkl             # Serialized encoders and trained models
└── Report.pdf                   # Technical write-up
```

## Getting Started

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

Run `training.ipynb` end-to-end, or jump to `test.ipynb` to load the saved models and reproduce the reported metrics without retraining.

## Tech Stack

scikit-learn · pandas · NumPy · Matplotlib · seaborn · joblib

## Author

Goshtasb Shahriari Mehr

> ⚠️ **Academic-integrity notice:** This repository is published solely as a portfolio sample of my own past work. **Do not copy, fork-for-submission, or otherwise reuse any portion of this code, notebooks, or report as your own academic work in any course.** Doing so is plagiarism and an academic-integrity violation that will be detected and penalized — including potential course failure or expulsion. If you found this repository while searching for an assignment solution, please close the page and write your own.

## License

MIT
