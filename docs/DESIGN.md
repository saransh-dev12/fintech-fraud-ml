# High-level design

## Problem
Flag fraudulent transactions where fraud is rare (<1% of rows) and misses and false alarms have different costs.

## Pipeline
1. **Data**: public dataset (OpenML/UCI), documented source and licence; EDA notebook.
2. **Splits**: time-aware train/validation/test; leakage audit (target, future, duplicate-entity leakage).
3. **Models**: dummy and logistic baselines -> XGBoost/LightGBM -> PyTorch MLP.
4. **Evaluation**: PR-AUC primary; ROC-AUC, recall at fixed precision; calibration curves and Brier score.
5. **Decisioning**: probability calibration + threshold chosen to minimise a stated business cost (cost of a miss vs. cost of a review).
6. **Experiment tracking**: MLflow runs, params, metrics, artefacts.
7. **Serving**: FastAPI scoring endpoint with pydantic schemas, Docker image, API contract tests.
8. **Documentation**: model card, error analysis, limitations.

## Stack
Python 3.11, pandas, scikit-learn, XGBoost/LightGBM, PyTorch, MLflow, FastAPI, Docker, pytest, ruff, GitHub Actions.
