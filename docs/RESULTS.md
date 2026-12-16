# Measured results

Every number in this file is generated from the run artifact `reports/metrics.json` produced by the command below.

```bash
python -m fraud_ml.cli train --config configs/default.yaml --seed 42
```

- Seed: `42`
- Config: `configs/default.yaml`
- MLflow experiment: `fraud-detection` (`sqlite:///mlruns/mlflow.db`)
- Selected base model (by validation PR-AUC): `xgb_unweighted`
- Selected calibration (by validation log loss): `isotonic`
- Final model: `xgb_unweighted+isotonic` (v1.0.0)

## Data and time-aware split

- Raw rows: 284,807; duplicate feature vectors removed (V1-V28 + Amount): 9,144 (of which fraud: 19); clean rows: 275,663.
- Leakage audit passed: **True** (9/9 checks).

| Split | Rows | Frauds | Prevalence | Time range (s) |
|---|---:|---:|---:|---|
| train | 165,398 | 342 | 0.2068% | 0 - 120,294 |
| val | 55,134 | 57 | 0.1034% | 120,295 - 144,951 |
| test | 55,131 | 74 | 0.1342% | 144,952 - 172,792 |

Audit checks:

- `target_not_in_features`: PASS
- `no_missing_values`: PASS
- `features_numeric`: PASS
- `all_expected_columns_used`: PASS
- `exact_duplicates_removed`: PASS
- `no_feature_row_overlap_across_splits`: PASS
- `chronological_split`: PASS
- `no_target_derived_features`: PASS
- `finite_correlations`: PASS

## Candidate models

PR-AUC (average precision) is the primary metric. Model selection uses validation PR-AUC only; test metrics are reported for every candidate for comparison. Imbalance variants: `_balanced` logistic uses `class_weight=balanced`; `xgb_weighted` uses `scale_pos_weight = negatives / positives` on train; `mlp_weighted` uses the same ratio as `pos_weight` in BCE loss.

| Model | Val PR-AUC | Val ROC-AUC | Val log loss | Test PR-AUC | Test ROC-AUC | Test Brier | Test log loss | Train s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_prior | 0.0010 | 0.5000 | 0.00846 | 0.0013 | 0.5000 | 0.00134 | 0.01036 | 0.01 |
| logistic_unweighted | 0.6312 | 0.9679 | 0.00311 | 0.6890 | 0.9719 | 0.00068 | 0.00360 | 0.08 |
| logistic_balanced | 0.7714 | 0.9705 | 0.12249 | 0.7630 | 0.9816 | 0.02443 | 0.10414 | 0.14 |
| xgb_unweighted | 0.7830 | 0.9827 | 0.00220 | 0.7962 | 0.9756 | 0.00040 | 0.00283 | 1.14 |
| xgb_weighted | 0.7681 | 0.9771 | 0.00302 | 0.7908 | 0.9712 | 0.00059 | 0.00345 | 1.06 |
| mlp_unweighted | 0.7608 | 0.9316 | 0.00283 | 0.8110 | 0.9618 | 0.00044 | 0.00287 | 1.83 |
| mlp_weighted | 0.7825 | 0.9498 | 0.09058 | 0.7978 | 0.9745 | 0.01658 | 0.07926 | 0.82 |

## Probability calibration

Calibrators are fitted on the validation split for the selected base model (`xgb_unweighted`). The calibration method is chosen by validation log loss.

| Method | Val log loss | Val Brier | Val ECE | Test log loss | Test Brier | Test ECE |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.00220 | 0.00033 | 0.00021 | 0.00283 | 0.00040 | 0.00034 |
| sigmoid | 0.00251 | 0.00033 | 0.00010 | 0.00306 | 0.00042 | 0.00016 |
| isotonic | 0.00186 | 0.00030 | 0.00000 | 0.00317 | 0.00039 | 0.00019 |

Selected calibration: **isotonic**. Reliability diagram: `reports/figures/calibration_test.png`.

## Cost-based threshold

Cost model: a false positive triggers a manual review costing $10.00; a false negative costs the transaction's `Amount` (chargeback loss). Threshold candidates are validation predicted probabilities; the threshold minimising validation total cost is selected, then applied unchanged to the test split.

- Selected threshold: **0.500000** (validation expected cost $4530.86, validation alert rate 0.0798%).

### Held-out test split at different decision rules

| Rule | Threshold | Precision | Recall | F1 | Alert rate | Missed frauds | False positives | Total cost | Cost / transaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| selected_threshold | 0.500000 | 0.9123 | 0.7027 | 0.7939 | 0.1034% | 22 | 5 | 3730.10 | 0.06766 |
| threshold_0.5 | 0.500000 | 0.9123 | 0.7027 | 0.7939 | 0.1034% | 22 | 5 | 3730.10 | 0.06766 |
| flag_none | 1.000000 | 0.0000 | 0.0000 | 0.0000 | 0.0000% | 74 | 0 | 7727.67 | 0.14017 |
| flag_all | -1.000000 | 0.0013 | 1.0000 | 0.0027 | 100.0000% | 0 | 55057 | 550570.00 | 9.98658 |

At the selected threshold on test: missed-fraud cost $3680.10, alert cost $50.00, savings vs. flagging nothing $3997.57, savings vs. flagging all $44848178.70.

## Final artifact

- Model bundle: `models/model.joblib` (features: 29).
- Metrics JSON: `reports/metrics.json`.
- Calibration figure: `reports/figures/calibration_test.png`.
- Figures: `reports/figures`.
- Serve locally: `make run` then `POST http://localhost:8000/score`.

## Reproduce

```bash
make setup
make data
make eda
make train
make test
make lint
```
