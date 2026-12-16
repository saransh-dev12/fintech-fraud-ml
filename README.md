# fintech-fraud-ml

Fraud detection on a public credit-card dataset, built as a reproducible, end-to-end
ML project: data ingestion and EDA, leakage audit, time-aware split, enhanced baselines,
gradient boosting, a PyTorch MLP, class-imbalance comparisons, probability calibration,
cost-based threshold selection, MLflow tracking, and a FastAPI scoring service.

## Problem statement

Given anonymised transaction features (V1-V28 PCA components and `Amount`), predict the
probability that a transaction is fraudulent. Fraud is rare (0.1716% of rows after
deduplication), so **PR-AUC (average precision)** is the primary metric rather than
accuracy or ROC-AUC. The decision threshold is chosen from an explicit cost model rather
than fixed at 0.5:
- false positive -> manual review costs **$10.00**;
- false negative -> chargeback loss equal to the transaction **`Amount`**.

## Dataset and licence

- **Credit Card Fraud Detection** (ULB Machine Learning Group / Worldline, September 2013
  European cardholders), OpenML dataset id `1597`, raw ARFF file id `1673544`:
  <https://www.openml.org/d/1597>
- The loader downloads the raw ARFF directly (the `sklearn.datasets.fetch_openml` frame
  omits the `Time` column needed for a time-aware split). Data is cached under `data/raw/`
  and `data/processed/` (both gitignored).
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0) as stated on the
  UCI Machine Learning Repository page
  (<https://archive.ics.uci.edu/dataset/257/credit+card+fraud+detection>); OpenML metadata
  lists the licence as "Public".
- **Citation:** A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, "Calibrating
  Probability with Undersampling for Unbalanced Classification", IEEE CIDM 2015.
- All features are numeric/anonymised; no personal data is included.

## Results (measured)

Full tables, audit output, calibration details and cost comparisons are in
[`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/EDA.md`](docs/EDA.md). Headline numbers
from the run below (seed `42`, config `configs/default.yaml`):

```bash
python -m fraud_ml.cli train --config configs/default.yaml --seed 42
```

- 284,807 raw rows; 9,144 duplicate feature vectors removed before splitting (19 frauds);
  275,663 clean rows with 473 fraud rows (prevalence 0.1716%).
- Chronological split: train 165,398 rows / val 55,134 / test 55,131. Leakage audit:
  9/9 checks pass.
- Selected base model (by validation PR-AUC): `xgb_unweighted`.
- Selected calibration (by validation log loss): `isotonic`; selected validation cost
  threshold: `0.5`.

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Brier |
|---|---:|---:|---:|---:|
| dummy_prior | 0.0010 | 0.0013 | 0.5000 | 0.00134 |
| logistic_unweighted | 0.6312 | 0.6890 | 0.9719 | 0.00068 |
| logistic_balanced | 0.7714 | 0.7630 | 0.9816 | 0.02443 |
| xgb_unweighted | 0.7830 | 0.7962 | 0.9756 | 0.00040 |
| xgb_weighted | 0.7681 | 0.7908 | 0.9712 | 0.00059 |
| mlp_unweighted | 0.7608 | 0.8110 | 0.9618 | 0.00044 |
| mlp_weighted | 0.7825 | 0.7978 | 0.9745 | 0.01658 |

Held-out test performance of the final calibrated model (`xgb_unweighted+isotonic`) at the
validation-selected threshold: precision 0.9123, recall 0.7027, F1 0.7939, 5 false
positives, 22 missed frauds out of 74, total cost $3730.10 (vs $7727.67 flagging nothing).

See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for intended use and risks, and
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) for known limitations and environment notes.

## Project layout

```text
configs/default.yaml        versioned experiment config (seed, split, cost, model params)
src/fraud_ml/
  data.py                   OpenML ARFF download, parse, schema validation, caching
  split.py                  feature-vector dedup, time-aware split, leakage audit
  eda.py                    measured EDA report + figures
  metrics.py                PR-AUC, ROC-AUC, Brier/log loss, calibration, cost threshold
  models.py                 dummy, logistic, XGBoost, PyTorch MLP, calibrators
  train.py                  end-to-end training + MLflow tracking + artifact bundle
  report.py                 generates docs/RESULTS.md from measured metrics JSON
  api.py                    FastAPI scoring service (pydantic schemas)
  cli.py                    `python -m fraud_ml.cli data|eda|train`
tests/                      unit, leakage, pipeline and API contract tests (synthetic data)
docs/                       RESULTS.md, EDA.md, MODEL_CARD.md, LIMITATIONS.md
reports/                    measured metrics JSON, audit JSON, figures
Dockerfile, Makefile, .github/workflows/ci.yml
```

## Reproduce

Requirements: Python 3.11, `make`, network access for the first dataset download.
(`make setup` creates `.venv` and installs exact pinned dependencies.)

```bash
make setup
make data     # download + parse + cache dataset
make eda      # docs/EDA.md + reports/figures/*.png
make train    # model comparison, calibration, threshold, MLflow, docs/RESULTS.md
make test     # pytest (synthetic fixtures, no network)
make lint     # ruff
```

MLflow runs are logged to a local SQLite store at `mlruns/mlflow.db` (gitignored):

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

To verify reproducibility, rerun the training command with the same seed and compare
`reports/metrics.json`.

## Scoring API

`make train` writes the model bundle to `models/model.joblib`. Start the service:

```bash
make run
# GET http://localhost:8000/health
# GET http://localhost:8000/model
# POST http://localhost:8000/score
# POST http://localhost:8000/score/batch
```

Example request (`V1`..`V28` and `Amount` are required; extra fields are rejected):

```bash
curl -s -X POST http://localhost:8000/score \
  -H 'Content-Type: application/json' \
  -d '{"transaction_id":"demo","V1":-1.36,"V2":-0.07,"V3":2.54,"V4":1.38,"V5":-0.34,
       "V6":0.46,"V7":0.24,"V8":0.10,"V9":0.36,"V10":0.09,"V11":-0.55,"V12":-0.62,
       "V13":-0.99,"V14":-0.31,"V15":1.47,"V16":-0.47,"V17":0.21,"V18":0.03,"V19":0.40,
       "V20":0.25,"V21":-0.02,"V22":0.28,"V23":-0.11,"V24":0.07,"V25":0.13,"V26":-0.19,
       "V27":0.13,"V28":-0.02,"Amount":149.62}'
```

Response fields: `transaction_id`, `fraud_probability` (calibrated), `threshold`,
`flagged` (`probability >= threshold`), `model_name`, `model_version`. Validation errors
return 422; a missing model bundle returns HTTP 503 on scoring while `/health` reports
`"model_loaded": false`.

## Docker

The image expects `models/model.joblib` to exist in the build context, so train first:

```bash
make train
make docker-build
docker run -p 8000:8000 fintech-fraud-ml:latest
```

The image installs CPU-only PyTorch wheels (via the PyTorch CPU index) to avoid CUDA
dependencies; locally the build and container `/health` + `/score` smoke test were
verified (see `docs/LIMITATIONS.md`).

## Limitations

See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md). Key points: single time-based split with
few frauds in validation/test, validation reused for calibration and threshold selection,
an assumed review cost of $10, no production hardening/drift monitoring, and GitHub
Actions has not run remotely (local lint/tests and a local Docker build + container smoke
test passed).

## Design
See [docs/DESIGN.md](docs/DESIGN.md) for the high-level design and [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) for the plan.
