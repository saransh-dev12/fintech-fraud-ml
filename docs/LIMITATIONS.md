# Limitations and environment notes

This file records what could not be run or verified, plus known methodological limits.
It is updated alongside the code rather than hiding gaps.

## Environment and verification gaps

- **Docker build verified locally, with caveats:** `docker build -t fintech-fraud-ml:test .`
  succeeded after `make train` (the Docker context must contain `models/model.joblib`,
  which is gitignored). The container was smoke-tested (`GET /health`, `POST /score`).
  The image installs the CPU-only Torch wheel via the PyTorch CPU index because default
  Linux PyPI Torch pulled multi-GB CUDA wheels; the first build attempt also hit a
  transient pip read timeout on a large wheel, so the Dockerfile uses longer pip timeouts
  and retries.
- **GitHub Actions CI not executed here:** no push or remote is allowed; the workflow
  `.github/workflows/ci.yml` runs `pip install --extra-index-url
  https://download.pytorch.org/whl/cpu -e ".[dev]"`, `ruff check .` and `pytest` with
  Python 3.11. The same lint and test commands were run locally and pass; the Docker
  install path using the same pins and CPU Torch index also succeeded locally.
- **macOS arm64 OpenMP/PyTorch conflict:** importing PyTorch before XGBoost in the same
  process segfaulted in this environment, and multi-threaded Torch after XGBoost hung.
  Workaround in `src/fraud_ml/models.py`: import XGBoost before Torch and set
  `torch.set_num_threads(1)`. This makes local training reliable; on Linux it is harmless
  but single-threaded Torch may be slower than multi-threaded.
- **Dataset download:** the UCI static ZIP URL returned HTTP 404 during development, so
  the loader downloads the OpenML ARFF file (file id `1673544`) directly. The ARFF file
  is ~150 MB and took on the order of a minute or two to download on the build machine.
  `sklearn.datasets.fetch_openml(data_id=1597)` drops the `Time` column in its returned
  frame (29 features instead of 30), so it was not used for loading.
- **No GPU training:** all models train on CPU. The PyTorch MLP is small (two hidden
  layers 64/32) and trains in seconds on the full training split.

## Methodological limitations

- **Single time-aware split:** chronological 60/20/20 split with equal timestamps kept
  together. There is no cross-validation or multiple time folds, so validation/test
  estimates come from few fraud events (57 validation frauds, 74 test frauds) and are
  noisy.
- **Validation reuse:** validation is used for MLP early stopping, base model selection,
  calibration fitting and cost-threshold selection. Test is never used for selection and
  is only reported afterward, but calibration/threshold selection has no separate
  holdout calibration split.
- **Calibration choice instability:** isotonic calibration had the best validation log
  loss but worse test log loss than uncalibrated XGBoost. With so few validation frauds,
  calibration method choice is fragile.
- **Cost assumptions:** false-positive review cost is fixed at $10.00 and false-negative
  cost equals the transaction `Amount`. These are illustrative assumptions, not measured
  business costs. Different costs change the optimal threshold and reported savings.
- **Deduplication choice:** 9,144 duplicate feature vectors (V1-V28 + Amount) were removed
  before splitting to prevent identical inputs crossing partitions; this includes 19
  fraud rows and 8,063 feature duplicates that differ only by timestamp/other
  non-feature columns. This changes prevalence (473/275,663 = 0.1716%).
- **No feature engineering beyond PCA features + Amount:** raw `Time` is excluded from
  model features because it is a dataset-relative seconds index that would not generalise
  as a raw feature. Time-of-day features could be added later with an API contract for
  timestamps.
- **No drift/fairness evaluation:** no customer demographics or temporal future data are
  available. Model behaviour under drift, adversarial inputs, or new fraud patterns is
  untested. API inputs are only checked for schema/type/finite values, not for
  out-of-distribution values.
- **Service hardening:** FastAPI service has no authentication, rate limiting, request
  logging, or concurrency/load testing. Model is loaded from a local joblib file; there
  is no model registry integration beyond MLflow run artifacts.
