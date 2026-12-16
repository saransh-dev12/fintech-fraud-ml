"""Shared test fixtures. All tests use synthetic data and never hit the network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def make_synthetic_frame(n: int = 900, seed: int = 7, fraud_rate: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {"Time": np.arange(n, dtype=float) * 10.0}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(size=n)
    data["Amount"] = np.abs(rng.normal(loc=100.0, scale=50.0, size=n)) + 1.0
    logits = 2.2 * data["V1"] - 1.8 * data["V2"] + 0.8 * data["V3"]
    probs = 1.0 / (1.0 + np.exp(-logits))
    threshold = np.quantile(probs, 1.0 - fraud_rate)
    # Keep a few guaranteed positives/negatives.
    y = (probs >= threshold).astype(int)
    y[:3] = 1
    y[3:6] = 0
    data["Class"] = y.astype("int8")
    return pd.DataFrame(data)


def valid_transaction_payload(transaction_id: str = "tx-1") -> dict[str, Any]:
    rng = np.random.default_rng(123)
    payload: dict[str, Any] = {"transaction_id": transaction_id}
    for i in range(1, 29):
        payload[f"V{i}"] = float(rng.normal())
    payload["Amount"] = 42.5
    return payload


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_frame()


@pytest.fixture(scope="session")
def tiny_config(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    root = tmp_path_factory.mktemp("tiny_run")
    frame = make_synthetic_frame(n=1200, seed=11, fraud_rate=0.10)
    processed = root / "data" / "processed" / "creditcard.csv"
    processed.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(processed, index=False)
    default_cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    cfg = dict(default_cfg)
    cfg["seed"] = 7
    cfg["data"] = {
        **default_cfg["data"],
        "raw_path": str(root / "data" / "raw" / "creditcard.arff"),
        "processed_path": str(processed),
    }
    cfg["xgb"] = {**default_cfg["xgb"], "n_estimators": 15, "max_depth": 3, "n_jobs": 1}
    cfg["mlp"] = {
        **default_cfg["mlp"],
        "hidden_dims": [8, 4],
        "max_epochs": 2,
        "batch_size": 256,
        "patience": 1,
    }
    cfg["mlflow"] = {
        "experiment_name": "fraud-detection-test",
        "tracking_uri": f"sqlite:///{root}/mlruns/mlflow.db",
    }
    cfg["artifacts"] = {
        "model_path": str(root / "models" / "model.joblib"),
        "metrics_path": str(root / "reports" / "metrics.json"),
        "leakage_path": str(root / "reports" / "leakage_audit.json"),
        "eda_path": str(root / "docs" / "EDA.md"),
        "results_path": str(root / "docs" / "RESULTS.md"),
        "figures_dir": str(root / "reports" / "figures"),
    }
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    return cfg, cfg_path


@pytest.fixture(scope="session")
def trained_run(tiny_config: tuple[dict[str, Any], Path]):
    from fraud_ml.config import load_config
    from fraud_ml.train import train_models

    _, cfg_path = tiny_config
    cfg = load_config(cfg_path)
    metrics = train_models(cfg, config_path=str(cfg_path))
    return cfg, metrics
