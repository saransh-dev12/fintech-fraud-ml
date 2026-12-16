"""Typed configuration loading for fraud_ml."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    data_id: int
    download_url: str
    source_page: str
    raw_path: str
    processed_path: str
    target: str
    time_column: str
    amount_column: str
    feature_columns: list[str]


@dataclass(frozen=True)
class SplitConfig:
    train_frac: float
    val_frac: float
    test_frac: float


@dataclass(frozen=True)
class CostConfig:
    fp_cost: float
    fn_cost_mode: str


@dataclass(frozen=True)
class LogisticConfig:
    C: float
    max_iter: int


@dataclass(frozen=True)
class XGBConfig:
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    min_child_weight: float
    reg_lambda: float
    n_jobs: int


@dataclass(frozen=True)
class MLPConfig:
    hidden_dims: list[int]
    dropout: float
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int


@dataclass(frozen=True)
class MLflowConfig:
    experiment_name: str
    tracking_uri: str


@dataclass(frozen=True)
class ArtifactsConfig:
    model_path: str
    metrics_path: str
    leakage_path: str
    eda_path: str
    results_path: str
    figures_dir: str


@dataclass(frozen=True)
class Config:
    seed: int
    data: DataConfig
    split: SplitConfig
    cost: CostConfig
    logistic: LogisticConfig
    xgb: XGBConfig
    mlp: MLPConfig
    mlflow: MLflowConfig
    artifacts: ArtifactsConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _build(cls: type, values: dict[str, Any]) -> Any:
    allowed = {f.name for f in cls.__dataclass_fields__.values()}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path, seed: int | None = None) -> Config:
    """Load and validate a YAML config. Optionally override the seed."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a mapping")
    cfg = Config(
        seed=int(raw["seed"]),
        data=_build(DataConfig, raw["data"]),
        split=_build(SplitConfig, raw["split"]),
        cost=_build(CostConfig, raw["cost"]),
        logistic=_build(LogisticConfig, raw["logistic"]),
        xgb=_build(XGBConfig, raw["xgb"]),
        mlp=_build(MLPConfig, raw["mlp"]),
        mlflow=_build(MLflowConfig, raw["mlflow"]),
        artifacts=_build(ArtifactsConfig, raw["artifacts"]),
        raw=raw,
    )
    total = cfg.split.train_frac + cfg.split.val_frac + cfg.split.test_frac
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1, got {total}")
    if cfg.cost.fn_cost_mode != "amount":
        raise ValueError("Only fn_cost_mode='amount' is supported")
    if seed is not None:
        cfg = replace(cfg, seed=int(seed))
    return cfg
