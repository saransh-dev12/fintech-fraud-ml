"""Command-line interface for data, EDA and training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from fraud_ml.config import load_config
from fraud_ml.data import ensure_dataset
from fraud_ml.eda import run_eda
from fraud_ml.train import train_models

DEFAULT_CONFIG = "configs/default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fraud-ml", description="Fraud modelling CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_data = sub.add_parser("data", help="Download/parse/cache the dataset")
    p_data.add_argument("--config", default=DEFAULT_CONFIG)
    p_data.add_argument("--force", action="store_true", help="Re-download raw file")

    p_eda = sub.add_parser("eda", help="Run EDA and write docs/EDA.md")
    p_eda.add_argument("--config", default=DEFAULT_CONFIG)

    p_train = sub.add_parser("train", help="Train, calibrate, select threshold, log to MLflow")
    p_train.add_argument("--config", default=DEFAULT_CONFIG)
    p_train.add_argument("--seed", type=int, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config, seed=getattr(args, "seed", None))
    if args.command == "data":
        df = ensure_dataset(cfg.data, force=args.force)
        print(f"Dataset ready: rows={len(df):,} cols={len(df.columns)}")
    elif args.command == "eda":
        stats = run_eda(cfg, config_path=args.config)
        print(
            f"EDA complete: clean_rows={stats['clean_rows']:,} "
            f"frauds={stats['clean_fraud']:,} -> {cfg.artifacts.eda_path}"
        )
    elif args.command == "train":
        train_models(cfg, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
