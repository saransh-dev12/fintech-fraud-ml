"""Training pipeline: candidates, imbalance variants, calibration, cost threshold, MLflow."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np

from fraud_ml.config import Config
from fraud_ml.data import ensure_dataset
from fraud_ml.metrics import (
    calibration_bins,
    classification_at_threshold,
    cost_at_threshold,
    prob_metrics,
    select_threshold_by_cost,
)
from fraud_ml.models import (
    CalibratedModel,
    build_dummy,
    build_logistic,
    build_mlp,
    build_xgb,
    set_seed,
)
from fraud_ml.report import write_results
from fraud_ml.split import build_splits


def _ensure_mlflow_dir(tracking_uri: str) -> None:
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif tracking_uri.startswith("file://"):
        Path(tracking_uri.replace("file://", "", 1)).mkdir(parents=True, exist_ok=True)


def _plot_calibration(
    y_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    selected: str,
    figures_dir: Path,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    for method, probs in test_probs.items():
        bins = calibration_bins(y_test, probs, n_bins=10)["bins"]
        xs = [b["mean_pred"] for b in bins if b["mean_pred"] is not None]
        ys = [b["fraud_rate"] for b in bins if b["fraud_rate"] is not None]
        marker = "o" if method == selected else "."
        width = 2.0 if method == selected else 1.0
        ax.plot(xs, ys, marker=marker, linewidth=width, label=f"{method} (test)")
    ax.set_xlabel("Mean predicted fraud probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Reliability diagram on held-out test set")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    out = figures_dir / "calibration_test.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return str(out)


def train_models(cfg: Config, config_path: str) -> dict[str, Any]:
    """Run the full modelling pipeline and write artifacts + docs."""
    set_seed(cfg.seed)
    seed = cfg.seed
    raw = ensure_dataset(cfg.data)
    splits, audit = build_splits(
        raw,
        cfg.split,
        cfg.data.feature_columns,
        cfg.data.target,
        cfg.data.time_column,
    )
    if not audit["passed"]:
        raise RuntimeError(f"Leakage audit failed: {audit['checks']}")

    model_reports_dir = Path(cfg.artifacts.metrics_path).parent
    model_reports_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg.artifacts.leakage_path).parent.mkdir(parents=True, exist_ok=True)
    Path(cfg.artifacts.leakage_path).write_text(json.dumps(audit, indent=2))

    feature_cols = cfg.data.feature_columns
    target = cfg.data.target
    amount_col = cfg.data.amount_column
    X_train = splits["train"][feature_cols]
    y_train = splits["train"][target].to_numpy(dtype=int)
    X_val = splits["val"][feature_cols]
    y_val = splits["val"][target].to_numpy(dtype=int)
    X_test = splits["test"][feature_cols]
    y_test = splits["test"][target].to_numpy(dtype=int)
    amt_val = splits["val"][amount_col].to_numpy(dtype=float)
    amt_test = splits["test"][amount_col].to_numpy(dtype=float)

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = float(neg / max(pos, 1))

    _ensure_mlflow_dir(cfg.mlflow.tracking_uri)
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    model_specs: list[tuple[str, Any, dict[str, Any], bool]] = [
        (
            "dummy_prior",
            build_dummy(),
            {"model_family": "dummy", "strategy": "prior"},
            False,
        ),
        (
            "logistic_unweighted",
            build_logistic(cfg.logistic, seed, class_weight=None),
            {
                "model_family": "logistic_regression",
                "C": cfg.logistic.C,
                "max_iter": cfg.logistic.max_iter,
                "class_weight": "none",
            },
            False,
        ),
        (
            "logistic_balanced",
            build_logistic(cfg.logistic, seed, class_weight="balanced"),
            {
                "model_family": "logistic_regression",
                "C": cfg.logistic.C,
                "max_iter": cfg.logistic.max_iter,
                "class_weight": "balanced",
            },
            False,
        ),
        (
            "xgb_unweighted",
            build_xgb(cfg.xgb, seed, scale_pos_weight=1.0),
            {
                "model_family": "xgboost",
                "n_estimators": cfg.xgb.n_estimators,
                "max_depth": cfg.xgb.max_depth,
                "learning_rate": cfg.xgb.learning_rate,
                "subsample": cfg.xgb.subsample,
                "colsample_bytree": cfg.xgb.colsample_bytree,
                "min_child_weight": cfg.xgb.min_child_weight,
                "reg_lambda": cfg.xgb.reg_lambda,
                "scale_pos_weight": 1.0,
            },
            False,
        ),
        (
            "xgb_weighted",
            build_xgb(cfg.xgb, seed, scale_pos_weight=scale_pos_weight),
            {
                "model_family": "xgboost",
                "n_estimators": cfg.xgb.n_estimators,
                "max_depth": cfg.xgb.max_depth,
                "learning_rate": cfg.xgb.learning_rate,
                "subsample": cfg.xgb.subsample,
                "colsample_bytree": cfg.xgb.colsample_bytree,
                "min_child_weight": cfg.xgb.min_child_weight,
                "reg_lambda": cfg.xgb.reg_lambda,
                "scale_pos_weight": scale_pos_weight,
            },
            False,
        ),
        (
            "mlp_unweighted",
            build_mlp(cfg.mlp, seed, pos_weight=None),
            {
                "model_family": "torch_mlp",
                "hidden_dims": cfg.mlp.hidden_dims,
                "dropout": cfg.mlp.dropout,
                "lr": cfg.mlp.lr,
                "weight_decay": cfg.mlp.weight_decay,
                "batch_size": cfg.mlp.batch_size,
                "max_epochs": cfg.mlp.max_epochs,
                "patience": cfg.mlp.patience,
                "pos_weight": "none",
            },
            True,
        ),
        (
            "mlp_weighted",
            build_mlp(cfg.mlp, seed, pos_weight=scale_pos_weight),
            {
                "model_family": "torch_mlp",
                "hidden_dims": cfg.mlp.hidden_dims,
                "dropout": cfg.mlp.dropout,
                "lr": cfg.mlp.lr,
                "weight_decay": cfg.mlp.weight_decay,
                "batch_size": cfg.mlp.batch_size,
                "max_epochs": cfg.mlp.max_epochs,
                "patience": cfg.mlp.patience,
                "pos_weight": scale_pos_weight,
            },
            True,
        ),
    ]

    results: dict[str, Any] = {}
    fitted: dict[str, Any] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}

    for name, model, params, passes_val in model_specs:
        start = time.monotonic()
        if passes_val:
            model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            model.fit(X_train, y_train)
        elapsed = time.monotonic() - start
        p_val = np.asarray(model.predict_proba(X_val))[:, 1]
        p_test = np.asarray(model.predict_proba(X_test))[:, 1]
        val_metrics = prob_metrics(y_val, p_val)
        test_metrics = prob_metrics(y_test, p_test)
        extra: dict[str, Any] = {}
        if passes_val:
            extra["best_epoch"] = int(model.best_epoch_)
            extra["epochs_run"] = int(len(model.history_))
        fitted[name] = model
        val_probs[name] = p_val
        test_probs[name] = p_test
        results[name] = {
            "params": params,
            "val": val_metrics,
            "test": test_metrics,
            "train_seconds": float(elapsed),
            **extra,
        }
        print(
            f"[model] {name}: val PR-AUC={val_metrics['pr_auc']:.4f} "
            f"test PR-AUC={test_metrics['pr_auc']:.4f} ({elapsed:.1f}s)"
        )
        with mlflow.start_run(run_name=name):
            log_params = {
                "stage": "candidate",
                "model_name": name,
                "seed": seed,
                **{k: str(v) for k, v in params.items()},
            }
            mlflow.log_params(log_params)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.log_metric("train_seconds", elapsed)

    # Model selection uses validation PR-AUC only.
    selected_base = max(results, key=lambda n: results[n]["val"]["pr_auc"])
    base_model = fitted[selected_base]
    print(f"[select] base model by validation PR-AUC: {selected_base}")

    calibration_results: dict[str, Any] = {}
    calibrated_probs_val: dict[str, np.ndarray] = {}
    calibrated_probs_test: dict[str, np.ndarray] = {}
    calibrated_models: dict[str, CalibratedModel] = {}
    for method in ["none", "sigmoid", "isotonic"]:
        cm = CalibratedModel(base_model, method).fit_calibrator(X_val, y_val)
        p_val_cal = np.asarray(cm.predict_proba(X_val))[:, 1]
        p_test_cal = np.asarray(cm.predict_proba(X_test))[:, 1]
        val_m = prob_metrics(y_val, p_val_cal)
        test_m = prob_metrics(y_test, p_test_cal)
        val_m["ece"] = float(calibration_bins(y_val, p_val_cal)["ece"])
        test_m["ece"] = float(calibration_bins(y_test, p_test_cal)["ece"])
        calibration_results[method] = {"val": val_m, "test": test_m}
        calibrated_probs_val[method] = p_val_cal
        calibrated_probs_test[method] = p_test_cal
        calibrated_models[method] = cm
        print(
            f"[calibration] {method}: val log_loss={val_m['log_loss']:.5f} "
            f"test log_loss={test_m['log_loss']:.5f} test ECE={test_m['ece']:.5f}"
        )
        with mlflow.start_run(run_name=f"calibration_{method}"):
            mlflow.log_params(
                {
                    "stage": "calibration",
                    "base_model": selected_base,
                    "calibration_method": method,
                    "seed": seed,
                }
            )
            mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})

    selected_calibration = min(
        calibration_results, key=lambda m: calibration_results[m]["val"]["log_loss"]
    )
    final_cm = calibrated_models[selected_calibration]
    p_val_final = calibrated_probs_val[selected_calibration]
    p_test_final = calibrated_probs_test[selected_calibration]
    print(f"[select] calibration by validation log loss: {selected_calibration}")

    threshold_selection = select_threshold_by_cost(
        y_val, p_val_final, amt_val, cfg.cost.fp_cost
    )
    threshold = float(threshold_selection["threshold"])
    test_classification = classification_at_threshold(y_test, p_test_final, threshold)
    test_cost = cost_at_threshold(
        y_test, p_test_final, amt_test, threshold, cfg.cost.fp_cost
    )
    no_flag_threshold = float(np.nextafter(float(np.max(p_test_final)), np.inf))
    comparisons = {
        "selected_threshold": {
            "cost": test_cost,
            "classification": test_classification,
        },
        "threshold_0.5": {
            "cost": cost_at_threshold(
                y_test, p_test_final, amt_test, 0.5, cfg.cost.fp_cost
            ),
            "classification": classification_at_threshold(y_test, p_test_final, 0.5),
        },
        "flag_none": {
            "cost": cost_at_threshold(
                y_test, p_test_final, amt_test, no_flag_threshold, cfg.cost.fp_cost
            ),
            "classification": classification_at_threshold(
                y_test, p_test_final, no_flag_threshold
            ),
        },
        "flag_all": {
            "cost": cost_at_threshold(
                y_test, p_test_final, amt_test, -1.0, cfg.cost.fp_cost
            ),
            "classification": classification_at_threshold(y_test, p_test_final, -1.0),
        },
    }
    print(
        f"[threshold] t={threshold:.5f} "
        f"val expected cost={threshold_selection['expected_cost']:.2f} "
        f"| test precision={test_classification['precision']:.3f} "
        f"recall={test_classification['recall']:.3f} "
        f"cost={test_cost['total_cost']:.2f}"
    )

    calibration_figure = _plot_calibration(
        y_test, calibrated_probs_test, selected_calibration, Path(cfg.artifacts.figures_dir)
    )

    final_name = f"{selected_base}+{selected_calibration}"
    model_version = "1.0.0"
    model_path = Path(cfg.artifacts.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_cm,
        "calibration_method": selected_calibration,
        "threshold": threshold,
        "feature_names": list(feature_cols),
        "model_name": final_name,
        "model_version": model_version,
        "seed": seed,
        "cost_config": {
            "fp_cost": cfg.cost.fp_cost,
            "fn_cost_mode": cfg.cost.fn_cost_mode,
        },
        "metrics": {
            "val": calibration_results[selected_calibration]["val"],
            "test": calibration_results[selected_calibration]["test"],
            "test_at_threshold": test_classification,
            "test_cost": test_cost,
        },
    }
    joblib.dump(bundle, model_path)

    command = f"python -m fraud_ml.cli train --config {config_path} --seed {seed}"
    metrics: dict[str, Any] = {
        "command": command,
        "config_path": config_path,
        "seed": seed,
        "dataset": {
            "data_id": cfg.data.data_id,
            "source_page": cfg.data.source_page,
            "download_url": cfg.data.download_url,
            "target": target,
            "time_column": cfg.data.time_column,
            "feature_columns": list(feature_cols),
            "raw_rows": audit["raw_rows"],
            "clean_rows": audit["clean_rows"],
            "duplicate_rows_removed": audit["duplicate_rows_removed"],
            "full_row_duplicates_removed": audit["full_row_duplicates_removed"],
            "duplicate_fraud_rows_removed": audit["duplicate_fraud_rows_removed"],
        },
        "leakage_audit": audit,
        "models": results,
        "selected_base_model": selected_base,
        "calibration": {
            "selected": selected_calibration,
            "methods": calibration_results,
        },
        "threshold": {
            "fp_cost": cfg.cost.fp_cost,
            "fn_cost_mode": cfg.cost.fn_cost_mode,
            "selection_validation": threshold_selection,
            "test_classification": test_classification,
            "test_cost": test_cost,
            "comparisons": comparisons,
        },
        "final_model": {
            "name": final_name,
            "version": model_version,
            "path": str(model_path),
            "calibration_figure": calibration_figure,
        },
        "mlflow": {
            "experiment_name": cfg.mlflow.experiment_name,
            "tracking_uri": cfg.mlflow.tracking_uri,
        },
    }
    Path(cfg.artifacts.metrics_path).write_text(json.dumps(metrics, indent=2))

    with mlflow.start_run(run_name=f"final_{final_name}"):
        mlflow.log_params(
            {
                "stage": "final",
                "base_model": selected_base,
                "calibration_method": selected_calibration,
                "threshold": threshold,
                "fp_cost": cfg.cost.fp_cost,
                "fn_cost_mode": cfg.cost.fn_cost_mode,
                "seed": seed,
                "model_version": model_version,
            }
        )
        final_val = calibration_results[selected_calibration]["val"]
        final_test = calibration_results[selected_calibration]["test"]
        mlflow.log_metrics({f"val_{k}": v for k, v in final_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in final_test.items()})
        mlflow.log_metrics(
            {
                "test_cost_total": test_cost["total_cost"],
                "test_cost_per_transaction": test_cost["cost_per_transaction"],
                "test_precision_at_threshold": test_classification["precision"],
                "test_recall_at_threshold": test_classification["recall"],
                "test_alert_rate_at_threshold": test_classification["alert_rate"],
                "val_expected_cost": threshold_selection["expected_cost"],
            }
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(cfg.artifacts.metrics_path)
        if Path(calibration_figure).exists():
            mlflow.log_artifact(calibration_figure)

    write_results(cfg, metrics, config_path)
    print(f"[done] metrics -> {cfg.artifacts.metrics_path}; model -> {model_path}")
    return metrics
