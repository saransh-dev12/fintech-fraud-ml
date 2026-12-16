from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def test_pipeline_artifacts_and_metrics(trained_run: tuple[Any, dict[str, Any]]) -> None:
    cfg, metrics = trained_run
    audits = metrics["leakage_audit"]
    assert audits["passed"] is True
    assert metrics["seed"] == 7
    assert metrics["selected_base_model"] in metrics["models"]
    assert metrics["calibration"]["selected"] in {"none", "sigmoid", "isotonic"}
    assert Path(cfg.artifacts.metrics_path).exists()
    assert Path(cfg.artifacts.results_path).exists()
    assert Path(cfg.artifacts.leakage_path).exists()
    assert Path(cfg.artifacts.model_path).exists()

    saved = json.loads(Path(cfg.artifacts.metrics_path).read_text())
    assert saved["command"].startswith("python -m fraud_ml.cli train")
    for name, res in saved["models"].items():
        for split in ("val", "test"):
            for key in ("pr_auc", "roc_auc", "brier", "log_loss"):
                value = res[split][key]
                assert 0.0 <= value <= 1.0, f"{name} {split} {key}={value}"

    threshold = saved["threshold"]
    assert 0.0 <= threshold["selection_validation"]["threshold"] <= 1.0
    cls_test = threshold["test_classification"]
    assert cls_test["tp"] + cls_test["fn"] == audits["split_fraud_counts"]["test"]
    # Flag none / all comparisons must be internally consistent.
    assert threshold["comparisons"]["flag_none"]["classification"]["tp"] == 0
    assert threshold["comparisons"]["flag_none"]["classification"]["fp"] == 0
    assert (
        threshold["comparisons"]["flag_all"]["classification"]["fn"] == 0
    )

    bundle = joblib.load(cfg.artifacts.model_path)
    assert bundle["feature_names"] == cfg.data.feature_columns
    assert bundle["threshold"] == threshold["selection_validation"]["threshold"]
    assert "model" in bundle


def test_leakage_audit_file_contents(trained_run: tuple[Any, dict[str, Any]]) -> None:
    cfg, _ = trained_run
    audit = json.loads(Path(cfg.artifacts.leakage_path).read_text())
    assert audit["passed"] is True
    for key in (
        "target_not_in_features",
        "no_feature_row_overlap_across_splits",
        "chronological_split",
    ):
        assert audit["checks"][key] is True
