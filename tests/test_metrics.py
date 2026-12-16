from __future__ import annotations

import numpy as np
import pytest

from fraud_ml.metrics import (
    calibration_bins,
    classification_at_threshold,
    cost_at_threshold,
    prob_metrics,
    select_threshold_by_cost,
)


def test_prob_metrics_perfect_and_constant() -> None:
    y = np.array([0, 0, 1, 1])
    perfect = prob_metrics(y, np.array([0.01, 0.02, 0.98, 0.99]))
    assert perfect["pr_auc"] == pytest.approx(1.0)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["brier"] < 0.001
    constant = prob_metrics(y, np.full(4, 0.5))
    assert constant["roc_auc"] == pytest.approx(0.5)
    assert constant["pr_auc"] == pytest.approx(0.5)


def test_classification_at_threshold() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    res = classification_at_threshold(y, p, 0.5)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 1
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["alert_rate"] == pytest.approx(0.5)


def test_cost_and_threshold_selection() -> None:
    y = np.array([1, 0, 0])
    p = np.array([0.9, 0.8, 0.1])
    amounts = np.array([100.0, 50.0, 20.0])
    # Flagging at 0.9: catches fraud, no FP -> cost 0.
    sel = select_threshold_by_cost(y, p, amounts, fp_cost=10.0)
    assert sel["threshold"] == pytest.approx(0.9)
    assert sel["expected_cost"] == pytest.approx(0.0)
    # Flagging at 0.0 flags all -> 2 FP = 20 cost.
    cost = cost_at_threshold(y, p, amounts, 0.0, fp_cost=10.0)
    assert cost["total_cost"] == pytest.approx(20.0)
    assert cost["false_positives"] == 2
    assert cost["false_negatives"] == 0
    # No flags -> missed fraud costs its amount 100.
    cost_none = cost_at_threshold(y, p, amounts, 1.0, fp_cost=10.0)
    assert cost_none["total_cost"] == pytest.approx(100.0)
    assert cost_none["false_negatives"] == 1


def test_threshold_selection_prefers_flag_none_when_cost_too_high() -> None:
    y = np.array([1, 0, 0])
    p = np.array([0.2, 0.8, 0.1])
    amounts = np.array([100.0, 50.0, 20.0])
    # Any alert flags a legitimate transaction costing 200 > missed fraud 100.
    sel = select_threshold_by_cost(y, p, amounts, fp_cost=200.0)
    assert sel["expected_cost"] == pytest.approx(100.0)
    assert sel["expected_alert_rate"] == pytest.approx(0.0)
    assert sel["threshold"] > 1.0


def test_calibration_bins_and_ece() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.15, 0.85, 0.95])
    res = calibration_bins(y, p, n_bins=10)
    assert len(res["bins"]) == 10
    assert res["ece"] == pytest.approx(0.1, abs=1e-9)
    total = sum(b["count"] for b in res["bins"])
    assert total == len(y)
