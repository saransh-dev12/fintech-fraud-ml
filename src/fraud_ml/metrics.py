"""Evaluation metrics: discrimination, calibration and cost-based thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

EPS = 1e-12


def prob_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics: PR-AUC (primary), ROC-AUC, Brier, log loss."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1 - EPS)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def calibration_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    """Equal-width reliability bins and expected calibration error (ECE)."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        # last bin is closed on both sides to include probability == 1.0
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {"lower": float(lo), "upper": float(hi), "count": 0,
                 "mean_pred": None, "fraud_rate": None}
            )
            continue
        mean_pred = float(p[mask].mean())
        fraud_rate = float(y[mask].mean())
        ece += abs(mean_pred - fraud_rate) * count / max(n, 1)
        bins.append(
            {"lower": float(lo), "upper": float(hi), "count": count,
             "mean_pred": mean_pred, "fraud_rate": fraud_rate}
        )
    return {"bins": bins, "ece": float(ece)}


def classification_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, float]:
    """Confusion-matrix metrics when flagging probability >= threshold."""
    y = np.asarray(y_true).astype(int)
    pred = np.asarray(probs) >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred.astype(int), average="binary", zero_division=0
    )
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float(pred.mean()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def cost_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    fp_cost: float,
) -> dict[str, float]:
    """Example-dependent cost: missed fraud costs its Amount, FP costs fp_cost."""
    y = np.asarray(y_true).astype(int)
    amt = np.asarray(amounts, dtype=float)
    pred = np.asarray(probs) >= threshold
    fn_mask = (y == 1) & ~pred
    fp_mask = (y == 0) & pred
    missed_cost = float(amt[fn_mask].sum())
    alert_cost = float(fp_mask.sum() * fp_cost)
    total = missed_cost + alert_cost
    n = len(y)
    total_fraud_amount = float(amt[y == 1].sum())
    flag_all_cost = float(amt[y == 0].sum() * fp_cost)
    return {
        "threshold": float(threshold),
        "total_cost": total,
        "cost_per_transaction": total / max(n, 1),
        "missed_fraud_cost": missed_cost,
        "alert_cost": alert_cost,
        "false_negatives": int(fn_mask.sum()),
        "false_positives": int(fp_mask.sum()),
        "savings_vs_flag_none": float(total_fraud_amount - total),
        "savings_vs_flag_all": float(flag_all_cost - total),
        "flag_none_cost": total_fraud_amount,
        "flag_all_cost": flag_all_cost,
    }


def select_threshold_by_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    fp_cost: float,
) -> dict[str, float]:
    """Find the threshold minimising validation cost.

    Candidate thresholds are the unique predicted probabilities plus a threshold
    above the maximum (flag nothing). Ties prefer the higher threshold (fewer alerts).
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probs, dtype=float)
    amt = np.asarray(amounts, dtype=float)
    total_fraud_amount = float(amt[y == 1].sum())

    best_threshold = float(np.max(p) + 1.0) if len(p) else 1.0
    best_cost = total_fraud_amount  # flag nothing
    best_alerts = 0
    best_fp = 0
    best_fn_amount = total_fraud_amount

    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    a_sorted = amt[order]
    n = len(p_sorted)
    idx = 0
    flagged_fraud_amount = 0.0
    flagged_fp = 0
    while idx < n:
        current = p_sorted[idx]
        j = idx
        while j < n and p_sorted[j] == current:
            if y_sorted[j] == 1:
                flagged_fraud_amount += float(a_sorted[j])
            else:
                flagged_fp += 1
            j += 1
        cost = (total_fraud_amount - flagged_fraud_amount) + flagged_fp * fp_cost
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_threshold = float(current)
            best_alerts = j
            best_fp = flagged_fp
            best_fn_amount = total_fraud_amount - flagged_fraud_amount
        idx = j

    return {
        "threshold": best_threshold,
        "expected_cost": float(best_cost),
        "expected_alert_rate": float(best_alerts / max(n, 1)),
        "expected_false_positives": int(best_fp),
        "expected_missed_fraud_cost": float(best_fn_amount),
    }
