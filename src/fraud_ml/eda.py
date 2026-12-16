"""Exploratory data analysis: measured report and figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraud_ml.config import Config  # noqa: E402
from fraud_ml.data import ensure_dataset  # noqa: E402
from fraud_ml.split import build_splits, deduplicate  # noqa: E402


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def run_eda(cfg: Config, config_path: str = "configs/default.yaml") -> dict[str, Any]:
    """Compute EDA statistics, write figures and docs/EDA.md."""
    raw = ensure_dataset(cfg.data)
    clean, dedup_info = deduplicate(raw, feature_cols=cfg.data.feature_columns)
    splits, audit = build_splits(
        raw,
        cfg.split,
        cfg.data.feature_columns,
        cfg.data.target,
        cfg.data.time_column,
    )
    target = cfg.data.target
    time_col = cfg.data.time_column
    amount_col = cfg.data.amount_column
    feature_cols = cfg.data.feature_columns
    figures_dir = Path(cfg.artifacts.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    y = clean[target].astype(int)
    amount = clean[amount_col].astype(float)
    time_s = clean[time_col].astype(float)
    n = len(clean)
    n_fraud = int(y.sum())

    stats: dict[str, Any] = {
        "raw_rows": int(len(raw)),
        "raw_fraud": int(raw[target].sum()),
        "raw_prevalence": float(raw[target].mean()),
        "clean_rows": n,
        "clean_fraud": n_fraud,
        "clean_prevalence": float(y.mean()),
        "missing_values": int(clean.isna().sum().sum()),
        "duplicate_info": dedup_info,
        "imbalance_ratio": float((n - n_fraud) / max(n_fraud, 1)),
        "time_min_seconds": float(time_s.min()),
        "time_max_seconds": float(time_s.max()),
        "time_span_hours": float((time_s.max() - time_s.min()) / 3600.0),
        "amount_by_class": {},
        "feature_range": {
            "min": float(clean[feature_cols].min().min()),
            "max": float(clean[feature_cols].max().max()),
        },
    }
    for label, value in [("legit", 0), ("fraud", 1)]:
        a = amount[y == value]
        stats["amount_by_class"][label] = {
            "count": int(len(a)),
            "mean": float(a.mean()),
            "median": float(a.median()),
            "max": float(a.max()),
            "mean_log1p": float(np.log1p(a).mean()),
        }

    corr = clean[feature_cols].corrwith(y.astype(float)).sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    stats["top_feature_correlations"] = {
        str(k): float(v) for k, v in corr.head(10).items()
    }

    hourly = pd.DataFrame(
        {
            "hour": ((time_s // 3600) % 24).astype(int),
            "fraud": y,
        }
    )
    by_hour = hourly.groupby("hour")["fraud"].agg(["count", "sum", "mean"])
    stats["hourly_fraud_rate"] = {
        str(int(h)): {
            "transactions": int(row["count"]),
            "frauds": int(row["sum"]),
            "fraud_rate": float(row["mean"]),
        }
        for h, row in by_hour.iterrows()
    }

    # Figures
    fig, ax = plt.subplots(figsize=(6, 3.5))
    counts = y.value_counts().sort_index()
    bars = ax.bar(
        ["Legitimate", "Fraud"],
        [int(counts.get(0, 0)), int(counts.get(1, 0))],
        color=["#4C72B0", "#C44E52"],
    )
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Class distribution after deduplication")
    for bar, val in zip(bars, [int(counts.get(0, 0)), int(counts.get(1, 0))], strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(figures_dir / "class_distribution.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, np.log1p(amount.max()), 50)
    ax.hist(np.log1p(amount[y == 0]), bins=bins, density=True, alpha=0.6,
            label="Legitimate", color="#4C72B0")
    ax.hist(np.log1p(amount[y == 1]), bins=bins, density=True, alpha=0.6,
            label="Fraud", color="#C44E52")
    ax.set_xlabel("log1p(Amount)")
    ax.set_ylabel("Density")
    ax.set_title("Transaction amount distribution by class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "amount_distribution.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_hour.index, by_hour["sum"], color="#C44E52")
    ax.set_xlabel("Hour of day (from Time, modulo 24h)")
    ax.set_ylabel("Fraud count")
    ax.set_title("Fraud count by hour of day")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    fig.savefig(figures_dir / "fraud_by_hour.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    top_corr = corr.head(10).iloc[::-1]
    ax.barh(top_corr.index, top_corr.values, color="#55A868")
    ax.set_xlabel("Pearson correlation with Class")
    ax.set_title("Top 10 feature correlations with fraud")
    fig.tight_layout()
    fig.savefig(figures_dir / "top_feature_correlations.png", dpi=120)
    plt.close(fig)

    stats["figures"] = [
        "reports/figures/class_distribution.png",
        "reports/figures/amount_distribution.png",
        "reports/figures/fraud_by_hour.png",
        "reports/figures/top_feature_correlations.png",
    ]

    _write_eda_markdown(cfg, stats, audit, config_path)
    reports_dir = Path(cfg.artifacts.metrics_path).parent
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eda_summary.json").write_text(json.dumps(stats, indent=2))
    return stats


def _write_eda_markdown(
    cfg: Config,
    stats: dict[str, Any],
    audit: dict[str, Any],
    config_path: str,
) -> None:
    lines: list[str] = []
    lines.append("# Exploratory Data Analysis")
    lines.append("")
    lines.append(
        f"Generated by `python -m fraud_ml.cli eda --config {config_path}`. "
        "All numbers below are computed from the downloaded dataset."
    )
    lines.append("")
    lines.append("## Source and licence")
    lines.append("")
    lines.append(
        "- Dataset: Credit Card Fraud Detection (ULB Machine Learning Group / Worldline), "
        "transactions by European cardholders in September 2013."
    )
    lines.append(
        f"- OpenML dataset id {cfg.data.data_id}: {cfg.data.source_page}; "
        f"raw ARFF file: {cfg.data.download_url}"
    )
    lines.append(
        "- Licence: Creative Commons Attribution 4.0 International "
        "(CC BY 4.0) as stated on the UCI Machine Learning Repository page "
        "(https://archive.ics.uci.edu/dataset/257/credit+card+fraud+detection); "
        "OpenML metadata lists the licence as 'Public'."
    )
    lines.append(
        "- Citation: A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, "
        "'Calibrating Probability with Undersampling for Unbalanced Classification', "
        "IEEE CIDM 2015."
    )
    lines.append(
        "- Features V1-V28 are anonymised PCA components; Time and Amount are the "
        "only original-scale columns. No personal data is present."
    )
    lines.append("")
    lines.append("## Class balance and duplicates")
    lines.append("")
    lines.append(f"- Raw rows: {stats['raw_rows']:,}; raw frauds: {stats['raw_fraud']:,} "
                 f"(prevalence {stats['raw_prevalence']:.5%}).")
    lines.append(
        f"- Duplicate feature vectors removed before splitting "
        f"(V1-V28 + Amount; includes "
        f"{stats['duplicate_info']['full_row_duplicates_removed']:,} exact full-row "
        f"duplicates): {stats['duplicate_info']['duplicate_rows_removed']:,} "
        f"(of which fraud: {stats['duplicate_info']['duplicate_fraud_rows_removed']:,})."
    )
    lines.append(
        f"- Clean rows: {stats['clean_rows']:,}; frauds: {stats['clean_fraud']:,} "
        f"(prevalence {stats['clean_prevalence']:.5%}; "
        f"{stats['imbalance_ratio']:.1f} legitimate transactions per fraud)."
    )
    lines.append(f"- Missing values in clean data: {stats['missing_values']}.")
    lines.append(
        f"- Time span: {stats['time_min_seconds']:,.0f} s to "
        f"{stats['time_max_seconds']:,.0f} s "
        f"({stats['time_span_hours']:.1f} hours)."
    )
    lines.append("")
    lines.append("## Amount by class")
    lines.append("")
    lines.append("| Class | Count | Mean | Median | Max | Mean log1p(Amount) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, key in [("Legitimate", "legit"), ("Fraud", "fraud")]:
        a = stats["amount_by_class"][key]
        lines.append(
            f"| {label} | {a['count']:,} | {_fmt(a['mean'], 2)} | "
            f"{_fmt(a['median'], 2)} | {_fmt(a['max'], 2)} | {_fmt(a['mean_log1p'], 4)} |"
        )
    lines.append("")
    lines.append("## Top feature correlations with fraud (diagnostic only)")
    lines.append("")
    lines.append("| Feature | Pearson correlation |")
    lines.append("|---|---:|")
    for feat, value in stats["top_feature_correlations"].items():
        lines.append(f"| {feat} | {value:+.4f} |")
    lines.append("")
    lines.append("## Time-aware split and leakage audit")
    lines.append("")
    lines.append(
        "Rows are sorted by `Time` and split chronologically into "
        f"{cfg.split.train_frac:.0%} / {cfg.split.val_frac:.0%} / "
        f"{cfg.split.test_frac:.0%} train/validation/test partitions. Split points are "
        "moved to the next timestamp change so equal timestamps never straddle "
        "partitions. Exact duplicates are removed first."
    )
    lines.append("")
    lines.append("| Split | Rows | Frauds | Prevalence | Time range (s) |")
    lines.append("|---|---:|---:|---:|---|")
    for name in ["train", "val", "test"]:
        t = audit["time_ranges"][name]
        lines.append(
            f"| {name} | {audit['split_rows'][name]:,} | "
            f"{audit['split_fraud_counts'][name]:,} | "
            f"{audit['split_fraud_prevalence'][name]:.4%} | "
            f"{t[0]:,.0f} - {t[1]:,.0f} |"
        )
    lines.append("")
    lines.append(f"Leakage audit passed: **{audit['passed']}**")
    lines.append("")
    for check, ok in audit["checks"].items():
        lines.append(f"- `{check}`: {'PASS' if ok else 'FAIL'}")
    lines.append("")
    lines.append(
        "Model features exclude `Class` and raw `Time`; `Time` is used only for "
        "ordering the split. All preprocessing (scaling) is fitted on train only."
    )
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    for fig in stats["figures"]:
        lines.append(f"![{Path(fig).stem}](../{fig})")
        lines.append("")
    eda_path = Path(cfg.artifacts.eda_path)
    eda_path.parent.mkdir(parents=True, exist_ok=True)
    eda_path.write_text("\n".join(lines))
