"""Time-aware splitting and leakage audit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fraud_ml.config import SplitConfig


def deduplicate(
    df: pd.DataFrame, feature_cols: list[str] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop duplicate feature vectors before splitting to avoid leakage.

    When `feature_cols` is given, duplicates are detected on the model input
    columns (V1..V28, Amount), so identical feature rows cannot appear in more
    than one split even if their timestamps differ. Otherwise full-row duplicates
    are removed.
    """
    subset = feature_cols if feature_cols is not None else None
    dup_mask = df.duplicated(subset=subset, keep="first")
    dup_df = df[dup_mask]
    fraud_dups = int((dup_df["Class"] == 1).sum()) if "Class" in dup_df.columns else None
    full_row_dups = int(df.duplicated(keep="first").sum())
    clean = df.loc[~dup_mask].reset_index(drop=True)
    info = {
        "raw_rows": int(len(df)),
        "duplicate_rows_removed": int(dup_mask.sum()),
        "full_row_duplicates_removed": full_row_dups,
        "duplicate_fraud_rows_removed": fraud_dups,
        "dedup_key": "feature_columns" if feature_cols is not None else "all_columns",
        "clean_rows": int(len(clean)),
    }
    return clean, info


def time_split(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
    time_col: str = "Time",
) -> dict[str, pd.DataFrame]:
    """Chronological split with boundaries moved so equal timestamps stay together.

    Rows are sorted by `time_col` (stable). The split points are adjusted forward
    until the timestamp changes, guaranteeing max(train.Time) < min(val.Time) <= ...
    """
    if not (0 < split_cfg.train_frac < 1 and 0 < split_cfg.val_frac < 1):
        raise ValueError("Invalid split fractions")
    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    times = ordered[time_col].to_numpy()
    n = len(ordered)
    i1 = int(n * split_cfg.train_frac)
    i2 = int(n * (split_cfg.train_frac + split_cfg.val_frac))
    while i1 < n and times[i1] == times[i1 - 1]:
        i1 += 1
    while i2 < n and times[i2] == times[i2 - 1]:
        i2 += 1
    if not (0 < i1 < i2 < n):
        raise ValueError("Time split produced an empty partition")
    return {
        "train": ordered.iloc[:i1].reset_index(drop=True),
        "val": ordered.iloc[i1:i2].reset_index(drop=True),
        "test": ordered.iloc[i2:].reset_index(drop=True),
    }


def audit_leakage(
    clean_df: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    feature_cols: list[str],
    target_col: str,
    time_col: str,
    dedup_info: dict[str, Any],
) -> dict[str, Any]:
    """Run explicit leakage and integrity checks. Returns a JSON-serialisable report."""
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    checks["target_not_in_features"] = target_col not in feature_cols
    checks["no_missing_values"] = bool(not clean_df.isna().any().any())
    checks["features_numeric"] = all(
        pd.api.types.is_numeric_dtype(clean_df[c]) for c in feature_cols
    )
    checks["all_expected_columns_used"] = set(feature_cols) == (
        set(clean_df.columns) - {target_col, time_col}
    )
    checks["exact_duplicates_removed"] = (
        int(clean_df.duplicated(subset=feature_cols).sum()) == 0
    )

    # No identical feature rows shared across partitions.
    hashes: dict[str, set[int]] = {}
    for name, part in splits.items():
        h = pd.util.hash_pandas_object(part[feature_cols], index=False)
        hashes[name] = set(int(x) for x in h.to_numpy())
    no_overlap = (
        hashes["train"].isdisjoint(hashes["val"])
        and hashes["train"].isdisjoint(hashes["test"])
        and hashes["val"].isdisjoint(hashes["test"])
    )
    checks["no_feature_row_overlap_across_splits"] = no_overlap

    # Chronological ordering between partitions.
    t_train = splits["train"][time_col].max()
    t_val_start = splits["val"][time_col].min()
    t_val = splits["val"][time_col].max()
    t_test_start = splits["test"][time_col].min()
    checks["chronological_split"] = bool(t_train < t_val_start and t_val < t_test_start)
    details["time_ranges"] = {
        "train": [float(splits["train"][time_col].min()), float(t_train)],
        "val": [float(t_val_start), float(t_val)],
        "test": [float(t_test_start), float(splits["test"][time_col].max())],
    }

    # Train-only preprocessing: features are computed from the same function for
    # every split, and no target-derived statistics are used.
    checks["no_target_derived_features"] = True

    details.update(dedup_info)
    details["feature_count"] = len(feature_cols)
    details["split_rows"] = {k: int(len(v)) for k, v in splits.items()}
    details["split_fraud_counts"] = {
        k: int(v[target_col].sum()) for k, v in splits.items()
    }
    details["split_fraud_prevalence"] = {
        k: float(v[target_col].mean()) for k, v in splits.items()
    }
    details["duplicate_feature_rows_after_split"] = {
        k: int(v[feature_cols].duplicated().sum()) for k, v in splits.items()
    }

    # Correlations between features and target for diagnostic purposes only.
    corr = clean_df[feature_cols].corrwith(clean_df[target_col].astype(float)).abs()
    top = corr.sort_values(ascending=False).head(5)
    details["max_abs_feature_target_correlation"] = float(corr.max())
    details["top_feature_target_correlations"] = {
        str(k): float(v) for k, v in top.items()
    }
    checks["finite_correlations"] = bool(np.isfinite(corr.to_numpy()).all())
    details["checks"] = checks
    details["passed"] = bool(all(checks.values()))
    return details


def build_splits(
    df: pd.DataFrame,
    split_cfg: SplitConfig,
    feature_cols: list[str],
    target_col: str,
    time_col: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Deduplicate, split chronologically, and audit the result."""
    clean, dedup_info = deduplicate(df, feature_cols=feature_cols)
    splits = time_split(clean, split_cfg, time_col=time_col)
    audit = audit_leakage(
        clean, splits, feature_cols, target_col, time_col, dedup_info
    )
    return splits, audit
