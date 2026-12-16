from __future__ import annotations

import pandas as pd

from fraud_ml.config import SplitConfig
from fraud_ml.split import audit_leakage, build_splits, deduplicate, time_split
from tests.conftest import FEATURES, make_synthetic_frame


def test_deduplicate_feature_vectors() -> None:
    df = make_synthetic_frame(n=20, seed=3)
    dup = df.iloc[[0]].copy()
    dup["Time"] = 999999.0  # same features, different timestamp
    combined = pd.concat([df, dup], ignore_index=True)
    clean, info = deduplicate(combined, feature_cols=FEATURES)
    assert info["raw_rows"] == 21
    assert info["duplicate_rows_removed"] == 1
    assert info["clean_rows"] == 20
    assert clean.duplicated(subset=FEATURES).sum() == 0


def test_time_split_is_chronological_and_contiguous() -> None:
    df = make_synthetic_frame(n=1000, seed=4)
    split_cfg = SplitConfig(train_frac=0.6, val_frac=0.2, test_frac=0.2)
    splits = time_split(df, split_cfg)
    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(train) + len(val) + len(test) == len(df)
    assert train["Time"].max() < val["Time"].min()
    assert val["Time"].max() < test["Time"].min()
    assert train["Time"].is_monotonic_increasing
    assert val["Time"].is_monotonic_increasing
    assert test["Time"].is_monotonic_increasing


def test_time_split_keeps_equal_timestamps_together() -> None:
    df = make_synthetic_frame(n=100, seed=5)
    df["Time"] = (df["Time"] // 100) * 100  # many ties
    split_cfg = SplitConfig(0.6, 0.2, 0.2)
    splits = time_split(df, split_cfg)
    assert splits["train"]["Time"].max() < splits["val"]["Time"].min()
    assert splits["val"]["Time"].max() < splits["test"]["Time"].min()


def test_leakage_audit_passes_on_clean_split() -> None:
    df = make_synthetic_frame(n=600, seed=6)
    split_cfg = SplitConfig(0.6, 0.2, 0.2)
    splits, audit = build_splits(df, split_cfg, FEATURES, "Class", "Time")
    assert audit["passed"] is True
    assert all(audit["checks"].values())
    assert audit["split_rows"]["train"] > 0
    assert set(audit["split_rows"]) == {"train", "val", "test"}


def test_leakage_audit_detects_overlap_and_target_leak() -> None:
    df = make_synthetic_frame(n=300, seed=8)
    clean, info = deduplicate(df, feature_cols=FEATURES)
    splits = time_split(clean, SplitConfig(0.6, 0.2, 0.2))
    # Deliberately copy a validation row into test to simulate leakage.
    leaked = pd.concat([splits["test"], splits["val"].iloc[[0]]], ignore_index=True)
    leaked_splits = {"train": splits["train"], "val": splits["val"], "test": leaked}
    audit = audit_leakage(clean, leaked_splits, FEATURES, "Class", "Time", info)
    assert audit["checks"]["no_feature_row_overlap_across_splits"] is False
    assert audit["passed"] is False

    leaky_features = [*FEATURES, "Class"]
    audit2 = audit_leakage(clean, splits, leaky_features, "Class", "Time", info)
    assert audit2["checks"]["target_not_in_features"] is False
    assert audit2["passed"] is False
