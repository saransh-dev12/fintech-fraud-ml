from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from fraud_ml.config import load_config
from fraud_ml.data import EXPECTED_COLUMNS, parse_arff, validate_schema


def test_parse_arff_tiny(tmp_path: Path) -> None:
    attrs = [f"@attribute {c} numeric" for c in EXPECTED_COLUMNS[:-1]]
    header = "@relation creditcard\n" + "\n".join(attrs) + "\n@attribute Class {'0','1'}\n@data\n"
    row0 = ",".join(["0"] + ["0.1"] * 28 + ["10.0"]) + ",'0'\n"
    row1 = ",".join(["1"] + ["0.2"] * 28 + ["20.0"]) + ",'1'\n"
    path = tmp_path / "tiny.arff"
    path.write_text(header + row0 + row1)
    df = parse_arff(path)
    assert list(df.columns) == EXPECTED_COLUMNS
    assert df.shape == (2, 31)
    assert df["Class"].tolist() == [0, 1]
    assert df["V1"].tolist() == [0.1, 0.2]
    assert df["Amount"].tolist() == [10.0, 20.0]


def test_validate_schema_rejects_missing_and_target_leak() -> None:
    cfg = load_config("configs/default.yaml")
    df = pd.DataFrame({c: [0.0, 1.0] for c in EXPECTED_COLUMNS[:-1]})
    df["Class"] = [0, 1]
    validate_schema(df, cfg.data)

    missing = df.drop(columns=["V28"])
    with pytest.raises(ValueError, match="missing columns"):
        validate_schema(missing, cfg.data)

    leaky_cfg = replace(cfg.data, feature_columns=[*cfg.data.feature_columns, "Class"])
    with pytest.raises(ValueError, match="Target column"):
        validate_schema(df, leaky_cfg)


def test_load_config_rejects_bad_splits(tmp_path: Path) -> None:
    text = Path("configs/default.yaml").read_text().replace("test_frac: 0.2", "test_frac: 0.5")
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(path)


def test_expected_columns_constant() -> None:
    assert EXPECTED_COLUMNS[0] == "Time"
    assert EXPECTED_COLUMNS[-2:] == ["Amount", "Class"]
    assert len(EXPECTED_COLUMNS) == 31
    assert sys.version_info[:2] == (3, 11) or sys.version_info[:2] >= (3, 11)
