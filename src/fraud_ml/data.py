"""Data download, ARFF parsing and caching.

Dataset: Credit Card Fraud Detection (ULB Machine Learning Group / Worldline),
OpenML dataset id 1597, file id 1673544. The OpenML ARFF file is used directly
because the sklearn fetch_openml frame drops the `Time` column, which we need
for the time-aware split. The raw file is cached under data/raw/ (gitignored).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from fraud_ml.config import DataConfig

USER_AGENT = "fintech-fraud-ml/0.1 (public research dataset downloader)"
EXPECTED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


def download_raw(url: str, destination: Path, timeout: int = 120) -> Path:
    """Download the raw ARFF file if it is not already cached."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(destination)
    return destination


def parse_arff(path: Path) -> pd.DataFrame:
    """Parse the numeric creditcard ARFF file into a typed DataFrame."""
    names: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            lower = line.lower()
            if lower.startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            elif lower.startswith("@data"):
                break
    if not names:
        raise ValueError(f"No @attribute lines found in {path}")
    df = pd.read_csv(
        path,
        comment="@",
        header=None,
        names=names,
        quotechar="'",
        low_memory=False,
    )
    df = _coerce_types(df)
    return df


def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col == "Class":
            out[col] = pd.to_numeric(out[col], errors="raise").astype("int8")
        else:
            out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
    return out


def validate_schema(df: pd.DataFrame, cfg: DataConfig) -> None:
    """Raise if the dataset does not match the expected schema."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if cfg.target not in df.columns:
        raise ValueError(f"Target column {cfg.target!r} not found")
    unknown = [c for c in cfg.feature_columns if c not in df.columns]
    if unknown:
        raise ValueError(f"Configured feature columns not in data: {unknown}")
    if cfg.target in cfg.feature_columns:
        raise ValueError("Target column must not be listed as a feature")
    if df[cfg.target].isna().any():
        raise ValueError("Target column contains missing values")
    if not df[cfg.target].isin([0, 1]).all():
        raise ValueError("Target column must be binary (0/1)")


def ensure_dataset(cfg: DataConfig, force: bool = False) -> pd.DataFrame:
    """Return the full raw dataset, downloading/parsing/caching if needed."""
    raw_path = Path(cfg.raw_path)
    processed_path = Path(cfg.processed_path)
    if processed_path.exists() and not force:
        df = pd.read_csv(processed_path)
        df = _coerce_types(df)
    else:
        if force or not raw_path.exists():
            download_raw(cfg.download_url, raw_path)
        df = parse_arff(raw_path)
        processed_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(processed_path, index=False)
    validate_schema(df, cfg)
    return df
