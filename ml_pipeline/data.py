"""Download, validate and clean the dataset."""

import urllib.request
from pathlib import Path

import pandas as pd

from ml_pipeline.config import CATEGORICAL, DATA_FILE, DATA_URL, NUMERIC, TARGET


def download(path: Path = DATA_FILE) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Check the columns, drop exact duplicates and fix types.

    Nothing here learns from the data, so it is safe to run before the train/test split.
    """
    missing = set(NUMERIC + CATEGORICAL + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[NUMERIC + CATEGORICAL + [TARGET]].drop_duplicates().reset_index(drop=True)
    df[NUMERIC] = df[NUMERIC].astype(float)
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)
    df[TARGET] = df[TARGET].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0})
    if df[TARGET].isna().any():
        raise ValueError(f"Unexpected values in {TARGET}")
    df[TARGET] = df[TARGET].astype(int)
    if (df[NUMERIC] < 0).any().any():
        raise ValueError("Counts, durations and rates cannot be negative")
    return df


def load() -> pd.DataFrame:
    return clean(pd.read_csv(download()))
