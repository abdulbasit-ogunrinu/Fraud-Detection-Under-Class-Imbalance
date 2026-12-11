"""Data loading, cleaning and leakage-safe splitting utilities."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED,
    DATA_RAW,
    FEATURES,
    OUT_TAB,
    SEED,
    TARGET,
    TEST_FRAC,
    VALID_FRAC,
)

CLEAN_PATH = DATA_PROCESSED / "creditcard_clean.csv"
SPLIT_DIR = DATA_PROCESSED / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / "creditcard.csv")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates and add a stable row id. Returns (df, quality_report)."""
    report = {
        "raw_rows": int(len(df)),
        "raw_columns": int(df.shape[1]),
        "raw_fraud": int(df[TARGET].sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_fraud_rows": int(df.loc[df.duplicated(), TARGET].sum()),
        "zero_amount_rows": int((df["Amount"] == 0).sum()),
        "negative_amount_rows": int((df["Amount"] < 0).sum()),
        "time_min_seconds": float(df["Time"].min()),
        "time_max_seconds": float(df["Time"].max()),
    }
    report["time_span_hours"] = report["time_max_seconds"] / 3600.0

    out = df.drop_duplicates().reset_index(drop=True).copy()
    out.insert(0, "row_id", np.arange(len(out)))
    report["clean_rows"] = int(len(out))
    report["clean_fraud"] = int(out[TARGET].sum())
    report["clean_prevalence_pct"] = 100.0 * report["clean_fraud"] / report["clean_rows"]
    report["dropped_rows"] = report["raw_rows"] - report["clean_rows"]
    return out, report


def make_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 60/20/20 train/validation/test split, preserving prevalence."""
    train_val, test = train_test_split(
        df, test_size=TEST_FRAC, stratify=df[TARGET], random_state=SEED
    )
    train, valid = train_test_split(
        train_val, test_size=VALID_FRAC, stratify=train_val[TARGET], random_state=SEED
    )
    return (train.reset_index(drop=True),
            valid.reset_index(drop=True),
            test.reset_index(drop=True))


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLIT_DIR / f"{name}.csv")


def data_dictionary() -> pd.DataFrame:
    rows = [
        ("Time", "float", "Seconds elapsed since the first transaction (0–172,792 s ≈ 48 h).",
         "Numeric; not a wall-clock timestamp."),
        ("V1–V28", "float", "Anonymised principal components from a PCA transformation of the original "
         "transaction features (exact source features undisclosed).", "Numeric, roughly centred and scaled."),
        ("Amount", "float", "Transaction amount in the dataset's currency (assumed EUR).",
         "Non-negative; heavy right tail."),
        ("Class", "int", "Ground-truth fraud label.", "1 = fraud, 0 = legitimate."),
    ]
    return pd.DataFrame(rows, columns=["column", "dtype", "description", "notes"])


def write_prepared_artifacts(df: pd.DataFrame, report: dict) -> None:
    df.to_csv(CLEAN_PATH, index=False)
    train, valid, test = make_splits(df)
    for name, part in (("train", train), ("valid", valid), ("test", test)):
        part.to_csv(SPLIT_DIR / f"{name}.csv", index=False)

    data_dictionary().to_csv(OUT_TAB / "data_dictionary.csv", index=False)

    dist = pd.DataFrame({
        "split": ["raw", "clean", "train", "valid", "test"],
        "rows": [report["raw_rows"], report["clean_rows"], len(train), len(valid), len(test)],
        "fraud": [report["raw_fraud"], report["clean_fraud"],
                  int(train[TARGET].sum()), int(valid[TARGET].sum()), int(test[TARGET].sum())],
    })
    dist["legitimate"] = dist["rows"] - dist["fraud"]
    dist["prevalence_pct"] = 100 * dist["fraud"] / dist["rows"]
    dist["imbalance_ratio"] = dist["legitimate"] / dist["fraud"]
    dist.to_csv(OUT_TAB / "class_distribution.csv", index=False)

    quality = pd.DataFrame([report]).T.reset_index()
    quality.columns = ["check", "value"]
    quality.to_csv(OUT_TAB / "data_quality.csv", index=False)
    with open(DATA_PROCESSED / "quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


def fraud_weights(y: np.ndarray) -> float:
    """scale_pos_weight = negatives / positives."""
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))
