# -*- coding: utf-8 -*-
"""
CIC-DDoS2019 — FAIR DATA CORRECTION
Remove ONLY the artifact column: Unnamed_0

Input:
- cicddos2019_fair_train_prepared.csv
- cicddos2019_fair_test_prepared.csv

Output:
- cicddos2019_fair_train_prepared_CORRECTED.csv
- cicddos2019_fair_test_prepared_CORRECTED.csv
- cicddos2019_fair_data_correction_audit.json

Guarantees:
- Same rows
- Same row order
- Same labels
- Same Train/Test split
- Same remaining feature values
- Only Unnamed_0 is removed
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\CIC-DDoS2019\BAPM\Fair_Comparison"
)

TRAIN_IN = ROOT / "cicddos2019_fair_train_prepared.csv"
TEST_IN = ROOT / "cicddos2019_fair_test_prepared.csv"

TRAIN_OUT = ROOT / "cicddos2019_fair_train_prepared_CORRECTED.csv"
TEST_OUT = ROOT / "cicddos2019_fair_test_prepared_CORRECTED.csv"
AUDIT_OUT = ROOT / "cicddos2019_fair_data_correction_audit.json"

ARTIFACT_COLUMN = "Unnamed_0"


def detect_label(df):
    for c in ["label", "__fair_label__", "Label"]:
        if c in df.columns:
            return c
    raise ValueError("Label column not found.")


def dataframe_signature(df):
    """Small reproducible structural/content signature excluding index."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "null_cells": int(df.isna().sum().sum()),
    }


def main():
    print("=" * 92)
    print("CIC-DDoS2019 — FAIR DATA CORRECTION — REMOVE Unnamed_0 ONLY")
    print("=" * 92)

    for p in [TRAIN_IN, TEST_IN]:
        if not p.exists():
            raise FileNotFoundError(f"Missing input file:\n{p}")

    train = pd.read_csv(TRAIN_IN, low_memory=False)
    test = pd.read_csv(TEST_IN, low_memory=False)

    label_train = detect_label(train)
    label_test = detect_label(test)

    if label_train != label_test:
        raise ValueError(
            f"Train/Test label column mismatch: {label_train} vs {label_test}"
        )

    if ARTIFACT_COLUMN not in train.columns:
        raise ValueError(
            f"{ARTIFACT_COLUMN} not found in Train. No correction performed."
        )

    if ARTIFACT_COLUMN not in test.columns:
        raise ValueError(
            f"{ARTIFACT_COLUMN} not found in Test. No correction performed."
        )

    if list(train.columns) != list(test.columns):
        raise ValueError(
            "Train/Test columns are not identical before correction."
        )

    print(f"Input Train shape : {train.shape}")
    print(f"Input Test shape  : {test.shape}")
    print(f"Label column      : {label_train}")

    train_labels_before = train[label_train].copy()
    test_labels_before = test[label_test].copy()

    train_artifact = train[ARTIFACT_COLUMN].copy()
    test_artifact = test[ARTIFACT_COLUMN].copy()

    train_corrected = train.drop(columns=[ARTIFACT_COLUMN]).copy()
    test_corrected = test.drop(columns=[ARTIFACT_COLUMN]).copy()

    # -----------------------------------------------------
    # HARD VALIDATION: only one column removed
    # -----------------------------------------------------
    if train_corrected.shape[0] != train.shape[0]:
        raise RuntimeError("Train row count changed unexpectedly.")

    if test_corrected.shape[0] != test.shape[0]:
        raise RuntimeError("Test row count changed unexpectedly.")

    if train_corrected.shape[1] != train.shape[1] - 1:
        raise RuntimeError("Train correction removed more than one column.")

    if test_corrected.shape[1] != test.shape[1] - 1:
        raise RuntimeError("Test correction removed more than one column.")

    if not train_labels_before.equals(train_corrected[label_train]):
        raise RuntimeError("Train labels changed unexpectedly.")

    if not test_labels_before.equals(test_corrected[label_test]):
        raise RuntimeError("Test labels changed unexpectedly.")

    expected_cols = [c for c in train.columns if c != ARTIFACT_COLUMN]

    if list(train_corrected.columns) != expected_cols:
        raise RuntimeError("Train column order changed unexpectedly.")

    if list(test_corrected.columns) != expected_cols:
        raise RuntimeError("Test column order changed unexpectedly.")

    # Compare every retained column exactly.
    for c in expected_cols:
        a = train[c]
        b = train_corrected[c]

        if not a.equals(b):
            raise RuntimeError(
                f"Train retained column changed unexpectedly: {c}"
            )

        a = test[c]
        b = test_corrected[c]

        if not a.equals(b):
            raise RuntimeError(
                f"Test retained column changed unexpectedly: {c}"
            )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------
    train_corrected.to_csv(TRAIN_OUT, index=False)
    test_corrected.to_csv(TEST_OUT, index=False)

    audit = {
        "dataset": "CIC-DDoS2019",
        "correction": "Remove CSV index artifact only",
        "removed_column": ARTIFACT_COLUMN,
        "train_input": str(TRAIN_IN),
        "test_input": str(TEST_IN),
        "train_output": str(TRAIN_OUT),
        "test_output": str(TEST_OUT),
        "label_column": label_train,
        "train_before": dataframe_signature(train),
        "train_after": dataframe_signature(train_corrected),
        "test_before": dataframe_signature(test),
        "test_after": dataframe_signature(test_corrected),
        "train_label_distribution": {
            str(k): int(v)
            for k, v in train_corrected[label_train]
            .value_counts()
            .sort_index()
            .items()
        },
        "test_label_distribution": {
            str(k): int(v)
            for k, v in test_corrected[label_train]
            .value_counts()
            .sort_index()
            .items()
        },
        "artifact_train_summary": {
            "dtype": str(train_artifact.dtype),
            "unique_values": int(train_artifact.nunique(dropna=False)),
            "min": (
                None if not pd.api.types.is_numeric_dtype(train_artifact)
                else float(train_artifact.min())
            ),
            "max": (
                None if not pd.api.types.is_numeric_dtype(train_artifact)
                else float(train_artifact.max())
            ),
            "first_10": train_artifact.head(10).tolist(),
        },
        "artifact_test_summary": {
            "dtype": str(test_artifact.dtype),
            "unique_values": int(test_artifact.nunique(dropna=False)),
            "min": (
                None if not pd.api.types.is_numeric_dtype(test_artifact)
                else float(test_artifact.min())
            ),
            "max": (
                None if not pd.api.types.is_numeric_dtype(test_artifact)
                else float(test_artifact.max())
            ),
            "first_10": test_artifact.head(10).tolist(),
        },
        "validation": {
            "same_train_rows": True,
            "same_test_rows": True,
            "same_train_labels": True,
            "same_test_labels": True,
            "same_remaining_values": True,
            "same_remaining_column_order": True,
            "only_column_removed": ARTIFACT_COLUMN,
        },
        "downstream_rule": (
            "Use the CORRECTED Train/Test files for Baseline, PCA, "
            "Autoencoder and BAPM-R from this point onward."
        ),
    }

    with open(AUDIT_OUT, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 92)
    print("CORRECTION COMPLETE")
    print("=" * 92)
    print(f"Removed            : {ARTIFACT_COLUMN}")
    print(f"Corrected Train    : {train_corrected.shape}")
    print(f"Corrected Test     : {test_corrected.shape}")
    print("\nTrain labels:")
    print(train_corrected[label_train].value_counts().sort_index())
    print("\nTest labels:")
    print(test_corrected[label_train].value_counts().sort_index())

    print("\nSaved:")
    print(TRAIN_OUT)
    print(TEST_OUT)
    print(AUDIT_OUT)


if __name__ == "__main__":
    main()
