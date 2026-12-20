# -*- coding: utf-8 -*-
"""
CICIoT2023 — FAIR PREPARATION FIXED
Reference protocol: final Edge-IIoTset FAIR experiment.

This script ONLY prepares the common FAIR dataset used later by:
- Baseline + LightGBM
- PCA + LightGBM
- Autoencoder + LightGBM
- BAPM-R + LightGBM

Locked protocol:
- Source: CICIoT2023 train.csv
- Fixed sample: 80,000 rows
- random_state = 42
- Stratified Train/Test = 80/20
- No fitted preprocessing before split
- No PCA / AE / BAPM / LightGBM before split
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# FIXED PATHS
# =========================================================
DATA_FILE = r"D:\Dataset CICIoT2023\Test Data\CICIOT23\train\train.csv"

OUTPUT_DIR = (
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\CICIoT2023\BAPM\Fair_Comparison"
)

# =========================================================
# LOCKED FAIR SETTINGS — SAME EXPERIMENTAL POLICY AS EDGE
# =========================================================
SAMPLE_SIZE = 80000
RANDOM_STATE = 42
TEST_SIZE = 0.20


def load_source():
    if not os.path.isfile(DATA_FILE):
        raise FileNotFoundError(
            f"CICIoT2023 source file not found:\n{DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE, low_memory=False)

    print("=" * 82)
    print("CICIOT2023 — FAIR PREPARATION FIXED")
    print("=" * 82)
    print(f"Source     : {DATA_FILE}")
    print(f"Raw shape  : {df.shape}")

    return df


def normalize_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^\w]", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return df


def detect_label_column(df):
    """
    CICIoT2023 normally uses 'label'.
    Fallback detection is included only to prevent a path/version mismatch.
    """
    lower_map = {str(c).lower(): c for c in df.columns}

    for candidate in ["label", "attack_label", "class", "target"]:
        if candidate in lower_map:
            return lower_map[candidate]

    raise ValueError(
        "Could not find the label column.\n"
        f"Available columns:\n{list(df.columns)}"
    )


def encode_binary_target(y):
    """
    Binary task:
    Benign/Normal -> 0
    every attack label -> 1
    """
    if pd.api.types.is_numeric_dtype(y):
        unique = sorted(pd.Series(y).dropna().unique().tolist())
        if set(unique).issubset({0, 1, 0.0, 1.0}):
            return pd.Series(y).astype(int)

    y_text = y.astype(str).str.strip().str.lower()

    return y_text.apply(
        lambda v: 0 if ("benign" in v or "normal" in v) else 1
    ).astype(int)


def sample_fixed(df):
    """
    SAME fixed-sample concept used for the adopted Edge FAIR experiment.
    """
    if len(df) < SAMPLE_SIZE:
        raise ValueError(
            f"Source contains only {len(df):,} rows, less than required "
            f"fixed sample size {SAMPLE_SIZE:,}."
        )

    if len(df) == SAMPLE_SIZE:
        sampled = df.copy().reset_index(drop=True)
    else:
        sampled = df.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
            replace=False,
        ).reset_index(drop=True)

    print(f"Fixed sample: {sampled.shape}")
    return sampled


def structural_cleanup(X, y):
    """
    Only structural cleanup is allowed before the FAIR split.

    No learned preprocessing occurs here.
    """
    X = X.copy()
    y = y.reset_index(drop=True)

    # Replace +/- infinity with NaN only as a structural safety step.
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        X.loc[:, numeric_cols] = X.loc[:, numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )

    all_nan_cols = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=all_nan_cols, errors="ignore")

    # Constant columns contain no information and require no fitted statistics.
    nunique = X.nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()
    X = X.drop(columns=constant_cols, errors="ignore")

    # Remove exact duplicate feature+label rows.
    tmp = X.copy()
    tmp["__fair_label__"] = y.to_numpy()

    before = len(tmp)
    tmp = tmp.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before - len(tmp)

    y = tmp.pop("__fair_label__").astype(int)
    X = tmp

    return X, y, all_nan_cols, constant_cols, duplicates_removed


def fixed_fair_split(X, y):
    ids = np.arange(len(X))

    train_ids, test_ids = train_test_split(
        ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train = X.iloc[train_ids].reset_index(drop=True)
    y_train = y.iloc[train_ids].reset_index(drop=True)

    X_test = X.iloc[test_ids].reset_index(drop=True)
    y_test = y.iloc[test_ids].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, train_ids, test_ids


def main():
    np.random.seed(RANDOM_STATE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------------------------------
    # 1) ORIGINAL CICIoT2023 SOURCE
    # -----------------------------------------------------
    df = load_source()
    df = normalize_column_names(df)

    label_col = detect_label_column(df)
    print(f"Label column: {label_col}")

    # -----------------------------------------------------
    # 2) FIXED 80K SAMPLE — BEFORE ANY LEARNED PROCESSING
    # -----------------------------------------------------
    df = sample_fixed(df)

    y = encode_binary_target(df[label_col])
    X = df.drop(columns=[label_col]).copy()

    print("\nSample label distribution:")
    print(y.value_counts().sort_index())

    if y.nunique() != 2:
        raise ValueError(
            "The fixed sample does not contain both binary classes."
        )

    # -----------------------------------------------------
    # 3) STRUCTURAL-ONLY CLEANUP
    # -----------------------------------------------------
    (
        X,
        y,
        all_nan_cols,
        constant_cols,
        duplicates_removed,
    ) = structural_cleanup(X, y)

    print("\nAfter structural cleanup:")
    print(f"Rows      : {len(X):,}")
    print(f"Features  : {X.shape[1]}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"All-NaN columns removed: {len(all_nan_cols)}")
    print(f"Constant columns removed: {len(constant_cols)}")

    print("\nBinary labels after cleanup:")
    print(y.value_counts().sort_index())

    if y.nunique() != 2:
        raise ValueError(
            "Both classes must remain after structural cleanup."
        )

    # -----------------------------------------------------
    # 4) FIXED FAIR 80/20 SPLIT
    # -----------------------------------------------------
    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_ids,
        test_ids,
    ) = fixed_fair_split(X, y)

    train_df = X_train.copy()
    train_df["label"] = y_train.to_numpy()

    test_df = X_test.copy()
    test_df["label"] = y_test.to_numpy()

    # -----------------------------------------------------
    # 5) SAVE COMMON INPUTS FOR ALL FOUR METHODS
    # -----------------------------------------------------
    train_file = os.path.join(
        OUTPUT_DIR,
        "ciciot2023_fair_train_prepared.csv",
    )
    test_file = os.path.join(
        OUTPUT_DIR,
        "ciciot2023_fair_test_prepared.csv",
    )
    split_file = os.path.join(
        OUTPUT_DIR,
        "ciciot2023_fair_split_indices.npz",
    )
    manifest_file = os.path.join(
        OUTPUT_DIR,
        "ciciot2023_fair_preparation_manifest.json",
    )

    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)

    np.savez(
        split_file,
        train_indices=train_ids,
        test_indices=test_ids,
    )

    manifest = {
        "dataset": "CICIoT2023",
        "experiment": "FAIR PREPARATION FIXED",
        "reference_protocol": "Final Edge-IIoTset FAIR protocol",
        "source_file": DATA_FILE,
        "fixed_sample_size_requested": SAMPLE_SIZE,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "rows_after_structural_cleanup": int(len(X)),
        "feature_count": int(X.shape[1]),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_label_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "test_label_distribution": {
            str(k): int(v)
            for k, v in y_test.value_counts().sort_index().items()
        },
        "duplicates_removed": int(duplicates_removed),
        "all_nan_columns_removed": all_nan_cols,
        "constant_columns_removed": constant_cols,
        "pre_split_learned_operations": [],
        "forbidden_before_split": [
            "encoder fitting",
            "imputer fitting",
            "winsorizer fitting",
            "scaler fitting",
            "PCA fitting",
            "Autoencoder training",
            "BAPM feature construction/scoring/selection",
            "LightGBM training",
            "threshold tuning",
        ],
        "downstream_rule": (
            "Baseline, PCA, Autoencoder and BAPM-R must all use "
            "these exact prepared Train/Test files."
        ),
    }

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # REPORT
    # -----------------------------------------------------
    print("\n" + "=" * 82)
    print("CICIOT2023 FAIR PREPARATION COMPLETE")
    print("=" * 82)

    print(f"Train shape : {train_df.shape}")
    print(f"Test shape  : {test_df.shape}")

    print("\nTrain labels:")
    print(y_train.value_counts().sort_index())

    print("\nTest labels:")
    print(y_test.value_counts().sort_index())

    print("\nSaved:")
    print(train_file)
    print(test_file)
    print(split_file)
    print(manifest_file)

    print("\nNEXT:")
    print("Do not create separate data splits for Baseline/PCA/AE/BAPM-R.")
    print("All four methods must use these exact FAIR Train/Test files.")


if __name__ == "__main__":
    main()
