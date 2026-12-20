# -*- coding: utf-8 -*-
"""
BAPM-R V3 Preprocessing for Edge-IIoTset — FAIR VERSION
--------------------------------------------------------
Purpose:
Create ONE common, leakage-controlled Train/Test starting point for:
1) Baseline + LightGBM
2) PCA + LightGBM
3) Autoencoder + LightGBM
4) BAPM-R V3 + LightGBM

IMPORTANT:
- This file does NOT run BAPM-R feature synthesis/selection.
- It does NOT fit imputation/scaling/winsorization on the full dataset.
- It performs only operations safe before the split, then saves the SAME split
  for all four downstream methods.
"""

import os
import glob
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# =========================================================
# SETTINGS
# =========================================================
DATA_PATH = r"D:\Dataset Edge-IIoTset\archive\Edge-IIoTset dataset\Selected dataset for ML and DL"

USE_SAMPLE = True
SAMPLE_SIZE = 80000
RANDOM_STATE = 42
TEST_SIZE = 0.20

OUTPUT_DIR = r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC\Edge-IIoTset\BAPM\Fair_Comparison"

# Keep the same leakage list used in the original BAPM-R V3 preprocessing.
LEAKAGE_COLUMNS = {
    "Attack_type",
    "attack_type",
    "frame_time",
    "ip_src_host",
    "ip_dst_host",
    "icmp_transmit_timestamp",
    "udp_time_delta",
    "mqtt_msgtype",
    "mbtcp_trans_id",
    "mbtcp_unit_id",
}

# =========================================================
# COMMON FAIR SHORTCUT EXCLUSION
# =========================================================
COMMON_SHORTCUT_EXCLUDE = {
    "tcp_ack",
    "tcp_checksum",
    "udp_port",
    "dns_qry_name_len",
    "icmp_checksum",
    "mqtt_conack_flags",
    "mqtt_msg",
    "mqtt_protoname",
}


# =========================================================
# FILE LOADING
# =========================================================
def find_target_csv(folder_path):
    all_csv = glob.glob(os.path.join(folder_path, "**", "*.csv"), recursive=True)

    if not all_csv:
        raise FileNotFoundError(f"No CSV files found in: {folder_path}")

    dnn_files = [
        f for f in all_csv
        if "dnn-edgeiiot-dataset.csv" in os.path.basename(f).lower()
    ]

    return dnn_files[0] if dnn_files else all_csv[0]


def load_data():
    csv_path = find_target_csv(DATA_PATH)

    print("=" * 72)
    print("EDGE-IIOTSET — FAIR FIXED COMMON DATA PREPARATION")
    print("=" * 72)
    print("Selected file:")
    print(csv_path)

    df = pd.read_csv(csv_path, low_memory=False)

    print(f"[INFO] Raw shape: {df.shape}")

    # Preserve the sampling policy used by the original V3 experiment.
    if USE_SAMPLE and len(df) > SAMPLE_SIZE:
        df = df.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        print(f"[INFO] Shape after fixed sampling: {df.shape}")

    return df, csv_path


# =========================================================
# SAFE PRE-SPLIT PREPARATION
# =========================================================
def clean_columns(df):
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
    lower_map = {c.lower(): c for c in df.columns}

    for candidate in ["attack_label", "label", "class", "target", "attack"]:
        if candidate in lower_map:
            return lower_map[candidate]

    raise ValueError("Label column not found.")


def binary_encode_labels(y):
    """
    Deterministic label mapping.
    No statistical information is learned from feature values.
    """
    y = y.astype(str).str.strip().str.lower()

    unique_vals = sorted(y.unique())

    print("[INFO] Label values:")
    for value in unique_vals:
        print(" -", value)

    if set(unique_vals).issubset({"0", "1"}):
        return y.astype(int)

    return y.apply(
        lambda value: 0 if ("benign" in value or "normal" in value) else 1
    ).astype(int)


def drop_leakage_columns(df):
    to_drop = [c for c in df.columns if c in LEAKAGE_COLUMNS]

    if to_drop:
        print("[INFO] Leakage-prone columns removed:")
        for col in to_drop:
            print(" -", col)

    return df.drop(columns=to_drop, errors="ignore"), to_drop


def remove_common_shortcut_features(X):
    """Remove known shortcut features from ALL FAIR comparison branches."""
    to_drop = [c for c in X.columns if c in COMMON_SHORTCUT_EXCLUDE]

    if to_drop:
        print(f"\n[INFO] Removing common FAIR shortcut features ({len(to_drop)}):")
        for c in to_drop:
            print(" -", c)

    X = X.drop(columns=to_drop, errors="ignore")
    return X, to_drop


def remove_structurally_bad_columns(X):
    """
    Only deterministic structural removals are performed here.

    No imputation, encoding, winsorization, scaling, MI scoring,
    feature selection, PCA, AE or BAPM is fitted here.
    """
    all_nan_cols = X.columns[X.isna().all()].tolist()

    if all_nan_cols:
        print(f"[INFO] All-NaN columns removed: {len(all_nan_cols)}")

    X = X.drop(columns=all_nan_cols, errors="ignore")

    nunique = X.nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()

    if constant_cols:
        print(f"[INFO] Constant columns removed: {len(constant_cols)}")

    X = X.drop(columns=constant_cols, errors="ignore")

    return X, all_nan_cols, constant_cols


def remove_duplicates(X, y):
    """
    Preserve the original V3 duplicate-removal policy before the split.
    Duplicate removal itself does not fit a statistical transformation.
    """
    tmp = X.copy()
    tmp["__label__"] = y.to_numpy()

    before = len(tmp)
    tmp = tmp.drop_duplicates().reset_index(drop=True)
    removed = before - len(tmp)

    y_clean = tmp.pop("__label__").astype(int)
    X_clean = tmp

    print(f"[INFO] Duplicates removed: {removed}")

    return X_clean, y_clean, removed


# =========================================================
# FIXED COMMON SPLIT
# =========================================================
def make_fixed_split(X, y):
    """
    This exact split is saved once and reused by ALL downstream methods.
    """
    row_ids = np.arange(len(X))

    train_ids, test_ids = train_test_split(
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train = X.iloc[train_ids].reset_index(drop=True)
    y_train = y.iloc[train_ids].reset_index(drop=True)

    X_test = X.iloc[test_ids].reset_index(drop=True)
    y_test = y.iloc[test_ids].reset_index(drop=True)

    return X_train, X_test, y_train, y_test, train_ids, test_ids


# =========================================================
# SAVE COMMON DATA
# =========================================================
def save_outputs(
    X_train, X_test, y_train, y_test,
    train_ids, test_ids,
    source_csv,
    removed_leakage,
    removed_shortcuts,
    all_nan_cols,
    constant_cols,
    duplicate_count
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_df = X_train.copy()
    train_df["label"] = y_train.to_numpy()

    test_df = X_test.copy()
    test_df["label"] = y_test.to_numpy()

    train_path = os.path.join(
        OUTPUT_DIR,
        "edgeiiot_fair_train_prepared.csv"
    )

    test_path = os.path.join(
        OUTPUT_DIR,
        "edgeiiot_fair_test_prepared.csv"
    )

    split_path = os.path.join(
        OUTPUT_DIR,
        "edgeiiot_fair_split_indices.npz"
    )

    manifest_path = os.path.join(
        OUTPUT_DIR,
        "edgeiiot_fair_preprocessing_manifest.json"
    )

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    np.savez(
        split_path,
        train_indices=train_ids,
        test_indices=test_ids
    )

    manifest = {
        "experiment": "Edge-IIoTset Fair Comparison — shortcut-corrected",
        "source_csv": source_csv,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "sampling_enabled": USE_SAMPLE,
        "sample_size": SAMPLE_SIZE if USE_SAMPLE else None,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_count_before_downstream_processing": int(X_train.shape[1]),
        "train_label_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "test_label_distribution": {
            str(k): int(v)
            for k, v in y_test.value_counts().sort_index().items()
        },
        "removed_leakage_columns": removed_leakage,
        "removed_common_shortcut_features": removed_shortcuts,
        "removed_all_nan_columns": all_nan_cols,
        "removed_constant_columns": constant_cols,
        "duplicates_removed": int(duplicate_count),

        "NOT_PERFORMED_BEFORE_SPLIT": [
            "categorical encoder fitting",
            "median imputer fitting",
            "winsorization quantile fitting",
            "RobustScaler fitting",
            "PCA fitting",
            "Autoencoder fitting",
            "BAPM behavioral feature synthesis",
            "BAPM perturbation/stability scoring",
            "Mutual Information feature scoring",
            "BAPM feature selection",
            "LightGBM training"
        ]
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return train_path, test_path, split_path, manifest_path


# =========================================================
# MAIN
# =========================================================
def main():
    np.random.seed(RANDOM_STATE)

    # 1. Raw load + fixed sample
    df, source_csv = load_data()

    # 2. Deterministic column cleanup
    df = clean_columns(df)

    # 3. Label
    label_col = detect_label_column(df)
    print(f"[INFO] Label column: {label_col}")

    y = binary_encode_labels(df[label_col])

    # 4. Remove label from X and remove known leakage columns
    X = df.drop(columns=[label_col], errors="ignore")
    X, removed_leakage = drop_leakage_columns(X)

    # 5. Remove shortcut features COMMONLY for all FAIR branches
    X, removed_shortcuts = remove_common_shortcut_features(X)

    # 6. Structural removals only
    X, all_nan_cols, constant_cols = remove_structurally_bad_columns(X)

    # 7. Duplicate removal
    X, y, duplicate_count = remove_duplicates(X, y)

    print("=" * 72)
    print("COMMON PRE-SPLIT DATA")
    print("=" * 72)
    print(f"Rows     : {len(X)}")
    print(f"Features : {X.shape[1]}")
    print("Labels:")
    print(y.value_counts().sort_index())

    # 7. ONE common split
    (
        X_train, X_test,
        y_train, y_test,
        train_ids, test_ids
    ) = make_fixed_split(X, y)

    print("=" * 72)
    print("FIXED FAIR SPLIT")
    print("=" * 72)
    print(f"Train: {X_train.shape}")
    print(f"Test : {X_test.shape}")

    print("\nTrain labels:")
    print(y_train.value_counts().sort_index())

    print("\nTest labels:")
    print(y_test.value_counts().sort_index())

    # 8. Save exact common starting point
    train_path, test_path, split_path, manifest_path = save_outputs(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_ids=train_ids,
        test_ids=test_ids,
        source_csv=source_csv,
        removed_leakage=removed_leakage,
        removed_shortcuts=removed_shortcuts,
        all_nan_cols=all_nan_cols,
        constant_cols=constant_cols,
        duplicate_count=duplicate_count
    )

    print("\n" + "=" * 72)
    print("FAIR PREPARATION COMPLETE")
    print("=" * 72)

    print("\nSaved:")
    print(train_path)
    print(test_path)
    print(split_path)
    print(manifest_path)

    print("\nNEXT:")
    print("All four methods MUST start from these same Train/Test files.")
    print("Any fitted preprocessing must be FIT on Train and only TRANSFORM Test.")


if __name__ == "__main__":
    main()
