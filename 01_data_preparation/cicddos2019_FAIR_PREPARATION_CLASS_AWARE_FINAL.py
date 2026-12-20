# -*- coding: utf-8 -*-
"""
CIC-DDoS2019 — FAIR PREPARATION — CLASS-AWARE FINAL

Main FAIR preparation for CIC-DDoS2019.

Fixed evaluation sample:
    20,000 Benign
    60,000 Attack
    80,000 Total

Protocol:
- Uses the 11 original CIC-DDoS2019 CSV files.
- random_state = 42.
- Stratified Train/Test = 80/20.
- No learned preprocessing before the split.
- The resulting Train/Test files are locked and must be shared by
  Baseline, PCA, Autoencoder and BAPM-R.
"""

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


SOURCE_DIR = Path(
    r"D:\Dataset CIC DDOS 2019\CIC DDOS 2019\archive\01-12"
)

SOURCE_FILES = [
    SOURCE_DIR / "DrDoS_DNS.csv",
    SOURCE_DIR / "DrDoS_LDAP.csv",
    SOURCE_DIR / "DrDoS_MSSQL.csv",
    SOURCE_DIR / "DrDoS_NetBIOS.csv",
    SOURCE_DIR / "DrDoS_NTP.csv",
    SOURCE_DIR / "DrDoS_SNMP.csv",
    SOURCE_DIR / "DrDoS_SSDP.csv",
    SOURCE_DIR / "DrDoS_UDP.csv",
    SOURCE_DIR / "Syn.csv",
    SOURCE_DIR / "TFTP.csv",
    SOURCE_DIR / "UDPLag.csv",
]

OUTPUT_DIR = Path(
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\CIC-DDoS2019\BAPM\Fair_Comparison"
)

TOTAL_SAMPLE_SIZE = 80000
BENIGN_TARGET = 20000
ATTACK_TARGET = 60000

RANDOM_STATE = 42
TEST_SIZE = 0.20
CHUNK_SIZE = 150000

IDENTIFIER_COLUMNS = {
    "flow_id", "source_ip", "destination_ip",
    "src_ip", "dst_ip", "timestamp",
}


def normalize_column_names(columns):
    s = pd.Index(columns).astype(str)
    s = (
        s.str.strip()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^\w]", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return list(s)


def detect_label_column(columns):
    lower_map = {str(c).lower(): c for c in columns}
    for candidate in ["label", "attack_label", "class", "target"]:
        if candidate in lower_map:
            return lower_map[candidate]
    raise ValueError("Could not detect label column.")


def benign_mask(series):
    text = series.astype(str).str.strip().str.lower()
    return text.str.contains("benign|normal", regex=True, na=False)


def validate_sources():
    missing = [str(p) for p in SOURCE_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing CIC-DDoS2019 source files:\n" + "\n".join(missing)
        )


def keep_smallest_priorities(
    retained_df, retained_priorities,
    candidate_df, candidate_priorities,
    target
):
    """Uniform fixed-size sampling using random priorities."""
    if len(candidate_df) == 0:
        return retained_df, retained_priorities

    candidate_priorities = np.asarray(candidate_priorities, dtype=float)

    if len(candidate_df) > target:
        idx = np.argpartition(candidate_priorities, target - 1)[:target]
        candidate_df = candidate_df.iloc[idx].reset_index(drop=True)
        candidate_priorities = candidate_priorities[idx]

    if retained_df is None:
        merged_df = candidate_df.reset_index(drop=True)
        merged_priorities = candidate_priorities
    else:
        merged_df = pd.concat(
            [retained_df, candidate_df],
            ignore_index=True
        )
        merged_priorities = np.concatenate(
            [retained_priorities, candidate_priorities]
        )

    if len(merged_df) <= target:
        return merged_df, merged_priorities

    idx = np.argpartition(merged_priorities, target - 1)[:target]
    return (
        merged_df.iloc[idx].reset_index(drop=True),
        merged_priorities[idx],
    )


def build_class_aware_sample():
    validate_sources()
    rng = np.random.default_rng(RANDOM_STATE)

    expected_columns = None
    label_col = None

    benign_df = None
    benign_priorities = np.array([], dtype=float)

    attack_df = None
    attack_priorities = np.array([], dtype=float)

    total_rows = 0
    total_benign = 0
    total_attack = 0
    audit = []

    print("=" * 96)
    print("CIC-DDoS2019 — FAIR PREPARATION — CLASS-AWARE FINAL")
    print("=" * 96)
    print(
        f"[INFO] Target sample: {BENIGN_TARGET:,} Benign + "
        f"{ATTACK_TARGET:,} Attack = {TOTAL_SAMPLE_SIZE:,}"
    )
    print(f"[INFO] random_state: {RANDOM_STATE}")

    for i, file_path in enumerate(SOURCE_FILES, 1):
        print(f"\n[{i:02d}/{len(SOURCE_FILES)}] {file_path.name}")

        file_rows = 0
        file_benign = 0
        file_attack = 0

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = normalize_column_names(chunk.columns)

            if expected_columns is None:
                expected_columns = list(chunk.columns)
                label_col = detect_label_column(expected_columns)
                print(f"[INFO] Label column: {label_col}")
                print(f"[INFO] Source column count: {len(expected_columns)}")
            elif list(chunk.columns) != expected_columns:
                current = set(chunk.columns)
                expected = set(expected_columns)
                raise ValueError(
                    f"Schema mismatch in {file_path.name}\n"
                    f"Missing: {sorted(expected-current)}\n"
                    f"Extra: {sorted(current-expected)}"
                )

            is_benign = benign_mask(chunk[label_col]).to_numpy()
            is_attack = ~is_benign

            n_b = int(is_benign.sum())
            n_a = int(is_attack.sum())

            file_rows += len(chunk)
            file_benign += n_b
            file_attack += n_a

            total_rows += len(chunk)
            total_benign += n_b
            total_attack += n_a

            priorities = rng.random(len(chunk))

            if n_b:
                benign_df, benign_priorities = keep_smallest_priorities(
                    benign_df,
                    benign_priorities,
                    chunk.loc[is_benign].copy(),
                    priorities[is_benign],
                    BENIGN_TARGET,
                )

            if n_a:
                attack_df, attack_priorities = keep_smallest_priorities(
                    attack_df,
                    attack_priorities,
                    chunk.loc[is_attack].copy(),
                    priorities[is_attack],
                    ATTACK_TARGET,
                )

        print(
            f"[INFO] Rows: {file_rows:,} | "
            f"Benign: {file_benign:,} | Attack: {file_attack:,}"
        )

        audit.append({
            "file": file_path.name,
            "rows_seen": int(file_rows),
            "benign_seen": int(file_benign),
            "attack_seen": int(file_attack),
        })

    if total_benign < BENIGN_TARGET:
        raise ValueError(
            f"Insufficient benign rows: found {total_benign:,}, "
            f"required {BENIGN_TARGET:,}."
        )

    if total_attack < ATTACK_TARGET:
        raise ValueError(
            f"Insufficient attack rows: found {total_attack:,}, "
            f"required {ATTACK_TARGET:,}."
        )

    if len(benign_df) != BENIGN_TARGET:
        raise RuntimeError("Final benign sample size is incorrect.")

    if len(attack_df) != ATTACK_TARGET:
        raise RuntimeError("Final attack sample size is incorrect.")

    sample = pd.concat([benign_df, attack_df], ignore_index=True)
    sample = sample.sample(
        frac=1.0,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    if len(sample) != TOTAL_SAMPLE_SIZE:
        raise RuntimeError("Final sample is not exactly 80,000 rows.")

    print("\n" + "=" * 96)
    print("CLASS-AWARE GLOBAL SAMPLE COMPLETE")
    print("=" * 96)
    print(f"Total source rows seen : {total_rows:,}")
    print(f"Total benign seen      : {total_benign:,}")
    print(f"Total attack seen      : {total_attack:,}")
    print(f"Fixed sample shape     : {sample.shape}")

    return (
        sample, label_col, total_rows,
        total_benign, total_attack, audit
    )


def structural_cleanup(df, label_col):
    y_text = df[label_col].astype(str).str.strip().str.lower()
    y = y_text.apply(
        lambda v: 0 if ("benign" in v or "normal" in v) else 1
    ).astype(int)

    X = df.drop(columns=[label_col]).copy()

    identifier_drop = [
        c for c in X.columns if c.lower() in IDENTIFIER_COLUMNS
    ]
    X = X.drop(columns=identifier_drop, errors="ignore")

    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        X.loc[:, numeric_cols] = X.loc[:, numeric_cols].replace(
            [np.inf, -np.inf], np.nan
        )

    all_nan_cols = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=all_nan_cols, errors="ignore")

    nunique = X.nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()
    X = X.drop(columns=constant_cols, errors="ignore")

    tmp = X.copy()
    tmp["__fair_label__"] = y.to_numpy()

    before = len(tmp)
    tmp = tmp.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before - len(tmp)

    y_clean = tmp.pop("__fair_label__").astype(int)
    X_clean = tmp

    return (
        X_clean, y_clean,
        identifier_drop, all_nan_cols,
        constant_cols, duplicates_removed
    )


def make_locked_split(X, y):
    row_ids = np.arange(len(X))

    train_ids, test_ids = train_test_split(
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return (
        X.iloc[train_ids].reset_index(drop=True),
        X.iloc[test_ids].reset_index(drop=True),
        y.iloc[train_ids].reset_index(drop=True),
        y.iloc[test_ids].reset_index(drop=True),
        train_ids,
        test_ids,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (
        sample_df,
        label_col,
        total_rows,
        total_benign,
        total_attack,
        source_audit,
    ) = build_class_aware_sample()

    print("\nRaw selected label values:")
    print(
        sample_df[label_col]
        .astype(str)
        .str.strip()
        .value_counts()
        .head(20)
    )

    (
        X, y,
        identifier_drop,
        all_nan_cols,
        constant_cols,
        duplicates_removed,
    ) = structural_cleanup(sample_df, label_col)

    print("\n" + "=" * 96)
    print("AFTER STRUCTURAL CLEANUP")
    print("=" * 96)
    print(f"Rows               : {len(X):,}")
    print(f"Features           : {X.shape[1]}")
    print(f"Identifier removed : {len(identifier_drop)}")
    print(f"All-NaN removed    : {len(all_nan_cols)}")
    print(f"Constant removed   : {len(constant_cols)}")
    print(f"Duplicates removed : {duplicates_removed}")

    print("\nBinary labels after cleanup:")
    print(y.value_counts().sort_index())

    if y.nunique() != 2:
        raise ValueError("Both Benign and Attack classes are required.")

    (
        X_train, X_test,
        y_train, y_test,
        train_ids, test_ids,
    ) = make_locked_split(X, y)

    train_df = X_train.copy()
    train_df["label"] = y_train.to_numpy()

    test_df = X_test.copy()
    test_df["label"] = y_test.to_numpy()

    train_file = OUTPUT_DIR / "cicddos2019_fair_train_prepared.csv"
    test_file = OUTPUT_DIR / "cicddos2019_fair_test_prepared.csv"
    split_file = OUTPUT_DIR / "cicddos2019_fair_split_indices.npz"
    manifest_file = OUTPUT_DIR / "cicddos2019_fair_preparation_manifest.json"
    audit_file = OUTPUT_DIR / "cicddos2019_fair_source_audit.csv"

    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)

    np.savez(
        split_file,
        train_indices=train_ids,
        test_indices=test_ids,
    )

    pd.DataFrame(source_audit).to_csv(audit_file, index=False)

    manifest = {
        "dataset": "CIC-DDoS2019",
        "experiment": "FAIR PREPARATION CLASS-AWARE FINAL",
        "status": "FINAL_MAIN_FAIR_SAMPLE",
        "source_directory": str(SOURCE_DIR),
        "source_files": [str(p) for p in SOURCE_FILES],
        "total_source_rows_seen": int(total_rows),
        "total_benign_rows_seen": int(total_benign),
        "total_attack_rows_seen": int(total_attack),
        "fixed_total_sample_size_requested": TOTAL_SAMPLE_SIZE,
        "fixed_benign_target": BENIGN_TARGET,
        "fixed_attack_target": ATTACK_TARGET,
        "sampling_strategy": (
            "Class-aware global random-priority sampling across all "
            "11 original CIC-DDoS2019 CSV files."
        ),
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
        "identifier_columns_removed": identifier_drop,
        "all_nan_columns_removed": all_nan_cols,
        "constant_columns_removed": constant_cols,
        "duplicates_removed": int(duplicates_removed),
        "pre_split_learned_operations": [],
        "downstream_rule": (
            "Baseline, PCA, Autoencoder and BAPM-R must use these "
            "exact locked FAIR Train/Test files."
        ),
    }

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print("CIC-DDoS2019 CLASS-AWARE FINAL FAIR PREPARATION COMPLETE")
    print("=" * 96)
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
    print(audit_file)


if __name__ == "__main__":
    main()
