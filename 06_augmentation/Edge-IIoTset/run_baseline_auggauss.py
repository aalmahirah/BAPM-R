# -*- coding: utf-8 -*-
"""
Baseline LightGBM for Edge-IIoTset — FAIR STRESS V3
-------------------------------------------------
Input:
- edgeiiot_fair_train_prepared.csv
- edgeiiot_fair_test_prepared.csv

Fairness rules:
1) Uses the fixed Train/Test files produced by:
   bapm_r_v3_preprocessing_edgeiiot_results_path_FAIR.py
2) Builds ONE fixed Fit/Validation split from the common Train file.
3) Fits categorical encoding, imputation, winsorization and RobustScaler
   on FIT only.
4) Applies the fitted preprocessing to Validation and locked Test.
5) Uses the SAME LightGBM configuration intended for Baseline, PCA,
   Autoencoder and BAPM-R.
6) Tunes the decision threshold on Validation only.
7) Evaluates the locked Test once using the selected threshold.
8) Also evaluates a reproducible noisy Test.

Outputs:
- edgeiiot_baseline_results_FAIR_STRESS_V3.csv
- edgeiiot_baseline_feature_importance_FAIR_STRESS_V3.csv
- edgeiiot_baseline_threshold_tuning_FAIR_STRESS_V3.csv
- edgeiiot_fair_train_sanitized.csv
- edgeiiot_fair_test_sanitized.csv
- edgeiiot_baseline_manifest_FAIR_STRESS_V3.json
"""

import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is not installed. Install it with:\n"
        "pip install lightgbm"
    ) from exc


# =========================================================
# SETTINGS
# =========================================================
import os
FAIR_DIR = Path(os.environ["RUN_DIR"])

TRAIN_FILE = FAIR_DIR / "edgeiiot_fair_train_prepared.csv"
TEST_FILE = FAIR_DIR / "edgeiiot_fair_test_prepared.csv"

RANDOM_STATE = int(os.environ["SEED"])
VALID_SIZE = 0.20


RUN_CLEAN = True

# =========================================================
# FAIR STRESS V3 — FIXED, TYPE-AWARE PROTOCOL
# =========================================================
# These are controlled experimental stress levels, not claimed
# probabilities of real-world corruption.
#
# Continuous numeric:
#   Gaussian perturbation in the common RobustScaler space.
#
# Low-cardinality numeric and categorical:
#   replace a controlled fraction of cells with ANOTHER VALID
#   value observed in FIT only.
#
# Same seeds + same common locked Test => reproducible and fair.

NOISE_MIN_UNIQUE = 20
STRESS_SEED_BASE = 42000

STRESS_LEVELS = {
    "Mild": {
        "continuous_std": 0.05,
        "discrete_rate": 0.02,
        "categorical_rate": 0.02,
    },
    "Moderate": {
        "continuous_std": 0.10,
        "discrete_rate": 0.05,
        "categorical_rate": 0.05,
    },
    "Severe": {
        "continuous_std": 0.20,
        "discrete_rate": 0.10,
        "categorical_rate": 0.10,
    },
}

# Same threshold policy as the adopted BAPM-R V3 family:
THRESHOLDS = np.arange(0.40, 0.951, 0.05)
FPR_PENALTY = 0.35

# SAME LightGBM configuration to be reused by all FAIR methods.
LGBM_PARAMS = {
    "objective": "binary",
    "n_estimators": 300,
    "learning_rate": 0.03,
    "num_leaves": 20,
    "max_depth": 6,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 0.5,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}

# Winsorization copied conceptually from adopted BAPM-R V3.
LOWER_Q = 0.01
UPPER_Q = 0.99


# =========================================================
# LOAD
# =========================================================
def load_fixed_data():
    for path in [TRAIN_FILE, TEST_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required FAIR file not found:\n{path}\n\n"
                "Run bapm_r_v3_preprocessing_edgeiiot_results_path_FAIR.py first."
            )

    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)

    if "label" not in train_df.columns or "label" not in test_df.columns:
        raise ValueError("Both FAIR files must contain a 'label' column.")

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Train/Test columns are not identical.")

    X_train_all = train_df.drop(columns=["label"]).copy()
    y_train_all = train_df["label"].astype(int).copy()

    X_test = test_df.drop(columns=["label"]).copy()
    y_test = test_df["label"].astype(int).copy()

    print("=" * 78)
    print("EDGE-IIOTSET BASELINE + LIGHTGBM — FAIR")
    print("=" * 78)
    print(f"Common Train: {X_train_all.shape}")
    print(f"Locked Test : {X_test.shape}")

    return X_train_all, y_train_all, X_test, y_test


# =========================================================
# FIXED FIT / VALIDATION SPLIT
# =========================================================
def split_fit_validation(X, y):
    row_ids = np.arange(len(X))

    fit_ids, val_ids = train_test_split(
        row_ids,
        test_size=VALID_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_fit = X.iloc[fit_ids].reset_index(drop=True)
    y_fit = y.iloc[fit_ids].reset_index(drop=True)

    X_val = X.iloc[val_ids].reset_index(drop=True)
    y_val = y.iloc[val_ids].reset_index(drop=True)

    return X_fit, X_val, y_fit, y_val, fit_ids, val_ids


# =========================================================
# TRAIN-FITTED PREPROCESSING
# =========================================================
class TrainFittedWinsorizer:
    """Fit 1%/99% clipping bounds on FIT only."""

    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lower_ = None
        self.upper_ = None
        self.columns_ = None

    def fit(self, X: pd.DataFrame):
        X = X.copy()
        self.columns_ = list(X.columns)
        self.lower_ = X.quantile(self.lower_q)
        self.upper_ = X.quantile(self.upper_q)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.lower_ is None or self.upper_ is None:
            raise RuntimeError("Winsorizer must be fitted before transform().")
        X = X.copy()
        X = X[self.columns_]
        for c in self.columns_:
            X[c] = X[c].clip(
                lower=self.lower_[c],
                upper=self.upper_[c],
            )
        return X


def fit_common_preprocessor(X_fit):
    categorical_cols = X_fit.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_cols = [
        c for c in X_fit.columns
        if c not in categorical_cols
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline([
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-1,
            ),
        ),
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    transformer.fit(X_fit)

    feature_names = numeric_cols + categorical_cols

    return transformer, feature_names, numeric_cols, categorical_cols


def transform_to_frame(transformer, X, feature_names):
    arr = transformer.transform(X)
    return pd.DataFrame(arr, columns=feature_names, index=X.index)


def fit_post_encoding_sanitization(X_fit_encoded):
    """
    Fit train-only winsorization and train-only RobustScaler.
    """
    X_fit_encoded = X_fit_encoded.replace([np.inf, -np.inf], np.nan)

    # After previous imputation we should not have NaN, but guard anyway.
    final_imputer = SimpleImputer(strategy="median")
    fit_arr = final_imputer.fit_transform(X_fit_encoded)

    X_fit_imp = pd.DataFrame(
        fit_arr,
        columns=X_fit_encoded.columns,
    )

    winsorizer = TrainFittedWinsorizer(
        lower_q=LOWER_Q,
        upper_q=UPPER_Q,
    ).fit(X_fit_imp)

    X_fit_clip = winsorizer.transform(X_fit_imp)

    scaler = RobustScaler()
    scaler.fit(X_fit_clip)

    return final_imputer, winsorizer, scaler


def apply_post_encoding_sanitization(
    X_encoded,
    final_imputer,
    winsorizer,
    scaler,
):
    X_encoded = X_encoded.replace([np.inf, -np.inf], np.nan)

    arr_imp = final_imputer.transform(X_encoded)
    X_imp = pd.DataFrame(
        arr_imp,
        columns=X_encoded.columns,
    )

    X_clip = winsorizer.transform(X_imp)

    arr_scaled = scaler.transform(X_clip)
    X_scaled = pd.DataFrame(
        arr_scaled,
        columns=X_encoded.columns,
    )

    return X_scaled


# =========================================================
# MODEL / METRICS
# =========================================================
def build_model():
    return LGBMClassifier(**LGBM_PARAMS)


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "FPR": fpr,
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def choose_threshold(y_val, val_prob):
    rows = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            y_val,
            val_prob,
            float(threshold),
        )

        score = metrics["F1-score"] - FPR_PENALTY * metrics["FPR"]

        rows.append({
            "Threshold": float(threshold),
            **metrics,
            "SelectionScore": score,
        })

    df = pd.DataFrame(rows).sort_values(
        ["SelectionScore", "F1-score", "FPR", "Accuracy"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)

    best_threshold = float(df.iloc[0]["Threshold"])
    return best_threshold, df



def identify_stress_groups(X_fit_raw, numeric_cols, categorical_cols, min_unique=NOISE_MIN_UNIQUE):
    continuous_numeric = []
    discrete_numeric = []

    for c in numeric_cols:
        nunique = int(X_fit_raw[c].nunique(dropna=True))
        if nunique > min_unique:
            continuous_numeric.append(c)
        else:
            discrete_numeric.append(c)

    return continuous_numeric, discrete_numeric, list(categorical_cols)


def fit_valid_value_pools(X_fit_sanitized, columns):
    pools = {}
    for c in columns:
        vals = pd.Series(X_fit_sanitized[c]).dropna().unique()
        pools[c] = np.asarray(vals, dtype=float)
    return pools


def _replace_with_different_valid_values(series, rate, valid_pool, rng):
    out = series.to_numpy(dtype=float, copy=True)
    n = len(out)

    if rate <= 0 or len(valid_pool) < 2 or n == 0:
        return out, 0

    mask = rng.random(n) < rate
    idx = np.flatnonzero(mask)
    changed = 0

    for i in idx:
        current = out[i]
        candidates = valid_pool[valid_pool != current]
        if len(candidates) == 0:
            continue
        out[i] = rng.choice(candidates)
        changed += 1

    return out, changed


def apply_fair_stress_v3(
    X_test_sanitized,
    continuous_cols,
    discrete_cols,
    categorical_cols,
    discrete_pools,
    categorical_pools,
    level_name,
    level_cfg,
):
    level_offsets = {"Mild": 1, "Moderate": 2, "Severe": 3}
    seed = STRESS_SEED_BASE + level_offsets[level_name]
    rng = np.random.default_rng(seed)

    Xs = X_test_sanitized.copy()

    if continuous_cols:
        noise = rng.normal(
            0.0,
            float(level_cfg["continuous_std"]),
            size=(len(Xs), len(continuous_cols)),
        )
        Xs.loc[:, continuous_cols] = (
            Xs.loc[:, continuous_cols].to_numpy(dtype=float) + noise
        )

    discrete_changes = 0
    for c in discrete_cols:
        new_vals, n_changed = _replace_with_different_valid_values(
            Xs[c],
            float(level_cfg["discrete_rate"]),
            discrete_pools[c],
            rng,
        )
        Xs.loc[:, c] = new_vals
        discrete_changes += n_changed

    categorical_changes = 0
    for c in categorical_cols:
        new_vals, n_changed = _replace_with_different_valid_values(
            Xs[c],
            float(level_cfg["categorical_rate"]),
            categorical_pools[c],
            rng,
        )
        Xs.loc[:, c] = new_vals
        categorical_changes += n_changed

    audit = {
        "StressLevel": level_name,
        "Seed": seed,
        "ContinuousStd": float(level_cfg["continuous_std"]),
        "DiscreteRate": float(level_cfg["discrete_rate"]),
        "CategoricalRate": float(level_cfg["categorical_rate"]),
        "ContinuousFeatureCount": len(continuous_cols),
        "DiscreteFeatureCount": len(discrete_cols),
        "CategoricalFeatureCount": len(categorical_cols),
        "DiscreteCellsChanged": int(discrete_changes),
        "CategoricalCellsChanged": int(categorical_changes),
    }

    return Xs, audit

# =========================================================
# SAVE COMMON SANITIZED DATA
# =========================================================
def save_sanitized_common_data(
    X_train_all_sanitized,
    y_train_all,
    X_test_sanitized,
    y_test,
):
    train_out = X_train_all_sanitized.copy()
    train_out["label"] = y_train_all.reset_index(drop=True)

    test_out = X_test_sanitized.copy()
    test_out["label"] = y_test.reset_index(drop=True)

    train_path = FAIR_DIR / "edgeiiot_fair_train_sanitized_FIXED.csv"
    test_path = FAIR_DIR / "edgeiiot_fair_test_sanitized_FIXED.csv"

    train_out.to_csv(train_path, index=False)
    test_out.to_csv(test_path, index=False)

    return train_path, test_path


# =========================================================
# MAIN
# =========================================================
def main():
    FAIR_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    X_train_all, y_train_all, X_test, y_test = load_fixed_data()

    (
        X_fit_raw,
        X_val_raw,
        y_fit,
        y_val,
        fit_ids,
        val_ids,
    ) = split_fit_validation(X_train_all, y_train_all)

    print(f"Fit        : {X_fit_raw.shape}")
    print(f"Validation : {X_val_raw.shape}")

    # -----------------------------------------------------
    # Fit common preprocessing ONLY on FIT
    # -----------------------------------------------------
    (
        transformer,
        feature_names,
        numeric_cols,
        categorical_cols,
    ) = fit_common_preprocessor(X_fit_raw)

    continuous_cols, discrete_cols, stress_categorical_cols = identify_stress_groups(
        X_fit_raw,
        numeric_cols,
        categorical_cols,
    )

    print(f"[INFO] FAIR STRESS V3 continuous features : {len(continuous_cols)}")
    print(f"[INFO] FAIR STRESS V3 discrete numeric    : {len(discrete_cols)}")
    print(f"[INFO] FAIR STRESS V3 categorical         : {len(stress_categorical_cols)}")

    X_fit_encoded = transform_to_frame(
        transformer, X_fit_raw, feature_names
    )
    X_val_encoded = transform_to_frame(
        transformer, X_val_raw, feature_names
    )
    X_train_all_encoded = transform_to_frame(
        transformer, X_train_all, feature_names
    )
    X_test_encoded = transform_to_frame(
        transformer, X_test, feature_names
    )

    (
        final_imputer,
        winsorizer,
        scaler,
    ) = fit_post_encoding_sanitization(X_fit_encoded)

    X_fit = apply_post_encoding_sanitization(
        X_fit_encoded, final_imputer, winsorizer, scaler
    )
    X_val = apply_post_encoding_sanitization(
        X_val_encoded, final_imputer, winsorizer, scaler
    )
    X_train_all_sanitized = apply_post_encoding_sanitization(
        X_train_all_encoded, final_imputer, winsorizer, scaler
    )
    X_test_sanitized = apply_post_encoding_sanitization(
        X_test_encoded, final_imputer, winsorizer, scaler
    )

    # FAIR STRESS V3: valid-value pools must be learned only after
    # the FIT subset has passed the common sanitization pipeline.
    discrete_pools = fit_valid_value_pools(
        X_fit,
        discrete_cols,
    )
    categorical_pools = fit_valid_value_pools(
        X_fit,
        stress_categorical_cols,
    )

    # Learn valid corruption pools ONLY after FIT has been sanitized.
    discrete_pools = fit_valid_value_pools(
        X_fit,
        discrete_cols,
    )
    categorical_pools = fit_valid_value_pools(
        X_fit,
        stress_categorical_cols,
    )

    # -----------------------------------------------------
    # Baseline model
    # -----------------------------------------------------
    model = build_model()

    print("\n[INFO] Training FAIR baseline LightGBM...")
    start = time.perf_counter()
    # --- NOISE AUGMENTATION (training only) ---------------------
    # One stressed copy of FIT per FAIR STRESS level, generated with
    # the same type-aware operator but seeds disjoint from the test seeds
    # and derived from RANDOM_STATE. Validation/test are untouched.
    global STRESS_SEED_BASE
    _test_base = STRESS_SEED_BASE
    _aug_X, _aug_y = [X_fit], [y_fit]
    for _lvl, _cfg in STRESS_LEVELS.items():
        if _lvl not in os.environ.get("AUG_LEVELS", "Mild,Moderate,Severe").split(","): continue
        STRESS_SEED_BASE = 900000 + 10 * RANDOM_STATE
        if os.environ.get("AUG_MODE")=="gauss": _cfg = dict(_cfg, discrete_rate=0.0, categorical_rate=0.0)
        _Xs, _ = apply_fair_stress_v3(X_fit, continuous_cols, discrete_cols,
            stress_categorical_cols, discrete_pools, categorical_pools, _lvl, _cfg)
        _aug_X.append(_Xs); _aug_y.append(y_fit)
    STRESS_SEED_BASE = _test_base
    X_fit_aug = pd.concat(_aug_X, ignore_index=True)
    y_fit_aug = pd.concat(_aug_y, ignore_index=True)
    model.fit(X_fit_aug, y_fit_aug)
    training_seconds = time.perf_counter() - start

    val_prob = model.predict_proba(X_val)[:, 1]

    best_threshold, threshold_df = choose_threshold(
        y_val,
        val_prob,
    )

    print(f"[INFO] Selected validation threshold: {best_threshold:.2f}")

    # Locked test evaluation
    results = []

    if RUN_CLEAN:
        prob_clean = model.predict_proba(X_test_sanitized)[:, 1]
        clean_metrics = calculate_metrics(
            y_test,
            prob_clean,
            best_threshold,
        )

        results.append({
            "Dataset": "Edge-IIoTset",
            "Method": "Baseline + LightGBM",
            "Test": "Clean",
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": best_threshold,
            **clean_metrics,
            "Training_seconds": training_seconds,
            "Rows": len(X_test_sanitized),
            "Features": X_test_sanitized.shape[1],
            "Random_state": RANDOM_STATE,
        })

    stress_audit_rows = []

    for level_name, level_cfg in STRESS_LEVELS.items():
        X_test_stress, audit = apply_fair_stress_v3(
            X_test_sanitized,
            continuous_cols,
            discrete_cols,
            stress_categorical_cols,
            discrete_pools,
            categorical_pools,
            level_name,
            level_cfg,
        )

        prob_stress = model.predict_proba(X_test_stress)[:, 1]
        stress_metrics = calculate_metrics(
            y_test,
            prob_stress,
            best_threshold,
        )

        results.append({
            "Dataset": "Edge-IIoTset",
            "Method": "Baseline + LightGBM",
            "Test": f"Stress_{level_name}",
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": best_threshold,
            **stress_metrics,
            "Training_seconds": training_seconds,
            "Rows": len(X_test_stress),
            "Features": X_test_stress.shape[1],
            "Random_state": RANDOM_STATE,
            "Continuous_std": level_cfg["continuous_std"],
            "Discrete_corruption_rate": level_cfg["discrete_rate"],
            "Categorical_corruption_rate": level_cfg["categorical_rate"],
        })

        stress_audit_rows.append(audit)

    results_df = pd.DataFrame(results)

    results_file = FAIR_DIR / "edgeiiot_baseline_results_FAIR_STRESS_V3.csv"
    importance_file = (
        FAIR_DIR / "edgeiiot_baseline_feature_importance_FAIR_STRESS_V3.csv"
    )
    threshold_file = (
        FAIR_DIR / "edgeiiot_baseline_threshold_tuning_FAIR_STRESS_V3.csv"
    )
    manifest_file = (
        FAIR_DIR / "edgeiiot_baseline_manifest_FAIR_STRESS_V3.json"
    )

    results_df.to_csv(results_file, index=False)
    stress_audit_file = FAIR_DIR / "edgeiiot_baseline_stress_audit_FAIR_STRESS_V3.csv"
    pd.DataFrame(stress_audit_rows).to_csv(stress_audit_file, index=False)

    importance_df = pd.DataFrame({
        "Feature": X_fit.columns,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    )
    importance_df.to_csv(importance_file, index=False)

    threshold_df.to_csv(threshold_file, index=False)

    train_sanitized_path, test_sanitized_path = (
        save_sanitized_common_data(
            X_train_all_sanitized,
            y_train_all,
            X_test_sanitized,
            y_test,
        )
    )

    manifest = {
        "experiment": "Edge-IIoTset Baseline FAIR STRESS V3 — shortcut-corrected common input",
        "train_input": str(TRAIN_FILE),
        "test_input": str(TEST_FILE),
        "random_state": RANDOM_STATE,
        "validation_size_within_common_train": VALID_SIZE,
        "fit_rows": int(len(X_fit)),
        "validation_rows": int(len(X_val)),
        "locked_test_rows": int(len(X_test_sanitized)),
        "feature_count": int(X_fit.shape[1]),
        "numeric_columns_before_encoding": len(numeric_cols),
        "categorical_columns_before_encoding": len(categorical_cols),
        "preprocessing_fit_scope": "FIT subset only",
        "winsorization": {
            "lower_quantile": LOWER_Q,
            "upper_quantile": UPPER_Q,
            "fit_scope": "FIT subset only",
        },
        "scaler": "RobustScaler",
        "threshold_selection": {
            "source": "Validation only",
            "grid_start": float(THRESHOLDS.min()),
            "grid_end": float(THRESHOLDS.max()),
            "grid_step": 0.05,
            "score": "F1 - 0.35*FPR",
            "selected_threshold": best_threshold,
        },
        "stress_protocol": "FAIR_STRESS_V3_type_aware_fixed",
        "stress_levels": STRESS_LEVELS,
        "stress_min_unique_fit": NOISE_MIN_UNIQUE,
        "stress_continuous_columns": continuous_cols,
        "stress_discrete_numeric_columns": discrete_cols,
        "stress_categorical_columns": stress_categorical_cols,
        "stress_seed_base": STRESS_SEED_BASE,
        "stress_rule": (
            "Continuous numeric: Gaussian perturbation in common RobustScaler space; "
            "low-cardinality numeric and categorical: controlled replacement with another "
            "valid FIT-observed transformed value."
        ),
        "lightgbm_params": LGBM_PARAMS,
        "fairness_rule": (
            "Reuse the same common sanitized inputs, Fit/Validation split, "
            "LightGBM parameters, threshold policy and metrics for PCA, "
            "Autoencoder and BAPM-R FAIR experiments."
        ),
        "saved_common_sanitized_train": str(train_sanitized_path),
        "saved_common_sanitized_test": str(test_sanitized_path),
        "fit_indices_within_common_train": fit_ids.tolist(),
        "validation_indices_within_common_train": val_ids.tolist(),
    }

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("FAIR BASELINE COMPLETE")
    print("=" * 78)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    for path in [
        results_file,
        importance_file,
        threshold_file,
        train_sanitized_path,
        test_sanitized_path,
        manifest_file,
    ]:
        print(path)


if __name__ == "__main__":
    main()
