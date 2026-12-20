# -*- coding: utf-8 -*-
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler

from lightgbm import LGBMClassifier

FAIR_DIR = Path(
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\Edge-IIoTset\BAPM\Fair_Comparison"
)
TRAIN_FILE = FAIR_DIR / "edgeiiot_fair_train_prepared.csv"
TEST_FILE = FAIR_DIR / "edgeiiot_fair_test_prepared.csv"

RANDOM_STATE = 42
VALID_SIZE = 0.20
LOWER_Q = 0.01
UPPER_Q = 0.99

THRESHOLDS = np.arange(0.40, 0.951, 0.05)
FPR_PENALTY = 0.35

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

NOISE_MIN_UNIQUE = 20
STRESS_SEED_BASE = 42000

STRESS_LEVELS = {
    "Mild": {"continuous_std": 0.05, "discrete_rate": 0.02, "categorical_rate": 0.02},
    "Moderate": {"continuous_std": 0.10, "discrete_rate": 0.05, "categorical_rate": 0.05},
    "Severe": {"continuous_std": 0.20, "discrete_rate": 0.10, "categorical_rate": 0.10},
}

class TrainFittedWinsorizer:
    def __init__(self, lower_q=0.01, upper_q=0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lower_ = None
        self.upper_ = None
        self.columns_ = None

    def fit(self, X):
        X = X.copy()
        self.columns_ = list(X.columns)
        self.lower_ = X.quantile(self.lower_q)
        self.upper_ = X.quantile(self.upper_q)
        return self

    def transform(self, X):
        X = X.copy()[self.columns_]
        for c in self.columns_:
            X[c] = X[c].clip(self.lower_[c], self.upper_[c])
        return X


def load_fixed_data():
    for p in (TRAIN_FILE, TEST_FILE):
        if not p.exists():
            raise FileNotFoundError(f"Missing FAIR input: {p}")

    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)

    if "label" not in train_df.columns or "label" not in test_df.columns:
        raise ValueError("FAIR files must contain 'label'.")
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Train/Test columns differ.")

    X_train = train_df.drop(columns=["label"]).copy()
    y_train = train_df["label"].astype(int).copy()
    X_test = test_df.drop(columns=["label"]).copy()
    y_test = test_df["label"].astype(int).copy()
    return X_train, y_train, X_test, y_test


def split_fit_validation(X, y):
    idx = np.arange(len(X))
    fit_ids, val_ids = train_test_split(
        idx, test_size=VALID_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return (
        X.iloc[fit_ids].reset_index(drop=True),
        X.iloc[val_ids].reset_index(drop=True),
        y.iloc[fit_ids].reset_index(drop=True),
        y.iloc[val_ids].reset_index(drop=True),
        fit_ids, val_ids,
    )


def fit_common_preprocessor(X_fit):
    categorical_cols = X_fit.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_cols = [c for c in X_fit.columns if c not in categorical_cols]

    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )),
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    transformer = ColumnTransformer(
        [("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    transformer.fit(X_fit)
    return transformer, numeric_cols + categorical_cols, numeric_cols, categorical_cols


def transform_to_frame(transformer, X, names):
    return pd.DataFrame(transformer.transform(X), columns=names)


def fit_sanitizer(X_fit_encoded):
    X_fit_encoded = X_fit_encoded.replace([np.inf, -np.inf], np.nan)
    imputer = SimpleImputer(strategy="median")
    fit_imp = pd.DataFrame(
        imputer.fit_transform(X_fit_encoded),
        columns=X_fit_encoded.columns
    )
    wins = TrainFittedWinsorizer(LOWER_Q, UPPER_Q).fit(fit_imp)
    fit_clip = wins.transform(fit_imp)
    scaler = RobustScaler().fit(fit_clip)
    return imputer, wins, scaler


def apply_sanitizer(X, imputer, wins, scaler):
    X = X.replace([np.inf, -np.inf], np.nan)
    X_imp = pd.DataFrame(imputer.transform(X), columns=X.columns)
    X_clip = wins.transform(X_imp)
    return pd.DataFrame(scaler.transform(X_clip), columns=X.columns)


def sanitize_all_from_fit(X_fit_raw, X_val_raw, X_test_raw):
    transformer, names, num_cols, cat_cols = fit_common_preprocessor(X_fit_raw)
    fit_enc = transform_to_frame(transformer, X_fit_raw, names)
    val_enc = transform_to_frame(transformer, X_val_raw, names)
    test_enc = transform_to_frame(transformer, X_test_raw, names)

    imputer, wins, scaler = fit_sanitizer(fit_enc)
    return (
        apply_sanitizer(fit_enc, imputer, wins, scaler),
        apply_sanitizer(val_enc, imputer, wins, scaler),
        apply_sanitizer(test_enc, imputer, wins, scaler),
        num_cols, cat_cols
    )


def identify_stress_groups(X_fit_raw, numeric_cols, categorical_cols):
    continuous, discrete = [], []
    for c in numeric_cols:
        if int(X_fit_raw[c].nunique(dropna=True)) > NOISE_MIN_UNIQUE:
            continuous.append(c)
        else:
            discrete.append(c)
    return continuous, discrete, list(categorical_cols)


def fit_valid_value_pools(X_fit_sanitized, columns):
    return {
        c: np.asarray(pd.Series(X_fit_sanitized[c]).dropna().unique(), dtype=float)
        for c in columns
    }


def _replace_with_different_valid_values(series, rate, valid_pool, rng):
    out = series.to_numpy(dtype=float, copy=True)
    if rate <= 0 or len(valid_pool) < 2:
        return out, 0
    mask = rng.random(len(out)) < rate
    changed = 0
    for i in np.flatnonzero(mask):
        candidates = valid_pool[valid_pool != out[i]]
        if len(candidates):
            out[i] = rng.choice(candidates)
            changed += 1
    return out, changed


def apply_fair_stress_v3(
    X_test, continuous_cols, discrete_cols, categorical_cols,
    discrete_pools, categorical_pools, level_name, cfg
):
    offsets = {"Mild": 1, "Moderate": 2, "Severe": 3}
    rng = np.random.default_rng(STRESS_SEED_BASE + offsets[level_name])
    Xs = X_test.copy()

    if continuous_cols:
        Xs.loc[:, continuous_cols] = (
            Xs.loc[:, continuous_cols].to_numpy(dtype=float)
            + rng.normal(0.0, cfg["continuous_std"],
                         size=(len(Xs), len(continuous_cols)))
        )

    dchg = 0
    for c in discrete_cols:
        vals, n = _replace_with_different_valid_values(
            Xs[c], cfg["discrete_rate"], discrete_pools[c], rng
        )
        Xs.loc[:, c] = vals
        dchg += n

    cchg = 0
    for c in categorical_cols:
        vals, n = _replace_with_different_valid_values(
            Xs[c], cfg["categorical_rate"], categorical_pools[c], rng
        )
        Xs.loc[:, c] = vals
        cchg += n

    return Xs, {
        "StressLevel": level_name,
        "ContinuousStd": cfg["continuous_std"],
        "DiscreteRate": cfg["discrete_rate"],
        "CategoricalRate": cfg["categorical_rate"],
        "ContinuousFeatureCount": len(continuous_cols),
        "DiscreteFeatureCount": len(discrete_cols),
        "CategoricalFeatureCount": len(categorical_cols),
        "DiscreteCellsChanged": dchg,
        "CategoricalCellsChanged": cchg,
    }


def calculate_metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-score": f1_score(y_true, pred, zero_division=0),
        "FPR": fpr,
        "ROC-AUC": roc_auc_score(y_true, prob),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def choose_threshold(y_val, prob):
    rows = []
    for t in THRESHOLDS:
        m = calculate_metrics(y_val, prob, float(t))
        rows.append({
            "Threshold": float(t),
            **m,
            "SelectionScore": m["F1-score"] - FPR_PENALTY * m["FPR"],
        })
    df = pd.DataFrame(rows).sort_values(
        ["SelectionScore", "F1-score", "FPR", "Accuracy"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)
    return float(df.iloc[0]["Threshold"]), df


def build_lgbm():
    return LGBMClassifier(**LGBM_PARAMS)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

AE_LATENT_DIM = 16
AE_EPOCHS = 40
AE_BATCH_SIZE = 256
AE_PATIENCE = 5


def build_autoencoder(input_dim, latent_dim):
    inp = keras.Input(shape=(input_dim,), name="input")
    x = layers.Dense(32, activation="relu")(inp)
    latent = layers.Dense(latent_dim, activation="relu", name="latent")(x)
    x = layers.Dense(32, activation="relu")(latent)
    out = layers.Dense(input_dim, activation="linear")(x)

    autoencoder = keras.Model(inp, out, name="edge_fair_autoencoder")
    encoder = keras.Model(inp, latent, name="edge_fair_encoder")
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder, encoder


def main():
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)
    FAIR_DIR.mkdir(parents=True, exist_ok=True)

    X_train_all, y_train_all, X_test_raw, y_test = load_fixed_data()
    X_fit_raw, X_val_raw, y_fit, y_val, fit_ids, val_ids = split_fit_validation(
        X_train_all, y_train_all
    )

    print("=" * 82)
    print("EDGE-IIOTSET — AUTOENCODER + LIGHTGBM — FAIR STRESS V3 FIXED")
    print("=" * 82)
    print("Common Train:", X_train_all.shape)
    print("Locked Test :", X_test_raw.shape)
    print("Fit         :", X_fit_raw.shape)
    print("Validation  :", X_val_raw.shape)

    X_fit, X_val, X_test, num_cols, cat_cols = sanitize_all_from_fit(
        X_fit_raw, X_val_raw, X_test_raw
    )

    continuous_cols, discrete_cols, stress_cat_cols = identify_stress_groups(
        X_fit_raw, num_cols, cat_cols
    )
    discrete_pools = fit_valid_value_pools(X_fit, discrete_cols)
    categorical_pools = fit_valid_value_pools(X_fit, stress_cat_cols)

    autoencoder, encoder = build_autoencoder(
        input_dim=X_fit.shape[1], latent_dim=AE_LATENT_DIM
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=AE_PATIENCE,
            restore_best_weights=True,
        )
    ]

    print("[INFO] Training Autoencoder on FIT only...")
    ae_start = time.perf_counter()
    hist = autoencoder.fit(
        X_fit.to_numpy(dtype=np.float32),
        X_fit.to_numpy(dtype=np.float32),
        validation_data=(
            X_val.to_numpy(dtype=np.float32),
            X_val.to_numpy(dtype=np.float32),
        ),
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )
    ae_training_seconds = time.perf_counter() - ae_start

    X_fit_rep = encoder.predict(X_fit.to_numpy(np.float32), verbose=0)
    X_val_rep = encoder.predict(X_val.to_numpy(np.float32), verbose=0)
    X_test_rep = encoder.predict(X_test.to_numpy(np.float32), verbose=0)

    model = build_lgbm()
    lgb_start = time.perf_counter()
    model.fit(X_fit_rep, y_fit)
    lgb_training_seconds = time.perf_counter() - lgb_start

    val_prob = model.predict_proba(X_val_rep)[:, 1]
    threshold, threshold_df = choose_threshold(y_val, val_prob)
    print(f"[INFO] Selected validation threshold: {threshold:.2f}")
    print(f"[INFO] AE epochs used: {len(hist.history['loss'])}")

    results = []

    clean_prob = model.predict_proba(X_test_rep)[:, 1]
    results.append({
        "Dataset": "Edge-IIoTset", "Method": "Autoencoder + LightGBM",
        "Test": "Clean", "Mode": "fair_stress_v3_binary_tuned",
        "Threshold": threshold,
        **calculate_metrics(y_test, clean_prob, threshold),
        "Training_seconds": lgb_training_seconds,
        "Representation_training_seconds": ae_training_seconds,
        "Rows": len(X_test), "Features": X_fit_rep.shape[1],
        "Random_state": RANDOM_STATE,
        "Continuous_std": np.nan,
        "Discrete_corruption_rate": np.nan,
        "Categorical_corruption_rate": np.nan,
    })

    audit_rows = []
    for level, cfg in STRESS_LEVELS.items():
        Xs, audit = apply_fair_stress_v3(
            X_test, continuous_cols, discrete_cols, stress_cat_cols,
            discrete_pools, categorical_pools, level, cfg
        )
        Xs_rep = encoder.predict(Xs.to_numpy(np.float32), verbose=0)
        prob = model.predict_proba(Xs_rep)[:, 1]
        results.append({
            "Dataset": "Edge-IIoTset", "Method": "Autoencoder + LightGBM",
            "Test": f"Stress_{level}", "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": threshold,
            **calculate_metrics(y_test, prob, threshold),
            "Training_seconds": lgb_training_seconds,
            "Representation_training_seconds": ae_training_seconds,
            "Rows": len(Xs), "Features": X_fit_rep.shape[1],
            "Random_state": RANDOM_STATE,
            "Continuous_std": cfg["continuous_std"],
            "Discrete_corruption_rate": cfg["discrete_rate"],
            "Categorical_corruption_rate": cfg["categorical_rate"],
        })
        audit_rows.append(audit)

    pd.DataFrame(results).to_csv(
        FAIR_DIR / "edgeiiot_autoencoder_results_FAIR_STRESS_V3.csv", index=False
    )
    threshold_df.to_csv(
        FAIR_DIR / "edgeiiot_autoencoder_threshold_tuning_FAIR_STRESS_V3.csv", index=False
    )
    pd.DataFrame(audit_rows).to_csv(
        FAIR_DIR / "edgeiiot_autoencoder_stress_audit_FAIR_STRESS_V3.csv", index=False
    )
    pd.DataFrame(hist.history).to_csv(
        FAIR_DIR / "edgeiiot_autoencoder_history_FAIR_STRESS_V3.csv", index=False
    )

    manifest = {
        "experiment": "Edge-IIoTset Autoencoder + LightGBM FAIR STRESS V3 FIXED",
        "train_input": str(TRAIN_FILE),
        "test_input": str(TEST_FILE),
        "random_state": RANDOM_STATE,
        "fit_rows": len(X_fit), "validation_rows": len(X_val),
        "locked_test_rows": len(X_test),
        "common_input_features": X_fit.shape[1],
        "latent_dim": AE_LATENT_DIM,
        "ae_epochs_max": AE_EPOCHS,
        "ae_epochs_used": len(hist.history["loss"]),
        "ae_batch_size": AE_BATCH_SIZE,
        "ae_fit_scope": "FIT only",
        "ae_validation_scope": "Validation only",
        "threshold_source": "Validation only",
        "stress_protocol": "FAIR_STRESS_V3_type_aware_fixed",
        "stress_levels": STRESS_LEVELS,
        "lightgbm_params": LGBM_PARAMS,
    }
    with open(FAIR_DIR / "edgeiiot_autoencoder_manifest_FAIR_STRESS_V3.json",
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 82)
    print("AUTOENCODER FAIR STRESS V3 COMPLETE")
    print("=" * 82)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
