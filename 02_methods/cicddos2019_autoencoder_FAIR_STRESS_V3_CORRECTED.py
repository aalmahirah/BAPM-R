# -*- coding: utf-8 -*-
"""
CIC-DDoS2019 — AUTOENCODER + LIGHTGBM — FAIR STRESS V3 — CORRECTED DATA

Locked FAIR protocol:
- Same CORRECTED FAIR Train/Test used by Baseline, BAPM-R and PCA
- Same Fit/Validation split
- FIT-only preprocessing
- Autoencoder fitted on FIT only
- Same LightGBM configuration
- Same threshold rule:
  Max F1 -> Min FPR -> Max Recall -> Max Accuracy -> Closest to 0.50
- Same Clean / Mild / Moderate / Severe stress protocol
"""

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping


ROOT = Path(
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\CIC-DDoS2019\BAPM\Fair_Comparison"
)

TRAIN_FILE = ROOT / "cicddos2019_fair_train_prepared_CORRECTED.csv"
TEST_FILE = ROOT / "cicddos2019_fair_test_prepared_CORRECTED.csv"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)

LATENT_DIM = 16
AE_EPOCHS = 50
AE_BATCH_SIZE = 512
AE_PATIENCE = 5

STRESS_LEVELS = {
    "Clean": (np.nan, np.nan, np.nan),
    "Stress_Mild": (0.05, 0.02, 0.02),
    "Stress_Moderate": (0.10, 0.05, 0.05),
    "Stress_Severe": (0.20, 0.10, 0.10),
}


def detect_label(df):
    for c in ["label", "__fair_label__", "Label"]:
        if c in df.columns:
            return c
    raise ValueError("Label column not found.")


def load_locked_data():
    tr = pd.read_csv(TRAIN_FILE, low_memory=False)
    te = pd.read_csv(TEST_FILE, low_memory=False)

    lc = detect_label(tr)
    if detect_label(te) != lc:
        raise ValueError("Train/Test label columns differ.")

    ytr = tr.pop(lc).astype(int).to_numpy()
    yte = te.pop(lc).astype(int).to_numpy()

    if list(tr.columns) != list(te.columns):
        raise ValueError("Train/Test feature columns differ.")

    if "Unnamed_0" in tr.columns or "Unnamed_0" in te.columns:
        raise RuntimeError("CORRECTED FAIR files still contain Unnamed_0.")

    return tr, ytr, te, yte, lc


def classify_columns(X_fit):
    numeric_cols = X_fit.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_fit.columns if c not in numeric_cols]

    continuous = []
    discrete = []

    for c in numeric_cols:
        s = pd.to_numeric(X_fit[c], errors="coerce").dropna()

        if not len(s):
            discrete.append(c)
            continue

        arr = s.to_numpy(dtype=float)
        integer_like = np.all(
            np.isclose(arr, np.round(arr), rtol=0.0, atol=1e-9)
        )

        if integer_like and s.nunique() <= max(256, int(0.02 * len(s))):
            discrete.append(c)
        else:
            continuous.append(c)

    return continuous, discrete, categorical_cols


def fit_preprocessor(X_fit):
    numeric_cols = X_fit.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_fit.columns if c not in numeric_cols]

    state = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "medians": {},
        "cat_modes": {},
        "cat_maps": {},
        "clip_low": {},
        "clip_high": {},
    }

    Z = pd.DataFrame(index=X_fit.index)

    for c in numeric_cols:
        s = pd.to_numeric(X_fit[c], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        med = float(s.median()) if s.notna().any() else 0.0
        state["medians"][c] = med
        Z[c] = s.fillna(med).astype(float)

    for c in categorical_cols:
        s = X_fit[c].astype("string")
        mode = s.mode(dropna=True)
        fill = str(mode.iloc[0]) if len(mode) else "__MISSING__"
        state["cat_modes"][c] = fill

        values = s.fillna(fill).astype(str).value_counts().index.tolist()
        mapping = {v: i for i, v in enumerate(values)}
        state["cat_maps"][c] = mapping

        Z[c] = s.fillna(fill).astype(str).map(mapping).fillna(-1).astype(float)

    Z = Z[X_fit.columns]

    for c in Z.columns:
        lo = float(Z[c].quantile(0.01))
        hi = float(Z[c].quantile(0.99))
        state["clip_low"][c] = lo
        state["clip_high"][c] = hi
        Z[c] = Z[c].clip(lo, hi)

    scaler = RobustScaler()
    scaler.fit(Z)
    state["scaler"] = scaler

    return state


def transform_preprocessor(X, state):
    Z = pd.DataFrame(index=X.index)

    for c in state["numeric_cols"]:
        s = pd.to_numeric(X[c], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        Z[c] = s.fillna(state["medians"][c]).astype(float)

    for c in state["categorical_cols"]:
        s = X[c].astype("string").fillna(state["cat_modes"][c]).astype(str)
        Z[c] = s.map(state["cat_maps"][c]).fillna(-1).astype(float)

    Z = Z[X.columns]

    for c in Z.columns:
        Z[c] = Z[c].clip(
            state["clip_low"][c],
            state["clip_high"][c],
        )

    return pd.DataFrame(
        state["scaler"].transform(Z),
        columns=Z.columns,
    )


def fit_stress_state(X_fit_raw, continuous, discrete, categorical):
    state = {
        "continuous": continuous,
        "discrete": discrete,
        "categorical": categorical,
        "std": {},
    }

    for c in continuous:
        s = pd.to_numeric(X_fit_raw[c], errors="coerce").dropna()
        sd = float(s.std(ddof=0)) if len(s) else 1.0
        state["std"][c] = sd if np.isfinite(sd) and sd > 0 else 1.0

    return state


def stress_raw(X, state, continuous_std, discrete_rate, categorical_rate, seed):
    Z = X.copy(deep=True)
    rng = np.random.default_rng(seed)

    for c in state["continuous"]:
        s = pd.to_numeric(Z[c], errors="coerce")
        valid = s.notna().to_numpy()
        arr = s.to_numpy(dtype=float)

        if valid.any():
            arr[valid] += rng.normal(
                0.0,
                continuous_std * state["std"][c],
                size=int(valid.sum()),
            )

        Z[c] = arr

    for c in state["discrete"]:
        s = pd.to_numeric(Z[c], errors="coerce")
        valid_idx = np.flatnonzero(s.notna().to_numpy())
        n = int(round(discrete_rate * len(valid_idx)))

        if n:
            chosen = rng.choice(valid_idx, n, replace=False)
            pool = s.dropna().to_numpy()
            arr = s.to_numpy(dtype=float)
            arr[chosen] = rng.choice(pool, n, replace=True)
            Z[c] = arr

    for c in state["categorical"]:
        s = Z[c].astype("string")
        valid_idx = np.flatnonzero(s.notna().to_numpy())
        n = int(round(categorical_rate * len(valid_idx)))

        if n:
            chosen = rng.choice(valid_idx, n, replace=False)
            pool = s.dropna().astype(str).to_numpy()
            arr = s.astype(object).to_numpy()
            arr[chosen] = rng.choice(pool, n, replace=True)
            Z[c] = arr

    return Z


def build_autoencoder(input_dim):
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    inp = Input(shape=(input_dim,), name="ae_input")
    x = Dense(64, activation="relu")(inp)
    x = Dense(32, activation="relu")(x)
    latent = Dense(LATENT_DIM, activation="relu", name="latent")(x)
    x = Dense(32, activation="relu")(latent)
    x = Dense(64, activation="relu")(x)
    out = Dense(input_dim, activation="linear", name="reconstruction")(x)

    autoencoder = Model(inp, out, name="cicddos2019_autoencoder")
    encoder = Model(inp, latent, name="cicddos2019_encoder")

    autoencoder.compile(
        optimizer="adam",
        loss="mse",
    )

    return autoencoder, encoder


def build_model():
    return LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1-score": f1_score(y, pred, zero_division=0),
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "ROC-AUC": roc_auc_score(y, prob),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def choose_threshold(y_val, prob_val):
    rows = []

    for t in THRESHOLDS:
        rows.append({
            "Threshold": float(t),
            **metrics(y_val, prob_val, float(t)),
        })

    df = pd.DataFrame(rows)
    df["Distance_to_0_50"] = (df["Threshold"] - 0.50).abs()

    best = df.sort_values(
        ["F1-score", "FPR", "Recall", "Accuracy", "Distance_to_0_50"],
        ascending=[False, True, False, False, True],
    ).iloc[0]

    return float(best["Threshold"]), df


def main():
    print("=" * 96)
    print("CIC-DDoS2019 — AUTOENCODER + LIGHTGBM — FAIR STRESS V3 — CORRECTED DATA")
    print("=" * 96)

    X_train, y_train, X_test, y_test, label_col = load_locked_data()

    print(f"Common FAIR Train: {X_train.shape}")
    print(f"Locked FAIR Test : {X_test.shape}")

    fit_idx, val_idx = train_test_split(
        np.arange(len(X_train)),
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    X_fit_raw = X_train.iloc[fit_idx].reset_index(drop=True)
    y_fit = y_train[fit_idx]

    X_val_raw = X_train.iloc[val_idx].reset_index(drop=True)
    y_val = y_train[val_idx]

    print(f"Fit        : {X_fit_raw.shape}")
    print(f"Validation : {X_val_raw.shape}")

    continuous, discrete, categorical = classify_columns(X_fit_raw)

    print(f"[INFO] FAIR STRESS V3 continuous features : {len(continuous)}")
    print(f"[INFO] FAIR STRESS V3 discrete numeric    : {len(discrete)}")
    print(f"[INFO] FAIR STRESS V3 categorical         : {len(categorical)}")

    stress_state = fit_stress_state(
        X_fit_raw,
        continuous,
        discrete,
        categorical,
    )

    prep = fit_preprocessor(X_fit_raw)

    X_fit = transform_preprocessor(X_fit_raw, prep).to_numpy(dtype=np.float32)
    X_val = transform_preprocessor(X_val_raw, prep).to_numpy(dtype=np.float32)
    X_test_clean = transform_preprocessor(X_test, prep).to_numpy(dtype=np.float32)

    autoencoder, encoder = build_autoencoder(X_fit.shape[1])

    print("\n[INFO] Training CIC-DDoS2019 Autoencoder on FIT only...")
    ae_start = time.perf_counter()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=AE_PATIENCE,
            restore_best_weights=True,
        )
    ]

    history = autoencoder.fit(
        X_fit,
        X_fit,
        validation_data=(X_val, X_val),
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        shuffle=True,
        verbose=0,
        callbacks=callbacks,
    )

    representation_training_seconds = time.perf_counter() - ae_start

    epochs_used = len(history.history["loss"])

    X_fit_ae = encoder.predict(X_fit, verbose=0)
    X_val_ae = encoder.predict(X_val, verbose=0)
    X_test_ae = encoder.predict(X_test_clean, verbose=0)

    print(f"[INFO] AE latent features: {X_fit_ae.shape[1]}")
    print(f"[INFO] AE epochs used: {epochs_used}")

    model = build_model()

    print("\n[INFO] Training CIC-DDoS2019 AE representation LightGBM...")
    start = time.perf_counter()
    model.fit(X_fit_ae, y_fit)
    training_seconds = time.perf_counter() - start

    val_prob = model.predict_proba(X_val_ae)[:, 1]
    threshold, threshold_df = choose_threshold(y_val, val_prob)

    print(f"[INFO] Selected validation threshold: {threshold:.2f}")

    rows = []
    audits = []

    clean_prob = model.predict_proba(X_test_ae)[:, 1]

    rows.append({
        "Dataset": "CIC-DDoS2019",
        "Method": "Autoencoder + LightGBM",
        "Test": "Clean",
        "Mode": "fair_stress_v3_binary_tuned",
        "Threshold": threshold,
        **metrics(y_test, clean_prob, threshold),
        "Training_seconds": training_seconds,
        "Representation_training_seconds": representation_training_seconds,
        "Rows": len(X_test),
        "Features": X_fit_ae.shape[1],
        "Random_state": RANDOM_STATE,
        "Continuous_std": np.nan,
        "Discrete_corruption_rate": np.nan,
        "Categorical_corruption_rate": np.nan,
    })

    for level_idx, (name, cfg) in enumerate(STRESS_LEVELS.items()):
        if name == "Clean":
            continue

        sd, dr, cr = cfg

        X_stress_raw = stress_raw(
            X_test,
            stress_state,
            sd,
            dr,
            cr,
            seed=RANDOM_STATE + 1000 * level_idx,
        )

        X_stress = transform_preprocessor(
            X_stress_raw,
            prep,
        ).to_numpy(dtype=np.float32)

        X_stress_ae = encoder.predict(
            X_stress,
            verbose=0,
        )

        prob = model.predict_proba(X_stress_ae)[:, 1]

        rows.append({
            "Dataset": "CIC-DDoS2019",
            "Method": "Autoencoder + LightGBM",
            "Test": name,
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": threshold,
            **metrics(y_test, prob, threshold),
            "Training_seconds": training_seconds,
            "Representation_training_seconds": representation_training_seconds,
            "Rows": len(X_test),
            "Features": X_fit_ae.shape[1],
            "Random_state": RANDOM_STATE,
            "Continuous_std": sd,
            "Discrete_corruption_rate": dr,
            "Categorical_corruption_rate": cr,
        })

    results = pd.DataFrame(rows)

    results_file = ROOT / "cicddos2019_autoencoder_results_FAIR_STRESS_V3_CORRECTED.csv"
    threshold_file = ROOT / "cicddos2019_autoencoder_threshold_tuning_FAIR_STRESS_V3_CORRECTED.csv"
    history_file = ROOT / "cicddos2019_autoencoder_history_FAIR_STRESS_V3_CORRECTED.csv"
    manifest_file = ROOT / "cicddos2019_autoencoder_manifest_FAIR_STRESS_V3_CORRECTED.json"

    results.to_csv(results_file, index=False)
    threshold_df.to_csv(threshold_file, index=False)

    pd.DataFrame(history.history).to_csv(
        history_file,
        index=False,
    )

    manifest = {
        "dataset": "CIC-DDoS2019",
        "method": "Autoencoder + LightGBM",
        "protocol": "FAIR STRESS V3 FIXED — CORRECTED DATA",
        "fair_train_file": str(TRAIN_FILE),
        "fair_test_file": str(TEST_FILE),
        "label_column": label_col,
        "common_train_shape": list(X_train.shape),
        "locked_test_shape": list(X_test.shape),
        "fit_shape": list(X_fit_raw.shape),
        "validation_shape": list(X_val_raw.shape),
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "autoencoder": {
            "input_features": int(X_fit.shape[1]),
            "latent_features": int(X_fit_ae.shape[1]),
            "epochs_requested": AE_EPOCHS,
            "epochs_used": int(epochs_used),
            "batch_size": AE_BATCH_SIZE,
            "early_stopping_patience": AE_PATIENCE,
            "representation_training_seconds": float(
                representation_training_seconds
            ),
            "fit_scope": "FIT only",
        },
        "selected_threshold": threshold,
        "threshold_rule": (
            "Max F1 -> Min FPR -> Max Recall -> Max Accuracy -> "
            "Closest to 0.50"
        ),
        "stress_applied_to": "Locked CORRECTED FAIR Test only",
        "test_labels_used_for_threshold_selection": False,
    }

    with open(
        manifest_file,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 96)
    print("CIC-DDoS2019 AUTOENCODER FAIR STRESS V3 COMPLETE")
    print("=" * 96)
    print(results.to_string(index=False))

    print("\nSaved:")
    for p in [
        results_file,
        threshold_file,
        history_file,
        manifest_file,
    ]:
        print(p)


if __name__ == "__main__":
    main()
