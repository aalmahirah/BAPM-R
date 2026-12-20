# -*- coding: utf-8 -*-
"""
CIC-DDoS2019 — BAPM-R V3 + LightGBM — FAIR STRESS V3 FIXED

BAPM-R V3 logic is adapted from the adopted CIC-DDoS2019 V3 preprocessing:
- behavior-aware derived features
- perturbation-stability features
- refinement scoring
- final TOP_K=35 feature selection

FAIR safeguards:
- Uses the same locked FAIR Train/Test as Baseline
- Same Fit/Validation split
- All BAPM fitting/scoring/selection uses FIT only
- Validation/Test reuse FIT-derived preprocessing and selected features
- Same LightGBM as current FAIR Baseline
- Same threshold rule, including tie-break closest to 0.50
- Same Clean/Mild/Moderate/Severe stress protocol
"""

import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer


# =========================================================
# PATHS / LOCKED FAIR SETTINGS
# =========================================================
import os
ROOT=Path(os.environ["RUN_DIR"])

TRAIN_FILE = ROOT / "cicddos2019_fair_train_prepared_CORRECTED.csv"
TEST_FILE = ROOT / "cicddos2019_fair_test_prepared_CORRECTED.csv"

RANDOM_STATE=int(os.environ["SEED"])
VALIDATION_SIZE = 0.20
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)

# Adopted BAPM-R V3 settings
N_PERTURB = 5
BAPM_NOISE_STD = 0.03
TOP_K_FEATURES = 35

STRESS_LEVELS = {
    "Clean": (np.nan, np.nan, np.nan),
    "Stress_Mild": (0.05, 0.02, 0.02),
    "Stress_Moderate": (0.10, 0.05, 0.05),
    "Stress_Severe": (0.20, 0.10, 0.10),
}


# =========================================================
# LOAD
# =========================================================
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

    return tr, ytr, te, yte, lc


# =========================================================
# SAME BASELINE TYPE-AWARE STRESS CLASSIFICATION
# =========================================================
def classify_columns(X_fit):
    numeric_cols = X_fit.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_fit.columns if c not in numeric_cols]

    continuous, discrete = [], []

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


# =========================================================
# FIT-ONLY COMMON SANITIZATION
# =========================================================
def fit_sanitizer(X_fit):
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

    # numeric
    numeric_frame = pd.DataFrame(index=X_fit.index)
    for c in numeric_cols:
        s = pd.to_numeric(X_fit[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        med = float(s.median()) if s.notna().any() else 0.0
        state["medians"][c] = med
        numeric_frame[c] = s.fillna(med)

    # categorical -> FIT-only ordinal mapping
    for c in categorical_cols:
        s = X_fit[c].astype("string")
        mode = s.mode(dropna=True)
        fill = str(mode.iloc[0]) if len(mode) else "__MISSING__"
        state["cat_modes"][c] = fill

        values = s.fillna(fill).astype(str).value_counts().index.tolist()
        state["cat_maps"][c] = {v: i for i, v in enumerate(values)}

        mapped = s.fillna(fill).astype(str).map(state["cat_maps"][c]).fillna(-1)
        numeric_frame[c] = mapped.astype(float)

    # FIT-only winsorization
    for c in numeric_frame.columns:
        state["clip_low"][c] = float(numeric_frame[c].quantile(0.01))
        state["clip_high"][c] = float(numeric_frame[c].quantile(0.99))
        numeric_frame[c] = numeric_frame[c].clip(
            state["clip_low"][c],
            state["clip_high"][c],
        )

    scaler = RobustScaler()
    scaler.fit(numeric_frame[X_fit.columns])

    state["scaler"] = scaler
    return state


def transform_sanitizer(X, state):
    Z = pd.DataFrame(index=X.index)

    for c in state["numeric_cols"]:
        s = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        Z[c] = s.fillna(state["medians"][c]).astype(float)

    for c in state["categorical_cols"]:
        s = X[c].astype("string").fillna(state["cat_modes"][c]).astype(str)
        Z[c] = s.map(state["cat_maps"][c]).fillna(-1).astype(float)

    Z = Z[X.columns]

    for c in Z.columns:
        Z[c] = Z[c].clip(state["clip_low"][c], state["clip_high"][c])

    arr = state["scaler"].transform(Z)
    return pd.DataFrame(arr, columns=Z.columns)


# =========================================================
# ADOPTED BAPM-R V3 BEHAVIOR FEATURES
# =========================================================
def clean_name(name):
    name = str(name).strip()
    name = pd.Series([name]).str.replace(r"\s+", "_", regex=True).iloc[0]
    name = pd.Series([name]).str.replace(r"[^\w]", "_", regex=True).iloc[0]
    name = pd.Series([name]).str.replace(r"_+", "_", regex=True).iloc[0]
    return name.strip("_")


def safe_div(a, b):
    return a / (np.abs(b) + 1e-6)


def find_col(columns, *names):
    lower_map = {c.lower(): c for c in columns}
    for name in names:
        key = clean_name(name).lower()
        if key in lower_map:
            return lower_map[key]
    return None


def add_behavior_features(X):
    Xb = X.copy()
    c = Xb.columns

    flow_duration = find_col(c, "Flow Duration")
    total_fwd_pkts = find_col(c, "Total Fwd Packets", "Tot Fwd Pkts")
    total_bwd_pkts = find_col(c, "Total Backward Packets", "Tot Bwd Pkts")
    total_len_fwd = find_col(c, "Total Length of Fwd Packets", "TotLen Fwd Pkts")
    total_len_bwd = find_col(c, "Total Length of Bwd Packets", "TotLen Bwd Pkts")
    flow_bytes_s = find_col(c, "Flow Bytes/s")
    flow_pkts_s = find_col(c, "Flow Packets/s")
    fwd_iat_mean = find_col(c, "Fwd IAT Mean")
    bwd_iat_mean = find_col(c, "Bwd IAT Mean")
    fwd_pkt_len_mean = find_col(c, "Fwd Packet Length Mean", "Fwd Pkt Len Mean")
    bwd_pkt_len_mean = find_col(c, "Bwd Packet Length Mean", "Bwd Pkt Len Mean")
    syn_flag = find_col(c, "SYN Flag Count")
    ack_flag = find_col(c, "ACK Flag Count")
    rst_flag = find_col(c, "RST Flag Count")
    psh_flag = find_col(c, "PSH Flag Count")
    active_mean = find_col(c, "Active Mean")
    idle_mean = find_col(c, "Idle Mean")

    new = {}

    if total_fwd_pkts and total_bwd_pkts:
        new["bapmr_directional_packet_ratio"] = safe_div(
            Xb[total_fwd_pkts], Xb[total_bwd_pkts] + 1
        )
        new["bapmr_packet_asymmetry"] = np.abs(
            Xb[total_fwd_pkts] - Xb[total_bwd_pkts]
        )

    if total_len_fwd and total_len_bwd:
        new["bapmr_directional_byte_ratio"] = safe_div(
            Xb[total_len_fwd], Xb[total_len_bwd] + 1
        )
        new["bapmr_byte_asymmetry"] = np.abs(
            Xb[total_len_fwd] - Xb[total_len_bwd]
        )

    if total_fwd_pkts and total_len_fwd:
        new["bapmr_fwd_mean_payload_proxy"] = safe_div(
            Xb[total_len_fwd], Xb[total_fwd_pkts] + 1
        )

    if total_bwd_pkts and total_len_bwd:
        new["bapmr_bwd_mean_payload_proxy"] = safe_div(
            Xb[total_len_bwd], Xb[total_bwd_pkts] + 1
        )

    if flow_bytes_s and flow_pkts_s:
        new["bapmr_flow_intensity_ratio"] = safe_div(
            Xb[flow_bytes_s], Xb[flow_pkts_s] + 1
        )

    if flow_duration and total_fwd_pkts and total_bwd_pkts:
        total_packets = Xb[total_fwd_pkts] + Xb[total_bwd_pkts]
        new["bapmr_temporal_packet_density"] = safe_div(
            total_packets, Xb[flow_duration] + 1
        )

    if fwd_iat_mean and bwd_iat_mean:
        new["bapmr_iat_direction_gap"] = np.abs(
            Xb[fwd_iat_mean] - Xb[bwd_iat_mean]
        )
        new["bapmr_iat_direction_ratio"] = safe_div(
            Xb[fwd_iat_mean], Xb[bwd_iat_mean] + 1
        )

    if fwd_pkt_len_mean and bwd_pkt_len_mean:
        new["bapmr_packet_length_gap"] = np.abs(
            Xb[fwd_pkt_len_mean] - Xb[bwd_pkt_len_mean]
        )

    flags = [x for x in [syn_flag, ack_flag, rst_flag, psh_flag] if x]
    if flags:
        new["bapmr_control_flag_intensity"] = Xb[flags].abs().sum(axis=1)

    if syn_flag and ack_flag:
        new["bapmr_syn_ack_imbalance"] = np.abs(
            Xb[syn_flag] - Xb[ack_flag]
        )

    if active_mean and idle_mean:
        new["bapmr_active_idle_ratio"] = safe_div(
            Xb[active_mean], Xb[idle_mean] + 1
        )
        new["bapmr_activity_gap"] = np.abs(
            Xb[active_mean] - Xb[idle_mean]
        )

    for name, values in new.items():
        Xb[name] = (
            pd.Series(values)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy()
        )

    return Xb, list(new.keys())


# =========================================================
# STABILITY REPRESENTATION
# =========================================================
def stability_features(X, seed):
    rng = np.random.default_rng(seed)
    perturbations = []

    for _ in range(N_PERTURB):
        noise = rng.normal(0, BAPM_NOISE_STD, size=X.shape)
        perturbations.append(X.to_numpy(dtype=float) + noise)

    stacked = np.stack(perturbations, axis=0)
    sample_std = np.std(stacked, axis=0)

    S = pd.DataFrame({
        "bapmr_sample_mean_volatility": sample_std.mean(axis=1),
        "bapmr_sample_max_volatility": sample_std.max(axis=1),
        "bapmr_sample_cv_volatility": (
            sample_std.mean(axis=1) /
            (np.abs(X.to_numpy(dtype=float)).mean(axis=1) + 1e-6)
        ),
        "bapmr_sample_stability_score": (
            1.0 / (1.0 + sample_std.mean(axis=1))
        ),
    })

    feature_volatility = pd.DataFrame({
        "Feature": X.columns,
        "PerturbationVolatility": sample_std.mean(axis=0),
    })

    return S, feature_volatility


# =========================================================
# FIT-ONLY FEATURE SCORING / SELECTION
# =========================================================
def score_features(X, y, volatility_df):
    mi = mutual_info_classif(
        X.to_numpy(dtype=float),
        np.asarray(y, dtype=int),
        discrete_features=False,
        random_state=RANDOM_STATE,
    )

    score_df = pd.DataFrame({
        "Feature": X.columns,
        "MutualInfo": mi,
    }).merge(
        volatility_df,
        on="Feature",
        how="left",
    )

    median_vol = score_df["PerturbationVolatility"].median()
    score_df["PerturbationVolatility"] = (
        score_df["PerturbationVolatility"].fillna(median_vol)
    )

    score_df["MI_norm"] = (
        score_df["MutualInfo"] /
        (score_df["MutualInfo"].max() + 1e-9)
    )

    score_df["Stability_norm"] = 1 - (
        score_df["PerturbationVolatility"] /
        (score_df["PerturbationVolatility"].max() + 1e-9)
    )

    score_df["DerivedBonus"] = score_df["Feature"].apply(
        lambda f: 0.12 if f.startswith("bapmr_sample_")
        else (0.08 if f.startswith("bapmr_") else 0.0)
    )

    score_df["RefinementScore"] = (
        0.40 * score_df["MI_norm"]
        + 0.50 * score_df["Stability_norm"]
        + score_df["DerivedBonus"]
    )

    return score_df.sort_values(
        "RefinementScore",
        ascending=False,
    ).reset_index(drop=True)


def select_features(score_df):
    selected = []

    stability = score_df[
        score_df["Feature"].str.startswith("bapmr_sample_")
    ]["Feature"].head(3).tolist()

    derived = score_df[
        score_df["Feature"].str.startswith("bapmr_")
        & ~score_df["Feature"].str.startswith("bapmr_sample_")
    ]["Feature"].head(8).tolist()

    selected.extend(stability)
    selected.extend([f for f in derived if f not in selected])

    remaining = score_df[
        ~score_df["Feature"].isin(selected)
    ]["Feature"].tolist()

    selected.extend(
        remaining[:max(0, TOP_K_FEATURES - len(selected))]
    )

    return selected[:TOP_K_FEATURES]


def fit_bapmr_v3(X_fit_sanitized, y_fit):
    X_behavior, derived = add_behavior_features(X_fit_sanitized)

    stab, feature_vol = stability_features(
        X_behavior,
        seed=RANDOM_STATE,
    )

    X_full = pd.concat(
        [
            X_behavior.reset_index(drop=True),
            stab.reset_index(drop=True),
        ],
        axis=1,
    )

    median_vol = feature_vol["PerturbationVolatility"].median()
    stab_vol = pd.DataFrame({
        "Feature": stab.columns,
        "PerturbationVolatility": median_vol,
    })

    volatility_aug = pd.concat(
        [feature_vol, stab_vol],
        ignore_index=True,
    )

    scores = score_features(
        X_full,
        y_fit,
        volatility_aug,
    )

    selected = select_features(scores)

    return X_full[selected].copy(), selected, scores, derived


def transform_bapmr_v3(X_sanitized, selected, seed):
    X_behavior, _ = add_behavior_features(X_sanitized)
    stab, _ = stability_features(X_behavior, seed=seed)

    X_full = pd.concat(
        [
            X_behavior.reset_index(drop=True),
            stab.reset_index(drop=True),
        ],
        axis=1,
    )

    missing = [c for c in selected if c not in X_full.columns]
    if missing:
        raise ValueError(
            "Missing selected BAPM-R features:\n" + "\n".join(missing)
        )

    return X_full[selected].copy()


# =========================================================
# SAME STRESS LOGIC AS CURRENT BASELINE
# =========================================================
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
    audit = []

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
        audit.append((c, "continuous", continuous_std, int(valid.sum())))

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

        audit.append((c, "discrete_numeric", discrete_rate, n))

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

        audit.append((c, "categorical", categorical_rate, n))

    return Z, audit


# =========================================================
# MODEL / METRICS / THRESHOLD
# =========================================================
def build_model():
    # EXACT same LightGBM configuration as current FAIR Baseline.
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
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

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


# =========================================================
# MAIN
# =========================================================
def main():
    print("=" * 92)
    print("CIC-DDoS2019 — BAPM-R V3 + LIGHTGBM — FAIR STRESS V3 — CORRECTED DATA")
    print("=" * 92)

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

    sanitizer = fit_sanitizer(X_fit_raw)

    X_fit_s = transform_sanitizer(X_fit_raw, sanitizer)
    X_val_s = transform_sanitizer(X_val_raw, sanitizer)
    X_test_s = transform_sanitizer(X_test, sanitizer)

    (
        X_fit_bapm,
        selected_features,
        score_df,
        derived_features,
    ) = fit_bapmr_v3(
        X_fit_s,
        y_fit,
    )

    X_val_bapm = transform_bapmr_v3(
        X_val_s,
        selected_features,
        seed=RANDOM_STATE + 1,
    )

    X_test_bapm = transform_bapmr_v3(
        X_test_s,
        selected_features,
        seed=RANDOM_STATE + 2,
    )

    print("\n[INFO] BAPM-R V3 selected features:")
    for f in selected_features:
        print(" -", f)

    print(f"[INFO] Selected feature count: {len(selected_features)}")

    model = build_model()

    print("\n[INFO] Training CIC-DDoS2019 BAPM-R V3 FAIR LightGBM...")
    start = time.perf_counter()
    _A=[X_fit_bapm]; _Y=[y_fit]
    for _j,_k in enumerate([k for k in STRESS_LEVELS if k!="Clean" and k.replace("Stress_","") in os.environ.get("AUG_LEVELS","Mild,Moderate,Severe").split(",")]):
        _sd,_dr,_cr=STRESS_LEVELS[_k]
        if os.environ.get("AUG_MODE")=="gauss": _dr,_cr=0.0,0.0
        _r,_=stress_raw(X_fit_raw,stress_state,_sd,_dr,_cr,seed=900000+10*RANDOM_STATE+_j)
        _A.append(transform_bapmr_v3(transform_sanitizer(_r,sanitizer),selected_features,seed=700000+10*RANDOM_STATE+_j)); _Y.append(y_fit)
    model.fit(pd.concat(_A,ignore_index=True),np.concatenate(_Y))
    training_seconds = time.perf_counter() - start

    val_prob = model.predict_proba(X_val_bapm)[:, 1]

    threshold, threshold_df = choose_threshold(
        y_val,
        val_prob,
    )

    print(f"[INFO] Selected validation threshold: {threshold:.2f}")

    result_rows = []
    audit_rows = []

    # Clean
    clean_prob = model.predict_proba(X_test_bapm)[:, 1]

    result_rows.append({
        "Dataset": "CIC-DDoS2019",
        "Method": "BAPM-R V3 + LightGBM",
        "Test": "Clean",
        "Mode": "fair_stress_v3_binary_tuned",
        "Threshold": threshold,
        **metrics(y_test, clean_prob, threshold),
        "Training_seconds": training_seconds,
        "Rows": len(X_test),
        "Features": len(selected_features),
        "Random_state": RANDOM_STATE,
        "Continuous_std": np.nan,
        "Discrete_corruption_rate": np.nan,
        "Categorical_corruption_rate": np.nan,
    })

    for level_idx, (test_name, cfg) in enumerate(STRESS_LEVELS.items()):
        if test_name == "Clean":
            continue

        sd, dr, cr = cfg

        X_stress_raw, audit = stress_raw(
            X_test,
            stress_state,
            sd,
            dr,
            cr,
            seed=42 + 1000 * level_idx,
        )

        X_stress_s = transform_sanitizer(
            X_stress_raw,
            sanitizer,
        )

        X_stress_bapm = transform_bapmr_v3(
            X_stress_s,
            selected_features,
            seed=RANDOM_STATE + 5000 + level_idx,
        )

        prob = model.predict_proba(X_stress_bapm)[:, 1]

        result_rows.append({
            "Dataset": "CIC-DDoS2019",
            "Method": "BAPM-R V3 + LightGBM",
            "Test": test_name,
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": threshold,
            **metrics(y_test, prob, threshold),
            "Training_seconds": training_seconds,
            "Rows": len(X_test),
            "Features": len(selected_features),
            "Random_state": RANDOM_STATE,
            "Continuous_std": sd,
            "Discrete_corruption_rate": dr,
            "Categorical_corruption_rate": cr,
        })

        audit_rows.extend([
            {
                "Test": test_name,
                "Feature": a[0],
                "Type": a[1],
                "Rate_or_std": a[2],
                "Affected_rows": a[3],
            }
            for a in audit
        ])

    results = pd.DataFrame(result_rows)

    # =====================================================
    # SAVE
    # =====================================================
    results_file = ROOT / "cicddos2019_bapmr_v3_results_FAIR_STRESS_V3_CORRECTED.csv"
    scores_file = ROOT / "cicddos2019_bapmr_v3_feature_scores_FAIR_STRESS_V3_CORRECTED.csv"
    selected_file = ROOT / "cicddos2019_bapmr_v3_selected_features_FAIR_STRESS_V3_CORRECTED.csv"
    threshold_file = ROOT / "cicddos2019_bapmr_v3_threshold_tuning_FAIR_STRESS_V3_CORRECTED.csv"
    importance_file = ROOT / "cicddos2019_bapmr_v3_feature_importance_FAIR_STRESS_V3_CORRECTED.csv"
    audit_file = ROOT / "cicddos2019_bapmr_v3_stress_audit_FAIR_STRESS_V3_CORRECTED.csv"
    manifest_file = ROOT / "cicddos2019_bapmr_v3_manifest_FAIR_STRESS_V3_CORRECTED.json"

    results.to_csv(results_file, index=False)
    score_df.to_csv(scores_file, index=False)

    pd.DataFrame({
        "Rank": np.arange(1, len(selected_features) + 1),
        "Feature": selected_features,
    }).to_csv(selected_file, index=False)

    threshold_df.to_csv(threshold_file, index=False)

    pd.DataFrame({
        "Feature": selected_features,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    ).to_csv(
        importance_file,
        index=False,
    )

    pd.DataFrame(audit_rows).to_csv(
        audit_file,
        index=False,
    )

    manifest = {
        "dataset": "CIC-DDoS2019",
        "method": "BAPM-R V3 + LightGBM",
        "protocol": "FAIR STRESS V3 FIXED — CORRECTED DATA",
        "source_bapm_lineage": (
            "Adapted from adopted bapm_r_v3_preprocessing_cicddos2019.py"
        ),
        "fair_train_file": str(TRAIN_FILE),
        "fair_test_file": str(TEST_FILE),
        "label_column": label_col,
        "common_train_shape": list(X_train.shape),
        "locked_test_shape": list(X_test.shape),
        "fit_shape": list(X_fit_raw.shape),
        "validation_shape": list(X_val_raw.shape),
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "selected_threshold": threshold,
        "threshold_rule": (
            "Max F1 -> Min FPR -> Max Recall -> Max Accuracy -> "
            "Closest to 0.50"
        ),
        "bapm_top_k": TOP_K_FEATURES,
        "selected_features": selected_features,
        "derived_features_available": derived_features,
        "bapm_fit_scope": (
            "Sanitization, behavior construction, stability scoring, "
            "feature scoring and feature selection use FIT only."
        ),
        "lightgbm": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": RANDOM_STATE,
        },
        "stress_applied_to": "Locked FAIR Test only",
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

    print("\n" + "=" * 92)
    print("CIC-DDoS2019 BAPM-R V3 FAIR STRESS V3 COMPLETE")
    print("=" * 92)
    print(results.to_string(index=False))

    print("\nSaved:")
    for p in [
        results_file,
        scores_file,
        selected_file,
        threshold_file,
        importance_file,
        audit_file,
        manifest_file,
    ]:
        print(p)


if __name__ == "__main__":
    main()
