# -*- coding: utf-8 -*-
"""
CICIoT2023 — BAPM-R V6 + LightGBM — FAIR STRESS V3 FIXED

Reference protocol:
- Final adopted Edge-IIoTset FAIR STRESS V3
- Same common FAIR Train/Test as CICIoT2023 Baseline
- Same Fit/Validation split
- Same FIT-only common preprocessing
- Same LightGBM hyperparameters
- Same Validation-only threshold policy
- Same Locked Test
- Same FAIR STRESS V3 levels and seeds

BAPM lineage preserved from the adopted CICIoT2023 work:
V5 = Transformation-Sensitivity-Aware representation
V6 = V5 + benign normal-profile deviation + selected interactions

All BAPM selection/profile/interaction learning is FIT ONLY.
"""

import json
import time
import warnings
from itertools import combinations
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import mutual_info_classif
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

from lightgbm import LGBMClassifier


# =========================================================
# PATHS
# =========================================================
import os
FAIR_DIR = Path(os.environ["RUN_DIR"])

TRAIN_FILE = FAIR_DIR / "ciciot2023_fair_train_prepared.csv"
TEST_FILE = FAIR_DIR / "ciciot2023_fair_test_prepared.csv"


# =========================================================
# LOCKED FAIR SETTINGS — SAME AS BASELINE / EDGE FINAL
# =========================================================
RANDOM_STATE = int(os.environ["SEED"])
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


# =========================================================
# ADOPTED BAPM-R V5 / V6 SETTINGS
# =========================================================
N_PERTURB = 5
BAPM_PERTURB_NOISE_STD = 0.03
TOP_K_FEATURES = 35

HARD_EXCLUDE_FEATURES = {
    "tcp_ack",
    "tcp_checksum",
    "udp_port",
    "dns_qry_name_len",
    "icmp_checksum",
    "mqtt_conack_flags",
    "mqtt_msg",
    "mqtt_protoname",
}

PROTOCOL_QUOTAS = {
    "tcp": 5,
    "mqtt": 4,
    "dns": 4,
    "http": 4,
    "icmp": 2,
    "arp": 3,
    "udp": 2,
    "others": 2,
    "bapmr_derived": 9,
    "bapmr_stability": 4,
}

MIN_STABILITY_FEATURES = 3
MIN_DERIVED_FEATURES = 8

# V6 normal-profile configuration
DEVIATION_THRESHOLD = 3.0
DEVIATION_CLIP = 20.0
TOP_WEIGHTED_FEATURES = 20

# V6 selected interactions
INTERACTION_SOURCE_TOP_K = 10
TOP_INTERACTIONS = 8


# =========================================================
# DATA
# =========================================================
def load_fixed_data():
    for p in (TRAIN_FILE, TEST_FILE):
        if not p.exists():
            raise FileNotFoundError(
                f"Required FAIR file not found:\n{p}\n"
                "Run ciciot2023_FAIR_PREPARATION_FIXED.py first."
            )

    train_df = pd.read_csv(TRAIN_FILE, low_memory=False)
    test_df = pd.read_csv(TEST_FILE, low_memory=False)

    if "label" not in train_df.columns or "label" not in test_df.columns:
        raise ValueError("Both FAIR files must contain 'label'.")

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("FAIR Train/Test columns are not identical.")

    X_train_all = train_df.drop(columns=["label"]).copy()
    y_train_all = train_df["label"].astype(int).copy()

    X_test = test_df.drop(columns=["label"]).copy()
    y_test = test_df["label"].astype(int).copy()

    print("=" * 88)
    print("CICIOT2023 — BAPM-R V6 + LIGHTGBM — FAIR STRESS V3 FIXED")
    print("=" * 88)
    print(f"Common Train: {X_train_all.shape}")
    print(f"Locked Test : {X_test.shape}")

    return X_train_all, y_train_all, X_test, y_test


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
# COMMON PREPROCESSING — IDENTICAL POLICY TO BASELINE
# =========================================================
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
            X[c] = X[c].clip(
                lower=self.lower_[c],
                upper=self.upper_[c],
            )
        return X


def fit_common_preprocessor(X_fit):
    categorical_cols = X_fit.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_cols = [c for c in X_fit.columns if c not in categorical_cols]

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
    return pd.DataFrame(
        transformer.transform(X),
        columns=feature_names,
    )


def fit_post_encoding_sanitization(X_fit_encoded):
    X_fit_encoded = X_fit_encoded.replace([np.inf, -np.inf], np.nan)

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
    X_imp = pd.DataFrame(arr_imp, columns=X_encoded.columns)

    X_clip = winsorizer.transform(X_imp)

    return pd.DataFrame(
        scaler.transform(X_clip),
        columns=X_encoded.columns,
    )


def sanitize_all_from_fit(X_fit_raw, X_val_raw, X_test_raw):
    (
        transformer,
        feature_names,
        numeric_cols,
        categorical_cols,
    ) = fit_common_preprocessor(X_fit_raw)

    X_fit_enc = transform_to_frame(
        transformer, X_fit_raw, feature_names
    )
    X_val_enc = transform_to_frame(
        transformer, X_val_raw, feature_names
    )
    X_test_enc = transform_to_frame(
        transformer, X_test_raw, feature_names
    )

    final_imputer, winsorizer, scaler = (
        fit_post_encoding_sanitization(X_fit_enc)
    )

    X_fit = apply_post_encoding_sanitization(
        X_fit_enc, final_imputer, winsorizer, scaler
    )
    X_val = apply_post_encoding_sanitization(
        X_val_enc, final_imputer, winsorizer, scaler
    )
    X_test = apply_post_encoding_sanitization(
        X_test_enc, final_imputer, winsorizer, scaler
    )

    return X_fit, X_val, X_test, numeric_cols, categorical_cols


# =========================================================
# FAIR STRESS V3 — IDENTICAL TO BASELINE
# =========================================================
def identify_stress_groups(
    X_fit_raw,
    numeric_cols,
    categorical_cols,
    min_unique=NOISE_MIN_UNIQUE,
):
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
        pools[c] = np.asarray(
            pd.Series(X_fit_sanitized[c]).dropna().unique(),
            dtype=float,
        )
    return pools


def _replace_with_different_valid_values(series, rate, valid_pool, rng):
    out = series.to_numpy(dtype=float, copy=True)

    if rate <= 0 or len(valid_pool) < 2 or len(out) == 0:
        return out, 0

    mask = rng.random(len(out)) < rate
    changed = 0

    for i in np.flatnonzero(mask):
        candidates = valid_pool[valid_pool != out[i]]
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
    offsets = {"Mild": 1, "Moderate": 2, "Severe": 3}
    seed = STRESS_SEED_BASE + offsets[level_name]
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
        vals, n_changed = _replace_with_different_valid_values(
            Xs[c],
            float(level_cfg["discrete_rate"]),
            discrete_pools[c],
            rng,
        )
        Xs.loc[:, c] = vals
        discrete_changes += n_changed

    categorical_changes = 0
    for c in categorical_cols:
        vals, n_changed = _replace_with_different_valid_values(
            Xs[c],
            float(level_cfg["categorical_rate"]),
            categorical_pools[c],
            rng,
        )
        Xs.loc[:, c] = vals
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
# BAPM V5 — GROUPING / BEHAVIOR SYNTHESIS
# =========================================================
def classify_feature_group(feat):
    fl = feat.lower()

    if fl.startswith("bapmr_sample_") or fl.startswith("bapmr_feature_"):
        return "bapmr_stability"
    if fl.startswith("bapmr_"):
        return "bapmr_derived"
    if fl.startswith("tcp") or "tcp_" in fl:
        return "tcp"
    if fl.startswith("udp") or "udp_" in fl:
        return "udp"
    if fl.startswith("mqtt") or "mqtt_" in fl:
        return "mqtt"
    if fl.startswith("dns") or "dns_" in fl:
        return "dns"
    if fl.startswith("icmp") or "icmp_" in fl:
        return "icmp"
    if fl.startswith("http") or "http_" in fl:
        return "http"
    if fl.startswith("arp") or "arp_" in fl:
        return "arp"
    return "others"


def safe_div(a, b):
    return a / (b + 1e-6)


def add_behavior_features(X):
    """
    Preserves the adopted V5 synthesis rules.
    Features are added only when the required source columns exist.
    """
    Xb = X.copy()

    def has(*cols):
        return all(c in Xb.columns for c in cols)

    new_cols = {}

    if has("tcp_payload", "tcp_len"):
        new_cols["bapmr_payload_len_ratio"] = safe_div(
            Xb["tcp_payload"], np.abs(Xb["tcp_len"]) + 1
        )
    if has("tcp_ack_raw", "tcp_seq"):
        new_cols["bapmr_seq_ack_gap"] = np.abs(
            Xb["tcp_seq"] - Xb["tcp_ack_raw"]
        )
    if has("tcp_srcport", "tcp_dstport"):
        new_cols["bapmr_port_gap"] = np.abs(
            Xb["tcp_srcport"] - Xb["tcp_dstport"]
        )
    if has("tcp_options", "tcp_len"):
        new_cols["bapmr_tcp_option_density"] = safe_div(
            Xb["tcp_options"], np.abs(Xb["tcp_len"]) + 1
        )
    if has("mqtt_len", "tcp_len"):
        new_cols["bapmr_mqtt_density"] = safe_div(
            Xb["mqtt_len"], np.abs(Xb["tcp_len"]) + 1
        )
    if has("mqtt_conflags", "mqtt_hdrflags"):
        new_cols["bapmr_mqtt_consistency"] = np.abs(
            Xb["mqtt_conflags"] - Xb["mqtt_hdrflags"]
        )
    if has("arp_src_proto_ipv4", "arp_dst_proto_ipv4"):
        new_cols["bapmr_arp_proto_gap"] = np.abs(
            Xb["arp_src_proto_ipv4"] - Xb["arp_dst_proto_ipv4"]
        )
    if has("http_content_length", "http_request_method"):
        new_cols["bapmr_http_request_density"] = safe_div(
            np.abs(Xb["http_content_length"]),
            np.abs(Xb["http_request_method"]) + 1,
        )
    if has("tcp_ack_raw", "tcp_len"):
        new_cols["bapmr_ack_len_ratio"] = safe_div(
            np.abs(Xb["tcp_ack_raw"]), np.abs(Xb["tcp_len"]) + 1
        )
    if has("tcp_payload", "tcp_ack_raw"):
        new_cols["bapmr_payload_ack_gap"] = np.abs(
            Xb["tcp_payload"] - Xb["tcp_ack_raw"]
        )
    if has("tcp_flags", "tcp_options"):
        new_cols["bapmr_tcp_control_compactness"] = safe_div(
            np.abs(Xb["tcp_flags"]), np.abs(Xb["tcp_options"]) + 1
        )
    if has("http_request_method", "http_request_version"):
        new_cols["bapmr_http_method_version_gap"] = np.abs(
            Xb["http_request_method"] - Xb["http_request_version"]
        )
    if has("dns_qry_qu", "dns_retransmit_request"):
        new_cols["bapmr_dns_query_retry_ratio"] = safe_div(
            np.abs(Xb["dns_retransmit_request"]),
            np.abs(Xb["dns_qry_qu"]) + 1,
        )

    for name, values in new_cols.items():
        Xb[name] = values

    return Xb, list(new_cols.keys())


# =========================================================
# BAPM V5 — TRANSFORMATION-SENSITIVITY STABILITY
# =========================================================
def make_perturbed_copy(X, noise_std, rng):
    Xn = X.copy()
    values = Xn.to_numpy(dtype=float)

    q75 = np.percentile(values, 75, axis=0)
    q25 = np.percentile(values, 25, axis=0)
    spread = q75 - q25

    std_fallback = np.std(values, axis=0)
    spread = np.where(spread > 1e-9, spread, std_fallback)
    spread = np.where(spread > 1e-9, spread, 1.0)

    noise = rng.normal(
        0.0,
        noise_std,
        size=values.shape,
    ) * spread

    return pd.DataFrame(
        values + noise,
        columns=X.columns,
    )


def compute_v5_stability(
    X_base,
    X_behavior_reference,
    seed,
):
    reference = X_behavior_reference.reset_index(drop=True).copy()
    ref_values = reference.to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    deltas = []

    for _ in range(N_PERTURB):
        perturbed_base = make_perturbed_copy(
            X_base,
            BAPM_PERTURB_NOISE_STD,
            rng,
        )

        perturbed_behavior, _ = add_behavior_features(
            perturbed_base
        )
        perturbed_behavior = perturbed_behavior.reindex(
            columns=reference.columns
        )

        deltas.append(
            np.abs(
                perturbed_behavior.to_numpy(dtype=float)
                - ref_values
            )
        )

    stacked = np.stack(deltas, axis=0)
    sensitivity = np.mean(stacked, axis=0)

    mean_vol = sensitivity.mean(axis=1)
    max_vol = sensitivity.max(axis=1)
    cv_vol = mean_vol / (
        np.abs(ref_values).mean(axis=1) + 1e-6
    )
    median_vol = np.median(sensitivity, axis=1)
    q75 = np.percentile(sensitivity, 75, axis=1)
    q25 = np.percentile(sensitivity, 25, axis=1)
    iqr_vol = q75 - q25

    sensitivity_sum = sensitivity.sum(axis=1, keepdims=True)
    prob = sensitivity / (sensitivity_sum + 1e-12)
    raw_entropy = -np.sum(
        prob * np.log(prob + 1e-12),
        axis=1,
    )
    entropy_den = np.log(max(sensitivity.shape[1], 2))
    entropy = raw_entropy / entropy_den

    consistency = 1.0 / (1.0 + iqr_vol)

    stability_df = pd.DataFrame({
        "bapmr_sample_mean_volatility": mean_vol,
        "bapmr_sample_max_volatility": max_vol,
        "bapmr_sample_cv_volatility": cv_vol,
        "bapmr_sample_stability_score": 1.0 / (1.0 + mean_vol),
        "bapmr_sample_median_volatility": median_vol,
        "bapmr_sample_iqr_volatility": iqr_vol,
        "bapmr_sample_entropy": entropy,
        "bapmr_sample_consistency": consistency,
    })

    feature_volatility = sensitivity.mean(axis=0)

    feat_vol_df = pd.DataFrame({
        "Feature": reference.columns,
        "PerturbationVolatility": feature_volatility,
    })

    return stability_df, feat_vol_df


# =========================================================
# BAPM V5 — FIT-ONLY FEATURE SCORING / SELECTION
# =========================================================
def protocol_bias_penalty(feat):
    fl = feat.lower()
    penalty = 0.0

    if fl in HARD_EXCLUDE_FEATURES:
        penalty += 10.0

    strong_shortcuts = [
        "tcp_ack",
        "tcp_checksum",
        "udp_port",
        "dns_qry_name_len",
        "icmp_checksum",
        "mqtt_conack_flags",
        "mqtt_msg",
        "mqtt_protoname",
    ]

    if any(s == fl or s in fl for s in strong_shortcuts):
        penalty += 0.25

    if fl.startswith("mqtt") and not fl.startswith("bapmr_"):
        penalty += 0.12
    if fl.startswith("tcp") and not fl.startswith("bapmr_"):
        penalty += 0.08
    if fl.startswith("dns") and not fl.startswith("bapmr_"):
        penalty += 0.05

    if fl.startswith("bapmr_sample_"):
        penalty -= 0.10
    elif fl.startswith("bapmr_"):
        penalty -= 0.06

    return penalty


def score_features_v5(X, y, feat_vol_df):
    mi = mutual_info_classif(
        X.to_numpy(dtype=float),
        y.to_numpy(dtype=int),
        discrete_features=False,
        random_state=RANDOM_STATE,
    )

    score_df = pd.DataFrame({
        "Feature": X.columns,
        "MutualInfo": mi,
    }).merge(
        feat_vol_df,
        on="Feature",
        how="left",
    )

    max_vol = score_df["PerturbationVolatility"].max()
    if pd.isna(max_vol):
        max_vol = 1.0

    score_df["PerturbationVolatility"] = (
        score_df["PerturbationVolatility"].fillna(max_vol)
    )

    mi_max = score_df["MutualInfo"].max() + 1e-9
    vol_max = score_df["PerturbationVolatility"].max() + 1e-9

    score_df["MI_norm"] = score_df["MutualInfo"] / mi_max
    score_df["Stability_norm"] = (
        1.0 - score_df["PerturbationVolatility"] / vol_max
    )
    score_df["ProtocolBiasPenalty"] = (
        score_df["Feature"].apply(protocol_bias_penalty)
    )
    score_df["FeatureGroup"] = (
        score_df["Feature"].apply(classify_feature_group)
    )

    def derived_bonus(feature):
        fl = feature.lower()
        if fl.startswith("bapmr_sample_"):
            return 0.14
        if fl.startswith("bapmr_"):
            return 0.08
        return 0.0

    score_df["DerivedBonus"] = (
        score_df["Feature"].apply(derived_bonus)
    )

    score_df["RefinementScore"] = (
        0.35 * score_df["MI_norm"]
        + 0.55 * score_df["Stability_norm"]
        + score_df["DerivedBonus"]
        - score_df["ProtocolBiasPenalty"]
    )

    score_df = score_df[
        ~score_df["Feature"].isin(HARD_EXCLUDE_FEATURES)
    ].copy()

    return score_df.sort_values(
        "RefinementScore",
        ascending=False,
    ).reset_index(drop=True)


def quota_select_features_v5(score_df):
    selected = []
    selected_set = set()

    stability = score_df[
        score_df["FeatureGroup"] == "bapmr_stability"
    ].head(MIN_STABILITY_FEATURES)["Feature"].tolist()

    for f in stability:
        selected.append(f)
        selected_set.add(f)

    derived = score_df[
        score_df["FeatureGroup"] == "bapmr_derived"
    ]["Feature"].tolist()

    derived = [
        f for f in derived
        if f not in selected_set
    ][:MIN_DERIVED_FEATURES]

    for f in derived:
        selected.append(f)
        selected_set.add(f)

    for group_name, quota in PROTOCOL_QUOTAS.items():
        group_feats = score_df[
            score_df["FeatureGroup"] == group_name
        ]["Feature"].tolist()

        group_feats = [
            f for f in group_feats
            if f not in selected_set
        ][:quota]

        for f in group_feats:
            selected.append(f)
            selected_set.add(f)

    if len(selected) < TOP_K_FEATURES:
        remaining = score_df[
            ~score_df["Feature"].isin(selected_set)
        ]["Feature"].tolist()

        for f in remaining[:TOP_K_FEATURES - len(selected)]:
            selected.append(f)
            selected_set.add(f)

    return selected[:TOP_K_FEATURES]


def fit_v5_representation(X_fit, y_fit):
    X_behavior, derived_names = add_behavior_features(X_fit)

    stability_fit, feat_vol_df = compute_v5_stability(
        X_fit,
        X_behavior,
        seed=RANDOM_STATE,
    )

    X_full = pd.concat(
        [
            X_behavior.reset_index(drop=True),
            stability_fit.reset_index(drop=True),
        ],
        axis=1,
    )

    median_vol = feat_vol_df["PerturbationVolatility"].median()
    if pd.isna(median_vol):
        median_vol = BAPM_PERTURB_NOISE_STD

    stability_vol = pd.DataFrame({
        "Feature": stability_fit.columns,
        "PerturbationVolatility": median_vol,
    })

    feat_vol_aug = pd.concat(
        [feat_vol_df, stability_vol],
        ignore_index=True,
    )

    score_df = score_features_v5(
        X_full,
        y_fit,
        feat_vol_aug,
    )

    selected_features = quota_select_features_v5(
        score_df
    )

    return (
        X_full[selected_features].copy(),
        selected_features,
        score_df,
        derived_names,
    )


def transform_v5_representation(X, selected_features, seed):
    X_behavior, _ = add_behavior_features(X)

    stability_df, _ = compute_v5_stability(
        X,
        X_behavior,
        seed=seed,
    )

    X_full = pd.concat(
        [
            X_behavior.reset_index(drop=True),
            stability_df.reset_index(drop=True),
        ],
        axis=1,
    )

    missing = [
        f for f in selected_features
        if f not in X_full.columns
    ]

    if missing:
        raise ValueError(
            "Missing selected BAPM-R V5 features:\n"
            + "\n".join(missing)
        )

    return X_full[selected_features].copy()


# =========================================================
# BAPM V6 — NORMAL PROFILE + SELECTED INTERACTIONS
# =========================================================
def safe_mutual_information(X, y):
    values = np.asarray(X, dtype=float)
    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    mi = mutual_info_classif(
        values,
        np.asarray(y, dtype=int),
        discrete_features=False,
        random_state=RANDOM_STATE,
    )

    return np.nan_to_num(
        mi,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def fit_normal_profile(X_fit_v5, y_fit):
    benign_mask = np.asarray(y_fit) == 0

    if benign_mask.sum() < 10:
        raise ValueError(
            "Too few benign FIT samples to build the V6 normal profile."
        )

    benign = X_fit_v5.loc[benign_mask].copy()

    median = benign.median(axis=0)
    q25 = benign.quantile(0.25, axis=0)
    q75 = benign.quantile(0.75, axis=0)
    iqr = q75 - q25

    fallback_std = benign.std(axis=0).replace(0, np.nan)
    scale = iqr.where(iqr.abs() > 1e-9, fallback_std)
    scale = scale.fillna(1.0).clip(lower=1e-9)

    mi = pd.Series(
        safe_mutual_information(X_fit_v5, y_fit),
        index=X_fit_v5.columns,
    )

    weighted_names = (
        mi.sort_values(ascending=False)
        .head(min(TOP_WEIGHTED_FEATURES, len(mi)))
        .index.tolist()
    )

    raw_weights = mi.loc[weighted_names].clip(lower=0.0)

    if raw_weights.sum() <= 1e-12:
        weights = pd.Series(
            np.repeat(
                1.0 / max(len(weighted_names), 1),
                len(weighted_names),
            ),
            index=weighted_names,
        )
    else:
        weights = raw_weights / raw_weights.sum()

    profile = {
        "median": median,
        "scale": scale,
        "mi": mi,
        "weighted_names": weighted_names,
        "weights": weights,
    }

    audit = pd.DataFrame({
        "Feature": X_fit_v5.columns,
        "NormalMedian": median.reindex(X_fit_v5.columns).values,
        "NormalScale": scale.reindex(X_fit_v5.columns).values,
        "TrainingMutualInformation": mi.reindex(X_fit_v5.columns).values,
        "UsedInWeightedDeviation": [
            f in weighted_names for f in X_fit_v5.columns
        ],
    })

    return profile, audit


def robust_deviation_matrix(X, profile):
    z = (
        X - profile["median"]
    ) / (
        profile["scale"] + 1e-9
    )

    return (
        z.replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(
            lower=-DEVIATION_CLIP,
            upper=DEVIATION_CLIP,
        )
        .abs()
    )


def transform_deviation_features(X, profile):
    abs_z = robust_deviation_matrix(X, profile)

    weighted_deviation = (
        abs_z[profile["weighted_names"]]
        .mul(profile["weights"], axis=1)
        .sum(axis=1)
    )

    exceedance = abs_z > DEVIATION_THRESHOLD

    row_sum = abs_z.sum(axis=1)
    row_max = abs_z.max(axis=1)

    return pd.DataFrame({
        "bapmr_normal_deviation_mean": abs_z.mean(axis=1),
        "bapmr_normal_deviation_median": abs_z.median(axis=1),
        "bapmr_normal_deviation_max": row_max,
        "bapmr_abnormal_feature_ratio": exceedance.mean(axis=1),
        "bapmr_abnormal_feature_count": exceedance.sum(axis=1).astype(float),
        "bapmr_weighted_normal_deviation": weighted_deviation,
        "bapmr_deviation_concentration": row_max / (row_sum + 1e-9),
    })


def fit_interaction_selector(X_fit_v5, y_fit, profile):
    abs_z = robust_deviation_matrix(
        X_fit_v5,
        profile,
    )

    source_features = (
        profile["mi"]
        .sort_values(ascending=False)
        .head(min(INTERACTION_SOURCE_TOP_K, X_fit_v5.shape[1]))
        .index.tolist()
    )

    candidate_series = {}
    candidate_pairs = []

    for first, second in combinations(source_features, 2):
        name = f"bapmr_interaction__{first}__x__{second}"
        candidate_series[name] = abs_z[first] * abs_z[second]
        candidate_pairs.append((name, first, second))

    if not candidate_series:
        return [], pd.DataFrame(
            columns=[
                "Interaction",
                "Feature1",
                "Feature2",
                "TrainingMI",
            ]
        )

    candidate_df = pd.DataFrame(candidate_series)
    scores = safe_mutual_information(
        candidate_df,
        y_fit,
    )

    ranking = pd.DataFrame(
        candidate_pairs,
        columns=[
            "Interaction",
            "Feature1",
            "Feature2",
        ],
    )

    ranking["TrainingMI"] = scores

    ranking = ranking.sort_values(
        ["TrainingMI", "Interaction"],
        ascending=[False, True],
    ).reset_index(drop=True)

    selected = ranking.head(
        min(TOP_INTERACTIONS, len(ranking))
    )

    selected_pairs = list(
        selected[
            ["Interaction", "Feature1", "Feature2"]
        ].itertuples(
            index=False,
            name=None,
        )
    )

    return selected_pairs, ranking


def transform_interactions(X_v5, profile, selected_pairs):
    abs_z = robust_deviation_matrix(
        X_v5,
        profile,
    )

    output = pd.DataFrame(index=X_v5.index)

    for name, first, second in selected_pairs:
        output[name] = (
            abs_z[first]
            * abs_z[second]
        )

    return output.reset_index(drop=True)


def transform_v6_representation(
    X_v5,
    profile,
    selected_pairs,
):
    deviation = transform_deviation_features(
        X_v5,
        profile,
    )

    interactions = transform_interactions(
        X_v5,
        profile,
        selected_pairs,
    )

    return pd.concat(
        [
            X_v5.reset_index(drop=True),
            deviation.reset_index(drop=True),
            interactions.reset_index(drop=True),
        ],
        axis=1,
    )


# =========================================================
# MODEL / METRICS — SAME AS BASELINE
# =========================================================
def build_model():
    return LGBMClassifier(**LGBM_PARAMS)


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (
        probabilities >= threshold
    ).astype(int)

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

        rows.append({
            "Threshold": float(threshold),
            **metrics,
            "SelectionScore": (
                metrics["F1-score"]
                - FPR_PENALTY * metrics["FPR"]
            ),
        })

    df = pd.DataFrame(rows).sort_values(
        ["SelectionScore", "F1-score", "FPR", "Accuracy"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)

    return float(df.iloc[0]["Threshold"]), df


# =========================================================
# MAIN
# =========================================================
def main():
    FAIR_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    # -----------------------------------------------------
    # 1) SAME FAIR INPUT / SAME FIT-VALIDATION SPLIT
    # -----------------------------------------------------
    X_train_all, y_train_all, X_test_raw, y_test = (
        load_fixed_data()
    )

    (
        X_fit_raw,
        X_val_raw,
        y_fit,
        y_val,
        fit_ids,
        val_ids,
    ) = split_fit_validation(
        X_train_all,
        y_train_all,
    )

    print(f"Fit        : {X_fit_raw.shape}")
    print(f"Validation : {X_val_raw.shape}")

    # -----------------------------------------------------
    # 2) SAME COMMON FIT-ONLY PREPROCESSING
    # -----------------------------------------------------
    (
        X_fit,
        X_val,
        X_test,
        numeric_cols,
        categorical_cols,
    ) = sanitize_all_from_fit(
        X_fit_raw,
        X_val_raw,
        X_test_raw,
    )

    # -----------------------------------------------------
    # 3) SAME STRESS GROUPS / SAME FIT-ONLY POOLS
    # -----------------------------------------------------
    (
        continuous_cols,
        discrete_cols,
        stress_categorical_cols,
    ) = identify_stress_groups(
        X_fit_raw,
        numeric_cols,
        categorical_cols,
    )

    discrete_pools = fit_valid_value_pools(
        X_fit,
        discrete_cols,
    )
    categorical_pools = fit_valid_value_pools(
        X_fit,
        stress_categorical_cols,
    )

    print(
        f"[INFO] FAIR STRESS V3 continuous features : "
        f"{len(continuous_cols)}"
    )
    print(
        f"[INFO] FAIR STRESS V3 discrete numeric    : "
        f"{len(discrete_cols)}"
    )
    print(
        f"[INFO] FAIR STRESS V3 categorical         : "
        f"{len(stress_categorical_cols)}"
    )

    # -----------------------------------------------------
    # 4) FIT BAPM-R V5 ON FIT ONLY
    # -----------------------------------------------------
    (
        X_fit_v5,
        selected_v5_features,
        v5_score_df,
        derived_names,
    ) = fit_v5_representation(
        X_fit,
        y_fit,
    )

    X_val_v5 = transform_v5_representation(
        X_val,
        selected_v5_features,
        seed=RANDOM_STATE + 1,
    )

    X_test_v5 = transform_v5_representation(
        X_test,
        selected_v5_features,
        seed=RANDOM_STATE + 2,
    )

    print(
        f"[INFO] BAPM-R V5 selected features: "
        f"{len(selected_v5_features)}"
    )

    # -----------------------------------------------------
    # 5) FIT V6 NORMAL PROFILE + INTERACTIONS ON FIT ONLY
    # -----------------------------------------------------
    profile, profile_audit = fit_normal_profile(
        X_fit_v5,
        y_fit,
    )

    selected_pairs, interaction_ranking = (
        fit_interaction_selector(
            X_fit_v5,
            y_fit,
            profile,
        )
    )

    X_fit_v6 = transform_v6_representation(
        X_fit_v5,
        profile,
        selected_pairs,
    )

    X_val_v6 = transform_v6_representation(
        X_val_v5,
        profile,
        selected_pairs,
    )

    X_test_v6 = transform_v6_representation(
        X_test_v5,
        profile,
        selected_pairs,
    )

    print(
        f"[INFO] BAPM-R V6 predictors: "
        f"{X_fit_v6.shape[1]}"
    )
    print(
        f"[INFO] Selected V6 interactions: "
        f"{len(selected_pairs)}"
    )

    # -----------------------------------------------------
    # 6) SAME LIGHTGBM / SAME THRESHOLD POLICY
    # -----------------------------------------------------
    model = build_model()

    print(
        "\n[INFO] Training CICIoT2023 "
        "BAPM-R V6 FAIR STRESS V3 LightGBM..."
    )

    start = time.perf_counter()
    global STRESS_SEED_BASE
    _test_base = STRESS_SEED_BASE
    _aug_X, _aug_y = [X_fit_v6], [y_fit]
    for _j, (_lvl, _cfg) in enumerate(STRESS_LEVELS.items()):
        if _lvl not in os.environ.get("AUG_LEVELS", "Mild,Moderate,Severe").split(","): continue
        STRESS_SEED_BASE = 900000 + 10 * RANDOM_STATE
        if os.environ.get("AUG_MODE")=="gauss": _cfg = dict(_cfg, discrete_rate=0.0, categorical_rate=0.0)
        _Xs, _ = apply_fair_stress_v3(X_fit, continuous_cols, discrete_cols,
            stress_categorical_cols, discrete_pools, categorical_pools, _lvl, _cfg)
        _aug_X.append(transform_v6_representation(transform_v5_representation(_Xs, selected_v5_features, seed=700000 + 10 * RANDOM_STATE + _j), profile, selected_pairs)); _aug_y.append(y_fit)
    STRESS_SEED_BASE = _test_base
    model.fit(pd.concat(_aug_X, ignore_index=True), pd.concat(_aug_y, ignore_index=True))
    training_seconds = time.perf_counter() - start

    val_prob = model.predict_proba(
        X_val_v6
    )[:, 1]

    best_threshold, threshold_df = choose_threshold(
        y_val,
        val_prob,
    )

    print(
        f"[INFO] Selected validation threshold: "
        f"{best_threshold:.2f}"
    )

    results = []

    # -----------------------------------------------------
    # 7A) CLEAN
    # -----------------------------------------------------
    clean_prob = model.predict_proba(
        X_test_v6
    )[:, 1]

    clean_metrics = calculate_metrics(
        y_test,
        clean_prob,
        best_threshold,
    )

    results.append({
        "Dataset": "CICIoT2023",
        "Method": "BAPM-R V6 + LightGBM",
        "Test": "Clean",
        "Mode": "fair_stress_v3_binary_tuned",
        "Threshold": best_threshold,
        **clean_metrics,
        "Training_seconds": training_seconds,
        "Rows": len(X_test_v6),
        "Features": X_test_v6.shape[1],
        "Random_state": RANDOM_STATE,
        "Continuous_std": np.nan,
        "Discrete_corruption_rate": np.nan,
        "Categorical_corruption_rate": np.nan,
    })

    # -----------------------------------------------------
    # 7B) SAME MILD / MODERATE / SEVERE
    # -----------------------------------------------------
    stress_audit_rows = []

    for level_name, level_cfg in STRESS_LEVELS.items():
        X_test_stress, audit = apply_fair_stress_v3(
            X_test,
            continuous_cols,
            discrete_cols,
            stress_categorical_cols,
            discrete_pools,
            categorical_pools,
            level_name,
            level_cfg,
        )

        X_stress_v5 = transform_v5_representation(
            X_test_stress,
            selected_v5_features,
            seed=RANDOM_STATE + audit["Seed"],
        )

        X_stress_v6 = transform_v6_representation(
            X_stress_v5,
            profile,
            selected_pairs,
        )

        prob = model.predict_proba(
            X_stress_v6
        )[:, 1]

        metrics = calculate_metrics(
            y_test,
            prob,
            best_threshold,
        )

        results.append({
            "Dataset": "CICIoT2023",
            "Method": "BAPM-R V6 + LightGBM",
            "Test": f"Stress_{level_name}",
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": best_threshold,
            **metrics,
            "Training_seconds": training_seconds,
            "Rows": len(X_stress_v6),
            "Features": X_stress_v6.shape[1],
            "Random_state": RANDOM_STATE,
            "Continuous_std": level_cfg["continuous_std"],
            "Discrete_corruption_rate": level_cfg["discrete_rate"],
            "Categorical_corruption_rate": level_cfg["categorical_rate"],
        })

        stress_audit_rows.append(audit)

    results_df = pd.DataFrame(results)

    # -----------------------------------------------------
    # 8) SAVE
    # -----------------------------------------------------
    results_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_results_FAIR_STRESS_V3.csv"
    )
    v5_scores_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v5_feature_scores_FAIR_STRESS_V3.csv"
    )
    selected_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v5_selected_features_FAIR_STRESS_V3.csv"
    )
    threshold_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_threshold_tuning_FAIR_STRESS_V3.csv"
    )
    importance_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_feature_importance_FAIR_STRESS_V3.csv"
    )
    profile_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_normal_profile_audit_FAIR_STRESS_V3.csv"
    )
    interactions_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_interaction_ranking_FAIR_STRESS_V3.csv"
    )
    stress_audit_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_stress_audit_FAIR_STRESS_V3.csv"
    )
    manifest_file = (
        FAIR_DIR
        / "ciciot2023_bapmr_v6_manifest_FAIR_STRESS_V3.json"
    )

    results_df.to_csv(
        results_file,
        index=False,
    )

    v5_score_df.to_csv(
        v5_scores_file,
        index=False,
    )

    pd.DataFrame({
        "Rank": np.arange(
            1,
            len(selected_v5_features) + 1,
        ),
        "Feature": selected_v5_features,
        "FeatureGroup": [
            classify_feature_group(f)
            for f in selected_v5_features
        ],
    }).to_csv(
        selected_file,
        index=False,
    )

    threshold_df.to_csv(
        threshold_file,
        index=False,
    )

    pd.DataFrame({
        "Feature": X_fit_v6.columns,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    ).to_csv(
        importance_file,
        index=False,
    )

    profile_audit.to_csv(
        profile_file,
        index=False,
    )

    interaction_ranking.to_csv(
        interactions_file,
        index=False,
    )

    pd.DataFrame(
        stress_audit_rows
    ).to_csv(
        stress_audit_file,
        index=False,
    )

    manifest = {
        "dataset": "CICIoT2023",
        "experiment": (
            "BAPM-R V6 + LightGBM FAIR STRESS V3 FIXED"
        ),
        "reference_protocol": (
            "Final adopted Edge-IIoTset FAIR STRESS V3"
        ),
        "train_input": str(TRAIN_FILE),
        "test_input": str(TEST_FILE),
        "random_state": RANDOM_STATE,
        "validation_size_within_common_train": VALID_SIZE,
        "fit_rows": int(len(X_fit_v6)),
        "validation_rows": int(len(X_val_v6)),
        "locked_test_rows": int(len(X_test_v6)),
        "common_input_feature_count": int(X_fit.shape[1]),
        "v5_selected_feature_count": int(
            len(selected_v5_features)
        ),
        "v6_feature_count": int(
            X_fit_v6.shape[1]
        ),
        "v5_selected_features": (
            selected_v5_features
        ),
        "v5_behavior_features_available": (
            derived_names
        ),
        "v6_selected_interactions": [
            {
                "name": name,
                "feature1": first,
                "feature2": second,
            }
            for name, first, second in selected_pairs
        ],
        "bapm_fit_scope": (
            "V5 selection, V6 normal profile, and "
            "V6 interaction selection use FIT only"
        ),
        "threshold_selection": {
            "source": "Validation only",
            "selected_threshold": best_threshold,
            "score": "F1 - 0.35*FPR",
        },
        "stress_protocol": (
            "FAIR_STRESS_V3_type_aware_fixed"
        ),
        "stress_levels": STRESS_LEVELS,
        "stress_seed_base": STRESS_SEED_BASE,
        "lightgbm_params": LGBM_PARAMS,
        "fit_indices_within_common_train": (
            fit_ids.tolist()
        ),
        "validation_indices_within_common_train": (
            val_ids.tolist()
        ),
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

    print("\n" + "=" * 88)
    print("CICIOT2023 BAPM-R V6 FAIR STRESS V3 COMPLETE")
    print("=" * 88)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    for p in [
        results_file,
        v5_scores_file,
        selected_file,
        threshold_file,
        importance_file,
        profile_file,
        interactions_file,
        stress_audit_file,
        manifest_file,
    ]:
        print(p)


if __name__ == "__main__":
    main()
