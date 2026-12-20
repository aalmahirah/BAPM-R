# -*- coding: utf-8 -*-
"""
BAPM-R V3 + LightGBM for Edge-IIoTset — FAIR STRESS V3 FIXED
----------------------------------------------------
Standalone FAIR experiment. It DOES NOT import or call old BAPM scripts.

Inputs (ONLY):
- edgeiiot_fair_train_prepared.csv
- edgeiiot_fair_test_prepared.csv

Both must exist in:
D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC\
Edge-IIoTset\BAPM\Fair_Comparison

Fairness protocol:
1) Same common FAIR Train/Test used by Baseline.
2) Same Fit/Validation split (random_state=42, stratified).
3) Common encoding/imputation/winsorization/scaling FIT on Fit only.
4) BAPM-R behavioral synthesis on the sanitized common input.
5) BAPM-R stability profiling + MI/scoring/selection learned from Fit only.
6) Same selected BAPM features applied to Validation and locked Test.
7) SAME LightGBM configuration as Baseline FAIR STRESS V3.
8) SAME threshold policy as Baseline FAIR STRESS V3.
9) SAME noisy protocol: Gaussian noise std=0.10 is added to the common
   sanitized Test BEFORE the BAPM representation is generated.

Outputs:
- edgeiiot_bapmr_v3_results_FAIR_STRESS_V3.csv
- edgeiiot_bapmr_v3_feature_scores_FAIR_STRESS_V3.csv
- edgeiiot_bapmr_v3_selected_features_FAIR_STRESS_V3.csv
- edgeiiot_bapmr_v3_threshold_tuning_FAIR_STRESS_V3.csv
- edgeiiot_bapmr_v3_feature_importance_FAIR_STRESS_V3.csv
- edgeiiot_bapmr_v3_manifest_FAIR_STRESS_V3.json
"""

import json
import time
import warnings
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

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is not installed. Install it with: pip install lightgbm"
    ) from exc


# =========================================================
# FAIR PATHS
# =========================================================
FAIR_DIR = Path(
    r"D:\BAPM_Research_Framework_RC\Copy of the Final File _BAPM_Research_Framework_RC"
    r"\Edge-IIoTset\BAPM\Fair_Comparison"
)

TRAIN_FILE = FAIR_DIR / "edgeiiot_fair_train_prepared.csv"
TEST_FILE = FAIR_DIR / "edgeiiot_fair_test_prepared.csv"


# =========================================================
# GLOBAL FAIR SETTINGS — SAME AS BASELINE FAIR STRESS V3
# =========================================================
RANDOM_STATE = 42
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

LOWER_Q = 0.01
UPPER_Q = 0.99


# =========================================================
# BAPM-R V3 SETTINGS
# =========================================================
N_PERTURB = 5
BAPM_PERTURB_NOISE_STD = 0.03
TOP_K_FEATURES = 35

# The common FAIR preprocessing has already removed these known shortcuts.
# Kept here only as a safety assertion/penalty guard.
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


# =========================================================
# FAIR DATA
# =========================================================
def load_fixed_data():
    for path in (TRAIN_FILE, TEST_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Required FAIR file not found:\n{path}\n\n"
                "Run bapm_r_v3_preprocessing_edgeiiot_results_path_FAIR_FIXED.py first."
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

    present_shortcuts = sorted(set(X_train_all.columns) & HARD_EXCLUDE_FEATURES)
    if present_shortcuts:
        raise ValueError(
            "FAIR input still contains forbidden shortcut features:\n"
            + "\n".join(present_shortcuts)
        )

    print("=" * 82)
    print("EDGE-IIOTSET — BAPM-R V3 + LIGHTGBM — FAIR STRESS V3 FIXED")
    print("=" * 82)
    print(f"Common FAIR Train: {X_train_all.shape}")
    print(f"Locked FAIR Test : {X_test.shape}")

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
# COMMON TRAIN-FITTED PREPROCESSING — SAME LOGIC AS BASELINE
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
        if self.lower_ is None or self.upper_ is None:
            raise RuntimeError("Winsorizer must be fitted first.")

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
    arr = transformer.transform(X)
    return pd.DataFrame(arr, columns=feature_names)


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

    arr_scaled = scaler.transform(X_clip)
    return pd.DataFrame(arr_scaled, columns=X_encoded.columns)


def sanitize_all_from_fit(X_fit_raw, X_val_raw, X_test_raw):
    transformer, feature_names, numeric_cols, categorical_cols = (
        fit_common_preprocessor(X_fit_raw)
    )

    X_fit_enc = transform_to_frame(transformer, X_fit_raw, feature_names)
    X_val_enc = transform_to_frame(transformer, X_val_raw, feature_names)
    X_test_enc = transform_to_frame(transformer, X_test_raw, feature_names)

    final_imputer, winsorizer, scaler = fit_post_encoding_sanitization(
        X_fit_enc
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

    return (
        X_fit,
        X_val,
        X_test,
        numeric_cols,
        categorical_cols,
    )


# =========================================================
# BAPM-R V3: FEATURE GROUPING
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


# =========================================================
# BAPM-R V3: BEHAVIORAL SYNTHESIS
# =========================================================
def safe_div(a, b):
    return a / (b + 1e-6)


def add_behavior_features(X):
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

    # These two require common-FAIR excluded shortcut fields.
    # They will therefore NOT be generated in the FAIR experiment.
    if has("mqtt_conack_flags", "mqtt_hdrflags"):
        new_cols["bapmr_mqtt_flag_intensity"] = safe_div(
            np.abs(Xb["mqtt_conack_flags"]),
            np.abs(Xb["mqtt_hdrflags"]) + 1,
        )

    if has("mqtt_msg", "mqtt_len"):
        new_cols["bapmr_mqtt_payload_compactness"] = safe_div(
            np.abs(Xb["mqtt_msg"]),
            np.abs(Xb["mqtt_len"]) + 1,
        )

    if has("mqtt_conflags", "mqtt_hdrflags"):
        new_cols["bapmr_mqtt_consistency"] = np.abs(
            Xb["mqtt_conflags"] - Xb["mqtt_hdrflags"]
        )

    if has("dns_qry_name_len", "dns_qry_qu"):
        new_cols["bapmr_dns_name_query_ratio"] = safe_div(
            np.abs(Xb["dns_qry_name_len"]),
            np.abs(Xb["dns_qry_qu"]) + 1,
        )

    if has("dns_retransmission", "dns_qry_name_len"):
        new_cols["bapmr_dns_retransmission_density"] = safe_div(
            np.abs(Xb["dns_retransmission"]),
            np.abs(Xb["dns_qry_name_len"]) + 1,
        )

    if has("icmp_seq_le", "icmp_checksum"):
        new_cols["bapmr_icmp_irregularity"] = np.abs(
            Xb["icmp_seq_le"] - Xb["icmp_checksum"]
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
            np.abs(Xb["tcp_ack_raw"]),
            np.abs(Xb["tcp_len"]) + 1,
        )

    if has("tcp_payload", "tcp_ack_raw"):
        new_cols["bapmr_payload_ack_gap"] = np.abs(
            Xb["tcp_payload"] - Xb["tcp_ack_raw"]
        )

    if has("tcp_flags", "tcp_options"):
        new_cols["bapmr_tcp_control_compactness"] = safe_div(
            np.abs(Xb["tcp_flags"]),
            np.abs(Xb["tcp_options"]) + 1,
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

    for k, v in new_cols.items():
        Xb[k] = v

    return Xb, list(new_cols.keys())


# =========================================================
# BAPM-R V3: STABILITY
# =========================================================
def compute_stability_features(
    X,
    n_perturb=N_PERTURB,
    noise_std=BAPM_PERTURB_NOISE_STD,
    seed=RANDOM_STATE,
):
    X_base = X.copy()
    rng = np.random.default_rng(seed)

    perturb_values = []

    for _ in range(n_perturb):
        noise = rng.normal(
            0.0,
            noise_std,
            size=X_base.shape,
        )
        perturb_values.append(
            X_base.to_numpy(dtype=float) + noise
        )

    stacked = np.stack(perturb_values, axis=0)

    sample_std = np.std(stacked, axis=0)
    sample_mean_std = sample_std.mean(axis=1)
    sample_max_std = sample_std.max(axis=1)
    sample_cv = sample_std.mean(axis=1) / (
        np.abs(X_base.to_numpy(dtype=float)).mean(axis=1) + 1e-6
    )

    stability_df = pd.DataFrame({
        "bapmr_sample_mean_volatility": sample_mean_std,
        "bapmr_sample_max_volatility": sample_max_std,
        "bapmr_sample_cv_volatility": sample_cv,
        "bapmr_sample_stability_score": 1.0 / (1.0 + sample_mean_std),
    })

    feature_volatility = sample_std.mean(axis=0)

    feat_vol_df = pd.DataFrame({
        "Feature": X_base.columns,
        "PerturbationVolatility": feature_volatility,
    }).sort_values(
        "PerturbationVolatility",
        ascending=True,
    )

    return stability_df, feat_vol_df


# =========================================================
# BAPM-R V3: SCORING / SELECTION — FIT ONLY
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


def score_features_v3(X_fit_full, y_fit, feat_vol_df_aug):
    mi = mutual_info_classif(
        X_fit_full,
        y_fit,
        discrete_features=False,
        random_state=RANDOM_STATE,
    )

    mi_df = pd.DataFrame({
        "Feature": X_fit_full.columns,
        "MutualInfo": mi,
    })

    score_df = pd.merge(
        mi_df,
        feat_vol_df_aug,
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

    def derived_bonus(f):
        fl = f.lower()
        if fl.startswith("bapmr_sample_"):
            return 0.14
        if fl.startswith("bapmr_"):
            return 0.08
        return 0.0

    score_df["DerivedBonus"] = (
        score_df["Feature"].apply(derived_bonus)
    )

    alpha = 0.35
    beta = 0.55
    gamma = 1.00
    delta = 1.00

    score_df["RefinementScore"] = (
        alpha * score_df["MI_norm"]
        + beta * score_df["Stability_norm"]
        + delta * score_df["DerivedBonus"]
        - gamma * score_df["ProtocolBiasPenalty"]
    )

    score_df = score_df[
        ~score_df["Feature"].isin(HARD_EXCLUDE_FEATURES)
    ].copy()

    return score_df.sort_values(
        "RefinementScore",
        ascending=False,
    ).reset_index(drop=True)


def quota_select_features_v3(
    score_df,
    total_top_k=TOP_K_FEATURES,
    quotas=PROTOCOL_QUOTAS,
):
    """A7: corrected quota-constrained selection.

    Reserve 4 stability and 9 derived features, then select
    protocol features using available quotas. Any remaining
    positions are filled by global RefinementScore ranking.
    """
    if total_top_k != 35:
        raise ValueError("A7 requires exactly 35 features.")

    targets = {
        "bapmr_stability": 4,
        "bapmr_derived": 9,
        "tcp": 5,
        "mqtt": 4,
        "dns": 4,
        "http": 4,
        "icmp": 1,
        "arp": 3,
        "udp": 1,
    }

    selected = []
    selected_set = set()

    ranked = score_df.sort_values(
        "RefinementScore",
        ascending=False,
        kind="stable",
    )

    for group_name, target_count in targets.items():
        candidates = ranked.loc[
            ranked["FeatureGroup"] == group_name,
            "Feature",
        ]

        added = 0
        for feature in candidates:
            if feature not in selected_set:
                selected.append(feature)
                selected_set.add(feature)
                added += 1

            if added >= target_count:
                break

    if len(selected) > total_top_k:
        raise RuntimeError(
            "A7 quotas exceed the feature limit."
        )

    for feature in ranked["Feature"]:
        if len(selected) >= total_top_k:
            break
        if feature not in selected_set:
            selected.append(feature)
            selected_set.add(feature)

    if len(selected) != total_top_k:
        raise RuntimeError(
            "A7 could not select exactly 35 features."
        )

    return selected


# =========================================================
# BAPM REPRESENTATION FIT / TRANSFORM
# =========================================================
def fit_bapm_representation(X_fit_sanitized, y_fit):
    X_behavior, derived_names = add_behavior_features(
        X_fit_sanitized
    )

    stability_fit, feat_vol_df = compute_stability_features(
        X_behavior,
        seed=RANDOM_STATE,
    )

    X_fit_full = pd.concat(
        [
            X_behavior.reset_index(drop=True),
            stability_fit.reset_index(drop=True),
        ],
        axis=1,
    )

    vol_median = feat_vol_df["PerturbationVolatility"].median()
    if pd.isna(vol_median):
        vol_median = BAPM_PERTURB_NOISE_STD

    extra_stability_rows = pd.DataFrame({
        "Feature": stability_fit.columns,
        "PerturbationVolatility": np.repeat(
            vol_median,
            len(stability_fit.columns),
        ),
    })

    feat_vol_df_aug = pd.concat(
        [feat_vol_df, extra_stability_rows],
        ignore_index=True,
    )

    score_df = score_features_v3(
        X_fit_full,
        y_fit,
        feat_vol_df_aug,
    )

    selected_features = quota_select_features_v3(
        score_df,
        total_top_k=TOP_K_FEATURES,
        quotas=PROTOCOL_QUOTAS,
    )

    if not selected_features:
        raise RuntimeError("BAPM-R selected zero features.")

    X_fit_bapm = X_fit_full[selected_features].copy()

    return (
        X_fit_bapm,
        selected_features,
        score_df,
        derived_names,
    )


def transform_bapm_representation(
    X_sanitized,
    selected_features,
    stability_seed,
):
    X_behavior, _ = add_behavior_features(X_sanitized)

    stability_df, _ = compute_stability_features(
        X_behavior,
        seed=stability_seed,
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
            "Selected BAPM features missing during transform:\n"
            + "\n".join(missing)
        )

    return X_full[selected_features].copy()


# =========================================================
# MODEL / METRICS — SAME POLICY AS BASELINE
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

        selection_score = (
            metrics["F1-score"]
            - FPR_PENALTY * metrics["FPR"]
        )

        rows.append({
            "Threshold": float(threshold),
            **metrics,
            "SelectionScore": selection_score,
        })

    df = pd.DataFrame(rows).sort_values(
        ["SelectionScore", "F1-score", "FPR", "Accuracy"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)

    return float(df.iloc[0]["Threshold"]), df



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
# MAIN
# =========================================================
def main():
    FAIR_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    # -----------------------------------------------------
    # 1) SAME FAIR INPUT AS BASELINE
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
    # 2) SAME COMMON PREPROCESSING, FIT ONLY
    # -----------------------------------------------------
    (
        X_fit_sanitized,
        X_val_sanitized,
        X_test_sanitized,
        numeric_cols,
        categorical_cols,
    ) = sanitize_all_from_fit(
        X_fit_raw,
        X_val_raw,
        X_test_raw,
    )

    continuous_cols, discrete_cols, stress_categorical_cols = identify_stress_groups(
        X_fit_raw,
        numeric_cols,
        categorical_cols,
    )

    discrete_pools = fit_valid_value_pools(X_fit_sanitized, discrete_cols)
    categorical_pools = fit_valid_value_pools(
        X_fit_sanitized,
        stress_categorical_cols,
    )

    print(f"[INFO] FAIR STRESS V3 continuous features : {len(continuous_cols)}")
    print(f"[INFO] FAIR STRESS V3 discrete numeric    : {len(discrete_cols)}")
    print(f"[INFO] FAIR STRESS V3 categorical         : {len(stress_categorical_cols)}")

    # -----------------------------------------------------
    # 3) BAPM-R FIT / SELECTION ON FIT ONLY
    # -----------------------------------------------------
    (
        X_fit_bapm,
        selected_features,
        score_df,
        derived_names,
    ) = fit_bapm_representation(
        X_fit_sanitized,
        y_fit,
    )

    X_val_bapm = transform_bapm_representation(
        X_val_sanitized,
        selected_features,
        stability_seed=RANDOM_STATE + 1,
    )

    X_test_bapm_clean = transform_bapm_representation(
        X_test_sanitized,
        selected_features,
        stability_seed=RANDOM_STATE + 2,
    )

    print("\n[INFO] BAPM-R selected features:")
    for f in selected_features:
        print(" -", f)

    # -----------------------------------------------------
    # 4) SAME LIGHTGBM
    # -----------------------------------------------------
    model = build_model()

    print("\n[INFO] Training BAPM-R V3 FAIR STRESS V3 LightGBM...")
    start = time.perf_counter()
    model.fit(X_fit_bapm, y_fit)
    training_seconds = time.perf_counter() - start

    # -----------------------------------------------------
    # 5) SAME THRESHOLD POLICY — VALIDATION ONLY
    # -----------------------------------------------------
    val_prob = model.predict_proba(X_val_bapm)[:, 1]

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
    # 6A) CLEAN LOCKED TEST
    # -----------------------------------------------------
    if RUN_CLEAN:
        prob_clean = model.predict_proba(
            X_test_bapm_clean
        )[:, 1]

        clean_metrics = calculate_metrics(
            y_test,
            prob_clean,
            best_threshold,
        )

        results.append({
            "Dataset": "Edge-IIoTset",
            "Method": "BAPM-R V3 + LightGBM",
            "Test": "Clean",
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": best_threshold,
            **clean_metrics,
            "Training_seconds": training_seconds,
            "Rows": len(X_test_bapm_clean),
            "Features": X_test_bapm_clean.shape[1],
            "Random_state": RANDOM_STATE,
        })

    # -----------------------------------------------------
    # 6B) FAIR STRESS V3 — 3 FIXED SEVERITY LEVELS
    # -----------------------------------------------------
    stress_audit_rows = []

    for level_name, level_cfg in STRESS_LEVELS.items():
        X_test_stress_base, audit = apply_fair_stress_v3(
            X_test_sanitized,
            continuous_cols,
            discrete_cols,
            stress_categorical_cols,
            discrete_pools,
            categorical_pools,
            level_name,
            level_cfg,
        )

        X_test_bapm_stress = transform_bapm_representation(
            X_test_stress_base,
            selected_features,
            stability_seed=RANDOM_STATE + audit["Seed"],
        )

        prob_stress = model.predict_proba(
            X_test_bapm_stress
        )[:, 1]

        stress_metrics = calculate_metrics(
            y_test,
            prob_stress,
            best_threshold,
        )

        results.append({
            "Dataset": "Edge-IIoTset",
            "Method": "BAPM-R V3 + LightGBM",
            "Test": f"Stress_{level_name}",
            "Mode": "fair_stress_v3_binary_tuned",
            "Threshold": best_threshold,
            **stress_metrics,
            "Training_seconds": training_seconds,
            "Rows": len(X_test_bapm_stress),
            "Features": X_test_bapm_stress.shape[1],
            "Random_state": RANDOM_STATE,
            "Continuous_std": level_cfg["continuous_std"],
            "Discrete_corruption_rate": level_cfg["discrete_rate"],
            "Categorical_corruption_rate": level_cfg["categorical_rate"],
        })

        stress_audit_rows.append(audit)

    results_df = pd.DataFrame(results)

    # -----------------------------------------------------
    # 7) SAVE
    # -----------------------------------------------------
    results_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_results_FAIR_STRESS_V3.csv"
    )
    score_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_feature_scores_FAIR_STRESS_V3.csv"
    )
    selected_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_selected_features_FAIR_STRESS_V3.csv"
    )
    threshold_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_threshold_tuning_FAIR_STRESS_V3.csv"
    )
    importance_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_feature_importance_FAIR_STRESS_V3.csv"
    )
    manifest_file = (
        FAIR_DIR
        / "edgeiiot_bapmr_v3_manifest_FAIR_STRESS_V3.json"
    )

    results_df.to_csv(results_file, index=False)
    stress_audit_file = FAIR_DIR / "edgeiiot_bapmr_v3_stress_audit_FAIR_STRESS_V3.csv"
    pd.DataFrame(stress_audit_rows).to_csv(stress_audit_file, index=False)
    score_df.to_csv(score_file, index=False)
    threshold_df.to_csv(threshold_file, index=False)

    selected_df = pd.DataFrame({
        "Rank": np.arange(1, len(selected_features) + 1),
        "Feature": selected_features,
        "FeatureGroup": [
            classify_feature_group(f)
            for f in selected_features
        ],
    })
    selected_df.to_csv(selected_file, index=False)

    importance_df = pd.DataFrame({
        "Feature": X_fit_bapm.columns,
        "Importance": model.feature_importances_,
    }).sort_values(
        "Importance",
        ascending=False,
    )
    importance_df.to_csv(
        importance_file,
        index=False,
    )

    manifest = {
        "experiment": (
            "Edge-IIoTset BAPM-R V3 FAIR STRESS V3"
        ),
        "standalone": True,
        "old_bapm_script_imported": False,
        "old_bapm_output_used": False,
        "train_input": str(TRAIN_FILE),
        "test_input": str(TEST_FILE),
        "random_state": RANDOM_STATE,
        "validation_size_within_common_train": VALID_SIZE,
        "fit_rows": int(len(X_fit_bapm)),
        "validation_rows": int(len(X_val_bapm)),
        "locked_test_rows": int(len(X_test_bapm_clean)),
        "common_input_feature_count": int(
            X_fit_sanitized.shape[1]
        ),
        "bapm_selected_feature_count": int(
            len(selected_features)
        ),
        "numeric_columns_before_encoding": len(
            numeric_cols
        ),
        "categorical_columns_before_encoding": len(
            categorical_cols
        ),
        "common_preprocessing_fit_scope": (
            "Fit subset only"
        ),
        "bapm_scoring_and_selection_fit_scope": (
            "Fit subset only"
        ),
        "bapm_settings": {
            "n_perturb": N_PERTURB,
            "perturb_noise_std": (
                BAPM_PERTURB_NOISE_STD
            ),
            "top_k": TOP_K_FEATURES,
            "derived_features_available": derived_names,
            "selected_features": selected_features,
        },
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
        "fairness_statement": (
            "Uses the same FAIR input, Fit/Validation split, "
            "common preprocessing policy, LightGBM parameters, "
            "threshold policy, locked Test and evaluation noise "
            "level as Baseline FAIR STRESS V3. BAPM scoring/selection "
            "is learned from Fit only."
        ),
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

    print("\n" + "=" * 82)
    print("BAPM-R V3 FAIR STRESS V3 COMPLETE")
    print("=" * 82)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    for path in (
        results_file,
        score_file,
        selected_file,
        threshold_file,
        importance_file,
        manifest_file,
    ):
        print(path)


if __name__ == "__main__":
    main()
