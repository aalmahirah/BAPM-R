
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent

TRAIN = ROOT / "edgeiiot_fair_train_prepared.csv"
TEST = ROOT / "edgeiiot_fair_test_prepared.csv"

train = pd.read_csv(TRAIN, low_memory=False)
test = pd.read_csv(TEST, low_memory=False)

assert "label" in train.columns
assert list(train.columns) == list(test.columns), \
    "Train/Test columns differ"

features = [c for c in train.columns if c != "label"]

# Combine datasets without changing original files.
train["_split"] = "train"
test["_split"] = "test"

data = pd.concat([train, test], ignore_index=True)

# Exact feature-row hashing using pandas.
# Hash matches are verified below using full feature equality.
data["_hash"] = pd.util.hash_pandas_object(
    data[features], index=False
).to_numpy()

def identical_features(a, b):
    return a[features].equals(b[features])

# Verify possible cross-split matches.
cross_matches = 0
cross_conflicts = 0

for _, group in data.groupby("_hash", sort=False):
    if group["_split"].nunique() < 2:
        continue

    train_group = group[group["_split"] == "train"]
    test_group = group[group["_split"] == "test"]

    for _, t in test_group.iterrows():
        for _, r in train_group.iterrows():
            if all(
                (pd.isna(t[c]) and pd.isna(r[c]))
                or t[c] == r[c]
                for c in features
            ):
                cross_matches += 1
                if t["label"] != r["label"]:
                    cross_conflicts += 1

# Feature duplicates, ignoring labels.
train_feature_duplicates = int(
    train.duplicated(subset=features).sum()
)
test_feature_duplicates = int(
    test.duplicated(subset=features).sum()
)

# Conflicting labels for identical feature rows.
conflicting_groups = 0
for _, group in data.groupby("_hash", sort=False):
    if group["label"].nunique() > 1:
        conflicting_groups += 1

report = {
    "train_rows": len(train),
    "test_rows": len(test),
    "feature_count": len(features),
    "train_feature_duplicates": train_feature_duplicates,
    "test_feature_duplicates": test_feature_duplicates,
    "cross_split_matching_pairs": cross_matches,
    "cross_split_conflicting_pairs": cross_conflicts,
    "hash_groups_with_conflicting_labels": conflicting_groups,
    "train_labels": train["label"].value_counts().to_dict(),
    "test_labels": test["label"].value_counts().to_dict(),
    "train_missing_cells": int(
        train[features].isna().sum().sum()
    ),
    "test_missing_cells": int(
        test[features].isna().sum().sum()
    )
}

output = ROOT / "edge_fair_integrity_audit.json"
output.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8"
)

print(json.dumps(report, indent=2, default=str))
print("\nSaved:", output)
