"""Create a seed/dir-parametrised copy of an original FAIR script.
Usage: patch.py SRC DST [--aug]
Only changes: FAIR_DIR -> env RUN_DIR, RANDOM_STATE -> env SEED,
optional noise-augmentation of the FIT set before model.fit (baseline only)."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
aug = "--aug" in sys.argv
s = open(src, encoding="utf-8").read()
s = re.sub(r'^FAIR_DIR = Path\((.|\n)*?\)\n', 'import os\nFAIR_DIR = Path(os.environ["RUN_DIR"])\n', s, count=1, flags=re.M)
n0 = s.count("RANDOM_STATE = 42\n")
assert n0 == 1, n0
s = s.replace("RANDOM_STATE = 42\n", 'RANDOM_STATE = int(os.environ["SEED"])\n')
if aug:
    old = "    model.fit(X_fit, y_fit)\n"
    assert s.count(old) == 1
    new = '''    # --- NOISE AUGMENTATION (training only) ---------------------
    # One stressed copy of FIT per FAIR STRESS level, generated with
    # the same type-aware operator but seeds disjoint from the test seeds
    # and derived from RANDOM_STATE. Validation/test are untouched.
    global STRESS_SEED_BASE
    _test_base = STRESS_SEED_BASE
    _aug_X, _aug_y = [X_fit], [y_fit]
    for _lvl, _cfg in STRESS_LEVELS.items():
        if _lvl not in os.environ.get("AUG_LEVELS", "Mild,Moderate,Severe").split(","): continue
        STRESS_SEED_BASE = 900000 + 10 * RANDOM_STATE
        _Xs, _ = apply_fair_stress_v3(X_fit, continuous_cols, discrete_cols,
            stress_categorical_cols, discrete_pools, categorical_pools, _lvl, _cfg)
        _aug_X.append(_Xs); _aug_y.append(y_fit)
    STRESS_SEED_BASE = _test_base
    X_fit_aug = pd.concat(_aug_X, ignore_index=True)
    y_fit_aug = pd.concat(_aug_y, ignore_index=True)
    model.fit(X_fit_aug, y_fit_aug)
'''
    s = s.replace(old, new)
if "--aug-bapm" in sys.argv:
    old = "    model.fit(X_fit_bapm, y_fit)\n"
    assert s.count(old) == 1
    new = '''    global STRESS_SEED_BASE
    _test_base = STRESS_SEED_BASE
    _aug_X, _aug_y = [X_fit_bapm], [y_fit]
    for _j, (_lvl, _cfg) in enumerate(STRESS_LEVELS.items()):
        if _lvl not in os.environ.get("AUG_LEVELS", "Mild,Moderate,Severe").split(","): continue
        STRESS_SEED_BASE = 900000 + 10 * RANDOM_STATE
        _Xs, _ = apply_fair_stress_v3(X_fit_sanitized, continuous_cols, discrete_cols,
            stress_categorical_cols, discrete_pools, categorical_pools, _lvl, _cfg)
        _aug_X.append(transform_bapm_representation(_Xs, selected_features,
            stability_seed=700000 + 10 * RANDOM_STATE + _j)); _aug_y.append(y_fit)
    STRESS_SEED_BASE = _test_base
    model.fit(pd.concat(_aug_X, ignore_index=True), pd.concat(_aug_y, ignore_index=True))
'''
    s = s.replace(old, new)
open(dst, "w", encoding="utf-8").write(s)
print("patched", dst, "aug" if aug else "")
