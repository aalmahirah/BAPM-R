# -*- coding: utf-8 -*-
"""Non-destructive Edge-IIoTset BAPM-R V3 ablation runner.

Run with --variant A0 ... A6. All legacy scripts, input CSVs and results
are read-only from this runner's perspective. Output directories are exclusive.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
import hashlib

ROOT = Path(r'D:\BAPM_Research_Framework_RC')
CODE_DIR = ROOT / 'RC1_ABLATION_NEW' / '01_Edge_IIoTset' / 'Code'
RESULTS_DIR = ROOT / 'RC1_ABLATION_NEW' / '01_Edge_IIoTset' / 'Results'
AUDIT_DIR = ROOT / 'RC1_ABLATION_NEW' / '01_Edge_IIoTset' / 'Audit'
SOURCE = CODE_DIR / 'edge_bapmr_ablation_working_copy.py'
INPUT_DIR = ROOT / '07_Results' / 'Edge-IIoTset' / 'Fair_Comparison'
TRAIN = INPUT_DIR / 'edgeiiot_fair_train_prepared.csv'
TEST = INPUT_DIR / 'edgeiiot_fair_test_prepared.csv'
VARIANTS = {
    'A0': 'Full BAPM-R V3 (unchanged algorithm)',
    'A1': 'Without derived behavioral features',
    'A2': 'Without sample-level perturbation stability features',
    'A3': 'Without stability contribution in refinement score',
    'A4': 'Without mutual information contribution in refinement score',
    'A5': 'Without quotas or mandatory group minima; global top-35',
    'A6': 'Mutual-information-only ranking; global top-35',
}

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def load_source(path):
    spec = importlib.util.spec_from_file_location('edge_bapmr_reference_for_ablation', str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def install_ablation(m, variant):
    if variant == 'A1':
        def no_derived(x):
            return x.copy(), []
        m.add_behavior_features = no_derived
    elif variant == 'A2':
        original = m.compute_stability_features
        def no_sample_stability(*args, **kwargs):
            sample, feature_volatility = original(*args, **kwargs)
            return sample.iloc[:, 0:0].copy(), feature_volatility
        m.compute_stability_features = no_sample_stability
        m.MIN_STABILITY_FEATURES = 0
    elif variant in ('A3', 'A4', 'A6'):
        original = m.score_features_v3
        def rescored(x, y, volatility):
            df = original(x, y, volatility).copy()
            if variant == 'A3':
                df['RefinementScore'] -= 0.55 * df['Stability_norm']
            elif variant == 'A4':
                df['RefinementScore'] -= 0.35 * df['MI_norm']
            else:
                df['RefinementScore'] = df['MI_norm']
            return df.sort_values('RefinementScore', ascending=False, kind='stable').reset_index(drop=True)
        m.score_features_v3 = rescored
    if variant in ('A5', 'A6'):
        def global_top_k(score_df, total_top_k=None, quotas=None):
            k = m.TOP_K_FEATURES if total_top_k is None else total_top_k
            return score_df.head(k)['Feature'].tolist()
        m.quota_select_features_v3 = global_top_k

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--run-id', default=None, help='Unique folder suffix; default UTC timestamp')
    args = parser.parse_args()
    for path in (SOURCE, TRAIN, TEST):
        if not path.is_file():
            parser.error('Required file not found: ' + str(path))
    run_id = args.run_id or datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    if not run_id.replace('_', '').replace('-', '').isalnum():
        parser.error('--run-id must contain only letters, numbers, _ or -')
    # Exclusive directory creation refuses to overwrite prior results.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f'{args.variant}_{run_id}'
    output.mkdir(exist_ok=False)
    before = {str(p): sha256(p) for p in (SOURCE, TRAIN, TEST)}
    audit = {
        'variant': args.variant,
        'description': VARIANTS[args.variant],
        'source': str(SOURCE),
        'inputs': [str(TRAIN), str(TEST)],
        'output': str(output),
        'input_sha256_before': before,
        'design_note': 'One-factor ablation except A6 (MI-only alternative ranking); A0 uses original functions.',
    }
    (output / 'ablation_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    m = load_source(SOURCE)
    m.FAIR_DIR = output
    m.TRAIN_FILE = TRAIN
    m.TEST_FILE = TEST
    install_ablation(m, args.variant)
    try:
        m.main()
    finally:
        after = {str(p): sha256(p) for p in (SOURCE, TRAIN, TEST)}
        audit['input_sha256_after'] = after
        audit['source_and_inputs_unchanged'] = before == after
        (output / 'ablation_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
        if before != after:
            raise RuntimeError('Unexpected change to source or inputs detected; inspect immediately')
    print('\n[SAFE] Results saved exclusively to:', output)

if __name__ == '__main__':
    main()
