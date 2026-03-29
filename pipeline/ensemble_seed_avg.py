"""
Ensemble: Seed averaging + d8 blend.
Runs locally (no GPU needed). Generates 2 submissions:
  1. seed_avg_3x_d6: average of 3 seeds (42, 123, 456) depth=6
  2. blend_4models: average of 3x d6 seeds + 1x d8
"""
import os
import numpy as np
import pandas as pd

if '__file__' in dir():
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    ROOT = os.getcwd()
os.chdir(ROOT)

INSURERS = list('ABCDEFGHIJK')
PRICE_COLS = [f'Insurer_{x}_price' for x in INSURERS]
PRED_DIR = os.path.join('models', 'predictions')
SUB_DIR = 'submissions'

# ---------------------------------------------
# LOAD ALL TEST PREDICTIONS
# ---------------------------------------------
print("Loading test predictions...")

models = {
    's42':  ('catboost_ts5k_test2.csv',      'catboost_ts5k_test3.csv'),
    's123': ('catboost_ts5k_s123_test2.csv',  'catboost_ts5k_s123_test3.csv'),
    's456': ('catboost_ts5k_s456_test2.csv',  'catboost_ts5k_s456_test3.csv'),
    'd8':   ('catboost_tsd8_test2.csv',       'catboost_tsd8_test3.csv'),
}

preds = {}
for name, (t2_file, t3_file) in models.items():
    t2 = pd.read_csv(os.path.join(PRED_DIR, t2_file))
    t3 = pd.read_csv(os.path.join(PRED_DIR, t3_file))
    preds[name] = {'test2': t2, 'test3': t3}
    print(f"  {name}: test2={t2.shape}, test3={t3.shape}")

# Load quote_ids from any submission file
ref_sub2 = pd.read_csv(os.path.join(SUB_DIR, 'catboost_ts5k_submission_block2.csv'), sep=';')
ref_sub3 = pd.read_csv(os.path.join(SUB_DIR, 'catboost_ts5k_submission_block3.csv'), sep=';')
test2_ids = ref_sub2['quote_id'].values
test3_ids = ref_sub3['quote_id'].values

# ---------------------------------------------
# ENSEMBLE 1: Seed average (3x d6)
# ---------------------------------------------
print("\n" + "=" * 70)
print("ENSEMBLE 1: Seed average (3 seeds x depth=6)")
print("=" * 70)

seed_names = ['s42', 's123', 's456']

for block, ids, label in [('test2', test2_ids, 'block2'), ('test3', test3_ids, 'block3')]:
    sub = pd.DataFrame()
    sub['quote_id'] = ids
    for col in PRICE_COLS:
        avg = np.mean([preds[s][block][col].values for s in seed_names], axis=0)
        sub[col] = (avg * 100).astype(int) / 100  # truncate to 2 decimals

    sub_path = os.path.join(SUB_DIR, f'seed_avg_3x_d6_submission_{label}.csv')
    sub.to_csv(sub_path, sep=';', index=False)

    expected_cols = ['quote_id'] + PRICE_COLS
    assert list(sub.columns) == expected_cols, f"Column mismatch"
    assert sub.drop('quote_id', axis=1).isnull().sum().sum() == 0, "Contains NaN!"
    print(f"Saved: {sub_path} ({sub.shape[0]} rows, verified OK)")
    for col in PRICE_COLS[:3]:
        print(f"  {col}: [{sub[col].min():.2f}, {sub[col].max():.2f}], mean={sub[col].mean():.2f}")

# ---------------------------------------------
# ENSEMBLE 2: 4-model blend (3x d6 + d8)
# ---------------------------------------------
print("\n" + "=" * 70)
print("ENSEMBLE 2: 4-model blend (3x d6 seeds + 1x d8)")
print("=" * 70)

all_names = ['s42', 's123', 's456', 'd8']

for block, ids, label in [('test2', test2_ids, 'block2'), ('test3', test3_ids, 'block3')]:
    sub = pd.DataFrame()
    sub['quote_id'] = ids
    for col in PRICE_COLS:
        avg = np.mean([preds[s][block][col].values for s in all_names], axis=0)
        sub[col] = (avg * 100).astype(int) / 100  # truncate to 2 decimals

    sub_path = os.path.join(SUB_DIR, f'blend_4models_submission_{label}.csv')
    sub.to_csv(sub_path, sep=';', index=False)

    expected_cols = ['quote_id'] + PRICE_COLS
    assert list(sub.columns) == expected_cols, f"Column mismatch"
    assert sub.drop('quote_id', axis=1).isnull().sum().sum() == 0, "Contains NaN!"
    print(f"Saved: {sub_path} ({sub.shape[0]} rows, verified OK)")
    for col in PRICE_COLS[:3]:
        print(f"  {col}: [{sub[col].min():.2f}, {sub[col].max():.2f}], mean={sub[col].mean():.2f}")

print("\n" + "=" * 70)
print("DONE. Submissions ready:")
print(f"  1. seed_avg_3x_d6  — 3 seeds, depth=6 (safest)")
print(f"  2. blend_4models   — 3 seeds d6 + 1x d8 (more diversity)")
print("=" * 70)
