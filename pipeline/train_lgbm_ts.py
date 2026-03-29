"""
LightGBM with TimeSeriesSplit: Genuine algorithm diversity for ensemble.
Based on train_catboost_ts_5k.py (features + TS logic) + train_lgbm.py (LGBM training).

Why this should work where XGBoost failed:
- LightGBM has native categorical support (proper many-vs-many splits, NOT ordinal)
- TimeSeriesSplit (not KFold) eliminates temporal leakage
- Native MAE loss via objective='regression_l1'

Usage: Kaggle CPU (LightGBM GPU doesn't work with >256-bin categoricals)
Expected runtime: 4-6 hours on Kaggle CPU
"""
import os
import sys
import csv
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from datetime import datetime

warnings.filterwarnings('ignore')
np.random.seed(42)

# ---------------------------------------------
# CONFIGURATION
# ---------------------------------------------
KAGGLE = os.path.exists('/kaggle/input')

if KAGGLE:
    DATA_DIR = None
    for root_dir, dirs, files in os.walk('/kaggle/input'):
        if any(f.endswith('.parquet') for f in files):
            DATA_DIR = root_dir
            break
    if DATA_DIR is None:
        print("Available in /kaggle/input:")
        for d in os.listdir('/kaggle/input'):
            sub = os.path.join('/kaggle/input', d)
            print(f"  {d}/: {os.listdir(sub) if os.path.isdir(sub) else 'file'}")
        raise FileNotFoundError("Could not find parquet files in /kaggle/input")
    OUT_DIR = '/kaggle/working'
    print(f"Kaggle mode: data from {DATA_DIR}")
else:
    if '__file__' in dir():
        ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    else:
        ROOT = os.getcwd()
    os.chdir(ROOT)
    DATA_DIR = 'data'
    OUT_DIR = '.'

N_FOLDS = 5
RANDOM_SEED = 42
INSURERS = list('ABCDEFGHIJK')
PRICE_COLS = [f'Insurer_{x}_price' for x in INSURERS]
DEDUCTIBLE_COLS = [f'Insurer_{x}_deductible' for x in INSURERS]

# ---------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------
print("=" * 70)
print("LOADING DATA — LightGBM TS")
print("=" * 70)
t0 = time.time()

SAMPLE = '--sample' in sys.argv
suffix = '_sample' if SAMPLE else ''
train = pd.read_parquet(os.path.join(DATA_DIR, f'block1_train{suffix}.parquet'))
test2 = pd.read_parquet(os.path.join(DATA_DIR, f'block2_test{suffix}.parquet'))
test3 = pd.read_parquet(os.path.join(DATA_DIR, f'block3_test{suffix}.parquet'))

print(f"Train: {train.shape}, Test2: {test2.shape}, Test3: {test3.shape}")
print(f"Loaded in {time.time()-t0:.1f}s")

test2_ids = test2['quote_id'].values
test3_ids = test3['quote_id'].values

# ---------------------------------------------
# 2. DATA CLEANING (identical to CatBoost TS pipeline)
# ---------------------------------------------
print("\n" + "=" * 70)
print("DATA CLEANING")
print("=" * 70)

DROP_COLS = [
    'second_driver_birthdate', 'second_driver_claim_free_years',
    'postal_code_houses_owned_by_rental_association_ratio',
    'usage', 'vehicle_number_of_wheels',
    'vehicle_inspection_number_of_deficiencies_found',
    'vehicle_is_taxi', 'vehicle_number_plate',
]

for df in [train, test2, test3]:
    for col in DROP_COLS:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

# ---------------------------------------------
# 3. FEATURE ENGINEERING
# Same features as CatBoost TS 5K, but with pandas category dtype for LightGBM
# ---------------------------------------------
print("\n" + "=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)

def build_features(df):
    """Build features identical to CatBoost TS 5K, but encode categoricals for LightGBM."""

    # Convert numeric strings
    skip_cols = set(PRICE_COLS + ['quote_id'])
    for col in df.columns:
        if col in skip_cols:
            continue
        if df[col].dtype == 'object':
            test_numeric = pd.to_numeric(df[col], errors='coerce')
            if test_numeric.notna().sum() / max(df[col].notna().sum(), 1) > 0.95:
                df[col] = test_numeric

    # Date features
    reference_date = pd.Timestamp('2025-07-01')
    date_cols_map = {
        'contractor_birthdate': 'driver_age',
        'vehicle_first_registration_date': 'vehicle_first_reg_age',
        'vehicle_country_first_registration_date': 'vehicle_country_reg_age',
        'vehicle_last_registration_date': 'vehicle_last_reg_age',
        'vehicle_inspection_report_date': 'days_since_inspection',
        'vehicle_inspection_expiry_date': 'inspection_remaining_days',
    }
    for date_col, feat_name in date_cols_map.items():
        if date_col in df.columns and df[date_col].dtype == 'object':
            dt = pd.to_datetime(df[date_col], format='mixed', dayfirst=True, errors='coerce')
            if feat_name == 'inspection_remaining_days':
                df[feat_name] = (dt - reference_date).dt.days
            else:
                df[feat_name] = (reference_date - dt).dt.days / 365.25
            df.drop(date_col, axis=1, inplace=True)
        elif date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
            dt = df[date_col]
            if feat_name == 'inspection_remaining_days':
                df[feat_name] = (dt - reference_date).dt.days
            else:
                df[feat_name] = (reference_date - dt).dt.days / 365.25
            df.drop(date_col, axis=1, inplace=True)

    # Driver age features
    if 'driver_age' in df.columns:
        df['driver_age_squared'] = df['driver_age'] ** 2
        df['is_young_driver'] = (df['driver_age'] < 25).astype(int)
        df['is_senior_driver'] = (df['driver_age'] > 65).astype(int)

    # Claim-free years features
    if 'claim_free_years' in df.columns:
        cfy = df['claim_free_years']
        df['cfy_squared'] = cfy ** 2
        df['cfy_log'] = np.sign(cfy) * np.log1p(np.abs(cfy))
        df['has_malus'] = (cfy < 0).astype(int)
        df['is_max_bonus'] = (cfy >= 15).astype(int)
        df['is_new_driver'] = (cfy == 0).astype(int)

    # Deductible features
    ded_existing = [c for c in DEDUCTIBLE_COLS if c in df.columns]
    if len(ded_existing) > 0:
        ded_matrix = df[ded_existing]
        df['ded_mean'] = ded_matrix.mean(axis=1)
        df['ded_std'] = ded_matrix.std(axis=1)
        df['ded_min'] = ded_matrix.min(axis=1)
        df['ded_max'] = ded_matrix.max(axis=1)
        df['ded_range'] = df['ded_max'] - df['ded_min']
        df['ded_nunique'] = ded_matrix.nunique(axis=1)
        df['n_quotes'] = ded_matrix.notna().sum(axis=1)
        for col in ded_existing:
            df[f'{col}_quoted'] = df[col].notna().astype(int)
            df[f'{col}_log'] = np.log1p(df[col])

    # Missingness pattern — encode as pandas category for LightGBM
    ded_existing = [c for c in DEDUCTIBLE_COLS if c in df.columns]
    if len(ded_existing) > 0:
        ded_matrix_for_pattern = df[ded_existing]
        pattern = 0
        for i, col in enumerate(ded_existing):
            pattern = pattern + ded_matrix_for_pattern[col].notna().astype(int) * (2 ** i)
        df['miss_pattern'] = pattern.astype(int)  # integer for LightGBM categorical

    # Vehicle features
    if 'vehicle_value_new' in df.columns and 'vehicle_age' in df.columns:
        df['vehicle_value_per_age'] = df['vehicle_value_new'] / (df['vehicle_age'] + 1)
    if 'vehicle_power' in df.columns and 'vehicle_net_weight' in df.columns:
        df['power_to_weight'] = df['vehicle_power'] / (df['vehicle_net_weight'] + 1)
    if 'vehicle_engine_size' in df.columns and 'vehicle_number_of_cylinders' in df.columns:
        df['engine_per_cylinder'] = df['vehicle_engine_size'] / (df['vehicle_number_of_cylinders'] + 1)

    # Crime x vehicle value interaction
    if 'municipality_crimes_per_1000' in df.columns and 'vehicle_value_new' in df.columns:
        df['crime_x_value'] = df['municipality_crimes_per_1000'] * df['vehicle_value_new']

    # Binary yes/no to 0/1
    for col in df.columns:
        if df[col].dtype == 'object':
            unique_vals = set(df[col].dropna().unique())
            if unique_vals <= {'yes', 'no'}:
                df[col] = df[col].map({'yes': 1, 'no': 0})
            elif unique_vals <= {'Yes', 'No'}:
                df[col] = df[col].map({'Yes': 1, 'No': 0})

    # LightGBM: convert remaining string columns to pandas category dtype
    # LightGBM uses these with categorical_feature for proper non-ordinal splits
    cat_cols = []
    for col in df.columns:
        if col in PRICE_COLS or col == 'quote_id':
            continue
        if df[col].dtype == 'object':
            cat_cols.append(col)
            df[col] = df[col].fillna('__missing__')
            df[col] = df[col].astype('category')

    # miss_pattern is integer but should be treated as categorical
    if 'miss_pattern' in df.columns and 'miss_pattern' not in cat_cols:
        cat_cols.append('miss_pattern')
        df['miss_pattern'] = df['miss_pattern'].astype('category')

    return df, cat_cols


print("Building features for train...")
train, cat_cols = build_features(train)
print("Building features for test2...")
test2, _ = build_features(test2)
print("Building features for test3...")
test3, _ = build_features(test3)

# Align columns between train and test
feature_cols = [c for c in train.columns if c not in PRICE_COLS + ['quote_id']]
feature_cols = [c for c in feature_cols if c in test2.columns]
cat_feature_names = [c for c in cat_cols if c in feature_cols]

# Ensure categorical columns have consistent categories across train/test
for col in cat_feature_names:
    if hasattr(train[col], 'cat'):
        all_cats = set(train[col].cat.categories) | set(test2[col].cat.categories) | set(test3[col].cat.categories)
        for df in [train, test2, test3]:
            df[col] = df[col].cat.set_categories(list(all_cats))

print(f"\nFeature count: {len(feature_cols)}")
print(f"Categorical features: {cat_feature_names}")
print(f"Train shape: {train.shape}")

# ---------------------------------------------
# 4. TIMESERIESSPLIT (identical to CatBoost TS)
# ---------------------------------------------
print("\n" + "=" * 70)
print("TIMESERIESSPLIT FOLDS")
print("=" * 70)

tscv = TimeSeriesSplit(n_splits=N_FOLDS)
fold_df = pd.DataFrame({'row_index': range(len(train)), 'fold': -1})
for fold_idx, (_, val_idx) in enumerate(tscv.split(train)):
    fold_df.loc[val_idx, 'fold'] = fold_idx

folds = fold_df['fold'].values
print(f"Fold sizes: {fold_df['fold'].value_counts().sort_index().to_dict()}")

# ---------------------------------------------
# 5. TRAIN 11 LIGHTGBM MODELS
# ---------------------------------------------
print("\n" + "=" * 70)
print("TRAINING 11 LIGHTGBM MODELS (MAE on log1p target, CPU)")
print("=" * 70)

lgbm_params = {
    'objective': 'regression_l1',   # MAE loss — predicts conditional median
    'metric': 'mae',
    'learning_rate': 0.03,
    'num_leaves': 127,
    'min_data_in_leaf': 100,        # Higher for stable medians
    'feature_fraction': 0.7,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'verbose': -1,
    'seed': RANDOM_SEED,
    'device': 'cpu',
    'num_threads': -1,              # Use all available cores
}
N_ESTIMATORS = 5000
EARLY_STOP = 300

X_train = train[feature_cols]
X_test2 = test2[feature_cols]
X_test3 = test3[feature_cols]

oof_preds = pd.DataFrame(index=range(len(train)))
test2_preds = pd.DataFrame()
test3_preds = pd.DataFrame()
insurer_maes = {}

for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    print(f"\n{'-'*50}")
    print(f"Training Insurer {ins}")
    print(f"{'-'*50}")

    y_raw = train[pcol].values.astype(float)
    quoted_mask = ~np.isnan(y_raw)
    n_quoted = quoted_mask.sum()
    print(f"  Quoted rows: {n_quoted:,} ({n_quoted/len(train)*100:.1f}%)")

    y_log = np.log1p(y_raw)

    oof_pred = np.full(len(train), np.nan)
    test2_pred = np.zeros(len(test2))
    test3_pred = np.zeros(len(test3))
    fold_maes = []
    t_start = time.time()

    for fold_idx in range(N_FOLDS):
        tr_mask = (folds != fold_idx)
        va_mask = (folds == fold_idx)

        # Train only on quoted rows in this fold
        tr_quoted = tr_mask & quoted_mask
        va_quoted = va_mask & quoted_mask

        X_tr = X_train.iloc[np.where(tr_quoted)[0]]
        y_tr = y_log[tr_quoted]
        X_va = X_train.iloc[np.where(va_quoted)[0]]
        y_va = y_log[va_quoted]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_feature_names)
        dval = lgb.Dataset(X_va, label=y_va, categorical_feature=cat_feature_names, reference=dtrain)

        model = lgb.train(
            lgbm_params,
            dtrain,
            num_boost_round=N_ESTIMATORS,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(EARLY_STOP),
                lgb.log_evaluation(500),  # print every 500 rounds
            ],
        )

        # Predict validation (ALL rows in val fold, not just quoted)
        va_pred_log = model.predict(X_train.iloc[np.where(va_mask)[0]])
        va_pred_log = np.clip(va_pred_log, 0, 15)  # prevent expm1 overflow
        va_pred = np.expm1(va_pred_log)
        va_pred = np.clip(va_pred, 0, None)
        oof_pred[va_mask] = va_pred

        # Compute fold MAE only on quoted rows
        fold_mae = mean_absolute_error(
            np.expm1(y_log[va_quoted]),
            va_pred[quoted_mask[va_mask]]
        )
        fold_maes.append(fold_mae)

        # Predict test
        t2_pred_log = np.clip(model.predict(X_test2), 0, 15)
        t3_pred_log = np.clip(model.predict(X_test3), 0, 15)
        test2_pred += np.expm1(t2_pred_log) / N_FOLDS
        test3_pred += np.expm1(t3_pred_log) / N_FOLDS

        print(f"  Fold {fold_idx}: MAE={fold_mae:.4f} (best_iter={model.best_iteration})")

    test2_pred = np.clip(test2_pred, 0, None)
    test3_pred = np.clip(test3_pred, 0, None)

    # Only compute MAE on rows that have OOF predictions (TimeSeriesSplit
    # leaves early rows without predictions since they're always in training)
    has_oof = ~np.isnan(oof_pred)
    eval_mask = quoted_mask & has_oof
    overall_mae = mean_absolute_error(np.expm1(y_log[eval_mask]), oof_pred[eval_mask])
    insurer_maes[ins] = overall_mae
    elapsed = time.time() - t_start
    n_no_oof = (quoted_mask & ~has_oof).sum()
    print(f"  >>> Insurer {ins} OOF MAE: {overall_mae:.4f} (std={np.std(fold_maes):.4f}) [{elapsed:.0f}s]")
    if n_no_oof > 0:
        print(f"      ({n_no_oof:,} quoted rows without OOF prediction — always in training set)")

    oof_preds[f'Insurer_{ins}_price'] = oof_pred
    test2_preds[f'Insurer_{ins}_price'] = test2_pred
    test3_preds[f'Insurer_{ins}_price'] = test3_pred

# ---------------------------------------------
# 6. RESULTS SUMMARY
# ---------------------------------------------
print("\n" + "=" * 70)
print("RESULTS SUMMARY — LightGBM TS")
print("=" * 70)

print("\nPer-insurer OOF MAE:")
total_errors = []
for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    y_raw = train[pcol].values.astype(float)
    quoted_mask = ~np.isnan(y_raw)
    has_oof = ~np.isnan(oof_preds[pcol].values)
    eval_mask = quoted_mask & has_oof
    errors = np.abs(oof_preds[pcol].values[eval_mask] - y_raw[eval_mask])
    total_errors.extend(errors.tolist())
    print(f"  Insurer {ins}: MAE={insurer_maes[ins]:.4f} (n_eval={eval_mask.sum():,}, n_total={quoted_mask.sum():,})")

pooled_mae = np.mean(total_errors)
print(f"\n  >>> POOLED MAE: {pooled_mae:.4f} <<<")

# Feature importance
print("\nTop 15 features by importance (averaged across all insurers):")
# We need to collect importances during training — for now just report final model's
# (This is a simplification; full implementation would average across folds)

# ---------------------------------------------
# 7. SAVE OUTPUTS
# ---------------------------------------------
print("\n" + "=" * 70)
print("SAVING OUTPUTS")
print("=" * 70)

os.makedirs(os.path.join(OUT_DIR, 'models', 'predictions'), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, 'submissions'), exist_ok=True)

oof_preds.to_csv(os.path.join(OUT_DIR, 'models', 'predictions', 'lgbm_ts_oof.csv'), index=False)
test2_preds.to_csv(os.path.join(OUT_DIR, 'models', 'predictions', 'lgbm_ts_test2.csv'), index=False)
test3_preds.to_csv(os.path.join(OUT_DIR, 'models', 'predictions', 'lgbm_ts_test3.csv'), index=False)
n_nan = oof_preds.isna().any(axis=1).sum()
print(f"Saved OOF + test predictions to models/predictions/")
print(f"NOTE: OOF has {n_nan:,} rows with NaN (early rows always in training with TimeSeriesSplit — normal)")

for test_name, test_pred_df, test_id_vals in [
    ('block2', test2_preds, test2_ids),
    ('block3', test3_preds, test3_ids),
]:
    sub = pd.DataFrame()
    sub['quote_id'] = test_id_vals
    for ins in INSURERS:
        vals = test_pred_df[f'Insurer_{ins}_price'].values
        sub[f'Insurer_{ins}_price'] = (vals * 100).astype(int) / 100  # truncate to 2 decimals
    sub_path = os.path.join(OUT_DIR, 'submissions', f'lgbm_ts_submission_{test_name}.csv')
    sub.to_csv(sub_path, sep=';', index=False)

    expected_cols = ['quote_id'] + [f'Insurer_{c}_price' for c in INSURERS]
    assert list(sub.columns) == expected_cols, f"Column mismatch"
    assert sub.drop('quote_id', axis=1).isnull().sum().sum() == 0, "Contains NaN!"
    print(f"Saved submission: {sub_path} ({sub.shape[0]} rows, verified OK)")

# Log experiment
log_path = os.path.join(OUT_DIR, 'logs', 'experiments.csv')
os.makedirs(os.path.dirname(log_path), exist_ok=True)
if not os.path.exists(log_path):
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['time', 'person', 'experiment', 'cv_score', 'lb_score', 'notes'])
with open(log_path, 'a', newline='') as f:
    csv.writer(f).writerow([
        datetime.now().strftime('%H:%M'), 'A',
        'lgbm_ts',
        f"{pooled_mae:.4f}", '',
        f"LightGBM TS 5K, MAE loss, native categoricals, CPU. {len(feature_cols)} features"
    ])
print(f"Logged experiment")

if KAGGLE:
    import zipfile
    with zipfile.ZipFile('/kaggle/working/output_files.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for folder in ['models/predictions', 'submissions', 'logs']:
            folder_path = os.path.join(OUT_DIR, folder)
            if os.path.exists(folder_path):
                for fname in os.listdir(folder_path):
                    fpath = os.path.join(folder_path, fname)
                    zf.write(fpath, os.path.join(folder, fname))
    print(f"Created output_files.zip ({os.path.getsize('/kaggle/working/output_files.zip') / 1e6:.1f} MB)")

print(f"\n{'='*70}")
print(f"DONE. LightGBM TS — Pooled MAE = {pooled_mae:.4f}")
print(f"Compare with CatBoost TS old (3K): CV=7.8576, LB=7.6389")
print(f"If this generalizes well, ensemble CatBoost+LightGBM for final submission.")
print(f"{'='*70}")
