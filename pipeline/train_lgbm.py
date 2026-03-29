"""
Phase 2: Baseline LightGBM Pipeline
Trains 11 separate LightGBM models (one per insurer) with MAE loss on log1p(price).
Produces: folds.csv, OOF predictions, test predictions, submission file.

Usage:
  Local:  python pipeline/train_lgbm.py
  Kaggle: Copy this script into a Kaggle notebook. Change DATA_DIR and OUT_DIR.
"""
import os
import sys
import csv
import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from datetime import datetime

warnings.filterwarnings('ignore')
np.random.seed(42)

# ---------------------------------------------
# CONFIGURATION — change these for Kaggle
# ---------------------------------------------
KAGGLE = os.path.exists('/kaggle/input')
SAMPLE = '--sample' in sys.argv  # Use sample data for quick local testing
FAST = '--fast' in sys.argv or False  # Set to True for quick feature testing (~15-20 min)
# To test a single insurer quickly, set: ONLY_INSURER = 'A'
ONLY_INSURER = None  # Set to 'A' to train only Insurer A for fast feedback

if KAGGLE:
    # Find the dataset directory containing parquet files
    DATA_DIR = None
    for root_dir, dirs, files in os.walk('/kaggle/input'):
        if any(f.endswith('.parquet') for f in files):
            DATA_DIR = root_dir
            break
    if DATA_DIR is None:
        # Fallback: list what's available and fail with helpful message
        print("Available in /kaggle/input:")
        for d in os.listdir('/kaggle/input'):
            sub = os.path.join('/kaggle/input', d)
            print(f"  {d}/: {os.listdir(sub) if os.path.isdir(sub) else 'file'}")
        raise FileNotFoundError("Could not find parquet files in /kaggle/input")
    OUT_DIR = '/kaggle/working'
    print(f"Kaggle mode: data from {DATA_DIR}")
else:
    # Resolve repo root from script location or cwd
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
print("LOADING DATA")
print("=" * 70)
t0 = time.time()

suffix = '_sample' if SAMPLE else ''
train = pd.read_parquet(os.path.join(DATA_DIR, f'block1_train{suffix}.parquet'))
test2 = pd.read_parquet(os.path.join(DATA_DIR, f'block2_test{suffix}.parquet'))
test3 = pd.read_parquet(os.path.join(DATA_DIR, f'block3_test{suffix}.parquet'))

print(f"Train: {train.shape}, Test2: {test2.shape}, Test3: {test3.shape}")
print(f"Loaded in {time.time()-t0:.1f}s")

# Save quote_ids for submission
test2_ids = train['quote_id'].values if False else test2['quote_id'].values  # for test2 submission
test3_ids = test3['quote_id'].values

# ---------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------
print("\n" + "=" * 70)
print("DATA CLEANING")
print("=" * 70)

# Columns to drop (zero information)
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
# ---------------------------------------------
print("\n" + "=" * 70)
print("FEATURE ENGINEERING")
print("=" * 70)

def build_features(df, is_train=False):
    """Build all features for a dataframe. Works on both train and test."""

    # --- Convert numeric strings ---
    # Identify columns that should be numeric
    skip_cols = set(PRICE_COLS + ['quote_id'])
    for col in df.columns:
        if col in skip_cols:
            continue
        if df[col].dtype == 'object':
            test_numeric = pd.to_numeric(df[col], errors='coerce')
            if test_numeric.notna().sum() / max(df[col].notna().sum(), 1) > 0.95:
                df[col] = test_numeric

    # --- Date features ---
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

    # Driver age derived features
    if 'driver_age' in df.columns:
        df['driver_age_squared'] = df['driver_age'] ** 2
        df['is_young_driver'] = (df['driver_age'] < 25).astype(int)
        df['is_senior_driver'] = (df['driver_age'] > 65).astype(int)

    # --- Claim-free years (bonus-malus) features ---
    if 'claim_free_years' in df.columns:
        cfy = df['claim_free_years']
        df['cfy_squared'] = cfy ** 2
        df['cfy_log'] = np.sign(cfy) * np.log1p(np.abs(cfy))
        df['has_malus'] = (cfy < 0).astype(int)
        df['is_max_bonus'] = (cfy >= 15).astype(int)
        df['is_new_driver'] = (cfy == 0).astype(int)

    # --- Deductible features ---
    ded_existing = [c for c in DEDUCTIBLE_COLS if c in df.columns]
    if len(ded_existing) > 0:
        ded_matrix = df[ded_existing]
        df['ded_mean'] = ded_matrix.mean(axis=1)
        df['ded_std'] = ded_matrix.std(axis=1)
        df['ded_min'] = ded_matrix.min(axis=1)
        df['ded_max'] = ded_matrix.max(axis=1)
        df['ded_range'] = df['ded_max'] - df['ded_min']
        df['ded_nunique'] = ded_matrix.nunique(axis=1)

        # Quote indicators (from deductible presence)
        df['n_quotes'] = ded_matrix.notna().sum(axis=1)
        for col in ded_existing:
            df[f'{col}_quoted'] = df[col].notna().astype(int)
            df[f'{col}_log'] = np.log1p(df[col])

    # --- Vehicle features ---
    if 'vehicle_value_new' in df.columns and 'vehicle_age' in df.columns:
        df['vehicle_value_per_age'] = df['vehicle_value_new'] / (df['vehicle_age'] + 1)
    if 'vehicle_power' in df.columns and 'vehicle_net_weight' in df.columns:
        df['power_to_weight'] = df['vehicle_power'] / (df['vehicle_net_weight'] + 1)
    if 'vehicle_engine_size' in df.columns and 'vehicle_number_of_cylinders' in df.columns:
        df['engine_per_cylinder'] = df['vehicle_engine_size'] / (df['vehicle_number_of_cylinders'] + 1)

    # --- Binary columns: convert yes/no to 0/1 ---
    for col in df.columns:
        if df[col].dtype == 'object':
            unique_vals = set(df[col].dropna().unique())
            if unique_vals <= {'yes', 'no'}:
                df[col] = df[col].map({'yes': 1, 'no': 0})
            elif unique_vals <= {'Yes', 'No'}:
                df[col] = df[col].map({'Yes': 1, 'No': 0})

    # --- Categorical encoding for LightGBM ---
    # Label-encode remaining string columns
    cat_cols = []
    for col in df.columns:
        if col in PRICE_COLS or col == 'quote_id':
            continue
        if df[col].dtype == 'object':
            cat_cols.append(col)
            df[col] = df[col].fillna('__missing__')
            df[col] = df[col].astype('category')

    return df, cat_cols


# Apply feature engineering
print("Building features for train...")
train, cat_cols = build_features(train, is_train=True)
print("Building features for test2...")
test2, _ = build_features(test2)
print("Building features for test3...")
test3, _ = build_features(test3)

# Align columns between train and test
feature_cols = [c for c in train.columns if c not in PRICE_COLS + ['quote_id']]
# Only keep features that exist in test
feature_cols = [c for c in feature_cols if c in test2.columns]
cat_feature_names = [c for c in cat_cols if c in feature_cols]

print(f"\nFeature count: {len(feature_cols)}")
print(f"Categorical features: {cat_feature_names}")
print(f"Train shape: {train.shape}")

# ---------------------------------------------
# 4. CREATE FOLD ASSIGNMENTS
# ---------------------------------------------
print("\n" + "=" * 70)
print("CREATING FOLD ASSIGNMENTS")
print("=" * 70)

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
fold_df = pd.DataFrame({'row_index': range(len(train)), 'fold': -1})
for fold_idx, (_, val_idx) in enumerate(kf.split(train)):
    fold_df.loc[val_idx, 'fold'] = fold_idx

folds_path = os.path.join(OUT_DIR, 'folds.csv')
fold_df.to_csv(folds_path, index=False)
print(f"Saved folds to {folds_path}")
print(f"Fold distribution: {fold_df['fold'].value_counts().sort_index().to_dict()}")

folds = fold_df['fold'].values

# ---------------------------------------------
# 5. TRAIN 11 LGBM MODELS
# ---------------------------------------------
print("\n" + "=" * 70)
print("TRAINING 11 LIGHTGBM MODELS (MAE on log1p target)")
print("=" * 70)

if FAST:
    print("*** FAST MODE — reduced iterations for quick feature testing ***")
    lgbm_params = {
        'objective': 'regression_l1',
        'metric': 'mae',
        'learning_rate': 0.1,
        'num_leaves': 63,
        'min_data_in_leaf': 100,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'verbose': -1,
        'seed': RANDOM_SEED,
        'device': 'cpu',
    }
    N_ESTIMATORS = 1500
    EARLY_STOP = 50
else:
    lgbm_params = {
        'objective': 'regression_l1',
        'metric': 'mae',
        'learning_rate': 0.03,
        'num_leaves': 127,
        'min_data_in_leaf': 100,
        'feature_fraction': 0.7,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'verbose': -1,
        'seed': RANDOM_SEED,
        'device': 'cpu',
    }
    N_ESTIMATORS = 5000
    EARLY_STOP = 200

X_train = train[feature_cols]
X_test2 = test2[feature_cols]
X_test3 = test3[feature_cols]

# Store all predictions
oof_preds = pd.DataFrame(index=range(len(train)))
test2_preds = pd.DataFrame()
test3_preds = pd.DataFrame()
insurer_maes = {}
feature_importances = {}

train_insurers = [ONLY_INSURER] if ONLY_INSURER else INSURERS
if ONLY_INSURER:
    print(f"*** SINGLE INSURER MODE — training only Insurer {ONLY_INSURER} ***")

for ins in train_insurers:
    pcol = f'Insurer_{ins}_price'
    print(f"\n{'-'*50}")
    print(f"Training Insurer {ins}")
    print(f"{'-'*50}")

    # Get target — only rows where this insurer quoted
    y_raw = train[pcol].values.astype(float)
    quoted_mask = ~np.isnan(y_raw)
    n_quoted = quoted_mask.sum()
    print(f"  Quoted rows: {n_quoted:,} ({n_quoted/len(train)*100:.1f}%)")

    # Log-transform target
    y_log = np.log1p(y_raw)

    oof_pred = np.full(len(train), np.nan)
    test2_pred = np.zeros(len(test2))
    test3_pred = np.zeros(len(test3))
    fold_maes = []
    fold_importances = np.zeros(len(feature_cols))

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
                lgb.log_evaluation(0),  # silent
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

        fold_importances += model.feature_importance(importance_type='gain')

        print(f"  Fold {fold_idx}: MAE={fold_mae:.4f} (best_iter={model.best_iteration})")

    # Clip test predictions
    test2_pred = np.clip(test2_pred, 0, None)
    test3_pred = np.clip(test3_pred, 0, None)

    # Overall MAE for this insurer
    overall_mae = mean_absolute_error(
        np.expm1(y_log[quoted_mask]),
        oof_pred[quoted_mask]
    )
    insurer_maes[ins] = overall_mae
    elapsed = time.time() - t_start
    print(f"  >>> Insurer {ins} OOF MAE: {overall_mae:.4f} (std={np.std(fold_maes):.4f}) [{elapsed:.0f}s]")

    # Store predictions
    oof_preds[f'Insurer_{ins}_price'] = oof_pred
    test2_preds[f'Insurer_{ins}_price'] = test2_pred
    test3_preds[f'Insurer_{ins}_price'] = test3_pred

    # Store feature importances
    feature_importances[ins] = fold_importances / N_FOLDS

# ---------------------------------------------
# 6. RESULTS SUMMARY
# ---------------------------------------------
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

# Per-insurer MAE
print("\nPer-insurer OOF MAE:")
total_errors = []
for ins in train_insurers:
    pcol = f'Insurer_{ins}_price'
    y_raw = train[pcol].values.astype(float)
    quoted_mask = ~np.isnan(y_raw)
    errors = np.abs(oof_preds[pcol].values[quoted_mask] - y_raw[quoted_mask])
    total_errors.extend(errors.tolist())
    print(f"  Insurer {ins}: MAE={insurer_maes[ins]:.4f} (n={quoted_mask.sum():,})")

# Pooled MAE (competition metric)
pooled_mae = np.mean(total_errors)
print(f"\n  >>> POOLED MAE: {pooled_mae:.4f} <<<")

# Top features per insurer
print("\nTop 10 features by importance (Insurer A):")
imp_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': feature_importances['A']
}).sort_values('importance', ascending=False)
for _, row in imp_df.head(10).iterrows():
    print(f"  {row['feature']:<50} {row['importance']:.0f}")

# ---------------------------------------------
# 7. SAVE OUTPUTS
# ---------------------------------------------
print("\n" + "=" * 70)
print("SAVING OUTPUTS")
print("=" * 70)

# Create output directories
os.makedirs(os.path.join(OUT_DIR, 'pipeline', 'predictions'), exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, 'submissions'), exist_ok=True)

# Save OOF predictions
oof_path = os.path.join(OUT_DIR, 'pipeline', 'predictions', 'lgbm_oof.csv')
oof_preds.to_csv(oof_path, index=False)
print(f"Saved OOF predictions: {oof_path}")

# Save test predictions
test2_path = os.path.join(OUT_DIR, 'pipeline', 'predictions', 'lgbm_test2.csv')
test2_preds.to_csv(test2_path, index=False)
print(f"Saved test2 predictions: {test2_path}")

test3_path = os.path.join(OUT_DIR, 'pipeline', 'predictions', 'lgbm_test3.csv')
test3_preds.to_csv(test3_path, index=False)
print(f"Saved test3 predictions: {test3_path}")

# Save submission files (semicolon separator!) — only when training all insurers
if not ONLY_INSURER:
    for test_name, test_df, test_pred_df, test_id_vals in [
        ('block2', test2, test2_preds, test2_ids),
        ('block3', test3, test3_preds, test3_ids),
    ]:
        sub = pd.DataFrame()
        sub['quote_id'] = test_id_vals
        for ins in INSURERS:
            sub[f'Insurer_{ins}_price'] = test_pred_df[f'Insurer_{ins}_price'].values

        sub_path = os.path.join(OUT_DIR, 'submissions', f'baseline_lgbm_{test_name}.csv')
        sub.to_csv(sub_path, sep=';', index=False)

        # Verify format
        expected_cols = ['quote_id'] + [f'Insurer_{c}_price' for c in INSURERS]
        assert list(sub.columns) == expected_cols, f"Column mismatch: {list(sub.columns)}"
        assert sub.drop('quote_id', axis=1).isnull().sum().sum() == 0, "Contains NaN!"
        print(f"Saved submission: {sub_path} ({sub.shape[0]} rows, verified OK)")
else:
    print("Skipping submission (single insurer mode)")

# Save feature importances for presentation
imp_all = pd.DataFrame({'feature': feature_cols})
for ins in train_insurers:
    imp_all[f'importance_{ins}'] = feature_importances[ins]
imp_all['importance_mean'] = imp_all[[f'importance_{c}' for c in INSURERS]].mean(axis=1)
imp_all = imp_all.sort_values('importance_mean', ascending=False)
imp_path = os.path.join(OUT_DIR, 'pipeline', 'predictions', 'feature_importances.csv')
imp_all.to_csv(imp_path, index=False)
print(f"Saved feature importances: {imp_path}")

# Log experiment
log_path = os.path.join(OUT_DIR, 'logs', 'experiments.csv')
os.makedirs(os.path.dirname(log_path), exist_ok=True)
if not os.path.exists(log_path):
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['time', 'person', 'experiment', 'cv_score', 'lb_score', 'notes'])
with open(log_path, 'a', newline='') as f:
    csv.writer(f).writerow([
        datetime.now().strftime('%H:%M'), 'A',
        'baseline_lgbm_log1p_mae',
        f"{pooled_mae:.4f}", '',
        f"11 LightGBM models, {len(feature_cols)} features, log1p target"
    ])
print(f"Logged experiment to {log_path}")

# Zip outputs for Kaggle download
if KAGGLE:
    import shutil
    shutil.make_archive('/kaggle/working/output_files', 'zip', '/kaggle/working')
    print("Created /kaggle/working/output_files.zip for download")

print(f"\n{'='*70}")
print(f"DONE. Pooled MAE = {pooled_mae:.4f}")
print(f"{'='*70}")
