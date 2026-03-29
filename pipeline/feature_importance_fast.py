"""
FAST Feature Importance Explorer
Trains CatBoost + XGBoost with 500 iterations, 1 fold only, per insurer.
Goal: get feature importance rankings FAST (~10 min on GPU), not accurate predictions.

Outputs:
  - feature_importance_catboost.csv
  - feature_importance_xgboost.csv
  - Console: top 20 features per insurer + aggregated top 30
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')
np.random.seed(42)

# ---------------------------------------------
# CONFIG
# ---------------------------------------------
KAGGLE = os.path.exists('/kaggle/input')

if KAGGLE:
    DATA_DIR = None
    for root_dir, dirs, files in os.walk('/kaggle/input'):
        if any(f.endswith('.parquet') for f in files):
            DATA_DIR = root_dir
            break
    if DATA_DIR is None:
        raise FileNotFoundError("No parquet files found")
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

INSURERS = list('ABCDEFGHIJK')
PRICE_COLS = [f'Insurer_{x}_price' for x in INSURERS]
DEDUCTIBLE_COLS = [f'Insurer_{x}_deductible' for x in INSURERS]

# ---------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------
print("=" * 70)
print("FAST FEATURE IMPORTANCE (500 iter, 1 fold)")
print("=" * 70)
t0 = time.time()

train = pd.read_parquet(os.path.join(DATA_DIR, 'block1_train.parquet'))
print(f"Train: {train.shape}, loaded in {time.time()-t0:.1f}s")

# ---------------------------------------------
# 2. CLEANING + FEATURES (same as v2)
# ---------------------------------------------
DROP_COLS = [
    'second_driver_birthdate', 'second_driver_claim_free_years',
    'postal_code_houses_owned_by_rental_association_ratio',
    'usage', 'vehicle_number_of_wheels',
    'vehicle_inspection_number_of_deficiencies_found',
    'vehicle_is_taxi', 'vehicle_number_plate',
]
for col in DROP_COLS:
    if col in train.columns:
        train.drop(col, axis=1, inplace=True)

skip_cols = set(PRICE_COLS + ['quote_id'])
for col in train.columns:
    if col in skip_cols:
        continue
    if train[col].dtype == 'object':
        test_numeric = pd.to_numeric(train[col], errors='coerce')
        if test_numeric.notna().sum() / max(train[col].notna().sum(), 1) > 0.95:
            train[col] = test_numeric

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
    if date_col in train.columns and train[date_col].dtype == 'object':
        dt = pd.to_datetime(train[date_col], format='mixed', dayfirst=True, errors='coerce')
        if feat_name == 'inspection_remaining_days':
            train[feat_name] = (dt - reference_date).dt.days
        else:
            train[feat_name] = (reference_date - dt).dt.days / 365.25
        train.drop(date_col, axis=1, inplace=True)

if 'driver_age' in train.columns:
    train['driver_age_squared'] = train['driver_age'] ** 2
    train['is_young_driver'] = (train['driver_age'] < 25).astype(int)
    train['is_senior_driver'] = (train['driver_age'] > 65).astype(int)

if 'claim_free_years' in train.columns:
    cfy = train['claim_free_years']
    train['cfy_squared'] = cfy ** 2
    train['cfy_log'] = np.sign(cfy) * np.log1p(np.abs(cfy))
    train['has_malus'] = (cfy < 0).astype(int)
    train['is_max_bonus'] = (cfy >= 15).astype(int)
    train['is_new_driver'] = (cfy == 0).astype(int)

ded_existing = [c for c in DEDUCTIBLE_COLS if c in train.columns]
if len(ded_existing) > 0:
    ded_matrix = train[ded_existing]
    train['ded_mean'] = ded_matrix.mean(axis=1)
    train['ded_std'] = ded_matrix.std(axis=1)
    train['ded_min'] = ded_matrix.min(axis=1)
    train['ded_max'] = ded_matrix.max(axis=1)
    train['ded_range'] = train['ded_max'] - train['ded_min']
    train['ded_nunique'] = ded_matrix.nunique(axis=1)
    train['n_quotes'] = ded_matrix.notna().sum(axis=1)
    for col in ded_existing:
        train[f'{col}_quoted'] = col in train.columns and train[col].notna()
        train[f'{col}_quoted'] = train[col].notna().astype(int)
        train[f'{col}_log'] = np.log1p(train[col])

if 'vehicle_value_new' in train.columns and 'vehicle_age' in train.columns:
    train['vehicle_value_per_age'] = train['vehicle_value_new'] / (train['vehicle_age'] + 1)
if 'vehicle_power' in train.columns and 'vehicle_net_weight' in train.columns:
    train['power_to_weight'] = train['vehicle_power'] / (train['vehicle_net_weight'] + 1)
if 'vehicle_engine_size' in train.columns and 'vehicle_number_of_cylinders' in train.columns:
    train['engine_per_cylinder'] = train['vehicle_engine_size'] / (train['vehicle_number_of_cylinders'] + 1)

train['time_idx'] = np.arange(len(train))

for col in train.columns:
    if train[col].dtype == 'object':
        unique_vals = set(train[col].dropna().unique())
        if unique_vals <= {'yes', 'no'}:
            train[col] = train[col].map({'yes': 1, 'no': 0})
        elif unique_vals <= {'Yes', 'No'}:
            train[col] = train[col].map({'Yes': 1, 'No': 0})

# Identify categoricals
cat_cols = []
for col in train.columns:
    if col in PRICE_COLS or col == 'quote_id':
        continue
    if train[col].dtype == 'object':
        cat_cols.append(col)

feature_cols = [c for c in train.columns if c not in PRICE_COLS + ['quote_id']]
cat_feature_names = [c for c in cat_cols if c in feature_cols]
print(f"Features: {len(feature_cols)}, Categoricals: {len(cat_feature_names)}")

# Prepare CatBoost version (strings for cats)
train_cb = train.copy()
for col in cat_feature_names:
    train_cb[col] = train_cb[col].fillna('missing').astype(str)

# Prepare XGBoost version (label-encoded, no vehicle_model)
xgb_drop = ['vehicle_model', 'vehicle_variant']
xgb_feature_cols = [c for c in feature_cols if c not in xgb_drop]
train_xgb = train.copy()
for col in cat_feature_names:
    if col in xgb_drop:
        continue
    train_xgb[col] = train_xgb[col].fillna('__missing__').astype('category').cat.codes

# Single fold split (80/20)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
tr_idx, va_idx = next(iter(kf.split(train)))
print(f"Train fold: {len(tr_idx):,}, Val fold: {len(va_idx):,}")

# =============================================
# CATBOOST FEATURE IMPORTANCE
# =============================================
print("\n" + "=" * 70)
print("CATBOOST FEATURE IMPORTANCE (500 iter, depth=8, MAE)")
print("=" * 70)

cb_fi_all = {}
cb_maes = {}

for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    y_raw = train_cb[pcol].values.astype(float)
    quoted = ~np.isnan(y_raw)
    y_log = np.log1p(y_raw)

    tr_q = np.isin(np.arange(len(train)), tr_idx) & quoted
    va_q = np.isin(np.arange(len(train)), va_idx) & quoted

    model = CatBoostRegressor(
        iterations=500, learning_rate=0.05, depth=8,
        loss_function='MAE', l2_leaf_reg=3,
        random_seed=42, verbose=0,
        early_stopping_rounds=50,
        task_type='GPU' if KAGGLE else 'CPU',
        allow_writing_files=False,
    )
    model.fit(
        train_cb.loc[tr_q, feature_cols], y_log[tr_q],
        eval_set=(train_cb.loc[va_q, feature_cols], y_log[va_q]),
        cat_features=cat_feature_names,
        use_best_model=True,
    )

    va_pred = np.expm1(np.clip(model.predict(train_cb.loc[va_q, feature_cols]), 0, 15))
    mae = mean_absolute_error(np.expm1(y_log[va_q]), va_pred)
    cb_maes[ins] = mae

    fi = model.get_feature_importance()
    fi_sorted = sorted(zip(feature_cols, fi), key=lambda x: -x[1])
    cb_fi_all[ins] = fi_sorted
    print(f"  Insurer {ins}: MAE={mae:.4f}, best_iter={model.best_iteration_}, top3=[{fi_sorted[0][0]}, {fi_sorted[1][0]}, {fi_sorted[2][0]}]")

# Aggregate CatBoost
print("\n--- CatBoost: Top 30 features (avg importance) ---")
cb_agg = {}
for ins, fi_list in cb_fi_all.items():
    for fname, fval in fi_list:
        cb_agg.setdefault(fname, []).append(fval)
cb_avg = sorted([(k, np.mean(v)) for k, v in cb_agg.items()], key=lambda x: -x[1])

for i, (fname, fval) in enumerate(cb_avg[:30]):
    print(f"  {i+1:2d}. {fname}: {fval:.2f}")

print("\n--- CatBoost: Bottom 20 features (candidates for removal) ---")
for fname, fval in cb_avg[-20:]:
    print(f"  {fname}: {fval:.4f}")

# =============================================
# XGBOOST FEATURE IMPORTANCE
# =============================================
print("\n" + "=" * 70)
print("XGBOOST FEATURE IMPORTANCE (500 iter, depth=6, MSE, no vehicle_model)")
print("=" * 70)

xgb_fi_all = {}
xgb_maes = {}

for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    y_raw = train_xgb[pcol].values.astype(float)
    quoted = ~np.isnan(y_raw)
    y_log = np.log1p(y_raw)

    tr_q = np.isin(np.arange(len(train)), tr_idx) & quoted
    va_q = np.isin(np.arange(len(train)), va_idx) & quoted

    dtrain = xgb.DMatrix(train_xgb.loc[tr_q, xgb_feature_cols], label=y_log[tr_q])
    dval = xgb.DMatrix(train_xgb.loc[va_q, xgb_feature_cols], label=y_log[va_q])

    model = xgb.train(
        {
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'learning_rate': 0.03,
            'max_depth': 6,
            'min_child_weight': 100,
            'subsample': 0.7,
            'colsample_bytree': 0.6,
            'reg_alpha': 1.0,
            'reg_lambda': 5.0,
            'tree_method': 'hist',
            'device': 'cuda' if KAGGLE else 'cpu',
            'seed': 42,
            'verbosity': 0,
        },
        dtrain,
        num_boost_round=500,
        evals=[(dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=0,
    )

    va_pred = np.expm1(np.clip(model.predict(dval), 0, 15))
    mae = mean_absolute_error(np.expm1(y_log[va_q]), va_pred)
    xgb_maes[ins] = mae

    fi_dict = model.get_score(importance_type='gain')
    fi_sorted = sorted(fi_dict.items(), key=lambda x: -x[1])
    xgb_fi_all[ins] = fi_sorted
    top3 = [f[0] for f in fi_sorted[:3]]
    print(f"  Insurer {ins}: MAE={mae:.4f}, best_iter={model.best_iteration}, top3={top3}")

# Aggregate XGBoost
print("\n--- XGBoost: Top 30 features (avg gain) ---")
xgb_agg = {}
for ins, fi_list in xgb_fi_all.items():
    for fname, fval in fi_list:
        xgb_agg.setdefault(fname, []).append(fval)
xgb_avg = sorted([(k, np.mean(v)) for k, v in xgb_agg.items()], key=lambda x: -x[1])

for i, (fname, fval) in enumerate(xgb_avg[:30]):
    print(f"  {i+1:2d}. {fname}: {fval:.2f}")

# =============================================
# COMPARISON + SAVE
# =============================================
print("\n" + "=" * 70)
print("COMPARISON: CatBoost vs XGBoost top features")
print("=" * 70)

cb_top20 = set(f for f, _ in cb_avg[:20])
xgb_top20 = set(f for f, _ in xgb_avg[:20])
shared = cb_top20 & xgb_top20
cb_only = cb_top20 - xgb_top20
xgb_only = xgb_top20 - cb_top20

print(f"\nShared in top 20: {sorted(shared)}")
print(f"CatBoost only:    {sorted(cb_only)}")
print(f"XGBoost only:     {sorted(xgb_only)}")

print(f"\nCatBoost avg MAE (1 fold): {np.mean(list(cb_maes.values())):.4f}")
print(f"XGBoost avg MAE (1 fold):  {np.mean(list(xgb_maes.values())):.4f}")

# Save
os.makedirs(os.path.join(OUT_DIR, 'models', 'predictions'), exist_ok=True)

rows = []
for ins, fi_list in cb_fi_all.items():
    for fname, fval in fi_list:
        rows.append({'model': 'catboost', 'insurer': ins, 'feature': fname, 'importance': fval})
for ins, fi_list in xgb_fi_all.items():
    for fname, fval in fi_list:
        rows.append({'model': 'xgboost', 'insurer': ins, 'feature': fname, 'importance': fval})

fi_df = pd.DataFrame(rows)
fi_path = os.path.join(OUT_DIR, 'models', 'predictions', 'feature_importance_fast.csv')
fi_df.to_csv(fi_path, index=False)
print(f"\nSaved all feature importances to {fi_path}")

if KAGGLE:
    import zipfile
    with zipfile.ZipFile('/kaggle/working/output_files.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.write(fi_path, 'feature_importance_fast.csv')
    print(f"Created output_files.zip")

print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")
print("DONE")
