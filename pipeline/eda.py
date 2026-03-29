"""
Phase 1: EDA — Exploratory Data Analysis
Loads parquet files, cleans data types, analyzes targets and features.
Produces console output + saves presentation-ready plots.
"""
import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Resolve paths from repo root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', 100)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 80)
print("LOADING DATA")
print("=" * 80)

train = pd.read_parquet('data/block1_train.parquet')
test2 = pd.read_parquet('data/block2_test.parquet')
test3 = pd.read_parquet('data/block3_test.parquet')

print(f"Train:  {train.shape[0]:>10,} rows × {train.shape[1]:>3} cols")
print(f"Test2:  {test2.shape[0]:>10,} rows × {test2.shape[1]:>3} cols")
print(f"Test3:  {test3.shape[0]:>10,} rows × {test3.shape[1]:>3} cols")

# Identify insurer columns
INSURERS = list('ABCDEFGHIJK')
price_cols = [f'Insurer_{x}_price' for x in INSURERS]
deductible_cols = [f'Insurer_{x}_deductible' for x in INSURERS]

# Columns only in train (targets)
train_only_cols = sorted(set(train.columns) - set(test2.columns))
print(f"\nColumns only in train (targets): {train_only_cols}")

# ─────────────────────────────────────────────
# 2. DROP USELESS COLUMNS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("DROPPING USELESS COLUMNS")
print("=" * 80)

drop_cols = []

# Check for columns that are 100% null
for col in train.columns:
    if train[col].isnull().all():
        print(f"  DROP {col}: 100% null")
        drop_cols.append(col)

# Check for single-value columns (excluding target/deductible cols)
non_target_cols = [c for c in train.columns if c not in price_cols + deductible_cols + ['quote_id']]
for col in non_target_cols:
    nunique = train[col].dropna().nunique()
    if nunique <= 1:
        val = train[col].dropna().unique()[0] if nunique == 1 else 'N/A'
        print(f"  DROP {col}: single value ({val})")
        if col not in drop_cols:
            drop_cols.append(col)

# ID-like columns
if 'vehicle_number_plate' not in drop_cols:
    nunique_plate = train['vehicle_number_plate'].nunique()
    print(f"  DROP vehicle_number_plate: {nunique_plate:,} unique values (ID-like)")
    drop_cols.append('vehicle_number_plate')

print(f"\nTotal columns to drop: {len(drop_cols)}")
print(f"Columns: {drop_cols}")

# Apply drops to all datasets
for col in drop_cols:
    if col in train.columns:
        train.drop(col, axis=1, inplace=True)
    if col in test2.columns:
        test2.drop(col, axis=1, inplace=True)
    if col in test3.columns:
        test3.drop(col, axis=1, inplace=True)

print(f"\nAfter dropping — Train: {train.shape}, Test2: {test2.shape}, Test3: {test3.shape}")

# ─────────────────────────────────────────────
# 3. DATA TYPES ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("DATA TYPES ANALYSIS")
print("=" * 80)

# Classify each feature column
feature_cols = [c for c in train.columns if c not in price_cols + ['quote_id']]

date_cols = []
numeric_as_str_cols = []
true_cat_cols = []
binary_cols = []
already_numeric_cols = []

for col in feature_cols:
    dtype = train[col].dtype

    if dtype in ['float64', 'float32', 'int64', 'int32']:
        already_numeric_cols.append(col)
        continue

    # Check if it's a date column
    sample_vals = train[col].dropna().head(20).astype(str).tolist()
    if any('/' in str(v) for v in sample_vals) and any(col_hint in col for col_hint in ['date', 'birthdate']):
        date_cols.append(col)
        continue

    # Try to convert to numeric
    test_series = pd.to_numeric(train[col], errors='coerce')
    non_null_original = train[col].dropna().shape[0]
    non_null_converted = test_series.dropna().shape[0]

    if non_null_original > 0 and non_null_converted / non_null_original > 0.95:
        numeric_as_str_cols.append(col)
        continue

    # Check binary
    nunique = train[col].dropna().nunique()
    if nunique == 2:
        binary_cols.append(col)
    else:
        true_cat_cols.append(col)

print(f"\nAlready numeric:       {len(already_numeric_cols)}")
print(f"Numeric stored as str: {len(numeric_as_str_cols)}")
print(f"Date columns:          {len(date_cols)}")
print(f"Binary columns:        {len(binary_cols)}")
print(f"True categoricals:     {len(true_cat_cols)}")

print(f"\n--- Date columns ---")
for col in date_cols:
    sample = train[col].dropna().iloc[0] if train[col].notna().any() else 'N/A'
    print(f"  {col}: sample='{sample}'")

print(f"\n--- Numeric stored as string ---")
for col in numeric_as_str_cols:
    sample = train[col].dropna().iloc[0] if train[col].notna().any() else 'N/A'
    print(f"  {col}: sample='{sample}'")

print(f"\n--- Binary columns ---")
for col in binary_cols:
    vals = train[col].dropna().unique().tolist()
    print(f"  {col}: {vals}")

print(f"\n--- True categorical columns ---")
for col in true_cat_cols:
    nunique = train[col].dropna().nunique()
    vals = train[col].dropna().unique().tolist()
    if nunique <= 15:
        print(f"  {col}: {nunique} unique — {vals}")
    else:
        print(f"  {col}: {nunique} unique — top: {train[col].value_counts().head(5).to_dict()}")

# ─────────────────────────────────────────────
# 4. CONVERT DATA TYPES
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("CONVERTING DATA TYPES")
print("=" * 80)

# Convert numeric-as-string columns
for col in numeric_as_str_cols:
    for df in [train, test2, test3]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
print(f"Converted {len(numeric_as_str_cols)} numeric columns from string")

# Convert date columns
for col in date_cols:
    for df in [train, test2, test3]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format='mixed', dayfirst=True, errors='coerce')
print(f"Converted {len(date_cols)} date columns")

# Convert binary columns to numeric where possible
for col in binary_cols:
    vals = train[col].dropna().unique().tolist()
    if set(str(v).lower() for v in vals) <= {'yes', 'no'}:
        mapping = {'yes': 1, 'no': 0, 'Yes': 1, 'No': 0}
        for df in [train, test2, test3]:
            if col in df.columns:
                df[col] = df[col].map(mapping)
    elif set(str(v).lower() for v in vals) <= {'true', 'false'}:
        mapping = {'true': 1, 'false': 0, 'True': 1, 'False': 0}
        for df in [train, test2, test3]:
            if col in df.columns:
                df[col] = df[col].map(mapping)
print(f"Converted binary columns to 0/1 where possible")

# ─────────────────────────────────────────────
# 5. TARGET ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("TARGET ANALYSIS — 11 INSURER PRICES")
print("=" * 80)

target_stats = []
for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    dcol = f'Insurer_{ins}_deductible'
    prices = train[pcol].dropna()
    deducts = train[dcol].dropna()

    stats = {
        'Insurer': ins,
        'Quote_rate': f"{len(prices)/len(train)*100:.1f}%",
        'Count': f"{len(prices):,}",
        'Mean': f"{prices.mean():.2f}",
        'Median': f"{prices.median():.2f}",
        'Std': f"{prices.std():.2f}",
        'Min': f"{prices.min():.2f}",
        'Max': f"{prices.max():.2f}",
        'Skew': f"{prices.skew():.2f}",
        'Deductible_values': sorted(deducts.unique().tolist()) if len(deducts) > 0 else []
    }
    target_stats.append(stats)
    print(f"\nInsurer {ins}:")
    print(f"  Quotes: {stats['Count']} ({stats['Quote_rate']})")
    print(f"  Price:  mean={stats['Mean']}, median={stats['Median']}, std={stats['Std']}")
    print(f"  Range:  [{stats['Min']}, {stats['Max']}], skew={stats['Skew']}")
    print(f"  Deductibles: {stats['Deductible_values']}")

# ─────────────────────────────────────────────
# 6. MISSING VALUES ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("MISSING VALUES — FEATURE COLUMNS")
print("=" * 80)

missing_info = []
for col in feature_cols:
    if col in train.columns:
        n_miss_train = train[col].isnull().sum()
        pct_train = n_miss_train / len(train) * 100
        n_miss_test = test2[col].isnull().sum() if col in test2.columns else -1
        pct_test = n_miss_test / len(test2) * 100 if n_miss_test >= 0 else -1
        if pct_train > 0 or pct_test > 0:
            missing_info.append((col, pct_train, pct_test))

missing_info.sort(key=lambda x: -x[1])
print(f"\n{'Column':<65} {'Train%':>7} {'Test%':>7}")
print("-" * 80)
for col, pct_tr, pct_te in missing_info[:50]:
    pct_te_str = f"{pct_te:.1f}" if pct_te >= 0 else "N/A"
    print(f"  {col:<63} {pct_tr:>6.1f}% {pct_te_str:>6}%")

if len(missing_info) > 50:
    print(f"  ... and {len(missing_info) - 50} more columns with missing values")

# ─────────────────────────────────────────────
# 7. INSURER PRICE CORRELATIONS (FOR PRESENTATION)
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("INSURER PRICE CORRELATION MATRIX (FOR PRESENTATION)")
print("=" * 80)

# Compute pairwise correlations using rows where both insurers quoted
price_corr = pd.DataFrame(index=INSURERS, columns=INSURERS, dtype=float)
for i, ins_i in enumerate(INSURERS):
    for j, ins_j in enumerate(INSURERS):
        if i == j:
            price_corr.loc[ins_i, ins_j] = 1.0
        elif j > i:
            pi = f'Insurer_{ins_i}_price'
            pj = f'Insurer_{ins_j}_price'
            mask = train[pi].notna() & train[pj].notna()
            if mask.sum() > 100:
                corr = train.loc[mask, pi].corr(train.loc[mask, pj])
                price_corr.loc[ins_i, ins_j] = corr
                price_corr.loc[ins_j, ins_i] = corr
            else:
                price_corr.loc[ins_i, ins_j] = np.nan
                price_corr.loc[ins_j, ins_i] = np.nan

print("\nPairwise price correlations:")
print(price_corr.round(3).to_string())

# ─────────────────────────────────────────────
# 8. QUOTE PATTERN ANALYSIS (FOR PRESENTATION)
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("QUOTE PATTERN ANALYSIS (FOR PRESENTATION)")
print("=" * 80)

# How many insurers quote each profile?
quote_counts = train[price_cols].notna().sum(axis=1)
print(f"\nNumber of insurers quoting per profile:")
print(quote_counts.value_counts().sort_index().to_string())
print(f"\nMean quotes per profile: {quote_counts.mean():.2f}")

# Quote rate by coverage type
if 'coverage' in train.columns:
    print(f"\nQuote rate by coverage type:")
    for cov in train['coverage'].dropna().unique():
        mask = train['coverage'] == cov
        rates = {}
        for ins in INSURERS:
            pcol = f'Insurer_{ins}_price'
            rates[ins] = f"{train.loc[mask, pcol].notna().mean()*100:.0f}%"
        print(f"  {cov}: {rates}")

# ─────────────────────────────────────────────
# 9. KEY FEATURE DISTRIBUTIONS (TRAIN vs TEST)
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("TRAIN vs TEST DISTRIBUTION COMPARISON")
print("=" * 80)

numeric_features = [c for c in train.columns
                    if c not in price_cols + deductible_cols + ['quote_id']
                    and train[c].dtype in ['float64', 'float32', 'int64', 'int32']]

print(f"\nChecking {len(numeric_features)} numeric features for distribution shift...")
shift_warnings = []
for col in numeric_features:
    if col in test2.columns:
        train_mean = train[col].mean()
        test_mean = test2[col].mean()
        if train_mean != 0:
            pct_diff = abs(test_mean - train_mean) / abs(train_mean) * 100
            if pct_diff > 20:
                shift_warnings.append((col, train_mean, test_mean, pct_diff))

if shift_warnings:
    shift_warnings.sort(key=lambda x: -x[3])
    print(f"\n⚠ {len(shift_warnings)} features with >20% mean difference:")
    print(f"  {'Column':<55} {'Train mean':>12} {'Test mean':>12} {'Diff%':>8}")
    print("  " + "-" * 90)
    for col, tm, tem, pct in shift_warnings[:20]:
        print(f"  {col:<55} {tm:>12.4f} {tem:>12.4f} {pct:>7.1f}%")
else:
    print("  No major distribution shifts detected (all within 20%)")

# ─────────────────────────────────────────────
# 10. DEDUCTIBLE ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("DEDUCTIBLE ANALYSIS")
print("=" * 80)

for ins in INSURERS:
    dcol = f'Insurer_{ins}_deductible'
    pcol = f'Insurer_{ins}_price'
    if dcol in train.columns:
        # Show deductible distribution and mean price per deductible
        mask = train[pcol].notna()
        if mask.sum() > 0:
            grouped = train.loc[mask].groupby(dcol)[pcol].agg(['mean', 'count'])
            print(f"\nInsurer {ins} — price by deductible:")
            for ded_val, row in grouped.iterrows():
                print(f"  Deductible={ded_val}: mean_price={row['mean']:.2f}, count={int(row['count']):,}")

# ─────────────────────────────────────────────
# 11. TOP FEATURE CORRELATIONS WITH TARGETS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("TOP FEATURE CORRELATIONS WITH INSURER PRICES")
print("=" * 80)

# Use Insurer A as proxy (highest quote rate)
if len(numeric_features) > 0:
    pcol_a = 'Insurer_A_price'
    mask_a = train[pcol_a].notna()
    correlations = {}
    for col in numeric_features:
        if col in train.columns and train.loc[mask_a, col].notna().sum() > 1000:
            corr = train.loc[mask_a, col].corr(train.loc[mask_a, pcol_a])
            if not np.isnan(corr):
                correlations[col] = corr

    sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    print(f"\nTop 25 features correlated with Insurer A price:")
    print(f"  {'Feature':<55} {'Correlation':>12}")
    print("  " + "-" * 68)
    for col, corr in sorted_corrs[:25]:
        print(f"  {col:<55} {corr:>12.4f}")

# ─────────────────────────────────────────────
# 12. SUMMARY AND RECOMMENDATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY AND RECOMMENDATIONS")
print("=" * 80)

print(f"""
DATASET:
  - Train: {train.shape[0]:,} rows × {train.shape[1]} cols (after cleanup)
  - Test2: {test2.shape[0]:,} rows × {test2.shape[1]} cols
  - Test3: {test3.shape[0]:,} rows × {test3.shape[1]} cols

TARGETS:
  - 11 insurer price columns (regression)
  - Quote rates range from 20.9% (Insurer H) to 97.4% (Insurer A)
  - Prices right-skewed (mean > median for all insurers)

FEATURES:
  - {len(numeric_features)} numeric features
  - {len(date_cols)} date columns (need feature extraction)
  - {len(true_cat_cols)} categorical columns
  - {len(binary_cols)} binary columns
  - {len(deductible_cols)} deductible columns (KEY features for each insurer model)

RECOMMENDATIONS:
  1. Train 11 separate CatBoostRegressor models (loss_function='MAE')
  2. Use KFold(5, shuffle=True, random_state=42) for CV
  3. Each insurer model uses: shared features + that insurer's deductible
  4. Consider log1p transform on prices (right-skewed targets)
  5. Date features are likely very strong — extract driver_age, vehicle_age, etc.
  6. Coverage type is probably the strongest categorical predictor
  7. Start with minimal features, add batches, measure improvement
""")

print("EDA COMPLETE. Ready for Phase 2 (baseline pipeline).")
