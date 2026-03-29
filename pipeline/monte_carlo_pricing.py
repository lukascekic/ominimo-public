"""
Monte Carlo Pricing Simulation — Ominimo Market Entry Strategy

Simulates Ominimo entering the market at various price points relative to
competitors. Uses our model's OOF predictions + error distributions to run
1000 simulations per profile.

Output: presentation-ready charts showing:
  1. Price discount vs market share vs revenue (efficient frontier)
  2. Optimal entry strategy by coverage type
  3. Revenue-maximizing price position per segment

Runs locally on CPU, ~3-5 minutes on full data.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings('ignore')
np.random.seed(42)

if '__file__' in dir():
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    ROOT = os.getcwd()
os.chdir(ROOT)

OUT_DIR = 'presentation'
os.makedirs(OUT_DIR, exist_ok=True)

INSURERS = list('ABCDEFGHIJK')
PRICE_COLS = [f'Insurer_{x}_price' for x in INSURERS]

# =============================================
# 1. LOAD DATA + OOF PREDICTIONS
# =============================================
print("=" * 70)
print("MONTE CARLO PRICING SIMULATION")
print("=" * 70)

print("\nLoading data...")
train = pd.read_parquet('data/block1_train.parquet')

# Convert coverage type
train['coverage'] = train['coverage'].astype(str).str.strip().str.lower()

# Convert numeric columns we need
train['claim_free_years'] = pd.to_numeric(train['claim_free_years'], errors='coerce')
train['vehicle_value_new'] = pd.to_numeric(train['vehicle_value_new'], errors='coerce')
train['contractor_birthdate'] = pd.to_datetime(
    train['contractor_birthdate'], format='mixed', dayfirst=True, errors='coerce'
)
train['driver_age'] = (pd.Timestamp('2025-07-01') - train['contractor_birthdate']).dt.days / 365.25

# Convert price columns
for col in PRICE_COLS:
    train[col] = pd.to_numeric(train[col], errors='coerce')

# Load best OOF predictions (ensemble or best single model)
# Try ensemble first, fall back to catboost
oof_files = [
    'pipeline/predictions/catboost_fast_oof.csv',
    'models/predictions/catboost_v2_oof.csv',
    'models/predictions/xgb_oof.csv',
]

oof_preds = {}
for f in oof_files:
    if os.path.exists(f):
        name = os.path.basename(f).replace('_oof.csv', '')
        oof_preds[name] = pd.read_csv(f)
        print(f"  Loaded {name}: {oof_preds[name].shape}")

if not oof_preds:
    print("ERROR: No OOF prediction files found!")
    sys.exit(1)

# Use simple average of all available models as our "best" prediction
print(f"\nAveraging {len(oof_preds)} models for competitor price estimates...")
avg_oof = pd.DataFrame()
for col in PRICE_COLS:
    vals = np.column_stack([df[col].values for df in oof_preds.values()])
    avg_oof[col] = vals.mean(axis=1)

# =============================================
# 2. COMPUTE ERROR DISTRIBUTION PER INSURER
# =============================================
print("\nComputing prediction error distributions...")

error_stats = {}
for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    actual = train[pcol].values.astype(float)
    predicted = avg_oof[pcol].values
    mask = ~np.isnan(actual)

    errors = actual[mask] - predicted[mask]
    error_stats[ins] = {
        'mean': np.mean(errors),
        'std': np.std(errors),
        'mae': np.mean(np.abs(errors)),
        'n_quoted': mask.sum(),
    }
    print(f"  Insurer {ins}: MAE={error_stats[ins]['mae']:.2f}, "
          f"bias={error_stats[ins]['mean']:+.2f}, "
          f"std={error_stats[ins]['std']:.2f}, "
          f"quoted={error_stats[ins]['n_quoted']:,}")

# =============================================
# 3. MONTE CARLO SIMULATION
# =============================================
N_SIMULATIONS = 500
# Discount relative to PREDICTED cheapest: +10% means 10% cheaper than predicted cheapest
DISCOUNT_LEVELS = np.arange(-0.15, 0.26, 0.01)  # -15% (more expensive) to +25% (cheaper)

# Sample profiles (full dataset is too slow for 500 sims)
SAMPLE_SIZE = 50_000
sample_idx = np.random.choice(len(train), size=min(SAMPLE_SIZE, len(train)), replace=False)
sample_idx.sort()

print(f"\nRunning Monte Carlo: {N_SIMULATIONS} simulations x {len(DISCOUNT_LEVELS)} price levels "
      f"x {len(sample_idx):,} profiles")

# Get actual competitor prices and our predictions for sample
actual_prices = np.full((len(sample_idx), 11), np.nan)
pred_prices = np.full((len(sample_idx), 11), np.nan)

for j, ins in enumerate(INSURERS):
    pcol = f'Insurer_{ins}_price'
    actual_prices[:, j] = train[pcol].values[sample_idx].astype(float)
    pred_prices[:, j] = avg_oof[pcol].values[sample_idx]

# Coverage type for segmented analysis
sample_coverage = train['coverage'].values[sample_idx]
sample_driver_age = train['driver_age'].values[sample_idx]
sample_cfy = train['claim_free_years'].values[sample_idx]

# Pre-compute error parameters
error_means = np.array([error_stats[ins]['mean'] for ins in INSURERS])
error_stds = np.array([error_stats[ins]['std'] for ins in INSURERS])

# Quote pattern mask (which insurers quote which profiles)
quoted_mask = ~np.isnan(actual_prices)

# Pre-compute PREDICTED cheapest competitor for each profile
# This is what Ominimo "sees" before setting its price
pred_with_nan = pred_prices.copy()
pred_with_nan[~quoted_mask] = np.nan
predicted_cheapest = np.nanmin(pred_with_nan, axis=1)

# Results storage
# For each discount level: [win_rate, avg_revenue_per_winner, total_revenue, avg_ominimo_price]
results_overall = np.zeros((len(DISCOUNT_LEVELS), 4))
results_by_coverage = {}

for cov in ['mtpl', 'limited_casco', 'casco']:
    results_by_coverage[cov] = np.zeros((len(DISCOUNT_LEVELS), 4))

print("\nSimulating...", end='', flush=True)

for d_idx, discount in enumerate(DISCOUNT_LEVELS):
    if d_idx % 5 == 0:
        print(f" {discount:+.0%}", end='', flush=True)

    # Ominimo sets price ONCE based on predicted cheapest (before seeing actual prices)
    # discount > 0 means cheaper than predicted cheapest
    ominimo_price = predicted_cheapest * (1 - discount)

    # Profiles with no competitors
    no_competitor = np.isnan(predicted_cheapest)
    has_competitors = ~no_competitor

    wins_total = np.zeros(len(sample_idx))
    revenue_total = np.zeros(len(sample_idx))

    wins_by_cov = {c: np.zeros(len(sample_idx)) for c in ['mtpl', 'limited_casco', 'casco']}
    revenue_by_cov = {c: np.zeros(len(sample_idx)) for c in ['mtpl', 'limited_casco', 'casco']}

    for sim in range(N_SIMULATIONS):
        # Sample what competitor prices ACTUALLY turn out to be
        noise = np.random.normal(error_means, error_stds, size=(len(sample_idx), 11))
        simulated_actual_prices = pred_prices + noise
        simulated_actual_prices = np.maximum(simulated_actual_prices, 1.0)
        simulated_actual_prices[~quoted_mask] = np.nan

        # The actual cheapest competitor (what the customer actually sees)
        actual_cheapest = np.nanmin(simulated_actual_prices, axis=1)

        # Win condition: Ominimo's pre-set price is cheaper than actual cheapest
        # This is uncertain because we don't know actual prices when we set ours
        wins = np.where(has_competitors, ominimo_price <= actual_cheapest, False)

        wins_total += wins.astype(float)
        revenue_total += np.where(wins, ominimo_price, 0)

        for cov in ['mtpl', 'limited_casco', 'casco']:
            cov_mask = sample_coverage == cov
            wins_by_cov[cov] += (wins & cov_mask).astype(float)
            revenue_by_cov[cov] += np.where(wins & cov_mask, ominimo_price, 0)

    # Average across simulations
    n_valid = has_competitors.sum()
    avg_win_rate = wins_total[has_competitors].sum() / (n_valid * N_SIMULATIONS) if n_valid > 0 else 0
    avg_revenue_total = revenue_total.sum() / N_SIMULATIONS
    avg_winners = wins_total.sum() / N_SIMULATIONS
    avg_revenue_per_winner = avg_revenue_total / avg_winners if avg_winners > 0 else 0

    results_overall[d_idx] = [
        avg_win_rate,
        avg_revenue_per_winner,
        avg_revenue_total,
        ominimo_price[has_competitors].mean() if n_valid > 0 else 0,
    ]

    for cov in ['mtpl', 'limited_casco', 'casco']:
        cov_mask = (sample_coverage == cov) & has_competitors
        n_cov = cov_mask.sum()
        if n_cov > 0:
            cov_wr = wins_by_cov[cov][cov_mask].sum() / (n_cov * N_SIMULATIONS)
            cov_rev = revenue_by_cov[cov].sum() / N_SIMULATIONS
            cov_winners = wins_by_cov[cov].sum() / N_SIMULATIONS
            cov_rpw = cov_rev / cov_winners if cov_winners > 0 else 0
            results_by_coverage[cov][d_idx] = [
                cov_wr,
                cov_rpw,
                cov_rev,
                ominimo_price[cov_mask].mean(),
            ]

print(" Done!")

# =============================================
# 4. FIND OPTIMAL PRICE POINTS
# =============================================
print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

# Scale total revenue to full dataset
scale_factor = len(train) / len(sample_idx)

print("\n--- Overall ---")
print(f"{'Discount':>10} {'Win Rate':>10} {'Avg Price':>10} {'Revenue/Winner':>15} {'Est. Total Rev':>15}")
for d_idx, discount in enumerate(DISCOUNT_LEVELS):
    wr, rpw, tr, ap = results_overall[d_idx]
    if d_idx % 3 == 0:  # print every 3rd
        print(f"  {discount:>+8.0%}   {wr:>8.1%}   €{ap:>8.1f}   €{rpw:>13.1f}   €{tr * scale_factor:>13,.0f}")

# Find revenue-maximizing discount
best_idx = np.argmax(results_overall[:, 2])
best_discount = DISCOUNT_LEVELS[best_idx]
best_wr, best_rpw, best_tr, best_ap = results_overall[best_idx]

print(f"\n*** OPTIMAL OVERALL: {best_discount:+.0%} discount ***")
print(f"    Win rate: {best_wr:.1%}")
print(f"    Avg Ominimo price: €{best_ap:.1f}")
print(f"    Revenue per winner: €{best_rpw:.1f}")
print(f"    Est. total revenue (full dataset): €{best_tr * scale_factor:,.0f}")

# By coverage
for cov in ['mtpl', 'limited_casco', 'casco']:
    cov_idx = np.argmax(results_by_coverage[cov][:, 2])
    d = DISCOUNT_LEVELS[cov_idx]
    wr, rpw, tr, ap = results_by_coverage[cov][cov_idx]
    cov_mask = sample_coverage == cov
    cov_scale = cov_mask.sum() / len(sample_idx) * scale_factor * len(sample_idx)
    print(f"\n  {cov:>15}: optimal {d:+.0%}, win rate {wr:.1%}, avg price €{ap:.1f}, "
          f"rev/winner €{rpw:.1f}")

# =============================================
# 5. GENERATE PRESENTATION CHARTS
# =============================================
print("\n" + "=" * 70)
print("GENERATING CHARTS")
print("=" * 70)

# Use a clean style
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {'mtpl': '#2196F3', 'limited_casco': '#FF9800', 'casco': '#4CAF50'}
OMINIMO_COLOR = '#E91E63'

# Helper: find result at a specific discount level
def get_at_discount(target_d):
    idx = np.argmin(np.abs(DISCOUNT_LEVELS - target_d))
    return idx, results_overall[idx]

# Realistic recommendation zone
REC_LO, REC_HI = 0.0, 0.05  # 0% to 5% cheaper

# Key reference points
idx_0, res_0 = get_at_discount(0.0)
idx_3, res_3 = get_at_discount(0.03)
idx_5, res_5 = get_at_discount(0.05)

discounts_pct = DISCOUNT_LEVELS * 100

# ---- Chart 1: Main Strategy Chart (Win Rate + Revenue with recommended zone) ----
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Win rate
ax1 = axes[0]
ax1.plot(discounts_pct, results_overall[:, 0] * 100, color=OMINIMO_COLOR, linewidth=2.5, label='Overall')
for cov in ['mtpl', 'limited_casco', 'casco']:
    ax1.plot(discounts_pct, results_by_coverage[cov][:, 0] * 100,
             color=COLORS[cov], linewidth=1.5, linestyle='--', alpha=0.8,
             label=cov.replace('_', ' ').title())

# Shade recommended zone
ax1.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.2, color='#4CAF50', label='Recommended zone')

# Annotate key points
for d, label in [(0.0, 'Same price'), (0.03, '3% cheaper'), (0.05, '5% cheaper')]:
    idx_d, res_d = get_at_discount(d)
    ax1.scatter([d * 100], [res_d[0] * 100], color=OMINIMO_COLOR, s=80, zorder=5)
    ax1.annotate(f'{label}\n{res_d[0]:.0%} win rate',
                 xy=(d * 100, res_d[0] * 100),
                 xytext=(d * 100 - 4, res_d[0] * 100 + 5),
                 fontsize=8, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

ax1.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax1.set_ylabel('Win Rate (%)', fontsize=11)
ax1.set_title('Market Share by Price Position', fontsize=13, fontweight='bold')
ax1.legend(fontsize=8, loc='upper right')
ax1.set_xlim(15, -15)

# Right: Revenue with recommended zone
ax2 = axes[1]
total_rev_scaled = results_overall[:, 2] * scale_factor
ax2.plot(discounts_pct, total_rev_scaled / 1e6, color=OMINIMO_COLOR, linewidth=2.5)
ax2.fill_between(discounts_pct, 0, total_rev_scaled / 1e6, alpha=0.1, color=OMINIMO_COLOR)
ax2.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.2, color='#4CAF50', label='Recommended zone')

# Annotate key points
for d in [0.0, 0.03, 0.05]:
    idx_d, res_d = get_at_discount(d)
    rev_d = res_d[2] * scale_factor / 1e6
    ax2.scatter([d * 100], [rev_d], color=OMINIMO_COLOR, s=80, zorder=5)
    ax2.annotate(f'{d:+.0%}: €{rev_d:.1f}M',
                 xy=(d * 100, rev_d),
                 xytext=(d * 100 - 4, rev_d + 1.5),
                 fontsize=9, fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.8))

ax2.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax2.set_ylabel('Estimated Revenue (€ millions)', fontsize=11)
ax2.set_title('Revenue by Price Position', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.set_xlim(15, -15)

plt.tight_layout()
path1 = os.path.join(OUT_DIR, '11_monte_carlo_frontier.png')
plt.savefig(path1, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path1}")

# ---- Chart 2: Revenue by Coverage Type ----
fig, ax = plt.subplots(figsize=(10, 6))
ax.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.15, color='#4CAF50', label='Recommended zone')

for cov in ['mtpl', 'limited_casco', 'casco']:
    cov_mask = sample_coverage == cov
    cov_scale = len(train) * (cov_mask.sum() / len(sample_idx))
    rev = results_by_coverage[cov][:, 2] * (cov_scale / cov_mask.sum()) if cov_mask.sum() > 0 else results_by_coverage[cov][:, 2]
    ax.plot(discounts_pct, rev / 1e6, color=COLORS[cov], linewidth=2,
            label=cov.replace('_', ' ').title())

    # Mark value at 3% discount (recommended sweet spot)
    idx_3pct = np.argmin(np.abs(DISCOUNT_LEVELS - 0.03))
    rev_3 = rev[idx_3pct] / 1e6
    ax.scatter([3], [rev_3], color=COLORS[cov], s=80, zorder=5)
    ax.annotate(f'€{rev_3:.1f}M',
                xy=(3, rev_3), xytext=(5, 5), textcoords='offset points',
                fontsize=9, color=COLORS[cov], fontweight='bold')

ax.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax.set_ylabel('Estimated Revenue (€ millions)', fontsize=11)
ax.set_title('Revenue Opportunity by Coverage Type', fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xlim(15, -15)

plt.tight_layout()
path2 = os.path.join(OUT_DIR, '12_revenue_by_coverage.png')
plt.savefig(path2, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path2}")

# ---- Chart 3: Segment Analysis (Young vs Experienced) ----
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

segments = {
    'Young drivers (<25)': sample_driver_age < 25,
    'Mid-age (25-50)': (sample_driver_age >= 25) & (sample_driver_age < 50),
    'Experienced (50+)': sample_driver_age >= 50,
}
segment_colors = {'Young drivers (<25)': '#F44336', 'Mid-age (25-50)': '#2196F3', 'Experienced (50+)': '#4CAF50'}

N_SIM_LIGHT = 200
print("\n  Running segment analysis (lighter simulation)...")

segment_results = {name: np.zeros((len(DISCOUNT_LEVELS), 3)) for name in segments}

for d_idx, discount in enumerate(DISCOUNT_LEVELS):
    ominimo_price = predicted_cheapest * (1 - discount)

    seg_wins = {name: 0 for name in segments}
    seg_revenue = {name: 0 for name in segments}
    seg_count = {name: 0 for name in segments}

    for sim in range(N_SIM_LIGHT):
        noise = np.random.normal(error_means, error_stds, size=(len(sample_idx), 11))
        sim_prices = pred_prices + noise
        sim_prices = np.maximum(sim_prices, 1.0)
        sim_prices[~quoted_mask] = np.nan

        actual_cheapest_sim = np.nanmin(sim_prices, axis=1)
        no_comp = np.isnan(predicted_cheapest)
        wins = np.where(~no_comp, ominimo_price <= actual_cheapest_sim, False)

        for name, mask in segments.items():
            seg_wins[name] += (wins & mask).sum()
            seg_revenue[name] += (np.where(wins & mask, ominimo_price, 0)).sum()
            seg_count[name] += (~no_comp & mask).sum()

    for name in segments:
        if seg_count[name] > 0:
            segment_results[name][d_idx] = [
                seg_wins[name] / seg_count[name],
                seg_revenue[name] / N_SIM_LIGHT,
                seg_count[name] / N_SIM_LIGHT,
            ]

# Left: Win rate by age segment
ax1 = axes[0]
ax1.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.15, color='#4CAF50')
for name, color in segment_colors.items():
    ax1.plot(discounts_pct, segment_results[name][:, 0] * 100,
             color=color, linewidth=2, label=name)
ax1.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax1.set_ylabel('Win Rate (%)', fontsize=11)
ax1.set_title('Win Rate by Driver Age Segment', fontsize=13, fontweight='bold')
ax1.legend(fontsize=9)
ax1.set_xlim(15, -15)

# Right: Revenue by age segment
ax2 = axes[1]
ax2.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.15, color='#4CAF50')
for name, color in segment_colors.items():
    rev_scaled = segment_results[name][:, 1] * scale_factor
    ax2.plot(discounts_pct, rev_scaled / 1e6, color=color, linewidth=2, label=name)
    # Annotate at 3%
    idx_3pct = np.argmin(np.abs(DISCOUNT_LEVELS - 0.03))
    rev_3 = rev_scaled[idx_3pct] / 1e6
    ax2.scatter([3], [rev_3], color=color, s=60, zorder=5)

ax2.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax2.set_ylabel('Estimated Revenue (€ millions)', fontsize=11)
ax2.set_title('Revenue by Driver Age Segment', fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.set_xlim(15, -15)

plt.tight_layout()
path3 = os.path.join(OUT_DIR, '13_segment_analysis.png')
plt.savefig(path3, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path3}")

# ---- Chart 4: Competitive Ranking ----
fig, ax = plt.subplots(figsize=(10, 6))

rank_discounts = [0.10, 0.05, 0.03, 0.0, -0.05, -0.10]
rank_results = {}

print("\n  Computing competitive ranking distribution...")
for discount in rank_discounts:
    ranks = []
    ominimo_price_rank = predicted_cheapest * (1 - discount)

    for sim in range(100):
        noise = np.random.normal(error_means, error_stds, size=(len(sample_idx), 11))
        sim_prices = pred_prices + noise
        sim_prices = np.maximum(sim_prices, 1.0)
        sim_prices[~quoted_mask] = np.nan

        n_beaten = np.nansum(sim_prices > ominimo_price_rank[:, None], axis=1)
        n_quoted = np.sum(~np.isnan(sim_prices), axis=1)

        rank = n_quoted - n_beaten + 1
        valid = ~np.isnan(predicted_cheapest)
        ranks.extend(rank[valid].tolist())

    rank_results[discount] = ranks

positions = list(range(len(rank_discounts)))
bp_data = [rank_results[d] for d in rank_discounts]
bp = ax.boxplot(bp_data, positions=positions, widths=0.6, patch_artist=True,
                showfliers=False, showmeans=True,
                meanprops=dict(marker='D', markerfacecolor='white', markersize=6))

colors_rank = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(rank_discounts)))
for i, (patch, color) in enumerate(zip(bp['boxes'], colors_rank)):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
    # Highlight recommended (3% and 5%)
    if rank_discounts[i] in [0.03, 0.05]:
        patch.set_edgecolor('#4CAF50')
        patch.set_linewidth(2.5)

ax.set_xticks(positions)
ax.set_xticklabels([f'{d:+.0%}' for d in rank_discounts])
ax.set_xlabel('Ominimo Price Position vs Cheapest Competitor', fontsize=11)
ax.set_ylabel('Ominimo Rank (1 = cheapest)', fontsize=11)
ax.set_title('Ominimo\'s Competitive Rank at Different Price Points', fontsize=13, fontweight='bold')
ax.invert_yaxis()
ax.axhline(y=1, color='green', linestyle='--', alpha=0.3, label='Rank 1 (cheapest)')
ax.axhline(y=3, color='orange', linestyle='--', alpha=0.3, label='Rank 3')

plt.tight_layout()
path4 = os.path.join(OUT_DIR, '14_competitive_ranking.png')
plt.savefig(path4, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path4}")

# ---- Chart 5: The "Sweet Spot" — focused on realistic range ----
fig, ax = plt.subplots(figsize=(10, 6))

win_rates = results_overall[:, 0] * 100
revenues = results_overall[:, 2] * scale_factor / 1e6

ax.plot(discounts_pct, win_rates, color='#2196F3', linewidth=2.5, label='Win Rate (%)')
ax.set_xlabel('Ominimo Price vs Cheapest Competitor (%)', fontsize=11)
ax.set_ylabel('Win Rate (%)', fontsize=11, color='#2196F3')
ax.tick_params(axis='y', labelcolor='#2196F3')

ax2 = ax.twinx()
ax2.plot(discounts_pct, revenues, color=OMINIMO_COLOR, linewidth=2.5, label='Revenue (€M)')
ax2.set_ylabel('Revenue (€ millions)', fontsize=11, color=OMINIMO_COLOR)
ax2.tick_params(axis='y', labelcolor=OMINIMO_COLOR)

# Shade recommended zone
ax.axvspan(REC_LO * 100, REC_HI * 100, alpha=0.2, color='#4CAF50', label='Recommended: 0-5%')

# Annotate the 3% point specifically
idx_rec, res_rec = get_at_discount(0.03)
rev_rec = res_rec[2] * scale_factor / 1e6
ax.scatter([3], [res_rec[0] * 100], color='#2196F3', s=120, zorder=5, edgecolors='black', linewidth=1.5)
ax2.scatter([3], [rev_rec], color=OMINIMO_COLOR, s=120, zorder=5, edgecolors='black', linewidth=1.5)
ax.annotate(f'RECOMMENDED: 3% cheaper\n{res_rec[0]:.0%} win rate | €{res_rec[3]:.0f} avg price | €{rev_rec:.1f}M rev',
            xy=(3, res_rec[0] * 100),
            xytext=(-8, res_rec[0] * 100 + 12),
            fontsize=9, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#4CAF50', alpha=0.3),
            arrowprops=dict(arrowstyle='->', color='black', lw=1.2))

ax.set_title('Ominimo Pricing: Win Rate vs Revenue Tradeoff',
             fontsize=13, fontweight='bold')

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)

ax.set_xlim(15, -15)
plt.tight_layout()
path5 = os.path.join(OUT_DIR, '15_pricing_sweet_spot.png')
plt.savefig(path5, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path5}")

# =============================================
# 6. SAVE NUMERICAL RESULTS
# =============================================
results_df = pd.DataFrame({
    'discount_vs_cheapest': DISCOUNT_LEVELS,
    'win_rate': results_overall[:, 0],
    'avg_ominimo_price': results_overall[:, 3],
    'revenue_per_winner': results_overall[:, 1],
    'total_revenue_est': results_overall[:, 2] * scale_factor,
})
results_path = os.path.join(OUT_DIR, 'monte_carlo_results.csv')
results_df.to_csv(results_path, index=False)
print(f"\n  Saved: {results_path}")

# =============================================
# 7. MULTI-STRATEGY COMPARISON
# =============================================
print("\n" + "=" * 70)
print("MULTI-STRATEGY MONTE CARLO COMPARISON")
print("=" * 70)

N_SIM_STRAT = 300
print(f"\nSimulating 5 strategies x {N_SIM_STRAT} simulations...")

# Number of quotes per profile (competition intensity)
n_quotes_per_profile = quoted_mask.sum(axis=1)

# Predicted 2nd cheapest (for Smart Second strategy)
pred_with_nan_sorted = pred_with_nan.copy()
pred_sorted = np.sort(pred_with_nan_sorted, axis=1)  # NaN sorts to end
predicted_2nd_cheapest = np.full(len(sample_idx), np.nan)
for i in range(len(sample_idx)):
    non_nan = pred_sorted[i][~np.isnan(pred_sorted[i])]
    if len(non_nan) >= 2:
        predicted_2nd_cheapest[i] = non_nan[1]
    elif len(non_nan) == 1:
        predicted_2nd_cheapest[i] = non_nan[0]

# ---- Define 5 strategies ----
def price_leader(pred_cheapest, pred_2nd, coverage, n_quotes):
    """Strategy 1: Always 3% below predicted cheapest."""
    return pred_cheapest * 0.97

def smart_second(pred_cheapest, pred_2nd, coverage, n_quotes):
    """Strategy 2: Price between cheapest and 2nd cheapest (higher margin)."""
    midpoint = (pred_cheapest + pred_2nd) / 2
    # Slightly below midpoint to increase win chance
    return midpoint * 0.98

def competition_reactive(pred_cheapest, pred_2nd, coverage, n_quotes):
    """Strategy 3: Discount depends on competition intensity."""
    discount = np.where(n_quotes <= 5, 0.00,   # low competition: match price
               np.where(n_quotes <= 8, 0.02,   # medium: small undercut
                                       0.04))  # high: must compete
    return pred_cheapest * (1 - discount)

def coverage_aware(pred_cheapest, pred_2nd, coverage, n_quotes):
    """Strategy 4: Different discount per coverage type."""
    discount = np.where(coverage == 'mtpl',          0.04,   # aggressive entry product
               np.where(coverage == 'limited_casco', 0.02,   # moderate
                                                     0.01))  # casco: protect margin
    return pred_cheapest * (1 - discount)

def selective_challenger(pred_cheapest, pred_2nd, coverage, n_quotes):
    """Strategy 5: COMBINES competition + coverage logic (recommended)."""
    # Base discount from competition intensity
    comp_discount = np.where(n_quotes <= 5, 0.00,
                    np.where(n_quotes <= 8, 0.02,
                                           0.04))
    # Coverage modifier
    cov_modifier = np.where(coverage == 'mtpl',          1.2,   # more aggressive on mtpl
                   np.where(coverage == 'limited_casco', 1.0,
                                                         0.6))  # conservative on casco
    final_discount = comp_discount * cov_modifier
    # Clamp to [0, 0.06]
    final_discount = np.clip(final_discount, 0, 0.06)
    return pred_cheapest * (1 - final_discount)

strategies = {
    'Price Leader\n(always -3%)': price_leader,
    'Smart Second\n(between 1st & 2nd)': smart_second,
    'Competition-\nReactive': competition_reactive,
    'Coverage-\nAware': coverage_aware,
    'Selective\nChallenger': selective_challenger,
}

strategy_results = {}

for strat_name, strat_fn in strategies.items():
    ominimo_price = strat_fn(predicted_cheapest, predicted_2nd_cheapest,
                              sample_coverage, n_quotes_per_profile)

    has_comp = ~np.isnan(predicted_cheapest)
    # Fix NaN prices (profiles with no competitors)
    ominimo_price = np.where(has_comp, ominimo_price, 0)

    total_wins = 0
    total_revenue = 0.0
    total_valid = 0
    wins_by_cov = {c: 0 for c in ['mtpl', 'limited_casco', 'casco']}
    rev_by_cov = {c: 0.0 for c in ['mtpl', 'limited_casco', 'casco']}
    count_by_cov = {c: 0 for c in ['mtpl', 'limited_casco', 'casco']}

    for sim in range(N_SIM_STRAT):
        noise = np.random.normal(error_means, error_stds, size=(len(sample_idx), 11))
        sim_prices = pred_prices + noise
        sim_prices = np.maximum(sim_prices, 1.0)
        sim_prices[~quoted_mask] = np.nan

        actual_cheapest_sim = np.nanmin(sim_prices, axis=1)
        wins = has_comp & (ominimo_price <= actual_cheapest_sim)

        total_wins += wins.sum()
        total_revenue += np.where(wins, ominimo_price, 0).sum()
        total_valid += has_comp.sum()

        for cov in ['mtpl', 'limited_casco', 'casco']:
            cm = sample_coverage == cov
            wins_by_cov[cov] += (wins & cm).sum()
            rev_by_cov[cov] += np.where(wins & cm, ominimo_price, 0).sum()
            count_by_cov[cov] += (has_comp & cm).sum()

    win_rate = total_wins / total_valid if total_valid > 0 else 0
    avg_rev = total_revenue / N_SIM_STRAT * scale_factor
    avg_winners = total_wins / N_SIM_STRAT
    rev_per_winner = (total_revenue / total_wins) if total_wins > 0 else 0
    avg_price = ominimo_price[has_comp].mean()

    cov_stats = {}
    for cov in ['mtpl', 'limited_casco', 'casco']:
        cwr = wins_by_cov[cov] / count_by_cov[cov] if count_by_cov[cov] > 0 else 0
        crpw = rev_by_cov[cov] / wins_by_cov[cov] if wins_by_cov[cov] > 0 else 0
        cov_stats[cov] = {'win_rate': cwr, 'rev_per_winner': crpw}

    strategy_results[strat_name] = {
        'win_rate': win_rate,
        'total_revenue': avg_rev,
        'rev_per_winner': rev_per_winner,
        'avg_price': avg_price,
        'n_winners': avg_winners,
        'by_coverage': cov_stats,
    }

    clean_name = strat_name.replace('\n', ' ')
    print(f"\n  {clean_name}:")
    print(f"    Win rate: {win_rate:.1%}, Avg price: €{avg_price:.1f}, "
          f"Rev/winner: €{rev_per_winner:.1f}, Total rev: €{avg_rev:,.0f}")
    for cov in ['mtpl', 'limited_casco', 'casco']:
        cs = cov_stats[cov]
        print(f"      {cov:>15}: win {cs['win_rate']:.1%}, rev/winner €{cs['rev_per_winner']:.1f}")

# ---- Chart 6: Strategy Comparison ----
print("\n  Generating strategy comparison chart...")

fig, axes = plt.subplots(1, 3, figsize=(18, 7))

strat_names = list(strategy_results.keys())
n_strats = len(strat_names)
x = np.arange(n_strats)

# Colors: highlight Selective Challenger
bar_colors = ['#90CAF9', '#90CAF9', '#90CAF9', '#90CAF9', '#4CAF50']
edge_colors = ['#1565C0', '#1565C0', '#1565C0', '#1565C0', '#2E7D32']

# Left: Win Rate
ax = axes[0]
win_rates = [strategy_results[s]['win_rate'] * 100 for s in strat_names]
bars = ax.bar(x, win_rates, color=bar_colors, edgecolor=edge_colors, linewidth=1.5)
ax.set_ylabel('Win Rate (%)', fontsize=11)
ax.set_title('Market Share', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strat_names, fontsize=8, ha='center')
for i, v in enumerate(win_rates):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9, fontweight='bold')

# Middle: Revenue per Winner (margin proxy)
ax = axes[1]
rpw = [strategy_results[s]['rev_per_winner'] for s in strat_names]
bars = ax.bar(x, rpw, color=bar_colors, edgecolor=edge_colors, linewidth=1.5)
ax.set_ylabel('Revenue per Customer (€)', fontsize=11)
ax.set_title('Revenue per Customer Won\n(proxy for margin)', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strat_names, fontsize=8, ha='center')
for i, v in enumerate(rpw):
    ax.text(i, v + 0.5, f'€{v:.0f}', ha='center', fontsize=9, fontweight='bold')

# Right: Total Revenue
ax = axes[2]
total_revs = [strategy_results[s]['total_revenue'] / 1e6 for s in strat_names]
bars = ax.bar(x, total_revs, color=bar_colors, edgecolor=edge_colors, linewidth=1.5)
ax.set_ylabel('Estimated Total Revenue (€M)', fontsize=11)
ax.set_title('Total Revenue\n(volume x margin)', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(strat_names, fontsize=8, ha='center')
for i, v in enumerate(total_revs):
    ax.text(i, v + 0.3, f'€{v:.1f}M', ha='center', fontsize=9, fontweight='bold')

plt.suptitle('Ominimo Pricing Strategy Comparison — Monte Carlo Simulation',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
path6 = os.path.join(OUT_DIR, '18_strategy_comparison.png')
plt.savefig(path6, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path6}")

# ---- Chart 7: Selective Challenger Breakdown ----
print("  Generating Selective Challenger breakdown chart...")

sc = strategy_results['Selective\nChallenger']
pl = strategy_results['Price Leader\n(always -3%)']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Left: Win rate by coverage for top 2 strategies
ax = axes[0]
covs = ['mtpl', 'limited_casco', 'casco']
cov_labels = ['MTPL', 'Limited Casco', 'Casco']
x_cov = np.arange(len(covs))
width = 0.35

sc_wr = [sc['by_coverage'][c]['win_rate'] * 100 for c in covs]
pl_wr = [pl['by_coverage'][c]['win_rate'] * 100 for c in covs]

ax.bar(x_cov - width/2, pl_wr, width, label='Price Leader (-3%)',
       color='#90CAF9', edgecolor='#1565C0', linewidth=1.5)
ax.bar(x_cov + width/2, sc_wr, width, label='Selective Challenger',
       color='#4CAF50', edgecolor='#2E7D32', linewidth=1.5)

for i in range(len(covs)):
    ax.text(i - width/2, pl_wr[i] + 0.5, f'{pl_wr[i]:.1f}%', ha='center', fontsize=9)
    ax.text(i + width/2, sc_wr[i] + 0.5, f'{sc_wr[i]:.1f}%', ha='center', fontsize=9)

ax.set_ylabel('Win Rate (%)', fontsize=11)
ax.set_title('Win Rate by Coverage Type', fontsize=13, fontweight='bold')
ax.set_xticks(x_cov)
ax.set_xticklabels(cov_labels, fontsize=10)
ax.legend(fontsize=9)

# Right: Revenue per winner by coverage (margin proxy)
ax = axes[1]
sc_rpw = [sc['by_coverage'][c]['rev_per_winner'] for c in covs]
pl_rpw = [pl['by_coverage'][c]['rev_per_winner'] for c in covs]

ax.bar(x_cov - width/2, pl_rpw, width, label='Price Leader (-3%)',
       color='#90CAF9', edgecolor='#1565C0', linewidth=1.5)
ax.bar(x_cov + width/2, sc_rpw, width, label='Selective Challenger',
       color='#4CAF50', edgecolor='#2E7D32', linewidth=1.5)

for i in range(len(covs)):
    ax.text(i - width/2, pl_rpw[i] + 0.5, f'€{pl_rpw[i]:.0f}', ha='center', fontsize=9)
    ax.text(i + width/2, sc_rpw[i] + 0.5, f'€{sc_rpw[i]:.0f}', ha='center', fontsize=9)

ax.set_ylabel('Revenue per Customer Won (€)', fontsize=11)
ax.set_title('Revenue per Customer (Margin Proxy)', fontsize=13, fontweight='bold')
ax.set_xticks(x_cov)
ax.set_xticklabels(cov_labels, fontsize=10)
ax.legend(fontsize=9)

plt.suptitle('Selective Challenger: Adapts Strategy by Segment',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
path7 = os.path.join(OUT_DIR, '19_recommended_strategy.png')
plt.savefig(path7, dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved: {path7}")

# =============================================
# SUMMARY
# =============================================
print("\n" + "=" * 70)
print("MONTE CARLO SIMULATION COMPLETE")
print("=" * 70)
print(f"\nSingle-strategy findings:")
print(f"  Revenue-maximizing price position: {best_discount:+.0%} vs cheapest competitor")
print(f"  At this level:")
print(f"    - Win rate: {best_wr:.1%} of customers choose Ominimo")
print(f"    - Average Ominimo price: €{best_ap:.1f}")
print(f"    - Revenue per customer won: €{best_rpw:.1f}")
print(f"    - Est. annual revenue potential: €{best_tr * scale_factor:,.0f}")

print(f"\nMulti-strategy comparison:")
best_strat = max(strategy_results.items(), key=lambda x: x[1]['total_revenue'])
print(f"  BEST STRATEGY: {best_strat[0].replace(chr(10), ' ')}")
print(f"    Win rate: {best_strat[1]['win_rate']:.1%}")
print(f"    Revenue per customer: €{best_strat[1]['rev_per_winner']:.1f}")
print(f"    Total revenue: €{best_strat[1]['total_revenue']:,.0f}")

print(f"\nAll charts saved to {OUT_DIR}/")
print(f"  18_strategy_comparison.png    — 5 strategies compared")
print(f"  19_recommended_strategy.png   — Selective Challenger breakdown")
