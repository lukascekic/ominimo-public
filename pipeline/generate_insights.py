"""
Generate presentation-ready visualizations from training data.
Runs locally on CPU — no GPU needed. Takes ~2-3 minutes.

Outputs: PNG files in presentation/ folder
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings('ignore')

if '__file__' in dir():
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
else:
    ROOT = os.getcwd()
os.chdir(ROOT)

OUT_DIR = 'presentation'
os.makedirs(OUT_DIR, exist_ok=True)

INSURERS = list('ABCDEFGHIJK')
PRICE_COLS = [f'Insurer_{x}_price' for x in INSURERS]

print("Loading data...")
train = pd.read_parquet('data/block1_train.parquet')

# Convert needed columns
for col in train.columns:
    if col in PRICE_COLS or col == 'quote_id':
        continue
    if train[col].dtype == 'object':
        converted = pd.to_numeric(train[col], errors='coerce')
        if converted.notna().sum() / max(train[col].notna().sum(), 1) > 0.95:
            train[col] = converted

train['contractor_birthdate'] = pd.to_datetime(train['contractor_birthdate'], format='mixed', dayfirst=True, errors='coerce')
train['driver_age'] = (pd.Timestamp('2025-07-01') - train['contractor_birthdate']).dt.days / 365.25
train['claim_free_years'] = pd.to_numeric(train['claim_free_years'], errors='coerce')

sns.set_theme(style='whitegrid', font_scale=1.2)
COLORS = sns.color_palette('tab10', 11)

# =============================================
# 1. INSURER PRICE CORRELATION HEATMAP
# =============================================
print("1/7 Correlation heatmap...")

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

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(price_corr.astype(float), annot=True, fmt='.2f', cmap='RdYlGn',
            vmin=0.3, vmax=1.0, square=True, ax=ax,
            cbar_kws={'label': 'Price Correlation'})
ax.set_title('Insurer Price Correlation Matrix\nHow similarly do competitors price?', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/01_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 2. QUOTE RATE BY INSURER
# =============================================
print("2/7 Quote rates...")

quote_rates = {}
for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    quote_rates[ins] = train[pcol].notna().mean() * 100

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(INSURERS, [quote_rates[ins] for ins in INSURERS], color=COLORS)
ax.set_ylabel('Quote Rate (%)')
ax.set_xlabel('Insurer')
ax.set_title('How selective is each insurer?\nPercentage of customer profiles that receive a quote', fontsize=14, fontweight='bold')
ax.set_ylim(0, 105)
for bar, ins in zip(bars, INSURERS):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{quote_rates[ins]:.0f}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/02_quote_rates.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 3. QUOTE RATE BY COVERAGE TYPE
# =============================================
print("3/7 Quote rates by coverage...")

coverage_types = ['mtpl', 'limited_casco', 'casco']
coverage_labels = ['MTPL\n(Third-party only)', 'Limited Casco\n(Partial coverage)', 'Casco\n(Full coverage)']

fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
for idx, (cov, label) in enumerate(zip(coverage_types, coverage_labels)):
    mask = train['coverage'] == cov
    rates = []
    for ins in INSURERS:
        pcol = f'Insurer_{ins}_price'
        rates.append(train.loc[mask, pcol].notna().mean() * 100)
    axes[idx].bar(INSURERS, rates, color=COLORS)
    axes[idx].set_title(label, fontsize=12, fontweight='bold')
    axes[idx].set_ylim(0, 105)
    axes[idx].set_xlabel('Insurer')
    if idx == 0:
        axes[idx].set_ylabel('Quote Rate (%)')
    for i, (ins, rate) in enumerate(zip(INSURERS, rates)):
        if rate < 20:
            axes[idx].text(i, rate + 2, f'{rate:.0f}%', ha='center', fontsize=8, color='red', fontweight='bold')

fig.suptitle('Market Segmentation: Who competes where?', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/03_quote_by_coverage.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 4. PRICE DISTRIBUTION BY INSURER (box plot)
# =============================================
print("4/7 Price distributions...")

price_data = []
for ins in INSURERS:
    pcol = f'Insurer_{ins}_price'
    prices = train[pcol].dropna()
    # Cap at 99th percentile for visualization
    cap = prices.quantile(0.99)
    prices_capped = prices[prices <= cap]
    for p in prices_capped.sample(min(5000, len(prices_capped)), random_state=42):
        price_data.append({'Insurer': ins, 'Price': p})

price_df = pd.DataFrame(price_data)
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=price_df, x='Insurer', y='Price', ax=ax, palette='tab10')
ax.set_ylabel('Monthly Premium (EUR)')
ax.set_title('Price Distribution by Insurer (99th percentile cap)\nWho is expensive? Who is cheap?', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/04_price_distributions.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 5. MEAN PRICE BY COVERAGE TYPE
# =============================================
print("5/7 Price by coverage type...")

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(INSURERS))
width = 0.25

for idx, (cov, color) in enumerate(zip(coverage_types, ['#2196F3', '#FF9800', '#F44336'])):
    mask = train['coverage'] == cov
    means = []
    for ins in INSURERS:
        pcol = f'Insurer_{ins}_price'
        m = train.loc[mask, pcol].dropna()
        means.append(m.mean() if len(m) > 0 else 0)
    ax.bar(x + idx * width, means, width, label=cov.upper(), color=color, alpha=0.8)

ax.set_xlabel('Insurer')
ax.set_ylabel('Mean Price (EUR)')
ax.set_title('Average Price by Coverage Type\nSome insurers charge MORE for basic coverage!', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(INSURERS)
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/05_price_by_coverage.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 6. CLAIM-FREE YEARS vs PRICE
# =============================================
print("6/7 Claim-free years impact...")

fig, ax = plt.subplots(figsize=(12, 6))
cfy = train['claim_free_years'].dropna()
# Bin claim_free_years
bins = [-5, 0, 2, 5, 10, 15, 20, 100]
labels_cfy = ['<0\n(claims)', '0\n(new)', '1-2', '3-5', '6-10', '11-15', '16+']
train['cfy_group'] = pd.cut(cfy, bins=bins, labels=labels_cfy)

for i, ins in enumerate(['A', 'C', 'E', 'K']):  # representative sample
    pcol = f'Insurer_{ins}_price'
    mask = train[pcol].notna() & train['cfy_group'].notna()
    grouped = train.loc[mask].groupby('cfy_group')[pcol].mean()
    ax.plot(grouped.index, grouped.values, 'o-', label=f'Insurer {ins}', linewidth=2, markersize=8)

ax.set_xlabel('Claim-Free Years')
ax.set_ylabel('Mean Price (EUR)')
ax.set_title('Impact of Claim-Free Years on Price\nThe #1 pricing factor across all insurers', fontsize=14, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/06_claim_free_impact.png', dpi=150, bbox_inches='tight')
plt.close()

# =============================================
# 7. NUMBER OF QUOTES PER PROFILE
# =============================================
print("7/7 Quotes per profile...")

n_quotes = train[PRICE_COLS].notna().sum(axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
counts = n_quotes.value_counts().sort_index()
bars = ax.bar(counts.index, counts.values, color='steelblue')
ax.set_xlabel('Number of Insurers Quoting')
ax.set_ylabel('Number of Profiles')
ax.set_title(f'How many quotes does each customer get?\nAverage: {n_quotes.mean():.1f} out of 11 insurers',
             fontsize=14, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, p: f'{x/1000:.0f}K'))

# Highlight 0 quotes
if 0 in counts.index:
    bars[0].set_color('red')
    ax.annotate(f'{counts[0]:,}\nunserved!', xy=(0, counts[0]), xytext=(1.5, counts[0]*1.1),
                arrowprops=dict(arrowstyle='->', color='red'), fontsize=10, color='red', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/07_quotes_per_profile.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\nAll visualizations saved to {OUT_DIR}/")
print("Files:")
for f in sorted(os.listdir(OUT_DIR)):
    if f.endswith('.png'):
        print(f"  {f}")
print("\nDone!")
