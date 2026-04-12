# Ominimo Insurance Hackathon — 2nd Place

**Competition:** Ominimo Insurance Hackathon (24-hour)
**Result:** 2nd place out of all competing teams
**Final score:** 8.3580 MAE (private leaderboard)
**Task:** Reverse-engineer the pricing strategies of 11 car insurance competitors and predict what premium each would quote for any given customer profile.

---

## Problem

Given 541,292 rows of historical car insurance quotes from 11 insurers (A–K), predict the price each insurer would offer for 306,308 new customer profiles (public + private test set).

- **Metric:** Pooled MAE across all 11 insurers (lower is better)
- **Format:** Multi-target regression — 11 price predictions per row
- **Challenge:** Each insurer quotes a different subset of customers (21%–97% quote rate), prices are right-skewed, and data is structured across 4 weeks of training + 2 weeks of test

---

## Solution

### Model

**CatBoost with TimeSeriesSplit cross-validation** — 11 independent models, one per insurer.

Key design decisions:
- Each model trains only on rows where that insurer quoted (non-null price)
- Log1p target transformation to handle right-skewed prices
- TimeSeriesSplit (5 folds) instead of KFold — reduced CV-LB gap from +31% to -3%
- CatBoost with native categorical support — no label encoding needed
- MAE loss function (`loss_function='MAE'`) aligned with competition metric

### Feature Engineering (177 features)

- **Date features:** driver age, vehicle age, days since inspection, inspection remaining days
- **Deductible features:** cross-insurer deductible aggregates (mean, std, min, max, range), quote indicators derived from deductible missingness (available in test set!)
- **Claim-free years:** squared, log-transformed, malus indicator, deviation from age-expected
- **Vehicle features:** value per age, power-to-weight ratio, engine size per cylinder
- **Location:** 90+ postal code statistics (demographics, housing, distances)
- **Categorical interactions:** coverage × maker, coverage × province, fuel × coverage
- **Missing value indicators:** per-column + total missing count

### Ensemble

4 models averaged with equal weights:
1. CatBoost TS depth=6, seed=42
2. CatBoost TS depth=6, seed=123
3. CatBoost TS depth=6, seed=456
4. CatBoost TS depth=8, seed=42

Each seed produces slightly different predictions; averaging cancels out random noise.

| Model | Public LB MAE |
|-------|--------------|
| Single model (seed 42) | 7.5043 |
| 3-seed average | 7.4277 |
| 4-model blend (3x d6 + d8) | **7.4015** |

---

## Repository Structure

```
pipeline/
├── eda.py                          # Exploratory data analysis
├── train_catboost_ts_5k.py         # Main model (best single model)
├── train_catboost_ts_5k_seed123.py # Seed variant
├── train_catboost_ts_5k_seed456.py # Seed variant
├── train_catboost_ts_d8.py         # Depth-8 variant
├── ensemble_seed_avg.py            # Final ensemble (4-model average)
├── train_lgbm.py                   # LightGBM baseline
├── train_lgbm_ts.py                # LightGBM with TimeSeriesSplit
├── strategic_analysis.py           # Market structure analysis
├── monte_carlo_pricing.py          # Pricing strategy simulation
├── generate_insights.py            # Presentation insights
└── feature_importance_fast.py      # Feature importance analysis

presentation/
└── *.png                           # 19 analysis charts
```

---

## From Predictions to Business Strategy

The model outputs aren't just competition predictions, we used them to simulate how Ominimo should actually price its own policies.

### Monte Carlo Pricing Simulation

Our predictions have uncertainty (~8 EUR MAE). A naive approach would set prices based on point estimates and risk being wrong. Instead, we ran a **Monte Carlo simulation** (500 iterations × 50,000 customers = 25M simulations):

1. For each customer, sample 500 possible competitor price sets by adding Gaussian noise scaled to our prediction error
2. For each scenario, test whether Ominimo wins the customer under a given pricing strategy
3. Aggregate win rates and revenue across all scenarios

This produces **robust estimates that account for prediction uncertainty**, not just best-case-scenario numbers.

### 5 Strategies Compared

| Strategy | Win Rate | Revenue/Customer | Total Revenue |
|----------|----------|-----------------|---------------|
| Price Leader | 35.7% | €120 | €24.6M |
| Coverage-Aware | 33.3% | €126 | €22.7M |
| Smart Second | 19.2% | €148 | €15.3M |
| Selective Challenger | 31.8% | €115 | €19.8M |


---

## Key Findings

**TimeSeriesSplit is critical.** The training data covers 4 weeks, with test data from weeks 5–6. Using KFold ignores temporal structure and causes a +31% CV-LB gap (CV looks better than actual performance). TimeSeriesSplit simulates real deployment conditions and gives a reliable -3% gap.

**CatBoost handles categoricals natively.** XGBoost with label encoding treats categories as ordinal numbers (e.g., "Toyota" < "BMW" makes no sense). CatBoost's native categorical handling was the single biggest differentiator vs other algorithms.

**Insurer H is a market outlier.** It quotes only 20.9% of customers (vs 97% for Insurer A) and has near-zero coverage for casco policies (4%). Its pricing correlates weakly (0.39–0.69) with other insurers — it uses a completely different risk model.

**Deductible columns are quote proxies in test data.** Since prices aren't available in test, deductible missingness perfectly mirrors which insurers quoted each customer — enabling powerful cross-insurer meta-features.

---

## Stack

- Python 3.10+
- CatBoost 1.2+
- LightGBM 4.0+
- pandas, numpy, scikit-learn
- Kaggle GPU T4 x2 (training)

## Requirements

```bash
pip install -r requirements.txt
```

---

*Built at the Ominimo Insurance Hackathon — 24 hours*
