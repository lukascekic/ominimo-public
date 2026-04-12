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

**CatBoost with time-blocked cross-validation**: 11 independent models, one per insurer.

Key design decisions:
- Each model trains only on rows where that insurer quoted (non-null price)
- Log1p target transformation to handle right-skewed prices
- 5 validation folds made of consecutive time blocks (fold boundaries come from `TimeSeriesSplit`) instead of random KFold. Each model is trained on all rows outside its validation block. For four of the five folds that includes rows that come after the block, so this is blocked cross-validation and not a strict train-on-past split
- CatBoost with native categorical support — no label encoding needed
- MAE loss function (`loss_function='MAE'`) aligned with competition metric

### Feature Engineering

Built by `build_features` in `pipeline/train_catboost_ts_5k.py`:

- **Date features:** driver age, three vehicle registration ages and time since the last inspection (all in years), days until the inspection expires
- **Driver age:** squared, young driver (under 25) and senior driver (over 65) flags
- **Claim-free years:** squared, signed log, malus flag, maximum bonus flag, new driver flag
- **Deductible features:** mean, std, min, max, range and number of distinct values across insurers, number of insurers that quoted, and for each insurer a quoted flag and the log of its deductible
- **Quote pattern:** the combination of insurers that quoted, as one categorical feature
- **Vehicle features:** value per year of age, power-to-weight ratio, engine size per cylinder
- **Interaction:** municipality crime rate × vehicle value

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

Leaderboard scores are the ones shown by the competition platform. They cannot be reproduced from this repository, because the test prices are not public.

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

The simulation uses out-of-fold predictions on the training data, averaged over the model variants listed in `oof_files` in `pipeline/monte_carlo_pricing.py`. These are not the predictions of the final 4-model ensemble, which is computed on the test set.

1. For each customer, sample 500 possible competitor price sets by adding Gaussian noise scaled to our prediction error
2. For each scenario, test whether Ominimo wins the customer under a given pricing strategy
3. Aggregate win rates and revenue across all scenarios

This produces **robust estimates that account for prediction uncertainty**, not just best-case-scenario numbers.

### 5 Strategies Compared

| Strategy | Win rate | Revenue per customer won | Estimated total revenue |
|----------|----------|--------------------------|-------------------------|
| Price Leader | 35.7% | €128 | €24.6M |
| Smart Second | 19.2% | €148 | €15.3M |
| Competition-Reactive | 32.0% | €115 | €19.8M |
| Coverage-Aware | 33.3% | €126 | €22.7M |
| Selective Challenger | 31.6% | €115 | €19.6M |

Values are read from `presentation/18_strategy_comparison.png`, which `pipeline/monte_carlo_pricing.py` produces. The strategy comparison uses 300 iterations per customer. These are simulation estimates, not realized revenue.


---

## Key Findings

**Time-blocked validation tracked the leaderboard better.** The training data covers 4 weeks, with test data from weeks 5–6. With random KFold (depth 8) the CV score was 5.67 and the leaderboard score 7.45, a 31% gap. With time-blocked folds (depth 6) the CV score was 7.86 and the leaderboard score 7.64, a -3% gap. The two runs also differ in tree depth, so the smaller gap cannot be credited to the fold scheme alone. In four of the five folds the model still trains on rows that come after the validation block.

**CatBoost handles categoricals natively.** Categorical columns are passed to CatBoost as strings, so no label encoding is needed.

**Insurer H quotes far fewer customers.** In the exploratory analysis (`pipeline/eda.py`) it quoted 20.9% of customers (97% for Insurer A) and 4% of casco policies, and its prices correlated less with the other insurers (0.39–0.69).

**Deductible columns are used as quote indicators.** Prices are not available in the test set. The pipeline uses a non-null deductible as a proxy for whether an insurer quoted. This could not be checked against test prices.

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
