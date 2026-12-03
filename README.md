# Predicting the Next Trading Venue: CFM × ENS Data Challenge

> Machine learning on high-frequency market data: predicting which of six stock exchanges will execute the next trade, from order-book and trade-history snapshots.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-orange)
![Leaderboard](https://img.shields.io/badge/leaderboard-8th%20%2F%20110-gold)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

| | Accuracy (public leaderboard) |
|---|---|
| Benchmark (same venue as last trade) | 0.3621 |
| **Our final model** | **0.5026 (+38.8%), ranked 8th / 110** |

**Highlights**
- 🏦 **Finance problem:** smart order routing across 6 exchanges, from ~1M order-book snapshots
- 🛠️ **151 engineered features** built from market-microstructure intuition (spreads, liquidity, trade inertia)
- 🌲 **LightGBM + XGBoost ensemble**, validated on held-out trading days to avoid look-ahead leakage
- 🔍 **Post-competition code review:** a feature bug fixed, per-stock venue preferences added, full-data refit, moving the team from **26th to 8th**

---

## 1. The finance problem

In modern equity markets, the same stock trades simultaneously on several electronic exchanges (in the US: NYSE, NASDAQ, BATS, Direct Edge…). At every moment, market participants route their orders to the venue offering the best conditions: tightest spread, deepest liquidity, best price.

This challenge, [*Where will the next trade take place?*](https://challengedata.ens.fr/challenges/40), proposed by **Capital Fund Management (CFM)** on the ENS Challenge Data platform, asks: **given the current state of the market, on which of the 6 venues will the next trade happen?**

Understanding venue selection matters for **smart order routing**, **execution cost analysis** and **market microstructure research**.

## 2. The data

| | Train | Test |
|---|---|---|
| Market snapshots | ~960,000 | ~954,000 |
| Raw columns | 97 | 97 |

Each snapshot contains three blocks:

- **Order books of the 6 venues** (54 columns): best two bid/ask prices (relative to the aggregated mid-price), sizes at those levels (normalized by aggregated volume), last update timestamp.
- **Last 10 trades on the asset, all venues combined** (40 columns): venue, price, quantity, timestamp (µs since midnight).
- **Identifiers**: anonymized stock and day, row ID.

Target: `source_id ∈ {0, …, 5}`, a 6-class, **imbalanced** classification problem: venue 4 alone handles a third of the trades, venue 0 only 3.4%. Always predicting venue 4 would score 33.8%; repeating the last trade's venue (the benchmark) scores 36.2% on the public leaderboard.

<p align="center"><img src="figures/venue_distribution.png" width="650" alt="Share of trades per venue: 3.4%, 16.0%, 26.6%, 12.6%, 33.8%, 7.6%"></p>

> ⚠️ The data belongs to CFM and is not redistributed here. See [`data/README.md`](data/README.md) to download it.

## 3. Approach

```mermaid
flowchart LR
    A["Raw snapshot<br/>6 order books<br/>+ last 10 trades"] --> B["Feature engineering<br/>247 features"]
    B --> C["LightGBM"]
    B --> D["XGBoost"]
    C --> E["Blend<br/>50 / 50"]
    D --> E
    E --> F["Predicted venue<br/>0 … 5"]
```

### Feature engineering: 151 new features

The raw columns describe the market but don't expose its regularities. We built features grounded in market-microstructure intuition:

**Trade history: market inertia**
- Frequency of each venue among the last 10 trades
- Last venue, dominant venue, and whether they coincide
- Streak of consecutive trades on the same venue
- Time elapsed since each venue last traded

**Order books: cost and liquidity of trading**
- Bid-ask spread per venue, its rank across venues, gap to the best spread
- Best bid / best ask venue and per-venue price ranks
- Buy/sell order imbalance and a combined "venue quality" score
- Available volume and each venue's share of total liquidity

**Cross features: book ↔ last trade**
- Distance between the last trade price and each venue's bid/ask
- Whether the last trade price lay inside each venue's spread

**Stock-level venue preferences**
- Share of each venue in the observed trade history of the stock, overall and on the same day (computed from features only, never from labels)

### Why gradient boosting for market data

Gradient boosting builds decision trees sequentially: each new tree fits the errors (the gradient of the loss) left by the previous ones, scaled by a learning rate. It suits this problem well:

- **Non-linear thresholds.** Venue choice depends on rules like "the spread is the tightest *and* the venue traded recently". Trees capture such interactions; linear models don't.
- **Robust to outliers.** Market data has extreme values (volume spikes, empty books). Trees isolate them in a branch instead of letting them distort the whole model.
- **Interpretable.** Feature importance lets us check that the model relies on economically meaningful signals rather than noise.
- **Scales to ~1M rows** with histogram-based training.

### Models

| Model | Why |
|---|---|
| **LightGBM** | *Leaf-wise* growth: low bias, picks up fine-grained patterns, very fast |
| **XGBoost** | *Level-wise* growth with L1/L2 regularization: more conservative, lower variance |
| CatBoost | Tested (native categorical features); it scored slightly below the other two and is not part of the final blend |

### Validation and training

- **Validation holds out whole days** (20% of `day_id`s), so snapshots from the same trading day never sit on both sides of the split.
- **Early stopping** (80 rounds) on the held-out days picks the number of trees.
- **Refit:** each model is then retrained on 100% of the training data with that number of trees (+10%) before predicting the test set.

### Ensembling

Each model outputs class probabilities, blended with a weighted average whose weights are grid-searched (step 0.1) on validation. LightGBM and XGBoost grow trees differently, so their errors are only partly correlated: averaging tempers LightGBM's aggressive splits with XGBoost's more conservative ones. Best blend: **50% LightGBM + 50% XGBoost**.

## 4. Results

### Leaderboard

| Submission | Public score | Rank (public academic leaderboard) |
|---|---|---|
| Benchmark | 0.3621 | |
| Original submission (during the course) | 0.4990 | 26th / 111 |
| **Final model** | **0.5026** | **8th / 110** |

The private leaderboard is refreshed twice a year by the organizers; the final model's private score will be added after the next update (15 December 2026).

### Validation (held-out days)

| | LightGBM | XGBoost | Blend |
|---|---|---|---|
| Accuracy | 0.5094 | 0.5094 | **0.5100** |

<p align="center"><img src="figures/precision_per_venue.png" width="650" alt="Model precision per venue, from 40.4% to 56.0%, next to each venue's share of trades"></p>

The grey bars are what a random guesser would get for each venue. The model adds the most on rare venues: when it predicts venue 0, it is right 40.4% of the time, although only 3.4% of trades happen there.

### What drives the predictions

<p align="center"><img src="figures/feature_importance.png" width="650" alt="Top 20 features by LightGBM gain"></p>

- **Trading cost dominates.** Spread features (`spread_diff_3`, `spread_rank_2`, `spread_rank_4`…) are by far the most important: traders go where trading is cheapest.
- **Each stock has its favourite venues.** `stock_day_venue_share_2` is the 4th most important feature.
- **Recency matters.** `time_since_last_*` features enter the top 20 once computed correctly (see section 5).
- **Class imbalance** shows in per-venue precision, from 56.0% on the most frequent venue to 40.4% on the rarest.

## 5. What changed after the competition

The original submission scored 0.4990. Reviewing the code afterwards surfaced a few issues; fixing them took the model from 26th to 8th place.

| Original pipeline (`--features v1`) | Final pipeline (`--features v2`) |
|---|---|
| `time_since_last_*` used the **oldest** occurrence of each venue in the 10-trade window (loop-order bug) | Time since each venue's **most recent** trade |
| The row counter `ID` was used as a feature | `ID` dropped: it carries no signal |
| `stock_id` only used as a raw number | Per-stock and per-stock-day venue shares |
| Random validation split | Whole days held out |
| Final models trained on 80% of the data | Refit on 100% of the training data |

On the same held-out days, the blend improved from **0.5081 to 0.5100** in validation, and from **0.4990 to 0.5026** on the public leaderboard. The original pipeline stays reproducible with `--features v1 --split random`.

## 6. Limitations and next steps

- Validation accuracy (~0.510) is slightly above the leaderboard score (~0.503), which points to some distribution shift between the training and test periods.
- The ensemble weights are tuned on the same held-out days used for early stopping, so the validation score is slightly optimistic.
- Missing values are filled with a sentinel (999999) instead of using the boosters' native NaN handling.
- No automated hyperparameter search (e.g. Optuna), and no explicit treatment of class imbalance.
- The stock-level features look at all snapshots of a stock; a live routing system would compute them on past data only.

## 7. Repository structure

```
├── data/                     # not versioned, see data/README.md
├── src/
│   ├── features.py           # feature engineering (v1 / v2)
│   ├── train.py              # LightGBM / XGBoost / CatBoost training
│   └── ensemble.py           # weight search, figures, submission
├── notebooks/
│   └── walkthrough.ipynb     # step-by-step tour of the pipeline
├── report/
│   └── report_fr.pdf         # original course report (in French, original pipeline)
├── figures/
├── requirements.txt
└── README.md
```

## 8. Reproduce

```bash
pip install -r requirements.txt
# put the challenge files in data/ (see data/README.md)

python -m src.train --features v2 --split day --refit --models lgb xgb
python -m src.ensemble --run-dir outputs/v2_day_refit
# -> outputs/v2_day_refit/submission.csv
```

About 20 minutes on a laptop CPU. On macOS, LightGBM and XGBoost need OpenMP (`brew install libomp` or `conda install -c conda-forge llvm-openmp`). Add `--gpu` to run XGBoost on a CUDA GPU.

## Team

Team project carried out as part of the ENS Challenge Data, maintained by **Baptiste Aribaud**.

| Member | GitHub |
|---|---|
| Baptiste Aribaud | [@baptistearibaud88-collab](https://github.com/baptistearibaud88-collab) |
| Hugo Balquet | [@hugobalquet-coder](https://github.com/hugobalquet-coder) |
| Paul Riou Qian | [@paulriouqian](https://github.com/paulriouqian) |
| Alexandre Pezin | — |
