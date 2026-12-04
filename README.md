# Where Will the Next Trade Happen? CFM × ENS Data Challenge

> Machine learning on high-frequency market data: predicting which of six competing exchanges will execute the next trade on a stock, from order-book and trade-history snapshots.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-brightgreen)
![XGBoost](https://img.shields.io/badge/XGBoost-gradient%20boosting-orange)
![Leaderboard](https://img.shields.io/badge/leaderboard-8th%20%2F%20110-gold)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

| The market question | The ML answer | The result |
|---|---|---|
| A stock trades on 6 competing venues. Given their order books and the last 10 trades, where will the next trade execute? | 151 market-microstructure features, LightGBM + XGBoost ensemble validated on held-out trading days, then refit on the full training set | **8th / 110** on the public leaderboard<br>accuracy **0.5026** vs 0.3621 for the benchmark (**+14.1 pts**) |

**Highlights**
- **Market microstructure:** ~1M snapshots of 6 order books + the last 10 trades, 6-class imbalanced classification
- **151 engineered features** grounded in trading intuition: spreads, liquidity, trade inertia, per-stock venue habits
- **Gradient-boosting ensemble:** LightGBM and XGBoost with early stopping, full-data refit and a validated 50/50 blend
- **Honest evaluation:** whole trading days held out for validation, known limitations documented below

---

## 1. The finance problem

Modern equity markets are fragmented: the same stock trades simultaneously on several electronic venues (in the US, for instance, NYSE, NASDAQ or Cboe). At every moment, brokers and algorithms decide where to send their orders, depending on price, spread, available liquidity, fees and habits.

This challenge, [*Where will the next trade take place?*](https://challengedata.ens.fr/challenges/40), proposed by Capital Fund Management (CFM) on the ENS Challenge Data platform, asks: given the current state of the market, on which of the 6 venues will the next trade happen?

Knowing where liquidity is about to be consumed is exactly the information a smart order router needs, and it matters for execution cost analysis and market microstructure research. The venues, stocks and days are anonymized; the market is not disclosed.

## 2. The data

| | Train | Test |
|---|---|---|
| Market snapshots | ~960,000 | ~954,000 |
| Raw columns | 97 | 97 |

Each snapshot contains three blocks:

- **Order books of the 6 venues** (54 columns): best two bid/ask prices (relative to the aggregated mid-price), sizes at those levels (normalized by aggregated volume), last update timestamp.
- **Last 10 trades on the asset, all venues combined** (40 columns): venue, price (relative to the mid-price), quantity, timestamp (µs since midnight).
- **Identifiers**: anonymized stock and day, row ID.

Target: `source_id ∈ {0, …, 5}`, a 6-class, imbalanced classification problem: the six venues handle 3.4%, 16.0%, 26.6%, 12.6%, 33.8% and 7.6% of the trades. Always predicting venue 4 would score 33.8%; repeating the last trade's venue (the official benchmark) scores 36.2% on the public leaderboard.

> ⚠️ The data belongs to CFM and is not redistributed here. See [`data/README.md`](data/README.md) to download it.

## 3. Approach

<p align="center"><img src="figures/pipeline.png" width="900" alt="Pipeline: raw snapshot (97 columns) → features (96 raw + 151 new = 247 inputs) → validation split on 20% of trading days → LightGBM and XGBoost with early stopping → refit on 100% of training data → 50/50 blend → predicted venue"></p>

### Feature engineering: 151 new features

The raw columns describe the market but don't expose its regularities. We built 151 features in four families. The models see them together with 96 of the raw columns (the row counter `ID` is dropped): 96 + 151 = 247 inputs.

**Full list → [Feature guide](docs/features.md)**: what each feature measures, how it is computed and why it helps.

| Family | Features | Examples |
|---|---|---|
| **Trade history**: market inertia | 23 | frequency of each venue in the last 10 trades, last and dominant venue, streaks, time since each venue last traded |
| **Order books**: cost and liquidity | 85 | spread per venue, its rank and gap to the best spread, best bid/ask venue, price ranks, order imbalance, share of total liquidity |
| **Cross features**: book ↔ last trade | 30 | distance between the last trade price and each venue's bid/ask, whether it lay inside each venue's spread |
| **Stock-level venue habits** | 13 | share of each venue in the trade history of the stock, overall and on the same day |

### Models and training

Gradient-boosted trees fit this problem: venue choice follows non-linear rules ("tightest spread *and* traded recently"), market data has extreme values, and histogram-based training scales to ~1M rows.

| | LightGBM | XGBoost |
|---|---|---|
| Tree growth | leaf-wise, 127 leaves | level-wise, depth 8 |
| Learning rate | 0.03 | 0.05 |
| Regularization | L1 0.5, L2 1.0, min 40 rows per leaf | L1 0.5, L2 1.0, min child weight 5 |
| Subsampling | 80% rows, 85% features | 80% rows, 85% features |
| Trees after refit | 445 | 548 |

- **Loss:** multiclass log-loss; models output a probability for each venue.
- **Validation:** 20% of the trading days are held out, so snapshots from the same day never sit on both sides of the split.
- **Early stopping** (80 rounds without improvement) picks the number of trees.
- **Refit:** each model is retrained on 100% of the training data with that number of trees +10%, then predicts the test set. About 4–5 minutes per model on a laptop CPU.
- **Ensemble:** class probabilities are averaged with weights grid-searched (step 0.1) on validation. LightGBM and XGBoost grow trees differently, so their errors are only partly correlated. Best blend: **50% LightGBM + 50% XGBoost**.
- **CatBoost** was also tried for its native handling of categorical variables (such as the last venue). It scored slightly below the other two (0.5067 vs 0.508 in validation during the competition) and brought no stable gain to the blend, so it was left out.

Both models converge to the same validation log-loss (about 1.256). Early stopping picks 405 trees for LightGBM and 499 for XGBoost; the refit adds 10%, hence the 445 and 548 trees above.

<details>
<summary>Learning curves</summary>
<br>

<p align="center"><img src="figures/learning_curves.png" width="650" alt="Validation log-loss against the number of trees for LightGBM and XGBoost, both flattening around 1.256"></p>

</details>

## 4. Results

| Submission | Public accuracy |
|---|---|
| Benchmark (same venue as the last trade) | 0.3621 |
| **Final model** | **0.5026: 8th / 110** on the public leaderboard |

Validation on held-out days: LightGBM 0.5094, XGBoost 0.5094, **blend 0.5100**. The team made 12 submissions over the whole challenge.

<p align="center"><img src="figures/precision_per_venue.png" width="650" alt="Model precision per venue, from 40.4% to 56.0%, next to each venue's share of trades"></p>

The grey bars are the precision a random guesser would get for each venue, i.e. its share of trades. Precision is highest on the busiest venue (56.0% on venue 4), but the gain over chance is largest on rare venues: when the model predicts venue 0, it is right 40.4% of the time, although only 3.4% of trades happen there.

Recall gives the other half of the picture. The model finds two thirds of the trades on the two busiest venues (66% on venue 2, 67% on venue 4) but only 12% on venue 0 and 19% on venue 5. When the signal is weak it falls back on the busy venues, and it only bets on a rare one when the evidence is strong, which is why its precision there stays high.

<details>
<summary>Confusion matrix</summary>
<br>

<p align="center"><img src="figures/confusion_matrix.png" width="520" alt="Confusion matrix on held-out days: recall of 12%, 24%, 66%, 42%, 67% and 19% for venues 0 to 5"></p>

</details>

### What drives the predictions, and what it says about the market

<p align="center"><img src="figures/feature_importance_by_family.png" width="650" alt="Share of LightGBM gain by feature family: order books 51%, stock-level venue habits 13%, raw order books 11%, trade history 11%, raw last 10 trades 8%, cross features 6%, identifiers 1%"></p>

The 151 engineered features carry 80% of the model's total gain, the 96 raw columns 20%: most of the predictive power comes from the feature engineering. Feature by feature:

- **Trading cost comes first.** Spread features (`spread_diff_3`, `spread_rank_2`, `spread_rank_4`…) dominate: liquidity is consumed where trading is cheapest.
- **Each stock has its habits.** `stock_day_venue_share_2` is the 4th most important feature: order flow on a given stock and day tends to keep going to the same venues, plausibly because of the routing choices of the brokers active on it.
- **Trade direction matters.** `0_price` is the last trade price minus the mid-price: its sign tells whether the last trade was buyer- or seller-initiated, i.e. which side of the books was being consumed.
- **Recency matters.** `time_since_last_*` features enter the top 20: a venue that just traded is likely to trade again.

Venue fees (maker-taker vs inverted pricing) and queue lengths probably explain part of what remains, but the anonymized data does not allow testing it.

<details>
<summary>Top 20 features</summary>
<br>

<p align="center"><img src="figures/feature_importance.png" width="650" alt="Top 20 features by LightGBM gain"></p>

</details>

## 5. After the competition

After the course ended, we reviewed our code and kept improving the model. That work led to the final score above:

- a bug fixed in the `time_since_last_*` features, which used the oldest occurrence of each venue in the 10-trade window instead of the most recent one;
- the stock-level venue features added, and the row counter `ID` removed from the inputs;
- validation on whole held-out days, and a refit of each model on the full training set.

The pipeline submitted during the course remains reproducible with `--features v1 --split random`.

## 6. Limitations and next steps

- Validation accuracy (~0.510) is slightly above the leaderboard score (~0.503), which points to some distribution shift between the training and test periods.
- The ensemble weights are tuned on the same held-out days used for early stopping, so the validation score is slightly optimistic.
- Missing values are filled with a sentinel (999999) instead of using the boosters' native NaN handling.
- No automated hyperparameter search (e.g. Optuna), and no explicit treatment of class imbalance.
- The stock-level features average over all snapshots of a stock and day, including later ones, so they carry a little information from later in the day; a live system would compute them on past data only ([details](docs/features.md#4-stock-level-venue-habits)).

## 7. Repository structure

```
├── data/                     # not versioned, see data/README.md
├── src/
│   ├── features.py           # feature engineering
│   ├── train.py              # LightGBM / XGBoost / CatBoost training
│   └── ensemble.py           # weight search, figures, submission
├── docs/
│   └── features.md           # guide to all 151 engineered features
├── notebooks/
│   └── walkthrough.ipynb     # step-by-step tour of the pipeline, with its results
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

Built by four classmates in the Double Licence Intelligence Artificielle et Sciences des Organisations (double bachelor's degree in AI and organization sciences) at Université Paris Dauphine – PSL, as part of the ENS Challenge Data. Maintained by Baptiste Aribaud.

| Member | GitHub |
|---|---|
| Baptiste Aribaud | [@baptistearibaud88-collab](https://github.com/baptistearibaud88-collab) |
| Hugo Balquet | [@hugobalquet-coder](https://github.com/hugobalquet-coder) |
| Paul Riou Qian | [@paulriouqian](https://github.com/paulriouqian) |
| Alexandre Pezin | — |
