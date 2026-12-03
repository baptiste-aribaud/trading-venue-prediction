# Feature guide

This page explains every feature the model uses: what it measures, how it is computed, and why it can help predict the venue of the next trade. The code is in [`src/features.py`](../src/features.py).

**How to read it.** There are 6 venues, numbered 0 to 5. Most features exist once per venue: `spread_v` stands for the six columns `spread_0` … `spread_5`. Prices are expressed relative to the aggregated mid-price, sizes relative to the aggregated volume, times in microseconds since midnight.

## At a glance

| | Columns | |
|---|---|---|
| Raw columns of the challenge | 97 | |
| − row counter `ID` | −1 | a row number, carries no information |
| + [Trade history](#1-trade-history-market-inertia) | +23 | where did the recent trades happen? |
| + [Order books](#2-order-books-cost-and-liquidity) | +85 | where is it cheapest and easiest to trade right now? |
| + [Cross features](#3-cross-features-last-trade-vs-each-book) | +30 | how does the last trade compare with each venue's prices? |
| + [Stock-level venue habits](#4-stock-level-venue-habits) | +13 | which venues does this stock usually trade on? |
| **Model inputs** | **247** | 96 raw + 151 engineered |

Missing values (an empty book, a venue absent from the last 10 trades) are replaced by the marker 999999.

---

## 1. Trade history: market inertia

**The idea.** Order flow is persistent. If the last trades happened on a venue, the next one often does too: the same algorithm may still be working a large order there, or the venue may be where the liquidity sits at the moment.

| Feature | Count | What it measures |
|---|---|---|
| `trade_freq_v` | 6 | Number of the last 10 trades that executed on venue *v* |
| `last_venue` | 1 | Venue of the most recent trade |
| `dominant_venue` | 1 | Most frequent venue among the last 10 trades |
| `dominant_is_last` | 1 | 1 if the most recent trade happened on the dominant venue |
| `streak` | 1 | How many of the 3 most recent pairs of consecutive trades share the same venue (0 to 3) |
| `streak_full` | 1 | Number of consecutive most-recent trades on the last venue (1 to 10) |
| `last_trade_time_v` | 6 | Time of the most recent trade on venue *v* within the 10-trade window |
| `time_since_last_v` | 6 | Time elapsed since venue *v* last traded, measured from the most recent trade |

## 2. Order books: cost and liquidity

**The idea.** A trader who wants to buy or sell now looks at the venues' order books. They tend to go where the spread is tightest (cheapest to trade), where the best price is quoted, and where enough volume is displayed to fill the order.

**Spread: the cost of trading**

| Feature | Count | What it measures |
|---|---|---|
| `spread_v` | 6 | Best ask − best bid on venue *v* |
| `spread_min` | 1 | Tightest spread across the 6 venues |
| `spread_diff_v` | 6 | How much wider venue *v*'s spread is than the tightest one (0 = tightest) |
| `spread_rank_v` | 6 | Rank of venue *v*'s spread, 1 = tightest |
| `best_spread_venue` | 1 | Venue with the tightest spread |
| `last_venue_has_best_spread` | 1 | 1 if the last trade's venue also has the tightest spread |

**Best prices: who quotes the best bid and ask**

| Feature | Count | What it measures |
|---|---|---|
| `best_bid_venue`, `best_ask_venue` | 2 | Venue with the highest bid / the lowest ask |
| `is_best_bid_v`, `is_best_ask_v` | 12 | 1 if venue *v* quotes the best bid / the best ask |
| `bid_rank_v`, `ask_rank_v` | 12 | Rank of venue *v*'s bid (1 = highest) and ask (1 = lowest) |
| `bid_diff_from_best_v`, `ask_diff_from_best_v` | 12 | Distance between venue *v*'s bid / ask and the best one |
| `last_venue_has_best_bid`, `last_venue_has_best_ask` | 2 | 1 if the last trade's venue also quotes the best bid / ask |

**Liquidity: how much can be traded**

| Feature | Count | What it measures |
|---|---|---|
| `volume_v` | 6 | Quantity displayed on venue *v*, both sides, best two levels |
| `volume_ratio_v` | 6 | Venue *v*'s share of the total displayed quantity |
| `imbalance_v` | 6 | (bid quantity − ask quantity) / total on venue *v*, from −1 (sellers dominate) to +1 (buyers dominate) |
| `quality_v` | 6 | Imbalance divided by spread: a combined score of a venue's attractiveness |

## 3. Cross features: last trade vs. each book

**The idea.** The last trade price tells which side of the market was active. A trade close to the ask was probably initiated by a buyer, one close to the bid by a seller. Comparing it with each venue's prices shows which venues could have filled that kind of order.

| Feature | Count | What it measures |
|---|---|---|
| `last_price_minus_bid_v` | 6 | Last trade price − best bid of venue *v* |
| `ask_minus_last_price_v` | 6 | Best ask of venue *v* − last trade price |
| `last_price_minus_bid1_v` | 6 | Same, with the second-best bid |
| `ask1_minus_last_price_v` | 6 | Same, with the second-best ask |
| `last_price_inside_spread_v` | 6 | 1 if the last trade price lies between venue *v*'s best bid and best ask |

## 4. Stock-level venue habits

**The idea.** Each stock has its usual venues, for instance because the brokers who trade it route their orders in a consistent way. The model does not know the stock's name, but it can measure its habits from the data.

| Feature | Count | What it measures |
|---|---|---|
| `stock_venue_share_v` | 6 | Share of venue *v* in the trade histories of this stock, over all days |
| `stock_day_venue_share_v` | 6 | Same, on this stock and this day only |
| `stock_share_of_last_venue` | 1 | Share of the last trade's venue in this stock's habits |

**How they are computed.** For each snapshot we already know the venues of its last 10 trades. We average these over all snapshots of the same stock (and of the same stock on the same day), in the training and test sets together. No label is used.

**A limit to keep in mind.** The average covers *all* snapshots of the day, including later ones. Example: for a snapshot taken at 10:00, the average also includes a snapshot taken at 10:05. The last 10 trades seen at 10:05 may include the trade that came right after 10:00, which is precisely what the model must predict for the 10:00 snapshot. These features therefore carry a little information from later in the day. This is allowed in the challenge, since the test set provides the same data and the validation uses it the same way, but a live system could only compute them from past data.

---

The most important features for the final model are shown in the [README](../README.md#what-drives-the-predictions-and-what-it-says-about-the-market).
