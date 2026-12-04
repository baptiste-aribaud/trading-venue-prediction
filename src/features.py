"""Feature engineering for the CFM venue-prediction challenge.

Turns the 97 raw columns (order books of 6 venues + last 10 trades + ids)
into the model inputs: 235 columns with the v1 features, 247 with v2
(row ID dropped, 151 engineered features). Logic is identical to the competition notebook;
the code is restructured to build all new columns at once (no DataFrame
fragmentation) and to apply the same transform to train and test.
"""
import re

import numpy as np
import pandas as pd

N_VENUES = 6
N_TRADES = 10
FILL_VALUE = 999_999  # missing value marker: an empty book is economically unattractive

CATEGORICAL_FEATURES = [
    "last_venue", "best_spread_venue", "dominant_venue", "best_bid_venue", "best_ask_venue",
]

VENUES = range(N_VENUES)
TRADES = range(N_TRADES)


def _best_venue(frame: pd.DataFrame, how: str) -> pd.Series:
    """Column label of the row-wise min/max, NaN when the whole row is missing.

    Same result as DataFrame.idxmin/idxmax under pandas 2, but does not raise
    on all-NaN rows (pandas >= 3 raises there).
    """
    values = frame.to_numpy(dtype=float)
    all_nan = np.isnan(values).all(axis=1)
    if how == "min":
        idx = np.nanargmin(np.where(all_nan[:, None], 0.0, values), axis=1)
    else:
        idx = np.nanargmax(np.where(all_nan[:, None], 0.0, values), axis=1)
    out = pd.Series(np.asarray(frame.columns)[idx], index=frame.index, dtype=float)
    out[all_nan] = np.nan
    return out


def _trade_history_features(df: pd.DataFrame) -> dict:
    """Market inertia: where did recent trades happen?"""
    f = {}
    src = pd.DataFrame({i: df[(i, "source_id")] for i in TRADES})

    for v in VENUES:
        f[f"trade_freq_{v}"] = (src == v).sum(axis=1)

    f["last_venue"] = src[0]
    f["streak"] = sum((src[i] == src[i + 1]).astype(int) for i in range(3))
    return f


def _order_book_features(df: pd.DataFrame, f: dict) -> None:
    """Cost and liquidity of trading on each venue."""
    for v in VENUES:
        f[f"spread_{v}"] = df[(v, "ask")] - df[(v, "bid")]
        bid_q = df[(v, "bid_size")].fillna(0) + df[(v, "bid_size1")].fillna(0)
        ask_q = df[(v, "ask_size")].fillna(0) + df[(v, "ask_size1")].fillna(0)
        f[f"imbalance_{v}"] = (bid_q - ask_q) / (bid_q + ask_q + 1e-9)
        f[f"volume_{v}"] = bid_q + ask_q

    spreads = pd.DataFrame({v: f[f"spread_{v}"] for v in VENUES})
    f["best_spread_venue"] = _best_venue(spreads, "min")
    f["last_venue_has_best_spread"] = (f["last_venue"] == f["best_spread_venue"]).astype(int)

    ranks = spreads.rank(axis=1)
    for v in VENUES:
        f[f"spread_rank_{v}"] = ranks[v]

    freqs = pd.DataFrame({v: f[f"trade_freq_{v}"] for v in VENUES})
    f["dominant_venue"] = _best_venue(freqs, "max")
    f["dominant_is_last"] = (f["dominant_venue"] == f["last_venue"]).astype(int)


def _recency_features(df: pd.DataFrame, f: dict, most_recent: bool) -> None:
    """Time elapsed since each venue appears in the trade history.

    Trades are ordered most recent first and later matches overwrite earlier
    ones. v1 loops 0 -> 9 and therefore keeps the *oldest* occurrence of the
    venue (a bug, kept to reproduce the submitted model). v2 loops 9 -> 0 and
    keeps the most recent occurrence, as intended.
    """
    last_tod = df[(0, "tod")]
    order = list(reversed(TRADES)) if most_recent else list(TRADES)
    for v in VENUES:
        t = pd.Series(np.nan, index=df.index)
        for i in order:
            mask = df[(i, "source_id")] == v
            t = t.where(~mask, df[(i, "tod")])
        f[f"last_trade_time_{v}"] = t
        f[f"time_since_last_{v}"] = (last_tod - t).fillna(FILL_VALUE)


def _best_price_features(df: pd.DataFrame, f: dict) -> None:
    """Which venue quotes the best bid / ask, and how far each venue is from it."""
    bids = pd.DataFrame({v: df[(v, "bid")] for v in VENUES})
    asks = pd.DataFrame({v: df[(v, "ask")] for v in VENUES})

    f["best_bid_venue"] = _best_venue(bids, "max")
    f["best_ask_venue"] = _best_venue(asks, "min")
    f["last_venue_has_best_bid"] = (f["last_venue"] == f["best_bid_venue"]).astype(int)
    f["last_venue_has_best_ask"] = (f["last_venue"] == f["best_ask_venue"]).astype(int)

    bid_ranks = bids.rank(axis=1, ascending=False)
    ask_ranks = asks.rank(axis=1, ascending=True)
    best_bid, best_ask = bids.max(axis=1), asks.min(axis=1)

    for v in VENUES:
        f[f"bid_rank_{v}"] = bid_ranks[v]
        f[f"ask_rank_{v}"] = ask_ranks[v]
        f[f"bid_diff_from_best_{v}"] = best_bid - df[(v, "bid")]
        f[f"ask_diff_from_best_{v}"] = df[(v, "ask")] - best_ask
        f[f"is_best_bid_{v}"] = (f["best_bid_venue"] == v).astype(int)
        f[f"is_best_ask_{v}"] = (f["best_ask_venue"] == v).astype(int)


def _cross_features(df: pd.DataFrame, f: dict) -> None:
    """Position of the last trade price relative to each venue's book."""
    last_price = df[(0, "price")]
    for v in VENUES:
        f[f"last_price_minus_bid_{v}"] = last_price - df[(v, "bid")]
        f[f"ask_minus_last_price_{v}"] = df[(v, "ask")] - last_price
        f[f"last_price_minus_bid1_{v}"] = last_price - df[(v, "bid1")]
        f[f"ask1_minus_last_price_{v}"] = df[(v, "ask1")] - last_price
        f[f"last_price_inside_spread_{v}"] = (
            (last_price >= df[(v, "bid")]) & (last_price <= df[(v, "ask")])
        ).astype(int)

    # Full streak: number of consecutive most-recent trades on the last venue
    last_src = df[(0, "source_id")]
    still_same = pd.Series(True, index=df.index)
    streak = pd.Series(0, index=df.index)
    for i in TRADES:
        still_same &= df[(i, "source_id")] == last_src
        streak += still_same.astype(int)
    f["streak_full"] = streak


def _relative_features(X: pd.DataFrame) -> pd.DataFrame:
    """Spread and volume expressed relative to the other venues."""
    f = {}
    spread_min = X[[f"spread_{v}" for v in VENUES]].min(axis=1)
    f["spread_min"] = spread_min
    for v in VENUES:
        f[f"spread_diff_{v}"] = X[f"spread_{v}"] - spread_min
        f[f"quality_{v}"] = X[f"imbalance_{v}"] / (X[f"spread_{v}"] + 1e-6)

    total_vol = X[[f"volume_{v}" for v in VENUES]].sum(axis=1)
    for v in VENUES:
        f[f"volume_ratio_{v}"] = X[f"volume_{v}"] / (total_vol + 1e-9)
    return pd.concat([X, pd.DataFrame(f, index=X.index)], axis=1)


def clean_col_name(col) -> str:
    """(0, 'ask') -> '0_ask' so that every library accepts the column names."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(col)).strip("_")


def make_features(df: pd.DataFrame, version: str = "v1") -> pd.DataFrame:
    """Raw challenge DataFrame (97 columns) -> feature matrix.

    v1: exact pipeline of the competition submission (235 columns).
    v2: fixes the recency bug and drops the row identifier `ID`.
        Stock-level features are added by `build_features`.
    """
    if version not in ("v1", "v2"):
        raise ValueError(f"unknown feature version: {version}")
    f = _trade_history_features(df)
    _order_book_features(df, f)
    _recency_features(df, f, most_recent=(version == "v2"))
    _best_price_features(df, f)
    _cross_features(df, f)

    X = pd.concat([df, pd.DataFrame(f, index=df.index)], axis=1).fillna(FILL_VALUE)
    X = _relative_features(X)
    X.columns = [clean_col_name(c) for c in X.columns]
    if version == "v2":
        # ID is a row counter: train and test ranges don't overlap, so it
        # carries no signal and can only add noise to the splits.
        X = X.drop(columns=["ID"])
    return X


def _stock_level_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Venue preferences of each stock, computed on train + test together.

    Uses only the observed trade history (no labels), so there is no target
    leakage. It does look at other snapshots of the same stock, which a live
    system would restrict to past data.
    """
    freq_cols = [f"trade_freq_{v}" for v in VENUES]
    both = pd.concat([X_train[["stock_id", "day_id"] + freq_cols],
                      X_test[["stock_id", "day_id"] + freq_cols]])

    stock_share = both.groupby("stock_id")[freq_cols].mean() / N_TRADES
    stock_day_share = both.groupby(["stock_id", "day_id"])[freq_cols].mean() / N_TRADES

    out = []
    for X in (X_train, X_test):
        s = stock_share.reindex(X["stock_id"]).to_numpy()
        sd = stock_day_share.reindex(pd.MultiIndex.from_frame(X[["stock_id", "day_id"]])).to_numpy()
        new = {}
        for v in VENUES:
            new[f"stock_venue_share_{v}"] = s[:, v]
            new[f"stock_day_venue_share_{v}"] = sd[:, v]
        new = pd.DataFrame(new, index=X.index)
        last = X["last_venue"].astype(int).clip(0, N_VENUES - 1).to_numpy()
        new["stock_share_of_last_venue"] = s[np.arange(len(X)), last]
        out.append(pd.concat([X, new], axis=1))
    return out[0], out[1]


def build_features(train: pd.DataFrame, test: pd.DataFrame, version: str = "v1"):
    """Feature matrices for train and test, with identical columns."""
    X_train = make_features(train, version)
    X_test = make_features(test, version)
    if version == "v2":
        X_train, X_test = _stock_level_features(X_train, X_test)
    common = [c for c in X_train.columns if c in X_test.columns]
    return X_train[common], X_test[common]
