"""Train LightGBM / XGBoost / CatBoost on the CFM venue-prediction data.

Writes, for each model, its class probabilities on the validation set and on
the test set to `outputs/`, so that `ensemble.py` can blend them.

Final pipeline (v2): day-grouped validation, then refit on all training data
before predicting the test set (public leaderboard 0.5026):
    python -m src.train --features v2 --split day --refit

Original pipeline (v1), as submitted during the course (public 0.4990):
    python -m src.train --features v1 --split random
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.features import CATEGORICAL_FEATURES, build_features

SEED = 42
EARLY_STOPPING = 80
N_CLASSES = 6

LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": N_CLASSES,
    "metric": "multi_logloss",
    "learning_rate": 0.03,
    "num_leaves": 127,
    "feature_fraction": 0.85,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_data_in_leaf": 40,
    "lambda_l1": 0.5,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": SEED,
}

XGB_PARAMS = {
    "objective": "multi:softprob",
    "num_class": N_CLASSES,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.85,
    "reg_alpha": 0.5,
    "reg_lambda": 1.0,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": -1,
}

CAT_PARAMS = {
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "bagging_temperature": 0.8,
    "border_count": 128,
    "loss_function": "MultiClass",
    "eval_metric": "Accuracy",
    "random_seed": SEED,
    "verbose": 100,
}


# --------------------------------------------------------------------------- data

def load_data(data_dir: Path):
    train = pd.read_hdf(data_dir / "train_dc2020.h5", "data")
    test = pd.read_hdf(data_dir / "test_dc2020.h5", "data")
    y = pd.read_csv(data_dir / "train_labels.csv", index_col=0)["source_id"]
    return train, test, y


def split(X, y, how: str):
    """Hold out 20% of the training data for validation.

    random: stratified random split (as in the competition notebook).
    day:    whole days are held out, so snapshots from the same day never sit
            on both sides; the score is closer to the leaderboard.
    """
    if how == "random":
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, val_idx = next(gss.split(X, y, groups=X["day_id"]))
    return X.iloc[tr_idx], X.iloc[val_idx], y.iloc[tr_idx], y.iloc[val_idx]


# ------------------------------------------------------------------------- models

def train_lgb(X_tr, y_tr, X_val, y_val, n_rounds=None):
    import lightgbm as lgb

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    if n_rounds is not None:  # refit with a fixed number of rounds
        return lgb.train(LGB_PARAMS, dtrain, num_boost_round=n_rounds)
    dval = lgb.Dataset(X_val, label=y_val)
    return lgb.train(
        LGB_PARAMS, dtrain, num_boost_round=1000, valid_sets=[dval],
        callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(100)],
    )


def train_xgb(X_tr, y_tr, X_val, y_val, n_rounds=None, gpu=False):
    from xgboost import XGBClassifier

    params = dict(XGB_PARAMS, device="cuda" if gpu else "cpu")
    if n_rounds is not None:
        model = XGBClassifier(n_estimators=n_rounds, **params)
        return model.fit(X_tr, y_tr)
    model = XGBClassifier(n_estimators=1000, early_stopping_rounds=EARLY_STOPPING, **params)
    return model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=100)


def train_cat(X_tr, y_tr, X_val, y_val, n_rounds=None, gpu=False):
    from catboost import CatBoostClassifier, Pool

    params = dict(CAT_PARAMS, task_type="GPU" if gpu else "CPU")
    cats = [c for c in CATEGORICAL_FEATURES if c in X_tr.columns]
    to_int = lambda X: X.astype({c: int for c in cats})
    if n_rounds is not None:
        model = CatBoostClassifier(iterations=n_rounds, **params)
        return model.fit(Pool(to_int(X_tr), y_tr, cat_features=cats))
    model = CatBoostClassifier(iterations=1000, early_stopping_rounds=EARLY_STOPPING, **params)
    return model.fit(Pool(to_int(X_tr), y_tr, cat_features=cats),
                     eval_set=Pool(to_int(X_val), y_val, cat_features=cats))


def best_rounds(name, model):
    if name == "lgb":
        return model.best_iteration
    if name == "xgb":
        return model.best_iteration + 1
    return model.get_best_iteration() + 1


def predict_proba(name, model, X):
    if name == "lgb":
        return model.predict(X, num_iteration=model.best_iteration or None)
    if name == "cat":
        cats = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        X = X.astype({c: int for c in cats})
    return model.predict_proba(X)


TRAINERS = {"lgb": train_lgb, "xgb": train_xgb, "cat": train_cat}


def save_feature_importance(model, columns, path: Path, top: int = 20):
    """Horizontal bar chart of LightGBM gain importance."""
    import matplotlib.pyplot as plt

    gain = pd.Series(model.feature_importance("gain"), index=columns).nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(gain.index, gain.values, color="#257de0", height=0.7)
    ax.set_title(f"Top {top} features (LightGBM gain)", loc="left", fontsize=13, color="#191919")
    ax.set_xlabel("Total gain", color="#666666")
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--features", choices=["v1", "v2"], default="v2")
    p.add_argument("--split", choices=["random", "day"], default="day")
    p.add_argument("--models", nargs="+", choices=list(TRAINERS), default=["lgb", "xgb"])
    p.add_argument("--refit", action="store_true",
                   help="retrain each model on 100%% of the training data before predicting test")
    p.add_argument("--gpu", action="store_true", help="use the GPU for XGBoost and CatBoost")
    args = p.parse_args()

    out = args.out_dir / f"{args.features}_{args.split}{'_refit' if args.refit else ''}"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    train, test, y = load_data(args.data_dir)
    print("Building features...")
    X_train, X_test = build_features(train, test, args.features)
    print(f"  train {X_train.shape} | test {X_test.shape}")

    X_tr, X_val, y_tr, y_val = split(X_train, y, args.split)
    np.save(out / "y_val.npy", y_val.to_numpy())
    np.save(out / "test_ids.npy", test["ID"].to_numpy())

    for name in args.models:
        print(f"\n=== {name} ===")
        t0 = time.time()
        kwargs = {"gpu": args.gpu} if name != "lgb" else {}
        model = TRAINERS[name](X_tr, y_tr, X_val, y_val, **kwargs)
        proba_val = predict_proba(name, model, X_val)
        score = accuracy_score(y_val, proba_val.argmax(axis=1))
        print(f"{name} validation accuracy: {score:.4f}  ({time.time() - t0:.0f}s)")
        np.save(out / f"{name}_val.npy", proba_val)

        if name == "lgb":
            Path("figures").mkdir(exist_ok=True)
            save_feature_importance(model, X_tr.columns, Path("figures") / f"feature_importance_{args.features}.png")

        if args.refit:
            n = int(best_rounds(name, model) * 1.1)  # ~10% more rounds for 25% more data
            print(f"Refitting {name} on the full training set ({n} rounds)...")
            model = TRAINERS[name](X_train, y, None, None, n_rounds=n, **kwargs)
        np.save(out / f"{name}_test.npy", predict_proba(name, model, X_test))

    print(f"\nProbabilities saved to {out}/  ->  next: python -m src.ensemble --run-dir {out}")


if __name__ == "__main__":
    main()
