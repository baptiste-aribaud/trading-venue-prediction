"""Blend the class probabilities of several models and write a submission.

Weights are grid-searched (step 0.1, summing to 1) on the validation set.

    python -m src.ensemble --run-dir outputs/v1_random --models lgb xgb
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score

N_CLASSES = 6


def weight_grid(n_models: int, step: float = 0.1):
    """All weight vectors on a `step` grid that sum to 1."""
    k = round(1 / step)
    for combo in itertools.product(range(k + 1), repeat=n_models):
        if sum(combo) == k:
            yield np.array(combo) / k


def search_weights(probas_val: dict, y_val: np.ndarray):
    names = list(probas_val)
    results = []
    for w in weight_grid(len(names)):
        blend = sum(wi * probas_val[n] for wi, n in zip(w, names))
        results.append((accuracy_score(y_val, blend.argmax(axis=1)), w))
    results.sort(key=lambda r: r[0], reverse=True)
    return names, results


def save_per_venue_precision(y_val, y_pred, path: Path, base_rate=None):
    """Precision per venue next to the venue's share of trades.

    The share of trades is the precision a random guesser would get for that
    venue, so the gap between the two bars is what the model adds.
    """
    import matplotlib.pyplot as plt

    prec = precision_score(y_val, y_pred, average=None, labels=range(N_CLASSES))
    if base_rate is None:
        base_rate = np.bincount(np.asarray(y_val, dtype=int), minlength=N_CLASSES) / len(y_val)
    x = np.arange(N_CLASSES)
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2 - 0.01, base_rate, w, color="#c4c4c4", label="Share of trades (random-guess precision)")
    bars = ax.bar(x + w / 2 + 0.01, prec, w, color="#257de0", label="Model precision")
    for b, p in zip(bars, prec):
        ax.text(b.get_x() + b.get_width() / 2, p + 0.01, f"{p:.1%}", ha="center", color="#191919", fontsize=9)
    ax.set_xticks(x, [f"Venue {v}" for v in range(N_CLASSES)])
    ax.set_title("Precision per venue vs. share of trades", loc="left", fontsize=13, color="#191919")
    ax.set_ylim(0, max(prec) + 0.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(loc="upper left", frameon=False, labelcolor="#666666", fontsize=9)
    ax.tick_params(colors="#666666", length=0)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True, help="folder written by src.train")
    p.add_argument("--models", nargs="+", default=["lgb", "xgb"])
    p.add_argument("--submission", type=Path, default=None)
    args = p.parse_args()

    y_val = np.load(args.run_dir / "y_val.npy")
    probas_val = {m: np.load(args.run_dir / f"{m}_val.npy") for m in args.models}

    for m, pv in probas_val.items():
        print(f"{m:>4}: {accuracy_score(y_val, pv.argmax(axis=1)):.4f}")

    names, results = search_weights(probas_val, y_val)
    print("\nTop 5 blends:")
    for score, w in results[:5]:
        print("  " + " + ".join(f"{wi:.0%} {n}" for wi, n in zip(w, names)) + f"  ->  {score:.4f}")
    best_score, best_w = results[0]

    blend_val = sum(wi * probas_val[n] for wi, n in zip(best_w, names))
    Path("figures").mkdir(exist_ok=True)
    save_per_venue_precision(y_val, blend_val.argmax(axis=1), Path("figures") / f"precision_per_venue_{args.run_dir.name}.png")

    blend_test = sum(wi * np.load(args.run_dir / f"{n}_test.npy") for wi, n in zip(best_w, names))
    submission = pd.DataFrame({
        "ID": np.load(args.run_dir / "test_ids.npy"),
        "source_id": blend_test.argmax(axis=1).astype(int),
    })
    path = args.submission or args.run_dir / "submission.csv"
    submission.to_csv(path, index=False)
    print(f"\nBest blend {best_score:.4f} -> submission written to {path} ({len(submission)} rows)")


if __name__ == "__main__":
    main()
