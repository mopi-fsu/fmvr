"""Does the look of what people buy follow the calendar?

Weekly visual centroid C_w = quantity-weighted mean FashionCLIP vector of the
week's purchases (105 weeks, 2018-09-20 .. 2020-09-22), centred on the
all-time mean so that cosines measure the direction of taste, not its average.

Tests, each on the image vectors (E) and on style residuals (R, product type
removed; seasonality that survives R is in the look, not only the coat-vs-
swimwear category mix):

1. Lag curve: mean cos(C_w, C_{w+k}) for k = 1..60. A yearly cycle gives a dip
   around k = 26 and a rise back near k = 52.
2. Shift test: d_w = C_{w+1} - C_w is how taste moved this week. Is
   cos(d_w, d_{w-52}) (the same calendar week a year earlier) larger than for
   other weeks of last year? Permutation p-value over offsets.
3. The same per age group (RQ1: do age groups follow the season differently?).

Usage:  python scripts/season_visual_analysis.py
Writes results/season/{lag_curve.csv, shift_test.csv, lag_curve.png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.avp import load_embeddings  # noqa: E402
from hmrec.data import AGE_BINS, AGE_LABELS, load_customers, load_transactions  # noqa: E402

OUT = ROOT / "results" / "season"
START = pd.Timestamp("2018-09-20")
MAX_LAG = 60
N_PERM = 2000


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def centroids(week: np.ndarray, item: np.ndarray, q: np.ndarray, X: np.ndarray, n_weeks: int) -> np.ndarray:
    C = np.zeros((n_weeks, X.shape[1]))
    for w in range(n_weeks):
        m = week == w
        C[w] = np.bincount(item[m], weights=q[m], minlength=len(X)) @ X
    return unit(C)


def lag_curve(C: np.ndarray) -> np.ndarray:
    Z = unit(C - C.mean(0))
    return np.array([np.mean(np.sum(Z[:-k] * Z[k:], 1)) for k in range(1, MAX_LAG + 1)])


def shift_test(C: np.ndarray, rng: np.random.Generator) -> dict:
    d = unit(np.diff(C, axis=0))                      # d[w]: change from week w to w+1
    S = d @ d.T
    w = np.arange(52, len(d))
    same = S[w, w - 52].mean()
    # Null: the change a year earlier but at a random other calendar week (|offset| >= 4).
    offs = np.array([o for o in range(-20, 21) if abs(o) >= 4])
    null = []
    for _ in range(N_PERM):
        o = rng.choice(offs, size=len(w))
        j = np.clip(w - 52 + o, 0, len(d) - 1)
        null.append(S[w, j].mean())
    null = np.array(null)
    return {"same_week_cos": same, "null_mean": null.mean(), "null_sd": null.std(),
            "z": (same - null.mean()) / null.std(), "p": (np.sum(null >= same) + 1) / (N_PERM + 1),
            "n_weeks": len(w)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    tx = load_transactions()
    items = np.sort(tx["article_id"].unique())
    E, R = load_embeddings(items)
    item = pd.Index(items).get_indexer(tx["article_id"])
    week = ((tx["t_dat"] - START).dt.days // 7).to_numpy()
    n_weeks = week.max() + 1
    q = tx["quantity"].to_numpy(np.float64)
    cu = load_customers().set_index("customer_id")
    age = cu["age"].astype("float64").reindex(tx["customer_id"]).to_numpy()
    grp = pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(str)

    curves, tests = {}, []
    for space, X in [("image", E), ("style_residual", R)]:
        for g in ["all", *AGE_LABELS]:
            m = np.ones(len(tx), bool) if g == "all" else grp == g
            C = centroids(week[m], item[m], q[m], X, n_weeks)
            curves[f"{space}|{g}"] = lag_curve(C)
            r = shift_test(C, rng)
            tests.append({"space": space, "group": g, **r})
            print(f"{space:15s} {g:6s}  lag26 {curves[f'{space}|{g}'][25]:+.3f}  lag52 {curves[f'{space}|{g}'][51]:+.3f}"
                  f"  shift cos {r['same_week_cos']:+.3f} vs null {r['null_mean']:+.3f}  z {r['z']:.1f}  p {r['p']:.4f}",
                  flush=True)

    lag = pd.DataFrame(curves, index=pd.RangeIndex(1, MAX_LAG + 1, name="lag_weeks"))
    lag.to_csv(OUT / "lag_curve.csv")
    pd.DataFrame(tests).to_csv(OUT / "shift_test.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for col, ls in [("image|all", "-"), ("style_residual|all", "--")]:
        ax.plot(lag.index, lag[col], ls, label=col.split("|")[0].replace("_", " "))
    ax.axvline(52, color="grey", lw=0.8, ls=":")
    ax.set(xlabel="lag (weeks)", ylabel="cos(centred weekly centroids)", title="Visual taste over the year")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "lag_curve.png", dpi=150)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
