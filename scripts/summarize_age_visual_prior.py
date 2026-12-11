"""Pool rolling ablation folds and bootstrap by customer across weeks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTRASTS = [
    "age_gain_text", "age_gain_multimodal", "age_image_interaction", "image_gain_global", "image_gain_age",
]


def bootstrap_sums(matrix, rng):
    batch_size = max(1, min(20, 500_000 // len(matrix)))
    return np.concatenate([
        matrix[rng.integers(len(matrix), size=(min(batch_size, 2000 - start), len(matrix)))].sum(axis=1)
        for start in range(0, 2000, batch_size)
    ])


def summary(scores):
    values = scores[CONTRASTS].assign(n=1)
    overall = values.groupby(level="customer_id").sum()
    separate = values.assign(history=scores["history"]).groupby(
        [scores.index.get_level_values("customer_id"), "history"], observed=True).sum()
    groups = {"all": overall}
    for h in separate.index.get_level_values("history").unique():
        groups[h] = separate.xs(h, level="history")
    rng = np.random.default_rng(2026)
    rows = []
    for group, frame in groups.items():
        matrix = frame.to_numpy()
        sums = bootstrap_sums(matrix, rng)
        totals = matrix.sum(axis=0)
        means = sums[:, :-1] / sums[:, -1:]
        for i, contrast in enumerate(CONTRASTS):
            lo, hi = np.quantile(means[:, i], [0.025, 0.975])
            rows.append({"group": group, "contrast": contrast, "buyer_weeks": int(totals[-1]),
                         "unique_buyers": len(matrix), "delta": totals[i] / totals[-1],
                         "ci95_lo": lo, "ci95_hi": hi})
    for sparse, contrast in (("0", "age_gain_multimodal"), ("1-4", "age_image_interaction")):
        if sparse not in groups or "5+" not in groups:
            continue
        cols = [contrast, "n"]
        low_history = groups[sparse].reindex(overall.index, fill_value=0)[cols]
        high_history = groups["5+"].reindex(overall.index, fill_value=0)[cols]
        joint = np.column_stack([low_history, high_history])
        joint = joint[(joint[:, 1] + joint[:, 3]) > 0]
        sums = bootstrap_sums(joint, rng)
        lo, hi = np.quantile(sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3], [0.025, 0.975])
        totals = joint.sum(axis=0)
        rows.append({"group": f"{sparse}_vs_5+", "contrast": contrast,
                     "buyer_weeks": int(totals[1] + totals[3]), "unique_buyers": len(joint),
                     "delta": totals[0] / totals[1] - totals[2] / totals[3], "ci95_lo": lo, "ci95_hi": hi})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="one experiment with one per-customer Parquet per week")
    args = parser.parse_args()
    files = sorted(args.directory.glob("*_s*.parquet"))
    if not files or len({p.stem.split("_")[0] for p in files}) != len(files):
        parser.error("expected one result per test week")
    scores = pd.concat({p.stem: pd.read_parquet(p) for p in files}, names=["fold", "customer_id"])
    weekly = scores.groupby(level="fold").mean(numeric_only=True)
    weekly.to_csv(args.directory / "weekly.csv")
    pooled = summary(scores)
    pooled.to_csv(args.directory / "pooled.csv", index=False)
    print(weekly.round(6).to_string())
    print(pooled.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
