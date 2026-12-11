"""Pool the reproduced mask experiment and report paired diagnostic outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_familiarity_mask import ARMS, SEGMENTS
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import FACTORIAL_WEEKS, SEEDS

METRICS = ("map12", *[f"ap_{s}" for s in SEGMENTS], "new_family_hit_rate12",
           "unexpected_precision12", "unexpected_hit_rate12")
CONTRASTS = (("masked_photo", "global_multimodal"), ("scoring_only_mask", "global_multimodal"),
             ("masked_photo", "scoring_only_mask"), ("masked_photo", "global_text"),
             ("global_multimodal", "global_text"))


def load(root):
    results, weekly = [], []
    details = {k: [] for k in ("tree_shap", "splits", "training_cosines")}
    for week in FACTORIAL_WEEKS:
        week_scores = []
        for seed in SEEDS:
            stem = root / f"{week}_s{seed}"
            m = json.loads(stem.with_suffix(".json").read_text())
            raw = pd.read_parquet(stem.with_suffix(".parquet")).sort_index().astype(float)
            if (m["week"], m["seed"], m["buyers"]) != (week, seed, len(raw)) or not raw.index.is_unique:
                raise ValueError(f"Invalid diagnostic fold {stem}")
            if week_scores:
                pd.testing.assert_index_equal(raw.index, week_scores[0].index)
                pd.testing.assert_frame_equal(raw.notna(), week_scores[0].notna())
            for k in details:
                details[k].extend({"week": week, "seed": seed, **row} for row in m[k])
            weekly.append({"week": week, "seed": seed, **raw.mean().to_dict()})
            week_scores.append(raw)
        results.append(sum(week_scores) / len(week_scores))
    return pd.concat(results), pd.DataFrame(weekly), {k: pd.DataFrame(v) for k, v in details.items()}


def run(root):
    scores, weekly, details = load(root)
    rng = np.random.default_rng(2034)
    means, contrasts = [], []
    for metric in METRICS:
        data = scores[[f"{arm}_{metric}" for arm in ARMS]].set_axis(ARMS, axis=1).dropna()
        draws = bootstrap_sums(data.assign(n=1).groupby(level="customer_id").sum().to_numpy(), rng)
        for arm in ARMS:
            field = f"{arm}_{metric}"
            means.append({"metric": metric, "arm": arm, "buyer_weeks": len(data), "mean": data[arm].mean()})
        for a, b in CONTRASTS:
            i, j = ARMS.index(a), ARMS.index(b)
            low, high = np.quantile((draws[:, i] - draws[:, j]) / draws[:, -1], [.025, .975])
            fold_deltas = weekly[f"{a}_{metric}"] - weekly[f"{b}_{metric}"]
            contrasts.append({"metric": metric, "arm_a": a, "arm_b": b, "delta": (data[a] - data[b]).mean(),
                              "ci95_low": low, "ci95_high": high, "positive_week_seeds": int(fold_deltas.gt(0).sum())})
    dest = root.parent
    pd.DataFrame(means).to_csv(dest / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(dest / "paired.csv", index=False)
    weekly.to_csv(dest / "weekly.csv", index=False)
    for name, frame in details.items():
        frame.to_csv(dest / f"{name}_by_fold.csv", index=False)
    attributions = details["tree_shap"]
    columns = ["mean_margin", "mean_absolute_margin"]
    weighted = attributions[columns].mul(attributions["pairs"], axis=0).assign(pairs=attributions["pairs"])
    grouped = weighted.groupby([attributions[c] for c in ("segment", "block", "arm")]).sum()
    grouped[columns] = grouped[columns].div(grouped["pairs"], axis=0)
    grouped.to_csv(dest / "tree_shap.csv")
    print(pd.DataFrame(contrasts).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folds", type=Path)
    run(p.parse_args().folds)
