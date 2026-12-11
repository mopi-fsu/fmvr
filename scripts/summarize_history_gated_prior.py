"""Summarize a validation-tuned age weight and compare routing to the existing ranker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_age_visual_prior import bootstrap_sums


def compare(scores, label, contrasts):
    rows = []
    rng = np.random.default_rng(2026)
    for name, (a, b) in contrasts.items():
        paired = (scores[a] - scores[b]).groupby(level="customer_id").agg(["sum", "size"])
        matrix = paired.to_numpy()
        totals = matrix.sum(axis=0)
        draws = bootstrap_sums(matrix, rng)
        lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
        rows.append({"evaluation": label, "contrast": name, "buyer_weeks": int(totals[1]),
                     "unique_buyers": len(matrix), "delta_map12": totals[0] / totals[1],
                     "ci95_lo": lo, "ci95_hi": hi})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--existing", type=Path, help="original all-history 2×2 per-customer results")
    args = parser.parse_args()
    weekly, sparse, new, routed = [], [], [], []
    for path in sorted(args.directory.glob("*_s*.parquet")):
        week = json.loads(path.with_suffix(".json").read_text())
        scores = pd.read_parquet(path)
        if (not scores.index.is_unique or len(scores) != week["n_buyers"]
                or not scores["tuned"].equals(scores[str(week["chosen_age_weight"])])):
            raise ValueError(f"Invalid score artifact {path}")
        weekly.append({"test_week": week["test_week"], "buyers": len(scores),
                       "chosen_age_weight": week["chosen_age_weight"], **scores.mean().to_dict()})
        sparse.append(scores)
        original = args.existing / path.name if args.existing else None
        if original is None or not original.exists():
            new.append(scores)
            continue
        baseline = pd.read_parquet(original)
        eligible = baseline["history"].eq("1-4")
        if set(baseline.index[eligible]) != set(scores.index):
            raise ValueError(f"History cohort mismatch in {path.name}")
        policy = baseline["global_multimodal"].to_frame("default")
        policy["tuned_gate"] = policy["default"]
        policy.loc[scores.index, "tuned_gate"] = scores["tuned"]
        policy["hard_gate"] = policy["default"].where(~eligible, baseline["age_multimodal"])
        routed.append(policy)

    contrasts = {"tuned_vs_global": ("tuned", "0.0"), "tuned_vs_full_age": ("tuned", "1.0"),
                 "full_age_vs_global": ("1.0", "0.0")}
    output = compare(pd.concat(sparse), "1-4 purchases, all folds", contrasts)
    if new and len(new) != len(sparse):
        output.extend(compare(pd.concat(new), "1-4 purchases, new full-data folds", contrasts))
    if routed:
        output.extend(compare(pd.concat(routed), "all buyers, matched original folds", {
            "tuned_gate_vs_default": ("tuned_gate", "default"),
            "hard_gate_vs_default": ("hard_gate", "default"),
            "tuned_gate_vs_hard_gate": ("tuned_gate", "hard_gate"),
        }))
    weeks, summary = pd.DataFrame(weekly), pd.DataFrame(output)
    weeks.to_csv(args.directory / "weekly.csv", index=False)
    summary.to_csv(args.directory / "pooled.csv", index=False)
    print(weeks.round(6).to_string(index=False))
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
