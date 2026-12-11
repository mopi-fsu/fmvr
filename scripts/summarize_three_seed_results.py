"""Build across-seed results for the matched prior and history-gate experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_age_visual_prior import CONTRASTS, summary
from summarize_history_gated_prior import compare
from test_age_visual_prior import VARIANTS

SEEDS = (0, 1, 2)
FACTORIAL_WEEKS = ("2020-08-12", "2020-08-26", "2020-09-09", "2020-09-16")
GATED_WEEKS = ("2020-07-29", "2020-08-12", "2020-08-19", "2020-08-26",
               "2020-09-02", "2020-09-09", "2020-09-16")


def load(directory, weeks, factorial):
    scores, choices = {}, []
    for week in weeks:
        reference = None
        for seed in SEEDS:
            path = directory / f"{week}_s{seed}"
            meta = json.loads(path.with_suffix(".json").read_text())
            frame = pd.read_parquet(path.with_suffix(".parquet")).sort_index()
            holdout = meta["val_week"] if factorial else meta["validation_week"]
            train = meta["train_weeks"] if factorial else meta["training_weeks"]
            n = meta["paired"]["all"]["n"] if factorial else meta["n_buyers"]
            if (meta["seed"] != seed or meta["test_week"] != week or len(train) != 4
                    or max(train) >= holdout or holdout >= week or n != len(frame)
                    or not frame.index.is_unique or frame.isna().any().any()):
                raise ValueError(f"Invalid run {path}")
            if factorial and meta["sample"] != 1:
                raise ValueError(f"Expected a full-data run in {path}")
            if reference is None:
                reference = frame
            pd.testing.assert_index_equal(frame.index, reference.index)
            if factorial:
                pd.testing.assert_series_equal(frame["history"], reference["history"])
            for model, data in meta["models"].items():
                metric = "map" if factorial else "test_map"
                if not np.isclose(data[metric], frame[model].mean(), atol=1e-12, rtol=0):
                    raise ValueError(f"MAP@12 mismatch for {model} in {path}")
            if not factorial:
                chosen = str(meta["chosen_age_weight"])
                best = max(meta["models"], key=lambda w: meta["models"][w]["val_map"])
                if chosen != best or not frame["tuned"].equals(frame[chosen]):
                    raise ValueError(f"Invalid validation choice in {path}")
                choices.append({"test_week": week, "validation_week": holdout, "seed": seed,
                                "chosen_age_weight": float(chosen)})
            scores[(week, seed)] = frame
    return scores, pd.DataFrame(choices)


def pool_by_seed(scores, columns):
    records = []
    for seed in SEEDS:
        frames = {week: frame[columns] for (week, s), frame in scores.items() if s == seed}
        for scope, frame in [("pooled", pd.concat(frames.values())), *frames.items()]:
            records.extend({"scope": scope, "model": model, "seed": seed, "map12": score}
                           for model, score in frame.mean().items())
    runs = pd.DataFrame(records)
    stats = runs.groupby(["scope", "model"], sort=False)["map12"].agg(
        mean_map12="mean", sd_map12="std", seeds="size").reset_index()
    return runs, stats


def average_seeds(scores):
    averaged = {}
    for week in sorted({week for week, _ in scores}):
        first = scores[(week, SEEDS[0])]
        cols = first.select_dtypes(include="number").columns
        mean = first.copy()
        mean[cols] = sum(scores[(week, seed)][cols] for seed in SEEDS) / len(SEEDS)
        averaged[week] = mean
    return averaged


def route_existing(factorial, gated):
    policies = {}
    for key, baseline in factorial.items():
        if key not in gated:
            continue
        expert = gated[key]
        eligible = baseline["history"].eq("1-4")
        pd.testing.assert_index_equal(baseline.index[eligible], expert.index)
        policy = baseline["global_multimodal"].to_frame("global_default")
        policy["tuned_gate"] = policy["global_default"]
        policy.loc[expert.index, "tuned_gate"] = expert["tuned"]
        policy["hard_gate"] = policy["global_default"].where(~eligible, baseline["age_multimodal"])
        policies[key] = policy
    return policies


def write_tables(prefix, scores, model_columns, output):
    runs, stats = pool_by_seed(scores, model_columns)
    runs.to_csv(output / f"{prefix}_per_seed.csv", index=False)
    stats.to_csv(output / f"{prefix}_mean_sd.csv", index=False)
    print(stats.loc[stats["scope"].eq("pooled")].round(7).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factorial", type=Path, required=True)
    parser.add_argument("--gated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    factorial, _ = load(args.factorial, FACTORIAL_WEEKS, factorial=True)
    gated, choices = load(args.gated, GATED_WEEKS, factorial=False)
    choices.to_csv(args.output / "gated_validation_weights.csv", index=False)
    routed = route_existing(factorial, gated)
    # Summarize the same weeks within each seed before measuring seed variability.
    write_tables("factorial", factorial, list(VARIANTS) + CONTRASTS, args.output)
    write_tables("gated", gated, list(next(iter(gated.values())).columns), args.output)
    write_tables("routing", routed, ["global_default", "hard_gate", "tuned_gate"], args.output)

    # Each buyer-week contributes once to the paired customer bootstrap.
    paired = pd.concat(average_seeds(factorial), names=["fold", "customer_id"])
    summary(paired).to_csv(args.output / "factorial_paired.csv", index=False)
    by_week = average_seeds(gated)
    comparisons = {"tuned_vs_global": ("tuned", "0.0"), "tuned_vs_full_age": ("tuned", "1.0"),
                   "full_age_vs_global": ("1.0", "0.0")}
    rows = compare(pd.concat(by_week, names=["fold", "customer_id"]), "1-4 purchases, all folds", comparisons)
    new = {week: frame for week, frame in by_week.items() if week not in FACTORIAL_WEEKS}
    rows.extend(compare(pd.concat(new, names=["fold", "customer_id"]),
                        "1-4 purchases, new full-data folds", comparisons))
    rows.extend(compare(pd.concat(average_seeds(routed), names=["fold", "customer_id"]),
                        "all buyers, matched original folds", {
                            "tuned_gate_vs_default": ("tuned_gate", "global_default"),
                            "hard_gate_vs_default": ("hard_gate", "global_default"),
                            "tuned_gate_vs_hard_gate": ("tuned_gate", "hard_gate")}))
    pd.DataFrame(rows).to_csv(args.output / "gated_paired.csv", index=False)


if __name__ == "__main__":
    main()
