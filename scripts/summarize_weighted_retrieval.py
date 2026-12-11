"""Summarize equal-budget ranking with paired uncertainty across customers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_candidate_budgets import ROOT
from diagnose_visual_discovery import SEGMENTS
from summarize_age_visual_prior import bootstrap_sums

WEEKS = ("2020-09-09", "2020-09-16")
METRICS = ("MAP", "NDCG", "R", "HR", *(f"ap_{mode}" for mode in SEGMENTS))
METHODS = ("baseline", "revised", "original_m1")


def paired(data, reference):
    delta = (data["revised_MAP"] - data[f"{reference}_MAP"]).rename("delta")
    buyers = delta.to_frame().assign(n=1).groupby(level="customer_id").sum()
    draws = bootstrap_sums(buyers.to_numpy(), np.random.default_rng(2026))
    lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
    return dict(reference=reference, mean_delta=delta.mean(), ci95_low=lo, ci95_high=hi,
                buyer_weeks=len(data), unique_buyers=len(buyers))


def summarize(output, reference):
    seed_records, weekly_frames, paired_rows, coverage = [], [], [], []
    target_cols = [f"target_{mode}" for mode in SEGMENTS]
    for week in WEEKS:
        trials = []
        for seed in range(3):
            key = f"{week}_s{seed}"
            result = pd.read_parquet(output / "folds" / f"{key}.parquet").sort_index()
            expected = pd.read_parquet(reference / f"{key}.parquet",
                                      columns=[f"masked_photo_{m}" for m in METRICS]
                                      + [f"n_{c}" for c in target_cols]).sort_index()
            result.index = result.index.astype(expected.index.dtype)
            pd.testing.assert_index_equal(result.index, expected.index)
            pd.testing.assert_frame_equal(result[target_cols], expected[[f"n_{c}" for c in target_cols]]
                                          .set_axis(target_cols, axis=1), check_dtype=False)
            original = expected.filter(like="masked_photo_").rename(
                columns=lambda col: col.replace("masked_photo_", "original_m1_", 1))
            scores = result.drop(columns=target_cols).join(original)
            trials.append(scores)
            for method in METHODS:
                means = {m: scores[f"{method}_{m}"].mean() for m in METRICS}
                seed_records.append(dict(week=week, seed=seed, method=method, buyers=len(scores), **means))
        average = sum(trials) / len(trials)
        weekly_frames.append(average)
        for comparator in ("baseline", "original_m1"):
            paired_rows.append(dict(week=week, **paired(average, comparator)))
        totals = result[target_cols].sum()
        audit = pd.read_csv(output / "retrieval" / f"{week}_retrieval.csv")
        totals.index = [c.removeprefix("target_") for c in totals.index]
        totals.loc["all"] = totals.sum()
        if not audit["target_pairs"].eq(totals["all"]).all():
            raise ValueError(f"Target count changed in the retrieval audit for {week}")
        audit["target_pairs"] = audit["mode"].map(totals)
        for method, column in (("baseline", "base_hits"), ("revised", "revised_hits")):
            audit[f"{method}_recall"] = audit[column] / audit["target_pairs"]
        coverage.append(audit)

    scores = pd.concat(weekly_frames)
    for comparator in ("baseline", "original_m1"):
        paired_rows.append(dict(week="pooled", **paired(scores, comparator)))
    aggregate = []
    for week, frame in zip((*WEEKS, "pooled"), (*weekly_frames, scores), strict=True):
        for method in METHODS:
            average = {m: frame[f"{method}_{m}"].mean() for m in METRICS}
            aggregate.append(dict(week=week, method=method, buyer_weeks=len(frame), **average))
    for name, frame in (("by_seed", pd.DataFrame(seed_records)), ("ranking", pd.DataFrame(aggregate)),
                        ("paired", pd.DataFrame(paired_rows)), ("coverage", pd.concat(coverage))):
        frame.to_csv(output / f"{name}.csv", index=False)
    return pd.DataFrame(aggregate), pd.DataFrame(paired_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "weighted_retrieval")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/familiarity_routing/folds")
    args = parser.parse_args()
    ranking, comparisons = summarize(args.output, args.reference)
    print((args.output / "retrieval/policy.json").read_text())
    print(ranking.to_string(index=False))
    print(comparisons.to_string(index=False))
