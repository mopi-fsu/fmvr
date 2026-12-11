"""Report the end-to-end and purchase-level effects of filling unfamiliar slots."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_candidate_budgets import ROOT
from diagnose_visual_discovery import SEGMENTS
from select_unfamiliar_slots import METHODS
from summarize_age_visual_prior import bootstrap_sums
from summarize_weighted_retrieval import WEEKS

NEW_AP = f"ap_{SEGMENTS[-1]}"
METRICS = ("MAP", "NDCG", "R", "HR", NEW_AP, "unfamiliar_HR")
CONTRASTS = (("behavior", "popularity"), ("photo", "behavior"))


def rank_funnel(ranks, audit, week, seed, methods=METHODS, contrasts=CONTRASTS):
    familiar = ranks.loc[~ranks["unfamiliar"], [f"{name}_rank" for name in methods]].notna()
    if not familiar.all(axis=None):
        raise ValueError(f"Familiar positive candidates differ between arms on {week}")
    unfamiliar = ranks.loc[ranks["unfamiliar"]]
    for name in methods:
        if unfamiliar[f"{name}_rank"].count() != audit[f"{name}_unfamiliar_hits"]:
            raise ValueError(f"Unfamiliar positive ranks disagree with retrieval for {week} and {name}")
    counters = []
    for changed, reference in contrasts:
        current = unfamiliar[f"{changed}_rank"]
        before = unfamiliar[f"{reference}_rank"]
        added = before.isna() & current.notna()
        displaced = before.notna() & current.isna()
        if (added.sum() != audit[f"{changed}_gained"]
                or displaced.sum() != audit[f"{changed}_displaced"]):
            raise ValueError(f"Gained and displaced targets disagree with retrieval for {week}")
        top, old_top = current.le(12).fillna(False), before.le(12).fillna(False)
        retained = current.notna() & before.notna()
        counters.append(dict(week=week, seed=seed, method=changed, reference=reference,
            added=int(added.sum()), displaced=int(displaced.sum()), added_to_top12=int((added & top).sum()),
            displaced_from_top12=int((displaced & old_top).sum()),
            retained_into_top12=int((retained & top & ~old_top).sum()),
            retained_out_of_top12=int((retained & old_top & ~top).sum())))
    return counters


def paired(frame, metric, method, reference):
    delta = (frame[f"{method}_{metric}"] - frame[f"{reference}_{metric}"]).dropna()
    units = delta.to_frame("value").assign(n=1).groupby(level="customer_id").sum()
    draws = bootstrap_sums(units.to_numpy(), np.random.default_rng(2026))
    low, high = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
    return dict(metric=metric, method=method, reference=reference, delta=delta.mean(),
                ci95_low=low, ci95_high=high, buyer_weeks=len(delta), unique_buyers=len(units))


def summarize(output, anchor_path, expanded=False, hybrid=False):
    references = ("anchor",)
    if hybrid:
        from prepare_expanded_exploration import HYBRID_ARMS

        methods = tuple(HYBRID_ARMS)
        contrasts = (("hybrid250", "multisource250"),)
        extra = (("hybrid250", "anchor"), ("multisource250", "anchor"), ("hybrid250", "previous_explore250"))
        references += ("previous_explore250",)
    elif expanded:
        from prepare_expanded_exploration import ARMS

        methods = tuple(ARMS)
        contrasts = (("photo250", "photo170"), ("explore250", "photo250"))
        extra = (("explore250", "photo170"), ("photo250", "anchor"), ("explore250", "anchor"))
    else:
        methods, contrasts = METHODS, CONTRASTS
        extra = (("photo", "popularity"), ("photo", "anchor"))
    per_seed, funnel, recall = [], [], []
    averages = {}
    targets = [f"target_{mode}" for mode in SEGMENTS]
    for week in WEEKS:
        audit = pd.read_csv(output / "pools" / f"{week}_retrieval.csv").iloc[0]
        folds = []
        for seed in range(3):
            key = f"{week}_s{seed}"
            result = pd.read_parquet(output / "folds" / f"{key}.parquet").sort_index()
            prior = pd.read_parquet(anchor_path / f"{key}.parquet", columns=targets + [
                f"revised_{m}" for m in METRICS if m != "unfamiliar_HR"]).sort_index()
            result.index = result.index.astype(prior.index.dtype)
            pd.testing.assert_frame_equal(result[targets], prior[targets], check_dtype=False)
            revised = prior[f"revised_{NEW_AP}"]
            prior["revised_unfamiliar_HR"] = revised.gt(0).astype(float).where(revised.notna())
            scores = result.drop(columns=targets).join(prior.drop(columns=targets).rename(
                columns=lambda name: name.replace("revised_", "anchor_", 1)))
            if hybrid:
                previous = pd.read_parquet(ROOT / "results/expanded_exploration/folds" / f"{key}.parquet",
                    columns=targets + [f"explore250_{m}" for m in METRICS]).sort_index()
                previous.index = previous.index.astype(prior.index.dtype)
                pd.testing.assert_frame_equal(result[targets], previous[targets], check_dtype=False)
                scores = scores.join(previous.drop(columns=targets).add_prefix("previous_"))
            folds.append(scores)
            for name in (*methods, *references):
                per_seed.append(dict(week=week, seed=seed, method=name, buyers=len(scores),
                                     **{m: scores[f"{name}_{m}"].mean() for m in METRICS}))
            ranks = pd.read_parquet(output / "folds" / f"{key}_positive_ranks.parquet")
            funnel.extend(rank_funnel(ranks, audit, week, seed, methods, contrasts))
        averages[week] = sum(folds) / len(folds)
        for name in methods:
            candidates = int(audit[f"{name}_candidates"] if expanded or hybrid else audit["candidates"])
            familiar = int(audit["familiar_candidates"])
            recall.append(dict(week=week, method=name, candidates=candidates,
                familiar_candidates=familiar, unfamiliar_candidates=candidates-familiar,
                overall_hits=int(audit[f"{name}_hits"]), overall_targets=int(result[targets].sum().sum()),
                unfamiliar_hits=int(audit[f"{name}_unfamiliar_hits"]), unfamiliar_targets=int(result[targets[-1]].sum())))
    averages["pooled"] = pd.concat(list(averages.values()))
    aggregates, intervals = [], []
    for week, frame in averages.items():
        for name in (*methods, *references):
            aggregates.append(dict(week=week, method=name, buyers=len(frame),
                                   **{m: frame[f"{name}_{m}"].mean() for m in METRICS}))
        for name, ref in (*contrasts, *extra):
            for metric in (NEW_AP, "MAP"):
                intervals.append(dict(week=week, **paired(frame, metric, name, ref)))

    recall = pd.DataFrame(recall)
    recall = pd.concat([recall, recall.drop(columns="week").groupby("method", as_index=False).sum()
                        .assign(week="pooled")], ignore_index=True)
    for mode in ("overall", "unfamiliar"):
        recall[f"{mode}_recall"] = recall[f"{mode}_hits"] / recall[f"{mode}_targets"]
    for name, rows in (("retrieval_summary", recall), ("by_seed", per_seed), ("ranking", aggregates),
                       ("paired", intervals), ("purchase_funnel", funnel)):
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)
    return pd.DataFrame(aggregates), pd.DataFrame(intervals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "results" / "unfamiliar_slots")
    cli.add_argument("--anchor", type=Path, default=ROOT / "results" / "weighted_retrieval" / "folds")
    experiment = cli.add_mutually_exclusive_group()
    experiment.add_argument("--expanded-exploration", action="store_true")
    experiment.add_argument("--hybrid-exploration", action="store_true")
    args = cli.parse_args()
    ranking, intervals = summarize(args.output, args.anchor, args.expanded_exploration, args.hybrid_exploration)
    print(ranking.to_string(index=False))
    print(intervals.query("week == 'pooled'").to_string(index=False))
