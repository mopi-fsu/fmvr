"""Audit matched photo reranking by pre-cutoff article sales and buyer history."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, classify_targets
from hmrec.data import INTERIM, load_articles
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import FACTORIAL_WEEKS, SEEDS

POPULARITY = ("head", "middle", "tail", "no_recent_sales")
HISTORY = ("0", "1-4", "5+")
K = 12
NEW_FAMILY = "new_product_family"
HIT_COLUMNS = {arm: [f"{arm}_s{s}" for s in SEEDS] for arm in ARMS}


def article_popularity(tx, cutoff):
    """Rank articles with positive unit sales in the previous 28 days, preserving ties."""
    recent = tx.loc[tx["t_dat"].ge(cutoff - pd.Timedelta(days=28)) & tx["t_dat"].lt(cutoff)]
    sales = recent.groupby("article_id")["quantity"].sum()
    sales = sales.loc[sales.gt(0)]
    fraction = sales.rank(method="max", ascending=False) / len(sales)
    tiers = pd.cut(fraction, [0, 0.1, 0.5, 1], labels=POPULARITY[:3])
    return tiers, sales


def load_week(week, tx, product, pairs_dir, archive):
    cutoff = pd.Timestamp(week)
    target = classify_targets(tx, week, product).sort_index()
    popularity, sales = article_popularity(tx, cutoff)
    metadata = []
    for tier in POPULARITY[:3]:
        rows = sales.loc[popularity.eq(tier)]
        metadata.append({"week": week, "popularity": tier, "articles": len(rows),
                         "min_recent_units": rows.min(), "max_recent_units": rows.max()})
    metadata.append({"week": week, "popularity": POPULARITY[-1], "articles": len(product) - len(sales),
                     "min_recent_units": 0, "max_recent_units": 0})

    buyer_ids = target.index.get_level_values("customer_id")
    past = tx.loc[tx["t_dat"].lt(cutoff) & tx["customer_id"].isin(buyer_ids.unique()), "customer_id"]
    history = pd.cut(past.value_counts().reindex(buyer_ids, fill_value=0),
                     [-1, 0, 4, np.inf], labels=HISTORY)
    data = target.rename("segment").to_frame()
    data["history"] = history.to_numpy()
    data["popularity"] = (popularity.astype("str").reindex(target.index.get_level_values("article_id"))
                          .fillna(POPULARITY[-1]).to_numpy())
    data["week"] = week
    columns = ["segment", "u_n_tx", *[f"{arm}_rank" for arm in ARMS]]
    for seed in SEEDS:
        stem = f"{week}_s{seed}"
        pairs = pd.read_parquet(pairs_dir / f"{stem}_pair_ranks.parquet",
                                columns=["customer_id", "article_id", *columns])
        pairs = pairs.set_index(["customer_id", "article_id"]).sort_index()
        if not pairs.index.is_unique or not pairs.index.isin(target.index).all():
            raise ValueError(f"Invalid retrieved purchases in {stem}")
        matched = data.reindex(pairs.index)
        if not np.array_equal(matched["segment"].to_numpy(), pairs["segment"].to_numpy()):
            raise ValueError(f"Purchase-type labels disagree in {stem}")
        cached_depth = pd.cut(pairs["u_n_tx"], [-1, 0, 4, np.inf], labels=HISTORY)
        if not np.array_equal(matched["history"].to_numpy(), cached_depth.to_numpy()):
            raise ValueError(f"History labels disagree on retrieved purchases in {stem}")
        retrieved = data.index.isin(pairs.index)
        if seed == SEEDS[0]:
            data["in_pool"] = retrieved
        elif not np.array_equal(data["in_pool"].to_numpy(), retrieved):
            raise ValueError(f"Candidate pools differ by seed in {week}")
        for arm in ARMS:
            rank = pairs[f"{arm}_rank"]
            if rank.isna().any() or rank.lt(1).any():
                raise ValueError(f"Invalid ranks for {arm} in {stem}")
            data[f"{arm}_s{seed}"] = rank.le(K).reindex(data.index, fill_value=False)
    reference = pd.read_parquet(archive / f"{week}_s{SEEDS[0]}.parquet", columns=["n_target_" + NEW_FAMILY])
    expected = reference["n_target_" + NEW_FAMILY]
    observed = data["segment"].eq(NEW_FAMILY).groupby(level="customer_id").sum()
    if len(observed) != len(expected) or not np.array_equal(observed.reindex(expected.index), expected):
        raise ValueError(f"Target totals disagree with the archived diagnostic in {week}")
    return data.reset_index(), metadata


def buyer_week_scores(targets):
    """Each buyer-week is eligible if it has a held-out purchase in this cohort."""
    keys = ["customer_id", "week"]
    grouped = targets.groupby(keys, sort=False)
    totals = grouped["in_pool"].agg(targets="size", retrieved="sum")
    hits = grouped[[c for cols in HIT_COLUMNS.values() for c in cols]].max()
    totals["any_retrieved"] = totals["retrieved"].gt(0)
    for arm, cols in HIT_COLUMNS.items():
        totals[arm] = hits[cols].mean(axis=1)
    totals["delta"] = totals[ARMS[1]] - totals[ARMS[0]]
    totals["eligible"] = 1
    return totals, hits


def pool_stats(frame, seed_hits):
    s = frame.sum()
    picked = int(s["any_retrieved"])
    return {
        "buyer_weeks": int(s["eligible"]),
        "target_pairs": int(s["targets"]),
        "candidate_pairs": int(s["retrieved"]),
        "candidate_recall": s["retrieved"] / s["targets"],
        "candidate_hit_rate": s["any_retrieved"] / s["eligible"],
        "text_hit_rate12": s[ARMS[0]] / s["eligible"],
        "photo_hit_rate12": s[ARMS[1]] / s["eligible"],
        "delta_hit_rate12": s["delta"] / s["eligible"],
        "delta_hit_rate12_given_candidate_hit": s["delta"] / picked if picked else np.nan,
        "positive_week_seed_cells": int(sum(
            (seed_hits[f"{ARMS[1]}_s{s}"] > seed_hits[f"{ARMS[0]}_s{s}"]).sum() for s in SEEDS)),
    }


def summarize(data):
    rng = np.random.default_rng(119)
    summaries, weekly, marginal = [], [], {}
    for segment in ("all", NEW_FAMILY):
        scope = data if segment == "all" else data.loc[data["segment"].eq(segment)]
        for history in ("all", *HISTORY):
            buyers = scope if history == "all" else scope.loc[scope["history"].eq(history)]
            for pop in ("all", *POPULARITY):
                targets = buyers if pop == "all" else buyers.loc[buyers["popularity"].eq(pop)]
                scores, hits = buyer_week_scores(targets)
                if scores.empty:
                    continue
                label = {"segment": segment, "history": history, "popularity": pop}
                cols = ["delta", "eligible"]
                clustered = scores[cols].groupby(level="customer_id").sum()
                draws = bootstrap_sums(clustered.to_numpy(), rng)
                ci = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
                hits_by_week = hits.groupby(level="week").mean()
                summaries.append({**label, **pool_stats(scores, hits_by_week),
                                  "unique_buyers": len(clustered), "ci95_low": ci[0], "ci95_high": ci[1]})
                if segment == NEW_FAMILY and (history == "all" or pop == "all"):
                    marginal[history, pop] = clustered
                for week, week_scores in scores.groupby(level="week", sort=False):
                    weekly.append({"week": week, **label,
                                   **pool_stats(week_scores, hits_by_week.loc[[week]])})
    contrasts = []
    for a, b in [(("all", "tail"), ("all", "head")),
                 (("5+", "all"), ("0", "all")), (("5+", "all"), ("1-4", "all"))]:
        left, right = marginal[a], marginal[b]
        paired = pd.concat([left, right], axis=1).fillna(0).to_numpy()
        sums = bootstrap_sums(paired, rng)
        ci = np.quantile(sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3], [.025, .975])
        point = left["delta"].sum() / left["eligible"].sum() - right["delta"].sum() / right["eligible"].sum()
        contrasts.append({"segment": NEW_FAMILY, "history_a": a[0], "popularity_a": a[1],
                          "history_b": b[0], "popularity_b": b[1], "delta_difference": point,
                          "ci95_low": ci[0], "ci95_high": ci[1]})
    return pd.DataFrame(summaries), pd.DataFrame(weekly), pd.DataFrame(contrasts)


def main(pairs, archive, output):
    tx = pd.read_parquet(INTERIM / "transactions_clean.parquet",
                         columns=["t_dat", "customer_id", "article_id", "quantity"])
    product = load_articles().set_index("article_id")["product_code"]
    folds, tier_stats = [], []
    for week in FACTORIAL_WEEKS:
        targets, metadata = load_week(week, tx, product, pairs, archive)
        folds.append(targets)
        tier_stats.extend(metadata)
        print(f"{week}: checked {len(targets):,} held-out purchases against all three candidate archives",
              flush=True)
    del tx
    summary, weekly, contrasts = summarize(pd.concat(folds, ignore_index=True))
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv", index=False)
    weekly.to_csv(output / "weekly.csv", index=False)
    contrasts.to_csv(output / "contrasts.csv", index=False)
    pd.DataFrame(tier_stats).to_csv(output / "popularity_thresholds.csv", index=False)
    print(summary.query("segment == @NEW_FAMILY and (history == 'all' or popularity == 'all')")
          .to_string(index=False))
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ("pairs", "archive", "output"):
        parser.add_argument(parameter, type=Path)
    args = parser.parse_args()
    main(args.pairs, args.archive, args.output)
