"""Compute paired top-12 recall, NDCG, and hit rate from the matched rankings."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, SEGMENTS
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import FACTORIAL_WEEKS, SEEDS

K = 12
METRICS = ("recall", "ndcg", "hit_rate")
IDEAL = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, K + 2)))]


def score_pairs(pairs, target_counts, segment):
    if segment == "all":
        denominator = target_counts.sum(axis=1)
    else:
        denominator = target_counts[f"n_target_{segment}"]
        pairs = pairs.loc[pairs["segment"].eq(segment)]
    denominator = denominator.loc[denominator.gt(0)]
    frame = pd.DataFrame(index=denominator.index)
    for arm in ARMS:
        rank = f"{arm}_rank"
        hits = pairs.loc[pairs[rank].le(K), ["customer_id", rank]].copy()
        hits["discount"] = 1 / np.log2(hits[rank] + 1)
        by_user = hits.groupby("customer_id").agg(n=(rank, "size"), dcg=("discount", "sum"))
        by_user = by_user.reindex(denominator.index, fill_value=0)
        frame[f"{arm}_recall"] = by_user["n"] / denominator
        frame[f"{arm}_ndcg"] = by_user["dcg"] / IDEAL[denominator.clip(upper=K)]
        frame[f"{arm}_hit_rate"] = by_user["n"].gt(0).astype(float)
    return frame


def main(pairs_dir, archive):
    rng = np.random.default_rng(2027)
    rows = []
    by_week = []
    for segment in ("all", *SEGMENTS):
        weeks = []
        for w in FACTORIAL_WEEKS:
            by_seed = []
            for s in SEEDS:
                key = f"{w}_s{s}"
                counts = pd.read_parquet(archive / f"{key}.parquet",
                                         columns=[f"n_target_{a}" for a in SEGMENTS]).sort_index()
                pairs = pd.read_parquet(pairs_dir / f"{key}_pair_ranks.parquet")
                if len(pairs) != len(pairs[["customer_id", "article_id"]].drop_duplicates()):
                    raise ValueError(f"Duplicate pairs in {key}")
                stats = score_pairs(pairs, counts, segment)
                by_week.append({"week": w, "seed": s, "segment": segment, **stats.mean().to_dict()})
                by_seed.append(stats)
            weeks.append(sum(by_seed) / len(SEEDS))
        pooled = pd.concat(weeks)
        delta = pd.DataFrame({m: pooled[f"{ARMS[1]}_{m}"] - pooled[f"{ARMS[0]}_{m}"] for m in METRICS})
        aggregates = delta.assign(n=1).groupby(level="customer_id").sum().to_numpy()
        draws = bootstrap_sums(aggregates, rng)
        cis = np.quantile(draws[:, :len(METRICS)] / draws[:, -1:], [0.025, 0.975], axis=0)
        for j, m in enumerate(METRICS):
            text = pooled[f"{ARMS[0]}_{m}"].mean()
            image = pooled[f"{ARMS[1]}_{m}"].mean()
            rows.append({"segment": segment, "metric": m, "buyer_weeks": len(pooled),
                         "global_text": text, "global_multimodal": image,
                         "delta": delta[m].mean(), "ci95_low": cis[0, j], "ci95_high": cis[1, j]})
    results = pd.DataFrame(rows)
    results.to_csv(pairs_dir / "additional_rank_metrics.csv", index=False)
    pd.DataFrame(by_week).to_csv(pairs_dir / "additional_rank_metrics_weekly.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    main(args.pairs, args.archive)
