"""Compare candidate sources under identical per-buyer budgets using reciprocal rank fusion."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.data import INTERIM, TARGET_DAYS


def rank_weight(values):
    return np.nan_to_num(1.0 / (60 + values.to_numpy(dtype=np.float32, na_value=np.nan)))


def compare(week, budgets):
    file = pq.ParquetFile(ROOT / "data" / "processed" / "avp" / f"cands_{week}.parquet")
    ranks = [c for c in file.schema.names if c.startswith("rank_")]
    base_ranks = [c for c in ranks if not c.startswith("rank_avp_")]
    pairs = file.read(columns=["uid", "iid", "label", *ranks]).to_pandas()
    uid, iid, labels = (pairs[c].to_numpy() for c in ("uid", "iid", "label"))
    base = rank_weight(pairs[base_ranks]).sum(axis=1)
    neighbor = rank_weight(pairs["rank_avp_nn"])
    age = rank_weight(pairs["rank_avp_age"])
    del pairs
    counts = np.bincount(uid[base > 0], minlength=int(uid.max()) + 1)

    cutoff = pd.Timestamp(week)
    truth = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=["customer_id", "article_id"],
                            filters=[("t_dat", ">=", cutoff),
                                     ("t_dat", "<", cutoff + pd.Timedelta(days=TARGET_DAYS))])
    buyer_count = truth["customer_id"].nunique()
    target_pairs = len(truth.drop_duplicates())

    for name, scores in (
        ("nonvisual", base),
        ("visual_neighbors", base + neighbor),
        ("visual_neighbors_and_age_trending", base + neighbor + age),
    ):
        rows = np.flatnonzero(scores > 0)
        rows = rows[np.lexsort((iid[rows], -scores[rows], uid[rows]))]
        users = uid[rows]
        starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
        offsets = np.arange(len(rows)) - np.repeat(starts, np.diff(np.r_[starts, len(rows)]))
        for budget in budgets:
            chosen = rows[offsets < np.minimum(counts[users], budget)]
            hits = int(labels[chosen].sum())
            yield {
                "week": week, "candidate_cap": budget, "method": name, "buyers": buyer_count,
                "candidates_per_buyer": len(chosen) / buyer_count, "target_pairs": target_pairs,
                "retrieved_pairs": hits, "purchase_pair_recall": hits / target_pairs,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[100, 170])
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "rq2_age_visual" / "matched_budget_retrieval.csv")
    args = parser.parse_args()
    records = []
    for week in args.weeks:
        records.extend(compare(week, args.budgets))
        print(f"{week}: compared candidate caps {args.budgets}", flush=True)
    result = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
