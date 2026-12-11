"""Verify protected familiarity and count distinct unfamiliar families per buyer."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hmrec.data import INTERIM, load_articles
from prepare_expanded_exploration import ARMS, BUDGETS


def audit(weeks, directory):
    catalog = load_articles().set_index("article_id")["product_code"]
    summaries = []
    for week in weeks:
        items = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=["article_id"],
                                filters=[("t_dat", "<", pd.Timestamp(week))])["article_id"]
        families = pd.factorize(catalog.reindex(np.sort(items.unique())))[0]
        del items
        if (families < 0).any():
            raise ValueError("Catalog product code missing")
        pairs = pq.read_table(directory / f"{week}.parquet",
                              columns=["uid", "iid", "arm_bits", "pair_prod_n_bought"]).to_pandas()
        familiar = pairs["pair_prod_n_bought"].gt(0).to_numpy()
        bits, uid, iid = (pairs[col].to_numpy() for col in ("arm_bits", "uid", "iid"))
        size = np.unique(uid).size
        if np.any(bits[familiar] != 7) or np.any(((bits & 1) > 0) & ((bits & 2) == 0)):
            raise ValueError("Familiar pools or nested budgets changed")
        source_audit = directory / f"{week}_retrieval.csv"
        table = pd.read_csv(source_audit).assign(familiar_candidates=int(familiar.sum()))
        for name, bit in ARMS.items():
            keep = ((bits & bit) > 0) & ~familiar
            keys = uid[keep].astype(np.int64) * (int(families.max()) + 1) + families[iid[keep]]
            n_unique = np.unique(keys).size
            summaries.append(dict(week=week, method=name, buyers=size,
                candidates_per_buyer=BUDGETS[name], unfamiliar_positions=int(keep.sum()),
                distinct_unfamiliar_families=int(n_unique), mean_unfamiliar_families=n_unique / size))
        staged = source_audit.with_suffix(".tmp")
        table.to_csv(staged, index=False)
        staged.replace(source_audit)
        print(f"{week}: verified the common familiar pool and summarized diversity", flush=True)
    pd.DataFrame(summaries).to_csv(directory / "family_diversity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", required=True, nargs="+")
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    audit(args.weeks, args.directory)
