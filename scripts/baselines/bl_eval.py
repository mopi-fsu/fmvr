"""Shared evaluation for the baselines: same test week and metric as our ranker.

Every test-week buyer (2020-09-16 .. 22) gets 12 articles. Customers the model
cannot score (not in its training window) and short lists are filled with last
week's best sellers, as in our Kaggle submissions. MAP@12 is reported over all
buyers (comparable to results/backbone) and over the customers the model scored.
Per-customer results go to results/backbone/bl_<name>_test_per_customer.parquet,
so scripts/compare_runs.py can compare them with our models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.data import load_transactions  # noqa: E402
from hmrec.metrics import average_precision  # noqa: E402

TEST = pd.Timestamp("2020-09-16")
RES = ROOT / "results" / "backbone"


def truth_and_fill(tx: pd.DataFrame | None = None) -> tuple[dict[str, set[str]], list[str]]:
    tx = load_transactions() if tx is None else tx
    t = tx[(tx["t_dat"] >= TEST) & (tx["t_dat"] < TEST + pd.Timedelta(days=7))]
    truth = {c: set(a) for c, a in t.groupby("customer_id")["article_id"].agg(list).items()}
    last = tx[(tx["t_dat"] < TEST) & (tx["t_dat"] >= TEST - pd.Timedelta(days=7))]
    fill = last.groupby("article_id")["quantity"].sum().nlargest(12).index.tolist()
    return truth, fill


def evaluate(recs: dict[str, list[str]], name: str, info: dict | None = None) -> dict:
    tx = load_transactions()
    truth, fill = truth_and_fill(tx)
    rows, hits = [], []
    for cid, actual in truth.items():
        pred = list(recs.get(cid, []))[:12]
        scored = cid in recs
        hits += [(cid, a) for a in actual.intersection(pred)]
        pred = pred + [a for a in fill if a not in pred][:12 - len(pred)]
        n_hit = len(actual.intersection(pred))
        rows.append((cid, average_precision(pred, actual), n_hit / len(actual), float(n_hit > 0), scored))
    d = pd.DataFrame(rows, columns=["customer_id", "MAP", "R", "HR", "scored"]).set_index("customer_id")
    d[["MAP", "R", "HR"]].to_parquet(RES / f"bl_{name}_test_per_customer.parquet")
    pd.DataFrame({"customer_id": list(recs), "recs": [" ".join(r[:12]) for r in recs.values()]}) \
        .to_parquet(RES / f"bl_{name}_recs.parquet")

    # Diagnostics on the model's own lists (before the popular fill): are its items
    # still selling, and are its hits repurchases or new items?
    before = tx[tx["t_dat"] < TEST]
    last_week = set(before.loc[before["t_dat"] >= TEST - pd.Timedelta(days=7), "article_id"])
    rec_items = [a for r in recs.values() for a in r[:12]]
    owned = before[before["customer_id"].isin(recs.keys())][["customer_id", "article_id"]].drop_duplicates()
    h = pd.DataFrame(hits, columns=["customer_id", "article_id"])
    rep = h.merge(owned.assign(own=True), how="left", on=["customer_id", "article_id"])["own"].fillna(False)
    diag = {"recs_sold_last_week": float(np.mean([a in last_week for a in rec_items])) if rec_items else None,
            "model_hits": len(h), "model_hits_repurchase_share": float(rep.mean()) if len(h) else None}

    out = {"test": {"MAP": d["MAP"].mean(), "R": d["R"].mean(), "HR": d["HR"].mean()},
           "MAP_scored_only": d.loc[d["scored"], "MAP"].mean(), "share_scored": d["scored"].mean(),
           "n_test_customers": len(d), "diagnostics": diag, **(info or {})}
    (RES / f"bl_{name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[{name}] test MAP@12 {out['test']['MAP']:.5f} (all buyers, popular fill)  "
          f"{out['MAP_scored_only']:.5f} (scored only, {out['share_scored']:.1%} of buyers)  {diag}", flush=True)
    return out
