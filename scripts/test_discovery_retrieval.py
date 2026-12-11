"""Compare reserved visual retrieval slots at identical per-buyer budgets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from scipy.sparse import csr_matrix

from compare_candidate_budgets import ROOT, rank_weight
from diagnose_visual_discovery import SEGMENTS, classify_targets
from hmrec.avp import AVP, _unit
from hmrec.data import load_articles, load_transactions, make_split

QUOTAS = (5, 10, 20)
METHODS = ("nonvisual", "unrestricted", "unseen_family")
CAP = 170


@njit
def evaluate_chunk(base_ptr, base_items, visual_items, family_ptr, family_items,
                   families, truth_ptr, truth_items, truth_types, quotas, cap):
    n = len(visual_items)
    # Methods, quotas, segments, and three counters: hits, gained, displaced.
    scores = np.zeros((n, 3, len(quotas), 3, 3), dtype=np.int16)
    marks = np.full(len(families), -1, dtype=np.int64)
    used = np.zeros((n, 3, len(quotas)), dtype=np.int16)
    for u in range(n):
        base = base_items[base_ptr[u]:base_ptr[u + 1]][:cap]
        known = family_items[family_ptr[u]:family_ptr[u + 1]]
        truth = truth_items[truth_ptr[u]:truth_ptr[u + 1]]
        types = truth_types[truth_ptr[u]:truth_ptr[u + 1]]
        base_positive = np.isin(truth, base)
        for m in range(3):
            for j in range(len(quotas)):
                tag = (u * 3 + m) * len(quotas) + j
                reserved = min(len(base), quotas[j]) if m else 0
                prefix = len(base) - reserved
                for i in base[:prefix]:
                    marks[i] = tag
                placed = 0
                for i in visual_items[u]:
                    if placed == reserved:
                        break
                    if marks[i] == tag:
                        continue
                    if m == 2:
                        k = np.searchsorted(known, families[i])
                        if k < len(known) and known[k] == families[i]:
                            continue
                    marks[i] = tag
                    placed += 1
                used[u, m, j] = placed
                for i in base[prefix:]:
                    if placed == reserved:
                        break
                    if marks[i] != tag:
                        marks[i] = tag
                        placed += 1
                for k in range(len(truth)):
                    hit = marks[truth[k]] == tag
                    s = types[k]
                    scores[u, m, j, s, 0] += hit
                    scores[u, m, j, s, 1] += hit and not base_positive[k]
                    scores[u, m, j, s, 2] += not hit and base_positive[k]
    return scores, used


def ordered_base(week, uids):
    path = ROOT / "data/processed/avp" / f"cands_{week}.parquet"
    file = pq.ParquetFile(path)
    cols = [c for c in file.schema.names if c.startswith("rank_") and not c.startswith("rank_avp_")]
    pairs = file.read(columns=["uid", "iid", *cols]).to_pandas()
    scores = rank_weight(pairs[cols]).sum(axis=1)
    keep = scores > 0
    uid = pairs["uid"].to_numpy()[keep]
    iid = pairs["iid"].to_numpy()[keep]
    order = np.lexsort((iid, -scores[keep], uid))
    pointers = np.searchsorted(uid[order], np.r_[uids, uids[-1] + 1])
    if not np.isin(uid, uids).all():
        raise ValueError("Candidate cache contains non-holdout users")
    return pointers, iid[order]


def run(week, output):
    tx = load_transactions()
    product = load_articles().set_index("article_id")["product_code"]
    target = classify_targets(tx, week, product)
    split = make_split(week, tx=tx)
    del tx
    buyer_ids = target.index.get_level_values("customer_id")
    buyers = pd.Index(split.user_ids)
    target_users = buyers.get_indexer(buyer_ids)
    uids = np.unique(target_users)
    if uids[0] < 0:
        raise ValueError("Unknown buyer in targets")
    buyer_rows = np.searchsorted(uids, target_users)
    types = pd.Categorical(target, categories=SEGMENTS).codes
    totals = np.zeros((len(uids), len(SEGMENTS)), dtype=np.int16)
    np.add.at(totals, (buyer_rows, types), 1)
    target_iid = pd.Index(split.item_ids).get_indexer(target.index.get_level_values("article_id"))
    has_item = target_iid >= 0
    truth_order = np.argsort(buyer_rows[has_item], kind="stable")
    truth_ptr = np.searchsorted(buyer_rows[has_item][truth_order], np.arange(len(uids) + 1))
    truth = target_iid[has_item][truth_order]
    truth_types = types[has_item][truth_order]
    families = pd.factorize(product.reindex(split.item_ids))[0]
    if (families < 0).any():
        raise ValueError("Catalog items missing product families")
    h = split.train.loc[split.train["uid"].isin(uids)]
    family_history = csr_matrix((np.ones(len(h), dtype=bool),
                                 (np.searchsorted(uids, h["uid"]), families[h["iid"]])),
                                shape=(len(uids), families.max() + 1))
    del h
    recent = split.train.loc[split.train["t_dat"] >= split.cutoff - pd.Timedelta(days=7)]
    popularity = np.bincount(recent["iid"], weights=recent["quantity"], minlength=split.n_items)
    alive = np.argsort(-popularity, kind="stable")[:1000]
    alive = alive[popularity[alive] > 0]
    del recent
    avp = AVP(split, uids)
    mixture = _unit((avp.n[:, None] * avp.P + avp.kappa * avp.m_global).astype(np.float32))
    vectors = avp.E[alive]
    del avp
    base_ptr, base_items = ordered_base(week, uids)
    print(f"{week}: {len(uids):,} buyers and {len(base_items):,} baseline pairs", flush=True)
    score_parts = []
    used_parts = []
    for start in range(0, len(uids), 2048):
        stop = min(start + 2048, len(uids))
        order = np.argsort(-(mixture[start:stop] @ vectors.T), axis=1, kind="stable")
        rows = slice(start, stop + 1)
        scores, used = evaluate_chunk(base_ptr[rows], base_items, alive[order],
                                      family_history.indptr[rows], family_history.indices,
                                      families, truth_ptr[rows], truth, truth_types, np.array(QUOTAS), CAP)
        score_parts.append(scores)
        used_parts.append(used)
    scores = np.concatenate(score_parts)
    used = np.concatenate(used_parts)
    if not np.array_equal(scores[:, :, :, :, 0],
                          scores[:, :1, :, :, 0] + scores[:, :, :, :, 1] - scores[:, :, :, :, 2]):
        raise ValueError("Gain and displacement counts do not reconcile")
    frame = pd.DataFrame({"customer_id": buyers.take(uids), "budget": np.minimum(np.diff(base_ptr), CAP)})
    for s, segment in enumerate(SEGMENTS):
        frame[f"target_{segment}"] = totals[:, s]
    for m, method in enumerate(METHODS):
        for q, quota in enumerate(QUOTAS):
            prefix = method if m == 0 else f"{method}_{quota}"
            if m == 0 and q > 0:
                continue
            frame[f"{prefix}_slots"] = used[:, m, q]
            for s, segment in enumerate(SEGMENTS):
                for k, metric in enumerate(("hits", "gained", "displaced")):
                    frame[f"{prefix}_{segment}_{metric}"] = scores[:, m, q, s, k]
    output.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output / f"{week}.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.week, args.output)
