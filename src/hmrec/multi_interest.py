"""Multi-interest visual features: compare a candidate with individual past items.

AVP summarises a customer by one mean vector, which blurs mixed tastes (a black
blazer and a floral kids' dress average to neither; shared accounts make this
common on H&M). These features keep the items apart:

    mi_max / mi_top3     highest / mean of 3 highest similarity to the last L items
    mi_last              similarity to the most recent item
    mi_n_close           number of the last L items with similarity > CLOSE
    mi_res_*             the same on style residuals (product type removed)
    mi_group             similarity to the user's mean vector within the candidate's
                         product group (tops vs tops); NaN if the group is new to them
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Split, load_articles
from .gpu import history_sims, rowwise_dot

L = 20
CLOSE = 0.85
WEEKS = 52
DECAY_DAYS = 7.0


def _unit(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def features(split: Split, cand: pd.DataFrame, E: np.ndarray, R: np.ndarray) -> pd.DataFrame:
    uids = np.unique(cand["uid"].to_numpy())
    row = pd.Index(uids)
    h = split.train[split.train["uid"].isin(uids) &
                    (split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=WEEKS))]

    # Last L distinct items per user, most recent first.
    last = (h.groupby(["uid", "iid"], as_index=False)["t_dat"].max()
            .sort_values(["uid", "t_dat"], ascending=[True, False]))
    last["k"] = last.groupby("uid").cumcount()
    last = last[last["k"] < L]
    H = np.full((len(uids), L), -1, dtype=np.int64)
    H[row.get_indexer(last["uid"].to_numpy()), last["k"].to_numpy()] = last["iid"].to_numpy()

    r = row.get_indexer(cand["uid"].to_numpy())
    iid = cand["iid"].to_numpy()
    out = {}
    for prefix, V in (("mi", E), ("mi_res", R)):
        S = history_sims(H, r, V, iid, V)
        with np.errstate(all="ignore"):
            top = -np.sort(-np.nan_to_num(S, nan=-np.inf), axis=1)[:, :3]
            top[np.isinf(top)] = np.nan
            out[f"{prefix}_max"] = top[:, 0]
            out[f"{prefix}_top3"] = np.nanmean(top, axis=1)
            out[f"{prefix}_last"] = S[:, 0]
            out[f"{prefix}_n_close"] = np.where(np.isnan(S[:, 0]), np.nan,
                                                (S > CLOSE).sum(axis=1)).astype(np.float32)

    # Per product-group profiles of each user.
    group = load_articles().set_index("article_id")["product_group_name"].reindex(split.item_ids)
    gcode = pd.factorize(group.fillna("unknown"))[0]
    days = (split.cutoff - h["t_dat"]).dt.days.to_numpy(np.float32)
    keys = pd.DataFrame({"uid": h["uid"].to_numpy(), "g": gcode[h["iid"].to_numpy()]})
    kidx, kuniq = pd.factorize(keys["uid"].astype(np.int64) * 100 + keys["g"])
    W = sp.csr_matrix((h["quantity"].to_numpy(np.float32) / (1 + days / DECAY_DAYS), (kidx, h["iid"].to_numpy())),
                      shape=(len(kuniq), split.n_items))
    for name, V in (("mi_group", E), ("mi_res_group", R)):
        Prof = _unit(np.asarray(W @ V, dtype=np.float32))
        ck = pd.Index(kuniq).get_indexer(cand["uid"].to_numpy().astype(np.int64) * 100 + gcode[iid])
        v = rowwise_dot(Prof, np.maximum(ck, 0), V, iid)
        v[ck < 0] = np.nan
        out[name] = v
    return pd.DataFrame(out).astype(np.float32)
