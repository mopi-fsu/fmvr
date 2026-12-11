"""Stage 2: candidate generation + features for a purchase classifier.

For every customer who buys something in a split's target week, the stage-1
recommenders propose candidate articles. Each (customer, article) pair becomes
one row with features and a binary label: did the customer buy it that week.
A classifier trained on these rows then re-ranks the candidates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import models
from .data import Split, load_articles

# How many items each source contributes per user.
SOURCES = {
    "repurchase": (dict(model="repurchase", weeks=12, half_life_days=14), 12),
    "als": (dict(model="als", factors=256, regularization=0.01, iterations=15, alpha=40.0,
                 weeks=8, half_life_days=60), 20),
    "itemknn": (dict(model="itemknn_cosine", K=100, weeks=26, half_life_days=60), 20),
    "age_pop": (dict(model="age_popularity", weeks=1), 12),
    "pop": (dict(model="popularity", weeks=1), 12),
}
RANK_MISSING = 50  # rank given when a source did not propose the item

CATEGORICAL = {"index_group_name": "idx", "product_group_name": "pg"}


def _source_ranks(split: Split, uids: np.ndarray) -> tuple[pd.DataFrame, dict]:
    frames, fitted = [], {}
    for src, (spec, n) in SOURCES.items():
        spec = dict(spec)
        with threadpool_limits(limits=1, user_api="blas"):
            m = models.build(spec.pop("model"), **spec).fit(split)
            recs = m.recommend(uids, n)
        fitted[src] = m
        u = np.repeat(uids, n)
        r = np.tile(np.arange(1, n + 1), len(uids))
        i = recs.ravel()
        keep = i >= 0
        frames.append(pd.DataFrame({"uid": u[keep], "iid": i[keep], f"rank_{src}": r[keep]}))
    cand = frames[0]
    for f in frames[1:]:
        cand = cand.merge(f, on=["uid", "iid"], how="outer")
    rank_cols = [f"rank_{s}" for s in SOURCES]
    cand["n_sources"] = cand[rank_cols].notna().sum(axis=1).astype(np.int8)
    cand[rank_cols] = cand[rank_cols].fillna(RANK_MISSING).astype(np.int16)
    return cand, fitted


def _user_features(split: Split, uids: np.ndarray, tx_u: pd.DataFrame) -> pd.DataFrame:
    c = split.cutoff
    recent4 = tx_u[tx_u["t_dat"] >= c - pd.Timedelta(weeks=4)]
    g = tx_u.groupby("uid")
    f = pd.DataFrame({
        "u_n_tx": g.size(),
        "u_n_items": g["iid"].nunique(),
        "u_days_since_last": (c - g["t_dat"].max()).dt.days,
        "u_mean_price": g["price"].mean(),
    })
    f["u_n_tx_4w"] = recent4.groupby("uid").size()
    f = f.reindex(uids)
    f["u_n_tx"] = f["u_n_tx"].fillna(0)
    f["u_n_items"] = f["u_n_items"].fillna(0)
    f["u_n_tx_4w"] = f["u_n_tx_4w"].fillna(0)
    # u_days_since_last and u_mean_price stay NaN for cold users (true missingness).
    f["u_age"] = split.customers["age"].astype("float64").to_numpy()[uids]
    f.index.name = "uid"
    return f.reset_index()


def _item_features(split: Split) -> pd.DataFrame:
    c = split.cutoff
    tr = split.train
    last1 = tr[tr["t_dat"] >= c - pd.Timedelta(weeks=1)].groupby("iid")["quantity"].sum()
    last4 = tr[tr["t_dat"] >= c - pd.Timedelta(weeks=4)].groupby("iid")["quantity"].sum()
    f = pd.DataFrame(index=pd.RangeIndex(split.n_items, name="iid"))
    f["i_pop_1w"] = last1.reindex(f.index).fillna(0)
    f["i_pop_4w"] = last4.reindex(f.index).fillna(0)
    f["i_trend"] = (f["i_pop_1w"] + 1) / (f["i_pop_4w"] / 4 + 1)
    f["i_days_on_sale"] = (c - tr.groupby("iid")["t_dat"].min()).dt.days.reindex(f.index)
    f["i_mean_price"] = tr.groupby("iid")["price"].mean().reindex(f.index)

    arts = load_articles().set_index("article_id").reindex(split.item_ids)
    for col, prefix in CATEGORICAL.items():
        top = arts[col].value_counts().index[:8]
        vals = arts[col].where(arts[col].isin(top), "other").to_numpy()
        for v in list(top) + ["other"]:
            f[f"{prefix}_{_slug(v)}"] = (vals == v).astype(np.int8)
    return f.reset_index()


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def _age_lift(split: Split) -> pd.DataFrame:
    """How over-represented an item is among buyers in each age group (last 4 weeks).

    lift = P(item | age group) / P(item), add-one smoothed. The group-level
    preference signal behind RQ1/RQ2.
    """
    tr = split.train[split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=4)]
    grp = split.customers["age_group"].to_numpy()[tr["uid"].to_numpy()]
    df = pd.DataFrame({"age_group": grp, "iid": tr["iid"].to_numpy()})
    cnt = df.groupby(["age_group", "iid"], observed=True).size().rename("c").reset_index()
    n_g = df.groupby("age_group", observed=True).size()
    c_i = df.groupby("iid").size()
    n_items, N = split.n_items, len(df)
    cnt["pair_age_lift"] = ((cnt["c"] + 1) / (cnt["age_group"].map(n_g).astype(float) + n_items)) / (
        (cnt["iid"].map(c_i) + 1) / (N + n_items))
    return cnt[["age_group", "iid", "pair_age_lift"]]


def build_week(split: Split) -> pd.DataFrame:
    """Candidates, features and labels for one split."""
    cids = np.array(list(split.truth))
    uids = np.array([split.uid_of[x] for x in cids])
    cand, fitted = _source_ranks(split, uids)

    # Pair features from the user's own history.
    tx_u = split.train[split.train["uid"].isin(uids)]
    pair = tx_u.groupby(["uid", "iid"]).agg(pair_n_bought=("t_dat", "size"), pair_last=("t_dat", "max"))
    pair["pair_days_since"] = (split.cutoff - pair.pop("pair_last")).dt.days
    cand = cand.merge(pair.reset_index(), on=["uid", "iid"], how="left")
    cand["pair_n_bought"] = cand["pair_n_bought"].fillna(0)

    als = fitted["als"].model
    cand["pair_als_score"] = np.einsum("ij,ij->i", als.user_factors[cand["uid"].to_numpy()],
                                       als.item_factors[cand["iid"].to_numpy()])

    cand["age_group"] = split.customers["age_group"].to_numpy()[cand["uid"].to_numpy()]
    cand = cand.merge(_age_lift(split), on=["age_group", "iid"], how="left")
    cand["pair_age_lift"] = cand["pair_age_lift"].fillna(1.0)

    cand = cand.merge(_user_features(split, uids, tx_u), on="uid", how="left")
    cand = cand.merge(_item_features(split), on="iid", how="left")
    cand["pair_price_ratio"] = cand["i_mean_price"] / cand["u_mean_price"]

    truth = pd.DataFrame([(split.uid_of[c], a) for c, arts in split.truth.items() for a in arts],
                         columns=["uid", "article_id"])
    truth["iid"] = pd.Index(split.item_ids).get_indexer(truth["article_id"])
    truth = truth[truth["iid"] >= 0]
    truth["label"] = np.int8(1)
    cand = cand.merge(truth[["uid", "iid", "label"]], on=["uid", "iid"], how="left")
    cand["label"] = cand["label"].fillna(0).astype(np.int8)

    cand["customer_id"] = split.user_ids[cand["uid"].to_numpy()]
    cand["article_id"] = split.item_ids[cand["iid"].to_numpy()]
    cand["week"] = split.cutoff
    cand["age_group"] = cand["age_group"].astype(str)
    return cand
