"""Backbone stage 2: features and labels for the candidates of `candidates.py`.

Extends the Assignment 6 features (`ranking.py`) with what the published H&M
solutions found useful:

    same-product history   how often / how recently the user bought the product
                           in any colour (Pisa 2023)
    buyer-age match        mean and spread of the item's buyers' age and the
                           user's distance to it (1st place; Pisa's top features)
    longer trends          2-week sales and the week-on-week change
    article attributes     product type, department, colour, garment group codes

The AVP visual features are added on top of this table later, so the
"backbone" baseline and the visual model share candidates and labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import candidates
from .agegraph import AgeGraph
from .avp import AVP, load_embeddings
from .classifiers import NEG_RATE
from .data import ROOT, Split, load_articles
from .ranking import _age_lift, _item_features, _user_features

ATTR_COLS = ["product_type_no", "department_no", "colour_group_code", "garment_group_no",
             "graphical_appearance_no", "index_group_no"]
BUYER_AGE_WEEKS = 12


def read_nonvisual_pairs(week: str, selected: np.ndarray, training: bool, seed: int) -> pd.DataFrame:
    """Recover the backbone pool from an expanded candidate cache."""
    file = pq.ParquetFile(ROOT / "data" / "processed" / "avp" / f"cands_{week}.parquet")
    columns = [c for c in file.schema.names
               if not c.startswith(("avp_", "rank_avp_", "score_avp_"))
               and c not in {"customer_id", "article_id", "week", "age_group"}]
    sources = [c for c in columns if c.startswith("rank_")]
    rng = np.random.default_rng(seed)
    batches = []
    for batch in file.iter_batches(columns=columns):
        df = batch.to_pandas()
        df = df.loc[selected[df["uid"].to_numpy()]].copy()
        df["n_sources"] = df[sources].notna().sum(axis=1).astype(np.int8)
        keep = df["n_sources"].gt(0)
        if training:
            keep &= df["label"].eq(1) | (rng.random(len(df)) < NEG_RATE)
        batches.append(df.loc[keep])
    return pd.concat(batches, ignore_index=True)


def with_global_multimodal(split: Split, pairs: pd.DataFrame) -> pd.DataFrame:
    """Add global text and image priors to the supplied candidate rows."""
    uids = np.unique(pairs["uid"].to_numpy())
    return pd.concat([pairs, *(
        AVP(split, uids, emb=embedding).ranker_features(
            pairs, prefix, age_conditioned=False).set_axis(pairs.index)
        for prefix, embedding in (("global_text", "fashionclip_text"), ("global_image", "fashionclip"))
    )], axis=1)


def _buyer_age(split: Split) -> pd.DataFrame:
    tr = split.train[split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=BUYER_AGE_WEEKS)]
    age = split.customers["age"].astype("float64").to_numpy()[tr["uid"].to_numpy()]
    df = pd.DataFrame({"iid": tr["iid"].to_numpy(), "age": age}).dropna()
    g = df.groupby("iid")["age"]
    return pd.DataFrame({"i_buyer_age_mean": g.mean(), "i_buyer_age_std": g.std()}).reset_index()


def _trend(split: Split) -> pd.DataFrame:
    tr = split.train
    c = split.cutoff
    w1 = tr[tr["t_dat"] >= c - pd.Timedelta(weeks=1)].groupby("iid")["quantity"].sum()
    w2 = tr[(tr["t_dat"] >= c - pd.Timedelta(weeks=2)) & (tr["t_dat"] < c - pd.Timedelta(weeks=1))]
    w2 = w2.groupby("iid")["quantity"].sum()
    f = pd.DataFrame({"i_pop_prev_w": w2}).reindex(np.union1d(w1.index, w2.index)).fillna(0)
    f["i_wow"] = (w1.reindex(f.index).fillna(0) + 1) / (f["i_pop_prev_w"] + 1)
    f.index.name = "iid"
    return f.reset_index()


def _pair_history(split: Split, cand: pd.DataFrame, tx_u: pd.DataFrame, product: np.ndarray) -> pd.DataFrame:
    days = lambda s: (split.cutoff - s).dt.days  # noqa: E731
    pair = tx_u.groupby(["uid", "iid"]).agg(pair_n_bought=("t_dat", "size"), last=("t_dat", "max"))
    pair["pair_days_since"] = days(pair.pop("last"))
    cand = cand.merge(pair.reset_index(), on=["uid", "iid"], how="left")
    cand["pair_n_bought"] = cand["pair_n_bought"].fillna(0)

    tp = tx_u.assign(product=product[tx_u["iid"].to_numpy()])
    prod = tp.groupby(["uid", "product"]).agg(pair_prod_n_bought=("t_dat", "size"), last=("t_dat", "max"))
    prod["pair_prod_days_since"] = days(prod.pop("last"))
    cand["product"] = product[cand["iid"].to_numpy()]
    cand = cand.merge(prod.reset_index(), on=["uid", "product"], how="left").drop(columns="product")
    cand["pair_prod_n_bought"] = cand["pair_prod_n_bought"].fillna(0)
    return cand


def build_week(split: Split, uids: np.ndarray | None = None, with_avp: bool = False,
               with_graph: bool = False, emb: str = "fashionclip") -> pd.DataFrame:
    """Candidates, features and (if the target week is known) labels for one split.

    `uids` defaults to the customers who bought in the target week, as in the
    offline evaluation; the Kaggle submission passes every customer instead.
    `with_avp` adds the AVP candidate sources and features (`avp.py`);
    `with_graph` adds the age-specific co-purchase graph (`agegraph.py`).
    `emb` names the item vectors AVP uses (fashionclip_text: descriptions instead of images).
    """
    if uids is None:
        uids = np.array([split.uid_of[c] for c in split.truth])
    avp = AVP(split, uids, emb=emb) if with_avp else None
    graph = AgeGraph(split, uids, load_embeddings(split.item_ids)[0]) if with_graph else None
    sources = (candidates.SOURCES | (candidates.AVP_SOURCES if with_avp else {})
               | (candidates.GRAPH_SOURCES if with_graph else {}))
    cand = candidates.generate(split, uids, sources, avp, graph)
    return featurize_pairs(split, cand, uids, avp, graph)


def featurize_pairs(split: Split, cand: pd.DataFrame, uids: np.ndarray,
                    avp: AVP | None = None, graph: AgeGraph | None = None) -> pd.DataFrame:
    """Add the backbone's cutoff-safe features and labels to preselected candidate pairs."""
    rank_cols = [c for c in cand.columns if c.startswith("rank_")]
    cand["n_sources"] = cand[rank_cols].notna().sum(axis=1).astype(np.int8)

    arts = load_articles().set_index("article_id").reindex(split.item_ids)
    tx_u = split.train[split.train["uid"].isin(uids)]
    cand = _pair_history(split, cand, tx_u, arts["product_code"].to_numpy())

    cand["age_group"] = split.customers["age_group"].to_numpy()[cand["uid"].to_numpy()]
    cand = cand.merge(_age_lift(split), on=["age_group", "iid"], how="left")
    cand["pair_age_lift"] = cand["pair_age_lift"].fillna(1.0)

    cand = cand.merge(_user_features(split, uids, tx_u), on="uid", how="left")
    cand = cand.merge(_item_features(split), on="iid", how="left")
    cand = cand.merge(_trend(split), on="iid", how="left")
    cand = cand.merge(_buyer_age(split), on="iid", how="left")
    cand["pair_price_ratio"] = cand["i_mean_price"] / cand["u_mean_price"]
    cand["pair_age_diff"] = cand["u_age"] - cand["i_buyer_age_mean"]
    cand["pair_age_z"] = cand["pair_age_diff"] / (cand["i_buyer_age_std"] + 1.0)

    attrs = arts[ATTR_COLS].fillna(-1).astype(np.int32).to_numpy()
    for j, col in enumerate(ATTR_COLS):
        cand[f"a_{col}"] = attrs[cand["iid"].to_numpy(), j]
    if avp is not None:
        cand = pd.concat([cand, avp.features(cand)], axis=1)
    if graph is not None:
        cand = pd.concat([cand, graph.features(cand)], axis=1)

    truth = pd.DataFrame([(split.uid_of[c], a) for c, items in split.truth.items() for a in items],
                         columns=["uid", "article_id"])
    truth["iid"] = pd.Index(split.item_ids).get_indexer(truth["article_id"])
    truth = truth[truth["iid"] >= 0].assign(label=np.int8(1))
    cand = cand.merge(truth[["uid", "iid", "label"]], on=["uid", "iid"], how="left")
    cand["label"] = cand["label"].fillna(0).astype(np.int8)

    cand["customer_id"] = split.user_ids[cand["uid"].to_numpy()]
    cand["article_id"] = split.item_ids[cand["iid"].to_numpy()]
    cand["week"] = split.cutoff
    cand["age_group"] = cand["age_group"].astype(str)
    floats = cand.select_dtypes("float64").columns
    cand[floats] = cand[floats].astype(np.float32)
    return cand
