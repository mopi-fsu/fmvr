"""Stage 1 of the backbone: candidate sources for the H&M ranker.

Each source returns a long table (uid, iid, score) with at most `k` rows per
user, higher score = better. Sources follow published H&M solutions:

    repurchase     the user's own purchases, time-decayed (all top teams)
    same_product   other colours/sizes of products the user bought (Pisa 2023)
    copurchase     items bought in the same basket as the user's items (Pisa; 1st place)
    itemknn / als  collaborative filtering, time-weighted (FLAIRS 2023)
    age_pop        best sellers among customers of a similar age (Pisa)
    dept_pop       best sellers in the user's main department (Pisa)
    pop            global best sellers last week

Every source except repurchase only proposes "alive" items, i.e. sold in the
last `WHITELIST_DAYS` before the cutoff (FLAIRS: 30 days cover ~90% of the
next week's purchased items).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import models
from .data import Split, load_articles

WHITELIST_DAYS = 30


def _recent(split: Split, days: int) -> pd.DataFrame:
    return split.train[split.train["t_dat"] >= split.cutoff - pd.Timedelta(days=days)]


def _decay(split: Split, t: pd.Series, half_life_days: float) -> np.ndarray:
    age = (split.cutoff - t).dt.days.to_numpy(np.float32)
    return np.power(0.5, age / half_life_days, dtype=np.float32)


def _topk(df: pd.DataFrame, k: int) -> pd.DataFrame:
    df = df.sort_values(["uid", "score"], ascending=[True, False], kind="stable")
    return df.groupby("uid", sort=False).head(k).reset_index(drop=True)


def _broadcast(uids: np.ndarray, items: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Same ranked list for every user."""
    return pd.DataFrame({"uid": np.repeat(uids, len(items)),
                         "iid": np.tile(items, len(uids)),
                         "score": np.tile(scores, len(uids)).astype(np.float32)})


class Context:
    """Per-split tables shared by the sources."""

    def __init__(self, split: Split, uids: np.ndarray, avp=None, graph=None):
        self.split, self.uids, self.avp, self.graph = split, uids, avp, graph
        arts = load_articles().set_index("article_id").reindex(split.item_ids)
        self.product = arts["product_code"].to_numpy()
        self.dept = arts["department_no"].fillna(-1).astype(np.int64).to_numpy()
        self.alive = np.unique(_recent(split, WHITELIST_DAYS)["iid"].to_numpy())
        last_week = _recent(split, 7)
        self.pop_1w = np.bincount(last_week["iid"], weights=last_week["quantity"],
                                  minlength=split.n_items).astype(np.float32)
        self.hist = split.train[split.train["uid"].isin(uids)]

    def user_items(self, weeks: int, half_life_days: float) -> pd.DataFrame:
        """(uid, iid, w): each user's items with time-decayed weight."""
        h = self.hist[self.hist["t_dat"] >= self.split.cutoff - pd.Timedelta(weeks=weeks)]
        w = h["quantity"].to_numpy(np.float32) * _decay(self.split, h["t_dat"], half_life_days)
        return (pd.DataFrame({"uid": h["uid"].to_numpy(), "iid": h["iid"].to_numpy(), "w": w})
                .groupby(["uid", "iid"], as_index=False)["w"].sum())


def repurchase(ctx: Context, k: int, weeks: int = 26, half_life_days: float = 21.0) -> pd.DataFrame:
    ui = ctx.user_items(weeks, half_life_days)
    return _topk(ui.rename(columns={"w": "score"}), k)


def same_product(ctx: Context, k: int, weeks: int = 12, half_life_days: float = 21.0) -> pd.DataFrame:
    ui = ctx.user_items(weeks, half_life_days)
    ui["product"] = ctx.product[ui["iid"]]
    up = ui.groupby(["uid", "product"], as_index=False)["w"].sum()
    alive = pd.DataFrame({"iid": ctx.alive, "product": ctx.product[ctx.alive],
                          "pop": ctx.pop_1w[ctx.alive] + 1.0})
    df = up.merge(alive, on="product")
    df["score"] = df["w"] * np.log1p(df["pop"])
    return _topk(df[["uid", "iid", "score"]], k)


def copurchase(ctx: Context, k: int, pair_weeks: int = 16, hist_weeks: int = 8,
               half_life_days: float = 14.0, per_item: int = 20, max_basket: int = 30) -> pd.DataFrame:
    """P(b | a) from same-customer same-day baskets, spread over the user's recent items."""
    tx = _recent(ctx.split, pair_weeks * 7)[["t_dat", "uid", "iid"]].drop_duplicates()
    size = tx.groupby(["uid", "t_dat"])["iid"].transform("size")
    tx = tx[(size > 1) & (size <= max_basket)]
    pairs = tx.merge(tx, on=["uid", "t_dat"], suffixes=("_a", "_b"))
    pairs = pairs[pairs["iid_a"] != pairs["iid_b"]]
    cnt = pairs.groupby(["iid_a", "iid_b"]).size().rename("n").reset_index()
    n_a = tx.groupby("iid").size()
    cnt["p"] = cnt["n"] / cnt["iid_a"].map(n_a).to_numpy()
    cnt = cnt[np.isin(cnt["iid_b"], ctx.alive)]
    cnt = (cnt.sort_values(["iid_a", "p"], ascending=[True, False])
           .groupby("iid_a").head(per_item))

    ui = ctx.user_items(hist_weeks, half_life_days)
    df = ui.merge(cnt[["iid_a", "iid_b", "p"]], left_on="iid", right_on="iid_a")
    df["score"] = df["w"] * df["p"]
    df = df.groupby(["uid", "iid_b"], as_index=False)["score"].sum().rename(columns={"iid_b": "iid"})
    return _topk(df, k)


def _implicit(ctx: Context, k: int, spec: dict) -> pd.DataFrame:
    spec = dict(spec)
    m = models.build(spec.pop("model"), **spec)
    with threadpool_limits(limits=1, user_api="blas"):
        m.fit(ctx.split)
        m.candidates = ctx.alive
        recs = m.recommend(ctx.uids, k)
    u = np.repeat(ctx.uids, k)
    i = recs.ravel()
    score = np.tile(-np.arange(k, dtype=np.float32), len(ctx.uids))
    keep = i >= 0
    return pd.DataFrame({"uid": u[keep], "iid": i[keep], "score": score[keep]})


def itemknn(ctx: Context, k: int) -> pd.DataFrame:
    return _implicit(ctx, k, dict(model="itemknn_cosine", K=100, weeks=26, half_life_days=60))


def als(ctx: Context, k: int) -> pd.DataFrame:
    return _implicit(ctx, k, dict(model="als", factors=256, regularization=0.01, iterations=15,
                                  alpha=40.0, weeks=8, half_life_days=60))


def age_pop(ctx: Context, k: int, days: int = 7, window: int = 2) -> pd.DataFrame:
    """Best sellers among buyers within +-`window` years of the user's age."""
    split = ctx.split
    ages = split.customers["age"].astype("float64").to_numpy()
    last = _recent(split, days)
    a = ages[last["uid"].to_numpy()]
    ok = ~np.isnan(a)
    df = pd.DataFrame({"age": a[ok].astype(np.int64), "iid": last["iid"].to_numpy()[ok],
                       "q": last["quantity"].to_numpy()[ok]})
    cnt = df.groupby(["age", "iid"], as_index=False)["q"].sum()
    # Sum counts over the age window by shifting each age's counts to its neighbours.
    win = pd.concat([cnt.assign(age=cnt["age"] + d) for d in range(-window, window + 1)])
    win = win.groupby(["age", "iid"], as_index=False)["q"].sum()
    win = win.sort_values(["age", "q"], ascending=[True, False]).groupby("age").head(k)

    u_age = ages[ctx.uids]
    known = ~np.isnan(u_age)
    users = pd.DataFrame({"uid": ctx.uids[known], "age": u_age[known].astype(np.int64)})
    out = users.merge(win, on="age").rename(columns={"q": "score"})[["uid", "iid", "score"]]
    # Unknown age: global best sellers.
    top = np.argsort(-ctx.pop_1w)[:k]
    cold = _broadcast(ctx.uids[~known], top, ctx.pop_1w[top])
    return _topk(pd.concat([out, cold], ignore_index=True), k)


def dept_pop(ctx: Context, k: int, weeks: int = 26) -> pd.DataFrame:
    """Last week's best sellers in the department the user buys from most."""
    ui = ctx.user_items(weeks, half_life_days=60.0)
    ui["dept"] = ctx.dept[ui["iid"]]
    main = (ui.groupby(["uid", "dept"], as_index=False)["w"].sum()
            .sort_values(["uid", "w"], ascending=[True, False]).groupby("uid").head(1))
    items = pd.DataFrame({"iid": np.flatnonzero(ctx.pop_1w > 0)})
    items["dept"] = ctx.dept[items["iid"]]
    items["score"] = ctx.pop_1w[items["iid"]]
    items = items.sort_values(["dept", "score"], ascending=[True, False]).groupby("dept").head(k)
    return _topk(main[["uid", "dept"]].merge(items, on="dept")[["uid", "iid", "score"]], k)


def pop(ctx: Context, k: int) -> pd.DataFrame:
    top = np.argsort(-ctx.pop_1w)[:k]
    return _broadcast(ctx.uids, top, ctx.pop_1w[top])


def avp_neighbours(ctx: Context, k: int) -> pd.DataFrame:
    """Last week's best sellers closest to the user's AVP profile (needs `ctx.avp`)."""
    return _topk(ctx.avp.neighbours(ctx.pop_1w, k), k)


def avp_age_trending(ctx: Context, k: int) -> pd.DataFrame:
    """Last week's sellers that look like the user's age prior (needs `ctx.avp`)."""
    return _topk(ctx.avp.age_trending(ctx.pop_1w, k), k)


AVP_SOURCES = {
    "avp_nn": (avp_neighbours, 30),
    "avp_age": (avp_age_trending, 30),
}

def graph_shared(ctx: Context, k: int) -> pd.DataFrame:
    """Visually smoothed co-purchase graph of all customers (needs `ctx.graph`)."""
    return _topk(ctx.graph.top_items(ctx.alive, k, shared=True), k)


def graph_age(ctx: Context, k: int) -> pd.DataFrame:
    """Same, using the graph of the user's age group (needs `ctx.graph`)."""
    return _topk(ctx.graph.top_items(ctx.alive, k), k)


GRAPH_SOURCES = {
    "graph_shared": (graph_shared, 30),
    "graph_age": (graph_age, 30),
}

SOURCES = {
    "repurchase": (repurchase, 30),
    "same_product": (same_product, 30),
    "copurchase": (copurchase, 40),
    "itemknn": (itemknn, 80),
    "als": (als, 30),
    "age_pop": (age_pop, 60),
    "dept_pop": (dept_pop, 20),
    "pop": (pop, 40),
}


def generate(split: Split, uids: np.ndarray, sources: dict | None = None, avp=None,
             graph=None) -> pd.DataFrame:
    """Union of all sources: one row per (uid, iid) with a rank column per source."""
    ctx = Context(split, uids, avp, graph)
    out = None
    for name, (fn, k) in (sources or SOURCES).items():
        df = fn(ctx, k)
        df[f"rank_{name}"] = (df.groupby("uid").cumcount() + 1).astype(np.int16)
        df = df.rename(columns={"score": f"score_{name}"})
        out = df if out is None else out.merge(df, on=["uid", "iid"], how="outer")
    return out
