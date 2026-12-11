"""Context features: discounts, sales channel, last year's season, customer fields.

    discount     ctx_i_disc          1 - (last week's mean price / highest price seen)
                 ctx_i_price_chg     last week's price / the 4 weeks before (price cut now?)
                 ctx_u_disc_share    share of the customer's purchases bought below 90% of max
                 ctx_pair_disc       customer's taste for discounts x item's current discount
    channel      ctx_u_online        customer's online share (sales_channel_id 2)
                 ctx_i_online        item's online share over the last 4 weeks
                 ctx_pair_channel    probability both sides use the same channel
    season       ctx_pt_ly_lift      sales of the item's product type in the target week a
                                     year ago / the week before that (seasonal momentum)
                 ctx_dept_ly_lift    the same for the department
                 ctx_i_ly_sales      the item's own sales in the target week a year ago
                 ctx_u_ly_active     the customer's purchases around this time last year
    customer     ctx_c_fn, ctx_c_active, ctx_c_club, ctx_c_news

Visual-season features (does the look of what people buy follow the calendar?)
come from `vseason`: they compare the item's image with what was bought in the
target week a year ago, overall and by the customer's age group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import AGE_BINS, INTERIM, Split, load_articles

LY = pd.Timedelta(days=364)       # same weekday, one year earlier
WEEK = pd.Timedelta(days=7)
_cache: dict[str, pd.DataFrame] = {}


def _channel(split: Split) -> np.ndarray:
    """sales_channel_id per row of split.train (same file, same order)."""
    if "tx" not in _cache:
        _cache["tx"] = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=["t_dat", "sales_channel_id"])
    tx = _cache["tx"]
    ch = tx.loc[tx["t_dat"] < split.cutoff, "sales_channel_id"].to_numpy()
    assert len(ch) == len(split.train), "split.train must be the full history before the cutoff"
    return ch


def _ly_lift(tr: pd.DataFrame, code: np.ndarray, c: pd.Timestamp) -> np.ndarray:
    """Per group code: (sales in target week last year + 1) / (sales the week before + 1)."""
    t = tr["t_dat"]
    now = (t >= c - LY) & (t < c - LY + WEEK)
    before = (t >= c - LY - WEEK) & (t < c - LY)
    n = code.max() + 1
    g = code[tr["iid"].to_numpy()]
    a = np.bincount(g[now.to_numpy()], minlength=n)
    b = np.bincount(g[before.to_numpy()], minlength=n)
    return np.log((a + 1) / (b + 1))


def features(split: Split, cand: pd.DataFrame, E: np.ndarray, R: np.ndarray) -> pd.DataFrame:
    c, tr = split.cutoff, split.train
    u, i = cand["uid"].to_numpy(), cand["iid"].to_numpy()
    nI, nU = split.n_items, split.n_users
    t = tr["t_dat"]
    iid, uid, price = tr["iid"].to_numpy(), tr["uid"].to_numpy(), tr["price"].to_numpy()
    f = {}

    # Discounts.
    pmax = np.zeros(nI)
    np.maximum.at(pmax, iid, price)
    w1 = (t >= c - WEEK).to_numpy()
    w4 = ((t >= c - 5 * WEEK) & (t < c - WEEK)).to_numpy()
    p1 = np.bincount(iid[w1], weights=price[w1], minlength=nI) / np.maximum(np.bincount(iid[w1], minlength=nI), 1)
    p4 = np.bincount(iid[w4], weights=price[w4], minlength=nI) / np.maximum(np.bincount(iid[w4], minlength=nI), 1)
    disc = np.where(p1 > 0, 1 - p1 / np.maximum(pmax, 1e-9), np.nan)
    f["ctx_i_disc"] = disc[i]
    f["ctx_i_price_chg"] = np.where((p1 > 0) & (p4 > 0), p1 / np.maximum(p4, 1e-9), np.nan)[i]
    cheap = (price < 0.9 * pmax[iid]).astype(np.float64)
    nu = np.bincount(uid, minlength=nU)
    u_disc = np.bincount(uid, weights=cheap, minlength=nU) / np.maximum(nu, 1)
    u_disc[nu == 0] = np.nan
    f["ctx_u_disc_share"] = u_disc[u]
    f["ctx_pair_disc"] = u_disc[u] * f["ctx_i_disc"]

    # Sales channel.
    online = (_channel(split) == 2).astype(np.float64)
    u_on = np.bincount(uid, weights=online, minlength=nU) / np.maximum(nu, 1)
    u_on[nu == 0] = np.nan
    r4 = (t >= c - 4 * WEEK).to_numpy()
    n4 = np.bincount(iid[r4], minlength=nI)
    i_on = np.bincount(iid[r4], weights=online[r4], minlength=nI) / np.maximum(n4, 1)
    i_on[n4 == 0] = np.nan
    f["ctx_u_online"], f["ctx_i_online"] = u_on[u], i_on[i]
    f["ctx_pair_channel"] = u_on[u] * i_on[i] + (1 - u_on[u]) * (1 - i_on[i])

    # Last year's season.
    arts = load_articles().set_index("article_id").reindex(split.item_ids)
    for name, col in [("pt", "product_type_no"), ("dept", "department_no")]:
        code = pd.factorize(arts[col].fillna(-1))[0]
        f[f"ctx_{name}_ly_lift"] = _ly_lift(tr, code, c)[code[i]]
    ly = ((t >= c - LY) & (t < c - LY + WEEK)).to_numpy()
    f["ctx_i_ly_sales"] = np.log1p(np.bincount(iid[ly], minlength=nI))[i]
    lyu = ((t >= c - LY - 4 * WEEK) & (t < c - LY + WEEK)).to_numpy()
    f["ctx_u_ly_active"] = np.log1p(np.bincount(uid[lyu], minlength=nU))[u]

    # Customer fields.
    cu = pd.read_parquet(INTERIM / "customers_clean.parquet",
                         columns=["customer_id", "FN", "Active", "club_member_status", "fashion_news_frequency"])
    cu = cu.set_index("customer_id").reindex(split.user_ids)
    f["ctx_c_fn"] = cu["FN"].fillna(0).to_numpy(np.float32)[u]
    f["ctx_c_active"] = cu["Active"].fillna(0).to_numpy(np.float32)[u]
    f["ctx_c_club"] = pd.factorize(cu["club_member_status"].astype(str))[0].astype(np.int8)[u]
    f["ctx_c_news"] = pd.factorize(cu["fashion_news_frequency"].astype(str))[0].astype(np.int8)[u]
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) if k not in ("ctx_c_club", "ctx_c_news") else v
                         for k, v in f.items()})


def _centroid(tr: pd.DataFrame, E: np.ndarray, rows: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    idx = tr["iid"].to_numpy()[rows]
    w = tr["quantity"].to_numpy(np.float64)[rows] if weights is None else weights
    m = np.bincount(idx, weights=w, minlength=len(E)) @ E
    return m / max(np.linalg.norm(m), 1e-8)


def vseason(split: Split, cand: pd.DataFrame, E: np.ndarray, R: np.ndarray) -> pd.DataFrame:
    """Visual season: the item's look vs what was bought in the target week last year.

    vs_ly_sim        cos(item, centroid of last year's target-week purchases)
    vs_ly_shift      item . (last year's target-week centroid - last year's previous-week
                     centroid): does the item lie in the direction tastes moved a year ago?
    vs_ly_res_*      the same on style residuals (product type removed)
    vs_ly_age_sim    cos(item, last year's target-week centroid of the customer's age group)
    vs_now_sim       cos(item, last week's centroid), the non-seasonal reference
    """
    c, tr = split.cutoff, split.train
    u, i = cand["uid"].to_numpy(), cand["iid"].to_numpy()
    t = tr["t_dat"]
    ly = ((t >= c - LY) & (t < c - LY + WEEK)).to_numpy()
    ly0 = ((t >= c - LY - WEEK) & (t < c - LY)).to_numpy()
    now = (t >= c - WEEK).to_numpy()
    f = {}
    for tag, X in [("", E), ("res_", R)]:
        m_ly, m_ly0 = _centroid(tr, X, ly), _centroid(tr, X, ly0)
        shift = m_ly - m_ly0
        shift /= max(np.linalg.norm(shift), 1e-8)
        f[f"vs_ly_{tag}sim"] = (X @ m_ly)[i]          # score items once, then index rows
        f[f"vs_ly_{tag}shift"] = (X @ shift)[i]
        if not tag:
            f["vs_now_sim"] = (X @ _centroid(tr, X, now))[i]

    # By age group: a centroid per group for last year's target week.
    age = split.customers["age"].astype("float64").to_numpy()
    grp = np.digitize(np.nan_to_num(age, nan=-1), AGE_BINS[1:-1], right=True)  # 0..4
    grp[np.isnan(age)] = -1
    g_tx = grp[tr["uid"].to_numpy()]
    M = np.zeros((5, E.shape[1]), np.float32)
    for g in range(5):
        M[g] = _centroid(tr, E, ly & (g_tx == g))
    gu = grp[u]
    f["vs_ly_age_sim"] = np.where(gu >= 0, (E @ M.T)[i, np.maximum(gu, 0)], np.nan)
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})
