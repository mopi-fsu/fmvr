"""AVP: Age-conditioned Visual Prior.

Every article i has a FashionCLIP image vector v_i (unit length). For a cutoff
week t, using only purchases before t:

    age prior          m_a   = time-decayed mean of v over purchases by customers
                               aged ~a (Gaussian kernel over age, width SIGMA)
    personal profile   p_u   = time-decayed mean of v over u's own purchases
    shrunk profile     q_u   = (n_u p_u + KAPPA m_age(u)) / (n_u + KAPPA)

n_u is u's time-decayed purchase count, so a customer without history gets the
age prior and a heavy buyer mostly their own taste. Everything is also computed
on the style residual (v minus the mean of its product type, re-normalised),
which removes "what kind of garment" and keeps "how it looks within its type".

AVP adds two candidate sources (visual neighbours of q_u; last week's sellers
that look like the age prior) and cosine-similarity features for the ranker.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import ROOT, Split, load_articles
from .gpu import rowwise_dot, topk_dot

EMB_DIR = ROOT / "data" / "embeddings"
AGES = np.arange(16, 100)
SIGMA = 3.0             # age kernel width (years)
KAPPA = 5.0             # prior strength, in time-decayed purchases
PRIOR_DAYS = 28         # window for the age prior (trends move fast)
PROFILE_WEEKS = 52      # window for personal profiles
DECAY_DAYS = 7.0        # power-law decay: w = 1 / (1 + age_days / DECAY_DAYS)


def load_embeddings(item_ids: np.ndarray, name: str = "fashionclip",
                    remove_direction: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(E, E_res): unit vectors per iid, and their style residuals.

    Articles without an image get the mean vector of their product type.
    """
    E_all = np.load(EMB_DIR / f"{name}.npy")
    ids = (EMB_DIR / f"{name}_ids.txt").read_text().split("\n")
    pos = pd.Index(ids).get_indexer(item_ids)
    E = np.zeros((len(item_ids), E_all.shape[1]), dtype=np.float32)
    present = pos >= 0
    E[present] = E_all[pos[present]]
    if remove_direction is not None:
        direction = np.asarray(remove_direction, dtype=np.float32)
        if direction.shape != (E.shape[1],) or not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError("Expected a unit vector in the embedding space")
        known = _unit(E[present])
        projection = known @ direction
        E[present] = _unit(known - projection[:, None] * direction)

    ptype = load_articles().set_index("article_id")["product_type_no"].reindex(item_ids).fillna(-1).to_numpy()
    codes, inv = np.unique(ptype, return_inverse=True)
    has = (pos >= 0).astype(np.float32)
    sums = np.zeros((len(codes), E.shape[1]), np.float32)
    np.add.at(sums, inv, E)
    means = sums / np.maximum(np.bincount(inv, weights=has, minlength=len(codes)), 1)[:, None]
    E[pos < 0] = means[inv[pos < 0]]
    E = _unit(E)
    return E, _unit(E - means[inv])


def _unit(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def _weights(split: Split, df: pd.DataFrame) -> np.ndarray:
    days = (split.cutoff - df["t_dat"]).dt.days.to_numpy(np.float32)
    return df["quantity"].to_numpy(np.float32) / (1.0 + days / DECAY_DAYS)


class AVP:
    def __init__(self, split: Split, uids: np.ndarray, kappa: float = KAPPA, sigma: float = SIGMA,
                 emb: str = "fashionclip", remove_direction: np.ndarray | None = None):
        self.split, self.uids, self.kappa = split, uids, kappa
        self.E, self.R = load_embeddings(split.item_ids, emb, remove_direction)
        self.ages = split.customers["age"].astype("float64").to_numpy()
        self.row = pd.Index(uids)

        # Age prior: per-age sums of weighted vectors, smoothed over neighbouring ages.
        tr = split.train[split.train["t_dat"] >= split.cutoff - pd.Timedelta(days=PRIOR_DAYS)]
        a = self.ages[tr["uid"].to_numpy()]
        ok = ~np.isnan(a)
        a_idx = np.clip(a[ok].astype(int), AGES[0], AGES[-1]) - AGES[0]
        W = sp.csr_matrix((_weights(split, tr)[ok], (a_idx, tr["iid"].to_numpy()[ok])),
                          shape=(len(AGES), split.n_items))
        K = np.exp(-0.5 * ((AGES[:, None] - AGES[None, :]) / sigma) ** 2)
        mass = K @ np.asarray(W.sum(axis=1)).ravel()
        self.M = (K @ (W @ self.E)) / mass[:, None]
        self.M_res = (K @ (W @ self.R)) / mass[:, None]
        total = np.asarray(W.sum(axis=0)).ravel()
        self.m_global = total @ self.E / total.sum()
        self.m_global_res = total @ self.R / total.sum()

        # Personal profiles of the requested users.
        h = split.train[split.train["uid"].isin(uids) &
                        (split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=PROFILE_WEEKS))]
        U = sp.csr_matrix((_weights(split, h), (self.row.get_indexer(h["uid"].to_numpy()), h["iid"].to_numpy())),
                          shape=(len(uids), split.n_items))
        self.n = np.asarray(U.sum(axis=1)).ravel().astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.P = (U @ self.E) / self.n[:, None]
            self.P_res = (U @ self.R) / self.n[:, None]
        self.P[self.n == 0] = 0
        self.P_res[self.n == 0] = 0

        prior, prior_res = self.prior_of(uids)
        lam = (self.n / (self.n + kappa))[:, None]
        self.Q = lam * self.P + (1 - lam) * prior
        self.Q_res = lam * self.P_res + (1 - lam) * prior_res

    def prior_of(self, uids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Age prior per user; the all-ages mean when age is unknown."""
        a = self.ages[uids]
        known = ~np.isnan(a)
        idx = np.clip(np.nan_to_num(a, nan=AGES[0]).astype(int), AGES[0], AGES[-1]) - AGES[0]
        m, mr = self.M[idx].copy(), self.M_res[idx].copy()
        m[~known], mr[~known] = self.m_global, self.m_global_res
        return m, mr

    # ---------------------------------------------------------------- features
    def features(self, cand: pd.DataFrame, *, age_conditioned: bool = True) -> pd.DataFrame:
        """Cosine similarities of each candidate item to the user's AVP vectors."""
        r = self.row.get_indexer(cand["uid"].to_numpy())
        iid = cand["iid"].to_numpy()
        prior, prior_res = self.prior_of(self.uids)
        q, q_res = self.Q, self.Q_res
        if not age_conditioned:
            prior = np.broadcast_to(self.m_global, self.P.shape)
            prior_res = np.broadcast_to(self.m_global_res, self.P_res.shape)
            weight = (self.n / (self.n + self.kappa))[:, None]
            q = weight * self.P + (1 - weight) * prior
            q_res = weight * self.P_res + (1 - weight) * prior_res
        vecs = {
            "avp_sim_q": (q, self.E), "avp_sim_m": (prior, self.E), "avp_sim_p": (self.P, self.E),
            "avp_res_q": (q_res, self.R), "avp_res_m": (prior_res, self.R), "avp_res_p": (self.P_res, self.R),
        }
        out = {k: rowwise_dot(_unit(U), r, I, iid) for k, (U, I) in vecs.items()}
        out["avp_glob"] = (self.E @ _unit(self.m_global[None])[0])[iid]
        out["avp_glob_res"] = (self.R @ _unit(self.m_global_res[None])[0])[iid]
        f = pd.DataFrame(out)
        cold = self.n[r] == 0
        f.loc[cold, ["avp_sim_p", "avp_res_p"]] = np.nan
        # Age-specificity: how much more the item matches the user's age than all ages.
        f["avp_age_rel"] = f["avp_sim_m"] - f.pop("avp_glob")
        f["avp_age_rel_res"] = f["avp_res_m"] - f.pop("avp_glob_res")
        f["avp_lambda"] = (self.n[r] / (self.n[r] + self.kappa)).astype(np.float32)
        return f

    def ranker_features(self, cand: pd.DataFrame, prefix: str, *, age_conditioned: bool) -> pd.DataFrame:
        """Shared feature block for the matched prior experiments and submission ranker."""
        return (self.features(cand, age_conditioned=age_conditioned)
                .drop(columns=["avp_age_rel", "avp_age_rel_res"])
                .add_prefix(prefix + "_").astype(np.float32))

    # ---------------------------------------------------------------- sources
    def neighbours(self, pop_1w: np.ndarray, k: int, top_n: int = 1000, batch: int = 8192) -> pd.DataFrame:
        """Of last week's `top_n` best sellers, the ones closest to each user's q_u.

        Restricting to current best sellers matters: over all alive items the
        nearest neighbours are mostly items nobody buys (validation recall@30
        0.005 vs 0.023 with top_n=1000).
        """
        alive = np.argsort(-pop_1w)[:top_n]
        top, sc = topk_dot(_unit(self.Q), self.E[alive], k, batch)
        return pd.DataFrame({"uid": np.repeat(self.uids, k), "iid": alive[top].ravel(), "score": sc.ravel()})

    def age_trending(self, pop_1w: np.ndarray, k: int) -> pd.DataFrame:
        """Last week's sellers ranked by how well they match the age prior."""
        sold = np.flatnonzero(pop_1w > 0)
        S = _unit(self.M) @ self.E[sold].T * np.log1p(pop_1w[sold])[None, :]
        top = np.argsort(-S, axis=1)[:, :k]
        per_age = pd.DataFrame({"a": np.repeat(np.arange(len(AGES)), k), "iid": sold[top].ravel(),
                                "score": np.take_along_axis(S, top, axis=1).ravel()})
        a = self.ages[self.uids]
        known = ~np.isnan(a)
        users = pd.DataFrame({"uid": self.uids[known],
                              "a": np.clip(a[known].astype(int), AGES[0], AGES[-1]) - AGES[0]})
        return users.merge(per_age, on="a")[["uid", "iid", "score"]]
