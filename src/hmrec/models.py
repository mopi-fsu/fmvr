"""Recommenders sharing one interface.

    model.fit(split)
    model.recommend(uids, k) -> int array (len(uids), k) of iids, -1 = no item

A model returns -1 where it has nothing to say (e.g. a CF model for a user with
no history); the runner fills those slots from a global-popularity fallback.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
from implicit.nearest_neighbours import BM25Recommender, CosineRecommender

from .data import Split


def _pad(rows: list[np.ndarray], k: int) -> np.ndarray:
    out = np.full((len(rows), k), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        r = r[:k]
        out[i, : len(r)] = r
    return out


class Popularity:
    """Most-bought items in the last `weeks` before the cutoff."""

    name = "popularity"

    def __init__(self, weeks: int = 1):
        self.weeks = weeks

    def fit(self, split: Split) -> "Popularity":
        m = split.user_item_matrix(weeks=self.weeks)
        self.top = np.argsort(-np.asarray(m.sum(axis=0)).ravel(), kind="stable")[:200]
        return self

    def recommend(self, uids: np.ndarray, k: int) -> np.ndarray:
        return np.tile(self.top[:k], (len(uids), 1))


class AgeGroupPopularity:
    """Most-bought items within the user's age group (works for cold-start users)."""

    name = "age_popularity"

    def __init__(self, weeks: int = 1):
        self.weeks = weeks

    def fit(self, split: Split) -> "AgeGroupPopularity":
        m = split.user_item_matrix(weeks=self.weeks)
        groups = split.customers["age_group"].to_numpy()
        self.group_of = groups
        self.top = {}
        for g in pd.unique(groups):
            mask = sp.diags((groups == g).astype(np.float32))
            counts = np.asarray((mask @ m).sum(axis=0)).ravel()
            self.top[g] = np.argsort(-counts, kind="stable")[:200]
        return self

    def recommend(self, uids: np.ndarray, k: int) -> np.ndarray:
        return np.stack([self.top[g][:k] for g in self.group_of[uids]])


class Repurchase:
    """The user's own past purchases, ranked by time-decayed purchase weight.

    Not collaborative, but repeat buying is strong in H&M, so every CF model
    has to be compared against it.
    """

    name = "repurchase"

    def __init__(self, weeks: int = 12, half_life_days: float = 14.0):
        self.weeks, self.half_life_days = weeks, half_life_days

    def fit(self, split: Split) -> "Repurchase":
        self.m = split.user_item_matrix(weeks=self.weeks, half_life_days=self.half_life_days)
        return self

    def recommend(self, uids: np.ndarray, k: int) -> np.ndarray:
        rows = []
        for u in uids:
            s, e = self.m.indptr[u], self.m.indptr[u + 1]
            idx, w = self.m.indices[s:e], self.m.data[s:e]
            rows.append(idx[np.argsort(-w, kind="stable")])
        return _pad(rows, k)


class ImplicitModel:
    """Wrapper for `implicit` models, restricted to recently sold items.

    History is weighted by quantity with an exponential time decay, then
    scaled by `alpha` (the confidence weight of Hu et al. 2008 for ALS).
    """

    def __init__(self, name: str, model, alpha: float = 1.0, weeks: int | None = None,
                 half_life_days: float | None = 60.0, candidate_weeks: int = 12, batch: int = 50_000):
        self.name, self.model, self.alpha = name, model, alpha
        self.weeks, self.half_life_days = weeks, half_life_days
        self.candidate_weeks, self.batch = candidate_weeks, batch

    def fit(self, split: Split) -> "ImplicitModel":
        self.ui = split.user_item_matrix(weeks=self.weeks, half_life_days=self.half_life_days)
        self.ui.data *= self.alpha
        self.has_hist = np.diff(self.ui.indptr) > 0
        self.candidates = split.recent_items(self.candidate_weeks)
        self.model.fit(self.ui, show_progress=False)
        return self

    def recommend(self, uids: np.ndarray, k: int) -> np.ndarray:
        out = np.full((len(uids), k), -1, dtype=np.int64)
        warm = np.flatnonzero(self.has_hist[uids])
        for s in range(0, len(warm), self.batch):
            pos = warm[s : s + self.batch]
            u = uids[pos]
            ids, _ = self.model.recommend(u, self.ui[u], N=k, filter_already_liked_items=False,
                                          items=self.candidates)
            out[pos] = ids
        return out


def build(name: str, **kw):
    """Factory used by the runner and configs."""
    if name == "popularity":
        return Popularity(**kw)
    if name == "age_popularity":
        return AgeGroupPopularity(**kw)
    if name == "repurchase":
        return Repurchase(**kw)

    wrap = {k: kw.pop(k) for k in ["alpha", "weeks", "half_life_days", "candidate_weeks"] if k in kw}
    if name == "itemknn_cosine":
        return ImplicitModel(name, CosineRecommender(**kw), **wrap)
    if name == "itemknn_bm25":
        return ImplicitModel(name, BM25Recommender(**kw), **wrap)
    if name == "als":
        kw.setdefault("random_state", 42)
        return ImplicitModel(name, AlternatingLeastSquares(**kw), **wrap)
    if name == "bpr":
        kw.setdefault("random_state", 42)
        return ImplicitModel(name, BayesianPersonalizedRanking(**kw), **wrap)
    raise ValueError(f"unknown model: {name}")
