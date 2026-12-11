"""Age-specific, visually smoothed co-purchase graph.

Item a points to item b with the probability that b is in the same basket
(same customer, same day) as a, from the last WEEKS weeks, time-decayed:

    shared graph   P(b|a)    from all customers' baskets
    age graph      P_g(b|a) = (n_g(a,b) + BETA P(b|a)) / (n_g(a) + BETA)

The age graph only uses baskets of age group g and is shrunk to the shared
graph, so it deviates from it only where group g has enough baskets to show a
different pattern (the feasibility check found age groups combine items mostly
alike; shrinkage keeps that from turning into noise).

Visual smoothing: an item's out-edges are mixed with those of its visual
neighbours (FashionCLIP), P' = (1 - ALPHA) P + ALPHA S P, so a new item with
few or no baskets inherits the partners of items that look like it.

A user's score for item b is sum_a w_ua P'(b|a) over the user's recent items a,
using the graph of the user's age group (shared graph if age is unknown).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import AGE_LABELS, Split

WEEKS = 16
HIST_WEEKS = 8
BETA = 20.0
ALPHA = 0.3
N_VISUAL = 10
TOP_PER_ITEM = 50
DECAY_DAYS = 14.0
MAX_BASKET = 30


def _row_normalise(M: sp.csr_matrix) -> tuple[sp.csr_matrix, np.ndarray]:
    n = np.asarray(M.sum(axis=1)).ravel()
    return sp.diags(1.0 / np.maximum(n, 1e-12)).dot(M).tocsr(), n


def _prune(M: sp.csr_matrix, k: int) -> sp.csr_matrix:
    """Keep the k largest entries of each row."""
    M = M.tocsr()
    rows, cols, vals = [], [], []
    for r in range(M.shape[0]):
        s, e = M.indptr[r], M.indptr[r + 1]
        if e - s == 0:
            continue
        d, c = M.data[s:e], M.indices[s:e]
        if e - s > k:
            top = np.argpartition(-d, k)[:k]
            d, c = d[top], c[top]
        rows.append(np.full(len(c), r)), cols.append(c), vals.append(d)
    if not rows:
        return sp.csr_matrix(M.shape, dtype=np.float32)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=M.shape, dtype=np.float32)


def _visual_knn(E: np.ndarray, rows: np.ndarray, targets: np.ndarray, k: int, batch: int = 4096) -> sp.csr_matrix:
    """Row-stochastic kNN matrix: each item in `rows` -> its k most similar items in `targets`."""
    Et = E[targets]
    r_idx, c_idx, vals = [], [], []
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        S = E[r] @ Et.T
        S[targets[None, :] == r[:, None]] = -1          # no self-loops
        top = np.argpartition(-S, k, axis=1)[:, :k]
        w = np.clip(np.take_along_axis(S, top, axis=1), 0, None)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        r_idx.append(np.repeat(r, k)), c_idx.append(targets[top].ravel()), vals.append(w.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(r_idx), np.concatenate(c_idx))),
                         shape=(len(E), len(E)), dtype=np.float32)


class AgeGraph:
    def __init__(self, split: Split, uids: np.ndarray, E: np.ndarray, beta: float = BETA,
                 alpha: float = ALPHA):
        self.split, self.uids = split, uids
        n = split.n_items
        group = split.customers["age_group"].astype(str).to_numpy()
        self.groups = list(AGE_LABELS)

        tx = split.train[split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=WEEKS)]
        tx = tx[["t_dat", "uid", "iid"]].drop_duplicates()
        size = tx.groupby(["uid", "t_dat"])["iid"].transform("size")
        tx = tx[(size > 1) & (size <= MAX_BASKET)]
        pairs = tx.merge(tx, on=["uid", "t_dat"], suffixes=("_a", "_b"))
        pairs = pairs[pairs["iid_a"] != pairs["iid_b"]]
        days = (split.cutoff - pairs["t_dat"]).dt.days.to_numpy(np.float32)
        pairs["w"] = 1.0 / (1.0 + days / DECAY_DAYS)
        pairs["g"] = group[pairs["uid"].to_numpy()]
        cnt = pairs.groupby(["g", "iid_a", "iid_b"], as_index=False)["w"].sum()
        del pairs

        def mat(df: pd.DataFrame) -> sp.csr_matrix:
            return sp.csr_matrix((df["w"].to_numpy(np.float32), (df["iid_a"], df["iid_b"])),
                                 shape=(n, n), dtype=np.float32)

        C = mat(cnt.groupby(["iid_a", "iid_b"], as_index=False)["w"].sum())
        P, _ = _row_normalise(C)
        P = _prune(P, TOP_PER_ITEM)
        P_g = {}
        for g in self.groups:
            Cg = mat(cnt[cnt["g"] == g])
            ng = np.asarray(Cg.sum(axis=1)).ravel()
            P_g[g] = _prune(sp.diags(1.0 / (ng + beta)).dot(Cg + beta * P).tocsr(), TOP_PER_ITEM)

        # Visual smoothing over the users' recent items, towards items that have baskets.
        hist = split.train[split.train["uid"].isin(uids) &
                           (split.train["t_dat"] >= split.cutoff - pd.Timedelta(weeks=HIST_WEEKS))]
        sources = np.unique(hist["iid"].to_numpy())
        has_edges = np.flatnonzero(np.diff(P.indptr) > 0)
        S = _visual_knn(E, sources, has_edges, N_VISUAL)
        smooth = lambda M: ((1 - alpha) * M + alpha * S.dot(M)).tocsr()  # noqa: E731
        self.P = smooth(P)
        self.P_g = {g: smooth(M) for g, M in P_g.items()}

        # User x item weights of recent purchases, normalised per user.
        days = (split.cutoff - hist["t_dat"]).dt.days.to_numpy(np.float32)
        row = pd.Index(uids).get_indexer(hist["uid"].to_numpy())
        U = sp.csr_matrix((hist["quantity"].to_numpy(np.float32) / (1 + days / DECAY_DAYS),
                           (row, hist["iid"].to_numpy())), shape=(len(uids), n), dtype=np.float32)
        self.U, _ = _row_normalise(U)
        self.user_group = group[uids]
        self.row = pd.Index(uids)

    def _graph_rows(self) -> dict[str, np.ndarray]:
        """User rows per graph: each age group, and 'shared' for unknown age."""
        out = {g: np.flatnonzero(self.user_group == g) for g in self.groups}
        out["shared"] = np.flatnonzero(~np.isin(self.user_group, self.groups))
        return out

    def _graph(self, g: str) -> sp.csr_matrix:
        return self.P if g == "shared" else self.P_g[g]

    def top_items(self, alive: np.ndarray, k: int, shared: bool = False, batch: int = 4096) -> pd.DataFrame:
        """Top-k alive items per user by (age-group or shared) graph score."""
        frames = []
        groups = {"shared": np.arange(len(self.uids))} if shared else self._graph_rows()
        for g, rows in groups.items():
            Pa = self._graph(g)[:, alive].tocsc().tocsr()
            for s in range(0, len(rows), batch):
                r = rows[s:s + batch]
                S = (self.U[r] @ Pa).toarray()
                kk = min(k, S.shape[1] - 1)
                top = np.argpartition(-S, kk, axis=1)[:, :kk]
                sc = np.take_along_axis(S, top, axis=1)
                keep = sc.ravel() > 0
                frames.append(pd.DataFrame({"uid": np.repeat(self.uids[r], kk)[keep],
                                            "iid": alive[top].ravel()[keep], "score": sc.ravel()[keep]}))
        return pd.concat(frames, ignore_index=True)

    def features(self, cand: pd.DataFrame, batch: int = 500_000) -> pd.DataFrame:
        """Graph scores of each candidate: shared, age-group, and their ratio."""
        r = self.row.get_indexer(cand["uid"].to_numpy())
        iid = cand["iid"].to_numpy()
        shared = np.zeros(len(cand), np.float32)
        age = np.zeros(len(cand), np.float32)
        PT = self.P.T.tocsr()
        PT_g = {g: M.T.tocsr() for g, M in self.P_g.items()}
        grp = self.user_group[r]
        for s in range(0, len(cand), batch):
            sl = slice(s, s + batch)
            Ur = self.U[r[sl]]
            shared[sl] = np.asarray(Ur.multiply(PT[iid[sl]]).sum(axis=1)).ravel()
            age[sl] = shared[sl]
            for g, M in PT_g.items():
                m = np.flatnonzero(grp[sl] == g)
                if len(m):
                    age[s + m] = np.asarray(Ur[m].multiply(M[iid[sl][m]]).sum(axis=1)).ravel()
        f = pd.DataFrame({"graph_shared": shared, "graph_age": age})
        f["graph_age_lift"] = (age + 1e-4) / (shared + 1e-4)
        return f
