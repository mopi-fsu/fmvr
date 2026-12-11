"""Neural AVP: a learned version of the Age-conditioned Visual Prior.

Same structure as `avp.py`, with each hand-set part replaced by a learned one:

    item     e_i = f(FashionCLIP v_i, style residual r_i[, text t_i]) + g(trend_i)
             (t_i: FashionCLIP text vector of name + description, with `text=True`)
             trend = recent sales, sales over 4 weeks, days on sale (no item IDs,
             so new items get a full representation from image and sales)
    personal h_p = Transformer over the customer's last L purchases (image
             tokens + gap between purchases + days before the cutoff), read out
             by a query token
    age      h_a = MLP(age embedding, this week's age-group visual vector m_age(t))
    gate     lam = sigmoid(MLP(age embedding, history length, recency, cold flag))
             h = lam * h_p + (1 - lam) * h_a
    score    s(u, i) = h . e_i

The fixed AVP mixes with lam = n/(n + kappa) for everyone; here the gate is
learned per customer, so it can rely on visual history more for some ages.

One model is trained per target week t, on the K weeks before it (targets: items
bought in the 7 days after each cutoff), early-stopped on the most recent of
those weeks. Its features for week t therefore use no information from week t.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .avp import load_embeddings
from .data import load_articles, load_customers

AGES = np.arange(16, 100)
SIGMA, PRIOR_DAYS, DECAY_DAYS = 3.0, 28, 7.0
HIST_WEEKS, L = 52, 50
N_GAP = N_REC = 12


def _bucket(days: np.ndarray) -> np.ndarray:
    """log2 day buckets 1..N-1 (0 = padding)."""
    return np.minimum(np.log2(1 + np.maximum(days, 0)).astype(np.int64) + 1, N_GAP - 1)


class Catalog:
    """Global article index (0 = padding), image (and optionally text) vectors and first-sale dates."""

    def __init__(self, tx: pd.DataFrame, text: bool = False, emb: str = "fashionclip"):
        """`emb` = fashionclip_text makes V, R (and the age prior) description vectors: no images."""
        self.arts = pd.Index(load_articles()["article_id"].to_numpy())
        E, R = load_embeddings(self.arts.to_numpy(), emb)
        pad = np.zeros((1, E.shape[1]), np.float32)
        self.V = np.vstack([pad, E]).astype(np.float32)
        self.R = np.vstack([pad, R]).astype(np.float32)
        self.T = np.vstack([pad, load_embeddings(self.arts.to_numpy(), "fashionclip_text")[0]]).astype(np.float32) \
            if text else None
        self.tx = tx.assign(item=self.arts.get_indexer(tx["article_id"].to_numpy()) + 1)
        first = self.tx.groupby("item")["t_dat"].min()
        self.first_day = np.full(len(self.arts) + 1, np.nan)
        self.first_day[first.index.to_numpy()] = (first - pd.Timestamp("2018-01-01")).dt.days.to_numpy()
        c = load_customers()
        self.age_of = pd.Series(c["age"].astype("float64").to_numpy(), index=c["customer_id"].to_numpy())

    @property
    def n_items(self) -> int:
        return len(self.arts) + 1


@dataclass
class Week:
    cutoff: pd.Timestamp
    customers: np.ndarray
    X: np.ndarray          # (n, L) history item ids, left-padded
    G: np.ndarray          # gap buckets
    Rb: np.ndarray         # days-before-cutoff buckets
    age_idx: np.ndarray    # 0 = unknown, 1.. = AGES
    stats: np.ndarray      # (n, 3): log1p history length, log1p days since last, cold flag
    trend: np.ndarray      # (n_items, 4) item trend features at the cutoff
    alive: np.ndarray      # items sold in the 30 days before the cutoff
    M: np.ndarray          # (len(AGES) + 1, 512) age prior; row 0 = all ages
    pos_u: np.ndarray | None = None   # target pairs: row in customers, item id
    pos_i: np.ndarray | None = None


def make_week(cat: Catalog, cutoff: str | pd.Timestamp, customers: np.ndarray | None = None) -> Week:
    """History and features at `cutoff`; targets if `customers` is None (the week's buyers)."""
    c = pd.Timestamp(cutoff)
    tx = cat.tx
    past = tx[tx["t_dat"] < c]
    pos_u = pos_i = None
    if customers is None:
        tgt = tx[(tx["t_dat"] >= c) & (tx["t_dat"] < c + pd.Timedelta(days=7))][["customer_id", "item"]]
        tgt = tgt.drop_duplicates()
        customers = np.unique(tgt["customer_id"].to_numpy())
        pos_u = pd.Index(customers).get_indexer(tgt["customer_id"].to_numpy())
        pos_i = tgt["item"].to_numpy()
    n = len(customers)

    h = past[(past["t_dat"] >= c - pd.Timedelta(weeks=HIST_WEEKS)) & past["customer_id"].isin(customers)]
    h = h[["customer_id", "t_dat", "item"]].drop_duplicates().sort_values(["customer_id", "t_dat"], kind="stable")
    row = pd.Index(customers).get_indexer(h["customer_id"].to_numpy())
    day = (h["t_dat"] - pd.Timestamp("2018-01-01")).dt.days.to_numpy()
    cday = (c - pd.Timestamp("2018-01-01")).days
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1] if len(row) else np.array([], int)
    gap = np.diff(day, prepend=day[:1]) if len(day) else day
    gap[starts] = 0
    X = np.zeros((n, L), np.int64)
    G = np.zeros((n, L), np.int64)
    Rb = np.zeros((n, L), np.int64)
    n_hist = np.zeros(n)
    since = np.zeros(n)
    item, gb, rb = h["item"].to_numpy(), _bucket(gap), _bucket(cday - day)
    for s, e in zip(starts, np.r_[starts[1:], len(row)]):
        u = row[s]
        n_hist[u], since[u] = e - s, cday - day[e - 1]
        s = max(s, e - L)
        X[u, L - (e - s):], G[u, L - (e - s):], Rb[u, L - (e - s):] = item[s:e], gb[s:e], rb[s:e]
    cold = (n_hist == 0).astype(np.float32)
    stats = np.stack([np.log1p(n_hist), np.log1p(since) * (1 - cold), cold], 1).astype(np.float32)

    age = cat.age_of.reindex(customers).to_numpy()
    age_idx = np.where(np.isnan(age), 0, np.clip(np.nan_to_num(age), AGES[0], AGES[-1]) - AGES[0] + 1).astype(np.int64)

    # Item trend features at the cutoff.
    q1 = np.bincount(past[past["t_dat"] >= c - pd.Timedelta(days=7)]["item"], minlength=cat.n_items)
    q4 = np.bincount(past[past["t_dat"] >= c - pd.Timedelta(days=28)]["item"], minlength=cat.n_items)
    on_sale = cday - cat.first_day
    never = np.isnan(on_sale) | (on_sale <= 0)
    trend = np.stack([np.log1p(q1), np.log1p(q4), np.log1p(np.where(never, 0, on_sale)) / 3, never], 1).astype(np.float32)
    alive = np.flatnonzero(np.bincount(past[past["t_dat"] >= c - pd.Timedelta(days=30)]["item"],
                                       minlength=cat.n_items) > 0)
    alive = alive[alive > 0]

    # Age prior m_age(t), as in the fixed AVP (time-decayed, Gaussian over age).
    rec = past[past["t_dat"] >= c - pd.Timedelta(days=PRIOR_DAYS)]
    a = cat.age_of.reindex(rec["customer_id"].to_numpy()).to_numpy()
    ok = ~np.isnan(a)
    w = rec["quantity"].to_numpy(np.float32)[ok] / (1 + (c - rec["t_dat"]).dt.days.to_numpy(np.float32)[ok] / DECAY_DAYS)
    ai = np.clip(a[ok].astype(int), AGES[0], AGES[-1]) - AGES[0]
    S = np.zeros((len(AGES), cat.V.shape[1]), np.float32)
    np.add.at(S, ai, w[:, None] * cat.V[rec["item"].to_numpy()[ok]])
    mass = np.bincount(ai, weights=w, minlength=len(AGES))
    K = np.exp(-0.5 * ((AGES[:, None] - AGES[None, :]) / SIGMA) ** 2)
    M = np.vstack([S.sum(0) / mass.sum(), (K @ S) / (K @ mass)[:, None]]).astype(np.float32)

    return Week(c, customers, X, G, Rb, age_idx, stats, trend, alive, M, pos_u, pos_i)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class NeuralAVP(nn.Module):
    def __init__(self, V: np.ndarray, R: np.ndarray, d: int = 128, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1, use_age: bool = True, T: np.ndarray | None = None):
        super().__init__()
        self.register_buffer("V", torch.from_numpy(V))
        self.register_buffer("R", torch.from_numpy(R))
        self.register_buffer("T", None if T is None else torch.from_numpy(T))
        self.content = mlp((2 if T is None else 3) * V.shape[1], 256, d)
        self.trend = mlp(4, 32, d)
        self.gap = nn.Embedding(N_GAP, d, padding_idx=0)
        self.rec = nn.Embedding(N_REC, d, padding_idx=0)
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.use_age = use_age
        if use_age:
            self.age = nn.Embedding(len(AGES) + 1, 32)
            self.prior = mlp(V.shape[1] + 32, 256, d)
            self.gate = mlp(32 + 3, 32, 1)
        self.scale = nn.Parameter(torch.tensor(10.0))

    def content_emb(self, idx: torch.Tensor) -> torch.Tensor:
        parts = [self.V[idx], self.R[idx]] + ([] if self.T is None else [self.T[idx]])
        return self.content(torch.cat(parts, -1))

    def items(self, idx: torch.Tensor, trend: torch.Tensor) -> torch.Tensor:
        return self.content_emb(idx) + self.trend(trend[idx])

    def users(self, X, G, Rb, age_idx, stats, M):
        tok = self.content_emb(X) + self.gap(G) + self.rec(Rb)
        tok = torch.cat([tok, self.query.expand(len(X), 1, -1)], 1)
        pad = torch.cat([X == 0, torch.zeros(len(X), 1, dtype=torch.bool, device=X.device)], 1)
        h_p = self.norm(self.enc(tok, src_key_padding_mask=pad)[:, -1])
        if not self.use_age:
            return h_p, h_p, torch.zeros_like(h_p), torch.ones(len(X), 1, device=X.device)
        a = self.age(age_idx)
        h_a = self.prior(torch.cat([M[age_idx], a], -1))
        lam = torch.sigmoid(self.gate(torch.cat([a, stats], -1)))
        return lam * h_p + (1 - lam) * h_a, h_p, h_a, lam


class Tensors:
    """A Week moved to the device once."""

    def __init__(self, wk: Week, device):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.X, self.G, self.Rb, self.age, self.stats = t(wk.X), t(wk.G), t(wk.Rb), t(wk.age_idx), t(wk.stats)
        self.trend, self.alive, self.M = t(wk.trend), t(wk.alive), t(wk.M)
        self.n = len(wk.customers)

    def users(self, model, rows):
        return model.users(self.X[rows], self.G[rows], self.Rb[rows], self.age[rows], self.stats[rows], self.M)


def train_week_model(model: NeuralAVP, train: list[Week], val: Week, device, epochs: int = 10,
                     batch: int = 1024, n_neg: int = 4096, lr: float = 1e-3, patience: int = 2,
                     seed: int = 0) -> dict:
    """Sampled-softmax training over (customer, purchased item) pairs; early stopping on val MAP@12."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    T = [Tensors(w, device) for w in train]
    pos = [(torch.from_numpy(w.pos_u).to(device), torch.from_numpy(w.pos_i).to(device)) for w in train]
    Tv = Tensors(val, device)
    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        t0, tot, steps = time.time(), 0.0, 0
        jobs = [(k, s) for k, w in enumerate(train) for s in range(0, len(w.customers), batch)]
        for j in rng.permutation(len(jobs)):
            k, s = jobs[j]
            t, (pu, pi) = T[k], pos[k]
            perm = torch.arange(s, min(s + batch, t.n), device=device)
            h, *_ = t.users(model, perm)
            sel = (pu >= s) & (pu < s + len(perm))
            u, i = pu[sel] - s, pi[sel]
            neg = t.alive[torch.randint(len(t.alive), (n_neg,), device=device)]
            e_pos = model.items(i, t.trend)
            e_neg = model.items(neg, t.trend)
            hu = nn.functional.normalize(h[u], dim=-1)
            lp = (hu * nn.functional.normalize(e_pos, dim=-1)).sum(-1, keepdim=True)
            ln = hu @ nn.functional.normalize(e_neg, dim=-1).T
            ln = ln.masked_fill(neg[None] == i[:, None], -1e4)
            logits = torch.cat([lp, ln], 1) * model.scale
            loss = nn.functional.cross_entropy(logits, torch.zeros(len(i), dtype=torch.long, device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, steps = tot + loss.item(), steps + 1
        score = evaluate(model, val, device, Tv)
        log.append({"epoch": ep + 1, "loss": tot / steps, "val_map12": score, "sec": time.time() - t0})
        print(f"    epoch {ep + 1}: loss {tot / steps:.4f}  val MAP@12 {score:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"best_val_map12": best, "log": log}


@torch.no_grad()
def embed(model: NeuralAVP, wk: Week, device, T: Tensors | None = None, batch: int = 8192):
    """(h, h_p, h_a, lam) per customer and unit item vectors for all items at the cutoff."""
    model.eval()
    T = T or Tensors(wk, device)
    outs = [T.users(model, torch.arange(s, min(s + batch, T.n), device=device)) for s in range(0, T.n, batch)]
    h, hp, ha, lam = (torch.cat([o[k] for o in outs]) for k in range(4))
    idx = torch.arange(len(wk.trend), device=device)
    I = torch.cat([model.items(idx[s:s + 65536], T.trend) for s in range(0, len(idx), 65536)])
    nz = lambda x: nn.functional.normalize(x, dim=-1)  # noqa: E731
    return nz(h), nz(hp), nz(ha), lam.squeeze(-1), nz(I)


@torch.no_grad()
def evaluate(model: NeuralAVP, wk: Week, device, T: Tensors | None = None, k: int = 12) -> float:
    """MAP@12 over the week's buyers, ranking items sold in the previous 30 days."""
    h, _, _, _, I = embed(model, wk, device, T)
    alive = torch.from_numpy(wk.alive).to(device)
    top = torch.cat([torch.topk(h[s:s + 8192] @ I[alive].T, k, dim=1).indices
                     for s in range(0, len(h), 8192)]).cpu().numpy()
    rec = wk.alive[top]
    truth = pd.Series(wk.pos_i).groupby(wk.pos_u).agg(set)
    ap = np.zeros(len(wk.customers))
    for u, t in truth.items():
        hits, s = 0, 0.0
        for j, a in enumerate(rec[u]):
            if a in t:
                hits += 1
                s += hits / (j + 1)
        ap[u] = s / min(len(t), k)
    return float(ap.mean())


@torch.no_grad()
def features(model: NeuralAVP, cat: Catalog, wk: Week, cand: pd.DataFrame, device, prefix: str) -> pd.DataFrame:
    """Scores of each (customer, article) candidate row."""
    h, hp, ha, lam, I = embed(model, wk, device)
    u = torch.from_numpy(pd.Index(wk.customers).get_indexer(cand["customer_id"].to_numpy())).to(device)
    i = torch.from_numpy(cat.arts.get_indexer(cand["article_id"].to_numpy()) + 1).to(device)
    out = {f"{prefix}_score": [], f"{prefix}_personal": [], f"{prefix}_age": []}
    for s in range(0, len(u), 1_000_000):
        uu, ii = u[s:s + 1_000_000], i[s:s + 1_000_000]
        e = I[ii]
        out[f"{prefix}_score"].append((h[uu] * e).sum(-1).cpu().numpy())
        out[f"{prefix}_personal"].append((hp[uu] * e).sum(-1).cpu().numpy())
        out[f"{prefix}_age"].append((ha[uu] * e).sum(-1).cpu().numpy())
    f = pd.DataFrame({k: np.concatenate(v).astype(np.float32) for k, v in out.items()})
    f[f"{prefix}_gate"] = lam[u].cpu().numpy().astype(np.float32)
    if not model.use_age:
        f = f.drop(columns=[f"{prefix}_age", f"{prefix}_gate", f"{prefix}_personal"])
    return f
