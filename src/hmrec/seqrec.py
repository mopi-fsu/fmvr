"""Sequential recommender (SASRec-style Transformer) with optional visual item tokens.

A customer's purchases, oldest to newest, form a sequence of item tokens. A
causal Transformer reads the sequence; its state after the last purchase is the
customer's representation, and items are scored by dot product with their token.

    item token = ID embedding                       (variant "id")
               + W v_item                           (variant "vis": v = FashionCLIP vector)

Items use a global vocabulary (all articles), so items first sold after training
still get a visual token in "vis". Each input token also carries the number of
days since the previous purchase (log-bucketed), since fashion buying is bursty.
Training is next-item prediction with a sampled softmax over shared negatives.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import ROOT, load_articles

EMB_DIR = ROOT / "data" / "embeddings"
N_GAP = 12


def vocabulary() -> tuple[pd.Index, np.ndarray]:
    """Global article index (0 = padding) and FashionCLIP matrix aligned to it."""
    arts = pd.Index(load_articles()["article_id"].to_numpy())
    E_all = np.load(EMB_DIR / "fashionclip.npy")
    ids = (EMB_DIR / "fashionclip_ids.txt").read_text().split("\n")
    pos = pd.Index(ids).get_indexer(arts)
    V = np.zeros((len(arts) + 1, E_all.shape[1]), np.float32)
    V[1:][pos >= 0] = E_all[pos[pos >= 0]]
    return arts, V


def sequences(tx: pd.DataFrame, cutoff: pd.Timestamp, arts: pd.Index, weeks: int, max_len: int,
              customers: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Last `max_len` purchases before `cutoff` (within `weeks`), left-padded.

    Returns (customer_ids, items, gaps), items as 1-based article indices.
    """
    t = tx[(tx["t_dat"] < cutoff) & (tx["t_dat"] >= cutoff - pd.Timedelta(weeks=weeks))]
    if customers is not None:
        t = t[t["customer_id"].isin(customers)]
    t = t[["customer_id", "t_dat", "article_id"]].drop_duplicates().sort_values(["customer_id", "t_dat"], kind="stable")
    item = arts.get_indexer(t["article_id"].to_numpy()) + 1
    cust, start = np.unique(t["customer_id"].to_numpy(), return_index=True)
    day = (t["t_dat"] - pd.Timestamp("2018-01-01")).dt.days.to_numpy()
    gap = np.diff(day, prepend=day[0])
    gap[start] = 0
    gb = np.minimum(np.log2(1 + gap).astype(np.int64) + 1, N_GAP - 1)  # 0 = padding

    ends = np.r_[start[1:], len(t)]
    X = np.zeros((len(cust), max_len), np.int64)
    G = np.zeros((len(cust), max_len), np.int64)
    for k, (s, e) in enumerate(zip(start, ends)):
        s = max(s, e - max_len)
        X[k, max_len - (e - s):] = item[s:e]
        G[k, max_len - (e - s):] = gb[s:e]
    return cust, X, G


class SeqRec(nn.Module):
    def __init__(self, n_items: int, V: np.ndarray | None, d: int = 128, layers: int = 2, heads: int = 2,
                 max_len: int = 64, dropout: float = 0.2):
        super().__init__()
        self.id_emb = nn.Embedding(n_items, d, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.vis = None
        if V is not None:
            self.register_buffer("V", torch.from_numpy(V))
            self.vis = nn.Sequential(nn.Linear(V.shape[1], d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(max_len, d)
        self.gap = nn.Embedding(N_GAP, d, padding_idx=0)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.max_len, self.heads = max_len, heads

    def items(self, idx: torch.Tensor) -> torch.Tensor:
        e = self.id_emb(idx)
        if self.vis is not None:
            e = e + self.vis(self.V[idx])
        return e

    def forward(self, X: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        L = X.shape[1]
        h = self.items(X) + self.pos(torch.arange(L, device=X.device))[None] + self.gap(G)
        # One boolean mask (True = blocked): causal, padded keys blocked, but every
        # position may attend to itself so no row is fully masked (a fully masked
        # row makes PyTorch's fused inference path return NaN for the batch).
        eye = torch.eye(L, dtype=torch.bool, device=X.device)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=X.device), 1)
        mask = (causal[None] | (X == 0)[:, None, :]) & ~eye[None]
        h = self.enc(self.drop(h), mask=mask.repeat_interleave(self.heads, 0))
        return self.norm(h)

    def user(self, X: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
        return self.forward(X, G)[:, -1]


def train(model: SeqRec, X: np.ndarray, G: np.ndarray, item_pool: np.ndarray, epochs: int, device,
          batch: int = 512, n_neg: int = 2048, lr: float = 1e-3, on_epoch=None, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    Xt, Gt = torch.from_numpy(X), torch.from_numpy(G)
    pool = torch.from_numpy(item_pool).to(device)
    keep = (X > 0).sum(axis=1) >= 2
    rows = np.flatnonzero(keep)
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        order = rows[rng.permutation(len(rows))]
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            x, g = Xt[b].to(device), Gt[b].to(device)
            h = model(x[:, :-1], g[:, :-1])
            tgt = x[:, 1:]
            m = (tgt > 0) & (x[:, :-1] > 0)
            hp, tp = h[m], tgt[m]
            neg = pool[torch.randint(len(pool), (n_neg,), device=device)]
            pos_logit = (hp * model.items(tp)).sum(-1, keepdim=True)
            neg_logit = hp @ model.items(neg).T
            neg_logit = neg_logit.masked_fill(neg[None] == tp[:, None], -1e9)
            logits = torch.cat([pos_logit, neg_logit], 1) / math.sqrt(h.shape[-1]) * 4
            loss = nn.functional.cross_entropy(logits, torch.zeros(len(tp), dtype=torch.long, device=device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot, n = tot + loss.item(), n + 1
        msg = f"epoch {ep + 1}: loss {tot / n:.4f} ({time.time() - t0:.0f}s)"
        if on_epoch:
            msg += "  " + on_epoch(ep)
        print(msg, flush=True)


@torch.no_grad()
def user_states(model: SeqRec, X: np.ndarray, G: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        out.append(model.user(torch.from_numpy(X[s:s + batch]).to(device),
                              torch.from_numpy(G[s:s + batch]).to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.norm.normalized_shape[0]), np.float32)


@torch.no_grad()
def item_matrix(model: SeqRec, idx: np.ndarray, device, batch: int = 65536) -> np.ndarray:
    model.eval()
    return np.concatenate([model.items(torch.from_numpy(idx[s:s + batch]).to(device)).float().cpu().numpy()
                           for s in range(0, len(idx), batch)])
