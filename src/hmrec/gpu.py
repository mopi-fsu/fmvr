"""Optional GPU for dense vector maths (PyTorch), with a NumPy fallback.

The project environment does not ship PyTorch. If it is missing, the
site-packages folder named by HMREC_TORCH_SITE (default: the lowbit_gnn venv on
the desktop, same Python 3.11) is appended to sys.path, read-only and after the
project's own packages, so only torch and its dependencies come from there.
`DEVICE` is None when no CUDA GPU is available; callers then use NumPy.
"""
from __future__ import annotations

import os
import sys

import numpy as np

TORCH_SITE = os.environ.get("HMREC_TORCH_SITE", "/home/pi/.venvs/lowbit_gnn/lib/python3.11/site-packages")


def _load():
    try:
        import torch
    except ImportError:
        if not os.path.isdir(TORCH_SITE):
            return None, None
        sys.path.append(TORCH_SITE)
        try:
            import torch
        except ImportError:
            return None, None
    if os.environ.get("HMREC_NO_GPU") or not torch.cuda.is_available():
        return torch, None
    return torch, torch.device("cuda")


torch, DEVICE = _load()


def rowwise_dot(U: np.ndarray, rows: np.ndarray, I: np.ndarray, cols: np.ndarray,
                batch: int = 250_000) -> np.ndarray:
    """out[k] = <U[rows[k]], I[cols[k]]> for unit-length or raw vectors."""
    out = np.empty(len(rows), np.float32)
    if DEVICE is None:
        for s in range(0, len(rows), batch):
            sl = slice(s, s + batch)
            out[sl] = np.einsum("ij,ij->i", U[rows[sl]], I[cols[sl]])
        return out
    Ut = torch.from_numpy(np.ascontiguousarray(U, dtype=np.float32)).to(DEVICE)
    It = torch.from_numpy(np.ascontiguousarray(I, dtype=np.float32)).to(DEVICE)
    for s in range(0, len(rows), batch):
        r = torch.from_numpy(rows[s:s + batch]).to(DEVICE)
        c = torch.from_numpy(cols[s:s + batch]).to(DEVICE)
        out[s:s + batch] = (Ut[r] * It[c]).sum(dim=1).cpu().numpy()
    return out


def topk_dot(Q: np.ndarray, T: np.ndarray, k: int, batch: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """For each row of Q, the k columns of Q @ T.T with the largest value (unsorted)."""
    if DEVICE is None:
        idx, val = [], []
        for s in range(0, len(Q), batch):
            S = Q[s:s + batch] @ T.T
            top = np.argpartition(-S, k, axis=1)[:, :k]
            idx.append(top), val.append(np.take_along_axis(S, top, axis=1))
        return np.concatenate(idx), np.concatenate(val)
    Tt = torch.from_numpy(np.ascontiguousarray(T, dtype=np.float32)).to(DEVICE)
    idx, val = [], []
    for s in range(0, len(Q), batch):
        S = torch.from_numpy(np.ascontiguousarray(Q[s:s + batch], dtype=np.float32)).to(DEVICE) @ Tt.T
        v, i = torch.topk(S, k, dim=1)
        idx.append(i.cpu().numpy()), val.append(v.cpu().numpy())
    return np.concatenate(idx), np.concatenate(val)


def history_sims(H: np.ndarray, rows: np.ndarray, I: np.ndarray, cols: np.ndarray, E: np.ndarray,
                 batch: int = 20_000) -> np.ndarray:
    """sims[k, j] = <E[H[rows[k], j]], I[cols[k]]>, NaN where H is -1 (padding).

    H (users x L) holds each user's recent item ids, most recent first.
    """
    L = H.shape[1]
    out = np.full((len(rows), L), np.nan, np.float32)
    if DEVICE is None:
        for s in range(0, len(rows), batch):
            h = H[rows[s:s + batch]]
            S = np.einsum("bld,bd->bl", E[np.maximum(h, 0)], I[cols[s:s + batch]])
            S[h < 0] = np.nan
            out[s:s + batch] = S
        return out
    Et = torch.from_numpy(np.ascontiguousarray(E, dtype=np.float32)).to(DEVICE).half()
    It = Et if I is E else torch.from_numpy(np.ascontiguousarray(I, dtype=np.float32)).to(DEVICE).half()
    Ht = torch.from_numpy(H).to(DEVICE)
    for s in range(0, len(rows), batch):
        h = Ht[torch.from_numpy(rows[s:s + batch]).to(DEVICE)]
        v = It[torch.from_numpy(cols[s:s + batch]).to(DEVICE)]
        S = torch.einsum("bld,bd->bl", Et[h.clamp(min=0)], v).float()
        S[h < 0] = float("nan")
        out[s:s + batch] = S.cpu().numpy()
    return out
