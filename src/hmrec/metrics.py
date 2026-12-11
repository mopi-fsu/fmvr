"""Ranking metrics, computed per user so results can be segmented later."""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 12


def average_precision(pred: list[str], actual: set[str], k: int = K) -> float:
    """Kaggle H&M AP@k: normalised by min(|actual|, k)."""
    hits, score = 0, 0.0
    for rank, item in enumerate(pred[:k], start=1):
        if item in actual:
            hits += 1
            score += hits / rank
    return score / min(len(actual), k)


def per_user_metrics(recs: dict[str, list[str]], truth: dict[str, list[str]], k: int = K) -> pd.DataFrame:
    rows = []
    for cid, actual_list in truth.items():
        actual = set(actual_list)
        pred = recs.get(cid, [])[:k]
        n_hit = len(actual.intersection(pred))
        rows.append((cid, average_precision(pred, actual, k), n_hit / len(actual), float(n_hit > 0)))
    return pd.DataFrame(rows, columns=["customer_id", f"map@{k}", f"recall@{k}", f"hr@{k}"])


def summarize(per_user: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    metric_cols = [c for c in per_user.columns if "@" in c]
    if by is None:
        out = per_user[metric_cols].mean().to_frame().T
        out.insert(0, "n_users", len(per_user))
        return out
    g = per_user.groupby(by, observed=True)
    out = g[metric_cols].mean()
    out.insert(0, "n_users", g.size())
    return out.reset_index()
