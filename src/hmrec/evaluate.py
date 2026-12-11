"""Multi-perspective evaluation of the stage-2 models.

Two decision rules are supported:

- Threshold: each (customer, candidate) row is predicted positive when its
  probability clears a cut-off. With ~0.5% positives this rewards predicting
  nothing (accuracy ~99.4% for the all-negative rule).
- Top-K, the recommender-system convention: each customer's K highest-scored
  candidates are the recommendation, i.e. the predicted positives. Ranking
  metrics (MAP, NDCG, precision/recall/hit rate @K) score that list against
  everything the customer bought, including purchases the candidate generator
  missed, so they are comparable with the stage-1 results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)

from .data import TARGET_DAYS, load_transactions

HIST_BINS = [-1, 0, 4, 19, np.inf]
HIST_LABELS = ["0 (cold)", "1-4", "5-19", "20+"]


def n_true_items(week: str) -> pd.Series:
    """Distinct articles each customer bought in the target week starting at `week`."""
    c = pd.Timestamp(week)
    tx = load_transactions()
    t = tx[(tx["t_dat"] >= c) & (tx["t_dat"] < c + pd.Timedelta(days=TARGET_DAYS))]
    return t.groupby("customer_id")["article_id"].nunique()


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15, strategy: str = "quantile") -> float:
    """Expected calibration error. Quantile bins, since most p are near zero."""
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    err = 0.0
    for k in range(len(edges) - 1):
        m = b == k
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return err


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return (pd.DataFrame({"bin": b, "y": y, "p": p}).groupby("bin")
            .agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size")).reset_index())


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5,
                           yhat: np.ndarray | None = None) -> dict:
    """Row-level metrics. `yhat` overrides the threshold rule (e.g. a top-k mask)."""
    yhat = (p >= threshold).astype(int) if yhat is None else np.asarray(yhat).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)),
        "brier": brier_score_loss(y, p),
        "ece": ece(y, p),
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising F1 (chosen on validation, applied to test)."""
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / max(ys.sum(), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)
    return float(p[order][np.argmax(f1)])


def map_at_k(df: pd.DataFrame, score: np.ndarray, n_true: pd.Series, k: int = 12) -> pd.Series:
    """Per-customer AP@k of candidates ranked by `score` (see `ranking_metrics`)."""
    return ranking_metrics(df, score, n_true, k)["MAP"]


def top_k_mask(df: pd.DataFrame, score: np.ndarray, k: int = 12) -> np.ndarray:
    """True for each customer's k highest-scored rows (the recommendation), in df's row order."""
    r = pd.Series(score).groupby(df["customer_id"].to_numpy()).rank(method="first", ascending=False)
    return (r <= k).to_numpy()


def ranking_metrics(df: pd.DataFrame, score: np.ndarray, n_true: pd.Series, k: int = 12) -> pd.DataFrame:
    """Per-customer top-k metrics: AP, NDCG, precision, recall, hit.

    Recall and the AP/NDCG ideal use all of the customer's purchases (n_true).
    Precision divides by k even when a customer has fewer candidates.
    """
    d = pd.DataFrame({"customer_id": df["customer_id"].to_numpy(), "label": df["label"].to_numpy(),
                      "s": score})
    d = d.sort_values(["customer_id", "s"], ascending=[True, False], kind="stable")
    d["rank"] = d.groupby("customer_id").cumcount() + 1
    d = d[d["rank"] <= k]
    d["hits"] = d.groupby("customer_id")["label"].cumsum()
    d["prec_at_hit"] = d["label"] * d["hits"] / d["rank"]
    d["gain"] = d["label"] / np.log2(d["rank"] + 1)
    g = d.groupby("customer_id").agg(ap=("prec_at_hit", "sum"), dcg=("gain", "sum"), hits=("label", "sum"))
    nt = n_true.reindex(g.index).fillna(1).to_numpy()
    n_ideal = np.minimum(nt, k).astype(int)
    idcg = np.concatenate([[0], np.cumsum(1 / np.log2(np.arange(2, k + 2)))])[n_ideal]
    return pd.DataFrame({"MAP": g["ap"] / n_ideal, "NDCG": g["dcg"] / idcg, "P": g["hits"] / k,
                         "R": g["hits"] / nt, "HR": (g["hits"] > 0).astype(float)}, index=g.index)


def grouped_auc(df: pd.DataFrame, score: np.ndarray) -> float:
    """Mean per-customer ROC-AUC (GAUC) over customers with both a hit and a miss.

    Row-level AUC also rewards separating customers from each other; GAUC only
    asks whether each customer's own purchases are ranked above their other
    candidates, which is what a recommendation list needs.
    """
    d = pd.DataFrame({"c": df["customer_id"].to_numpy(), "y": df["label"].to_numpy(), "s": score})
    d["r"] = d.groupby("c")["s"].rank(method="average")
    g = d.groupby("c").agg(n=("y", "size"), pos=("y", "sum"))
    g["rank_sum"] = d[d["y"] == 1].groupby("c")["r"].sum()
    g = g[(g["pos"] > 0) & (g["pos"] < g["n"])]
    auc = (g["rank_sum"] - g["pos"] * (g["pos"] + 1) / 2) / (g["pos"] * (g["n"] - g["pos"]))
    return float(auc.mean())


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile CI of the mean, resampling customers."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def history_bucket(n_tx: pd.Series) -> pd.Categorical:
    return pd.cut(n_tx, HIST_BINS, labels=HIST_LABELS)
