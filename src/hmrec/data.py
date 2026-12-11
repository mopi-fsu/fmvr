"""Load the cleaned H&M tables and build leakage-free temporal splits.

The split mirrors the Kaggle protocol: everything before a cutoff date is
training history, and the following 7 days are the target week. Two splits are
used throughout:

    val  : train < 2020-09-09, target 2020-09-09 .. 2020-09-15  (tuning)
    test : train < 2020-09-16, target 2020-09-16 .. 2020-09-22  (reporting)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim"

SPLITS = {
    "val": pd.Timestamp("2020-09-09"),
    "test": pd.Timestamp("2020-09-16"),
}
TARGET_DAYS = 7

# Age bins used for group-level models and for segmenting results (RQ1/RQ2).
AGE_BINS = [0, 24, 34, 44, 54, 120]
AGE_LABELS = ["16-24", "25-34", "35-44", "45-54", "55+"]


def load_transactions() -> pd.DataFrame:
    cols = ["t_dat", "customer_id", "article_id", "quantity", "price"]
    return pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=cols)


def load_customers() -> pd.DataFrame:
    c = pd.read_parquet(INTERIM / "customers_clean.parquet", columns=["customer_id", "age"])
    age = c["age"].astype("float64")
    c["age_group"] = pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=True)
    c["age_group"] = c["age_group"].cat.add_categories("unknown").fillna("unknown")
    return c


def load_articles() -> pd.DataFrame:
    return pd.read_parquet(INTERIM / "articles.parquet")


@dataclass
class Split:
    """Train history, ground truth, and the index maps shared by all models."""

    name: str
    cutoff: pd.Timestamp
    train: pd.DataFrame              # rows with integer uid / iid columns
    truth: dict[str, list[str]]      # customer_id -> articles bought in target week
    user_ids: np.ndarray             # uid -> customer_id
    item_ids: np.ndarray             # iid -> article_id
    uid_of: dict[str, int]
    customers: pd.DataFrame          # customer_id, age, age_group

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def user_item_matrix(self, weeks: int | None = None, half_life_days: float | None = None,
                         binary: bool = False) -> sp.csr_matrix:
        """CSR (users x items) of interaction strength.

        weeks: keep only the last `weeks` of history (None = all).
        half_life_days: exponential time decay of each purchase's weight.
        binary: 1 per (user, item) pair instead of summed quantities.
        """
        df = self.train
        if weeks is not None:
            df = df[df["t_dat"] >= self.cutoff - pd.Timedelta(weeks=weeks)]
        w = np.ones(len(df), dtype=np.float32) if binary else df["quantity"].to_numpy(np.float32)
        if half_life_days:
            age_days = (self.cutoff - df["t_dat"]).dt.days.to_numpy(np.float32)
            w = w * np.power(0.5, age_days / half_life_days, dtype=np.float32)
        m = sp.csr_matrix((w, (df["uid"].to_numpy(), df["iid"].to_numpy())),
                          shape=(self.n_users, self.n_items), dtype=np.float32)
        m.sum_duplicates()
        if binary:
            m.data[:] = 1.0
        return m

    def recent_items(self, weeks: int) -> np.ndarray:
        """iids sold in the last `weeks` before the cutoff (the 'in-stock' proxy)."""
        recent = self.train[self.train["t_dat"] >= self.cutoff - pd.Timedelta(weeks=weeks)]
        return np.unique(recent["iid"].to_numpy())


def make_split(name: str, history_weeks: int | None = None, tx: pd.DataFrame | None = None) -> Split:
    """`name` is "val", "test", or any ISO date used as the cutoff.

    Pass `tx` to reuse an already-loaded transactions table across splits.
    """
    cutoff = SPLITS[name] if name in SPLITS else pd.Timestamp(name)
    tx = load_transactions() if tx is None else tx
    target = tx[(tx["t_dat"] >= cutoff) & (tx["t_dat"] < cutoff + pd.Timedelta(days=TARGET_DAYS))]
    train = tx[tx["t_dat"] < cutoff]
    if history_weeks is not None:
        train = train[train["t_dat"] >= cutoff - pd.Timedelta(weeks=history_weeks)]
    del tx

    truth = target.groupby("customer_id", observed=True)["article_id"].agg(lambda s: list(dict.fromkeys(s))).to_dict()

    customers = load_customers()
    user_ids = customers["customer_id"].to_numpy()
    uid_of = {c: i for i, c in enumerate(user_ids)}
    item_ids = np.sort(train["article_id"].unique())

    train = train.copy()
    train["uid"] = train["customer_id"].map(uid_of).astype(np.int64)
    train["iid"] = pd.Index(item_ids).get_indexer(train["article_id"]).astype(np.int64)
    train = train[["t_dat", "uid", "iid", "quantity", "price"]].reset_index(drop=True)

    return Split(name, cutoff, train, truth, user_ids, item_ids, uid_of, customers)
