"""Stage-2 models trained on candidate tables: purchase classifiers and a ranker.

Classifiers train on negative-subsampled weeks (positives are ~0.5% of rows),
which inflates predicted probabilities; `correct_subsampling` maps them back to
the true base rate so calibration can be judged fairly.

`LambdaRanker` follows the recipe of the H&M Kaggle solutions instead: each
customer-week is a query, only queries with at least one purchase are used,
and LightGBM optimises a listwise ranking objective (LambdaRank/NDCG).
`fit_model` and `predict` hide the difference from the evaluation code.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

TRAIN_WEEKS = ["2020-08-19", "2020-08-26", "2020-09-02"]
VAL_WEEK, TEST_WEEK, OLD_WEEK = "2020-09-09", "2020-09-16", "2019-09-18"

ID_COLS = ["uid", "iid", "customer_id", "article_id", "week", "age_group", "label", "qid"]
NEG_RATE = 0.10
# Heavy-tailed counts are log-transformed before linear/neural models.
LOG_COLS = ["pair_n_bought", "u_n_tx", "u_n_items", "u_n_tx_4w", "i_pop_1w", "i_pop_4w",
            "i_trend", "i_mean_price", "u_mean_price", "pair_price_ratio", "pair_age_lift"]


def load_week(week: str) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / f"cands_{week}.parquet")
    # Query id: one ranking list per customer and week.
    df["qid"] = (df["week"] - pd.Timestamp("2018-01-01")).dt.days.astype(np.int64) * 2_000_000 + df["uid"]
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS]


def subsample_negatives(df: pd.DataFrame, rate: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keep = (df["label"] == 1).to_numpy() | (rng.random(len(df)) < rate)
    return df[keep].reset_index(drop=True)


def correct_subsampling(p: np.ndarray, rate: float) -> np.ndarray:
    """Undo negative subsampling at `rate`: true odds = model odds * rate."""
    odds = p / np.clip(1 - p, 1e-12, None) * rate
    return odds / (1 + odds)


def _log1p_columns(X, idx):
    X = np.array(X, dtype=np.float64, copy=True)
    X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
    return X


def _log_transform(cols: list[str]):
    idx = [i for i, c in enumerate(cols) if c in LOG_COLS]
    return FunctionTransformer(_log1p_columns, kw_args={"idx": idx})


LGB_PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def ranker_split(y, qid, seed: int = 0, calib_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Row masks (train, held_out) for `LambdaRanker`.

    A `calib_frac` share of queries is held out for calibration; of the rest,
    only queries with at least one purchase are trained on. Exposed so an
    ablation can be trained on exactly the same rows.
    """
    y, qid = np.asarray(y), np.asarray(qid)
    uq = np.unique(qid)
    held = np.isin(qid, np.random.default_rng(seed).choice(uq, int(len(uq) * calib_frac), replace=False))
    has_pos = pd.Series(y).groupby(qid).transform("max").to_numpy() > 0
    return ~held & has_pos, held


class LambdaRanker:
    """LightGBM LambdaRank over customer-week queries (the H&M Kaggle recipe).

    Queries without a purchase carry no ranking signal and are dropped from
    training. Scores are mapped to probabilities by Platt scaling fitted on a
    held-out share of queries (all of them, with or without a purchase), so
    probability metrics are comparable with the classifiers'. `split_seed`
    fixes that hold-out independently of the model seed.
    """

    def __init__(self, seed: int = 0, calib_frac: float = 0.1, split_seed: int = 0, **params):
        self.seed, self.calib_frac, self.split_seed = seed, calib_frac, split_seed
        self.params = LGB_PARAMS | params

    def fit(self, X: pd.DataFrame, y, qid):
        y, qid = np.asarray(y), np.asarray(qid)
        train, held = ranker_split(y, qid, self.split_seed, self.calib_frac)
        tr = np.flatnonzero(train)
        tr = tr[np.argsort(qid[tr], kind="stable")]
        sizes = np.unique(qid[tr], return_counts=True)[1]
        self.ranker_ = lgb.LGBMRanker(objective="lambdarank", random_state=self.seed, **self.params)
        self.ranker_.fit(X.iloc[tr], y[tr], group=sizes)
        s = self.ranker_.predict(X[held]).reshape(-1, 1)
        self.calibrator_ = LogisticRegression(C=1e6).fit(s, y[held])
        return self

    def decision_function(self, X, num_iteration: int | None = None) -> np.ndarray:
        return self.ranker_.predict(X, num_iteration=num_iteration)

    def predict_proba(self, X) -> np.ndarray:
        p = self.calibrator_.predict_proba(self.decision_function(X).reshape(-1, 1))[:, 1]
        return np.column_stack([1 - p, p])


def make_models(cols: list[str], seed: int = 0, params: dict | None = None, split_seed: int = 0) -> dict:
    """The model families compared in the assignment: four classifiers and a ranker.

    `params` overrides hyperparameters per model, e.g. tuned values
    {"LogReg": {"C": 0.1}, "LightGBM": {"n_estimators": 400}}.
    """
    params = params or {}
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)  # noqa: E731
    return {
        "LogReg": make_pipeline(_log_transform(cols), impute(), StandardScaler(),
                                LogisticRegression(**({"C": 1.0, "max_iter": 2000} | params.get("LogReg", {})))),
        "RandomForest": make_pipeline(impute(), RandomForestClassifier(
            n_estimators=200, max_depth=16, min_samples_leaf=50, max_features="sqrt",
            n_jobs=-1, random_state=seed)),
        "LightGBM": lgb.LGBMClassifier(random_state=seed, **(LGB_PARAMS | params.get("LightGBM", {}))),
        "MLP": make_pipeline(_log_transform(cols), impute(), StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
            max_iter=30, early_stopping=True, n_iter_no_change=4, random_state=seed)),
        "LambdaRank": LambdaRanker(seed=seed, split_seed=split_seed, **params.get("LambdaRank", {})),
    }


def fit_model(model, df: pd.DataFrame, cols: list[str], seed: int = 0) -> float:
    """Fit on full training weeks; classifiers see all positives and NEG_RATE of negatives.

    `seed` draws the negative subsample (the ranker's hold-out uses its own
    `split_seed`). Returns the fit time in seconds (subsampling excluded).
    """
    if isinstance(model, LambdaRanker):
        t0 = time.perf_counter()
        model.fit(df[cols], df["label"].to_numpy(), df["qid"].to_numpy())
    else:
        d = subsample_negatives(df, NEG_RATE, seed=seed)
        t0 = time.perf_counter()
        model.fit(d[cols], d["label"].to_numpy())
    return time.perf_counter() - t0


def predict(model, X: pd.DataFrame, raw: bool = False) -> np.ndarray:
    """P(purchase) on the true base rate.

    `raw=True` returns the uncorrected classifier output, or the ranker's
    sigmoid(score), for the calibration comparison.
    """
    if isinstance(model, LambdaRanker):
        return 1 / (1 + np.exp(-model.decision_function(X))) if raw else model.predict_proba(X)[:, 1]
    p = model.predict_proba(X)[:, 1]
    return p if raw else correct_subsampling(p, NEG_RATE)


def predict_timed(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    p = predict(model, X)
    return p, time.perf_counter() - t0
