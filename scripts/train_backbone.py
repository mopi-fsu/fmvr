"""Train the LightGBM ranker on backbone tables and report MAP@12.

Usage:
    python scripts/train_backbone.py                        # backbone, all features
    python scripts/train_backbone.py --drop pair_age_ a_    # ablation: drop features (regex, matched at start)
    python scripts/train_backbone.py --tag no_age --drop pair_age_ i_buyer_age_ 'u_age$'
    python scripts/train_backbone.py --data avp --tag avp_full   # AVP tables
    python scripts/train_backbone.py --data avp --extra multi_interest --tag avp_mi
    python scripts/train_backbone.py --data avp --test-week 2020-02-26 --tag x   # window shifted back
    python scripts/train_backbone.py --data avp --train-weeks 12 --refit-val --tag x   # more weeks, then + validation week

Trains a LightGBM classifier on the training weeks (all positives, NEG_RATE of
negatives), picks the number of trees by validation MAP@12, then scores the
test week (--refit-val: first refit with that many trees on the training weeks
plus the validation week). Metrics are over every customer who bought in the target week;
purchases the candidates missed count as misses.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.classifiers import ID_COLS, LGB_PARAMS, NEG_RATE  # noqa: E402
from hmrec.evaluate import n_true_items, ranking_metrics  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "results" / "backbone"
TEST_WEEK = "2020-09-16"
TREE_GRID = [100, 200, 300, 400, 600, 800, 1000]


def window(test_week: str, n_train: int = 4) -> tuple[list[str], str, str]:
    """n_train training weeks, the validation week and the test week ending at `test_week`
    (2020-09-16 gives 08-12 .. 09-02, 09-09, 09-16)."""
    t = pd.Timestamp(test_week)
    weeks = [str((t - pd.Timedelta(weeks=k)).date()) for k in range(n_train + 1, -1, -1)]
    return weeks[:n_train], weeks[n_train], weeks[n_train + 1]


def load(week: str, neg_rate: float | None = None, seed: int = 0, data: str = "backbone",
         extra: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / data / f"cands_{week}.parquet")
    for name in extra or []:
        df = pd.concat([df, pd.read_parquet(PROCESSED / name / f"feat_{week}.parquet")], axis=1)
    if neg_rate is not None:
        rng = np.random.default_rng(seed)
        df = df[(df["label"] == 1).to_numpy() | (rng.random(len(df)) < neg_rate)]
    return df.reset_index(drop=True)


def evaluate(model, df: pd.DataFrame, cols: list[str], week: str, n_iter: int) -> pd.DataFrame:
    s = model.predict_proba(df[cols], num_iteration=n_iter)[:, 1]
    return ranking_metrics(df, s, n_true_items(week), k=12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="backbone")
    ap.add_argument("--drop", nargs="*", default=[], help="regexes of features to leave out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="backbone", help="table folder under data/processed")
    ap.add_argument("--extra", nargs="*", default=[], help="extra feature folders (build_extra_features.py)")
    ap.add_argument("--test-week", default=TEST_WEEK, help="shift the whole window so this is the test week")
    ap.add_argument("--train-weeks", type=int, default=4, help="training weeks before the validation week")
    ap.add_argument("--refit-val", action="store_true", help="refit on training + validation weeks before testing")
    args = ap.parse_args()
    TRAIN_WEEKS, VAL_WEEK, TEST_WEEK_ = window(args.test_week, args.train_weeks)
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train = pd.concat([load(w, NEG_RATE, args.seed, args.data, args.extra) for w in TRAIN_WEEKS], ignore_index=True)
    drop = re.compile("|".join(args.drop)) if args.drop else None
    cols = [c for c in train.columns if c not in ID_COLS and not (drop and drop.match(c))]
    cats = [c for c in cols if c.startswith("a_")]
    print(f"[{args.tag}] train rows {len(train):,}  pos {train['label'].mean():.3f}  "
          f"features {len(cols)}  ({time.time() - t0:.0f}s)", flush=True)

    params = LGB_PARAMS | dict(n_estimators=max(TREE_GRID), n_jobs=-1)
    model = lgb.LGBMClassifier(random_state=args.seed, **params)
    model.fit(train[cols], train["label"], categorical_feature=cats)
    if not args.refit_val:
        del train
    print(f"fit {time.time() - t0:.0f}s", flush=True)

    val = load(VAL_WEEK, data=args.data, extra=args.extra)
    val_map = {n: float(evaluate(model, val, cols, VAL_WEEK, n)["MAP"].mean()) for n in TREE_GRID}
    best = max(val_map, key=val_map.get)
    print("val MAP@12 by trees: " + "  ".join(f"{n}:{v:.5f}" for n, v in val_map.items()), flush=True)
    del val
    if args.refit_val:
        train = pd.concat([train, load(VAL_WEEK, NEG_RATE, args.seed, args.data, args.extra)], ignore_index=True)
        model = lgb.LGBMClassifier(random_state=args.seed, **(params | dict(n_estimators=best)))
        model.fit(train[cols], train["label"], categorical_feature=cats)
        del train
        print(f"refit with {VAL_WEEK}, {best} trees ({time.time() - t0:.0f}s)", flush=True)

    test = load(TEST_WEEK_, data=args.data, extra=args.extra)
    m = evaluate(model, test, cols, TEST_WEEK_, best)
    res = {"tag": args.tag, "test_week": TEST_WEEK_, "train_weeks": TRAIN_WEEKS, "refit_val": args.refit_val,
           "trees": best, "val_MAP12": val_map[best],
           "test": {k: float(v) for k, v in m.mean().items()}, "n_test_customers": len(m),
           "features": cols}
    print(f"test @ {best} trees: " + "  ".join(f"{k} {v:.5f}" for k, v in res["test"].items()), flush=True)

    imp = pd.Series(model.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print("top features (gain share):\n" + (imp / imp.sum()).head(15).round(3).to_string())
    (OUT / f"{args.tag}.json").write_text(json.dumps(res, indent=1))
    m.to_parquet(OUT / f"{args.tag}_test_per_customer.parquet")


if __name__ == "__main__":
    main()
