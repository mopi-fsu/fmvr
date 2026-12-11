"""Matched age × image ranker experiment on the nonvisual subset of cached AVP pairs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.avp import AVP
from hmrec.backbone import read_nonvisual_pairs
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import load_customers, load_transactions, make_split
from hmrec.evaluate import ranking_metrics
from train_backbone import window

VARIANTS = {
    "global_text": ("global_text",),
    "age_text": ("age_text",),
    "global_multimodal": ("global_text", "global_image"),
    "age_multimodal": ("age_text", "age_image"),
}


def load_week(week, tx, customer_ids, selected, training, seed):
    df = read_nonvisual_pairs(week, selected, training, seed)
    cutoff = pd.Timestamp(week)
    target = tx.loc[(tx["t_dat"] >= cutoff) & (tx["t_dat"] < cutoff + pd.Timedelta(days=7)),
                    ["customer_id", "article_id"]]
    truth = target.groupby("customer_id")["article_id"].nunique()
    truth = truth.loc[selected[customer_ids.get_indexer(truth.index)]]
    df["customer_id"] = customer_ids.take(df["uid"].to_numpy())
    base = [c for c in df.columns if c not in ID_COLS]
    uids = np.unique(df["uid"])
    split = make_split(week, tx=tx)
    features = {}
    for modality, embedding in (("text", "fashionclip_text"), ("image", "fashionclip")):
        avp = AVP(split, uids, emb=embedding)
        for prior in ("global", "age"):
            key = f"{prior}_{modality}"
            f = avp.ranker_features(df, key, age_conditioned=prior == "age")
            features[key] = f.columns.tolist()
            df[f.columns] = f
        del avp
    print(f"{week}: {len(df):,} pairs across {df['uid'].nunique():,} customers", flush=True)
    return df, truth, base, features


def paired_interval(values, rng):
    draws = []
    batch_size = max(1, min(100, 1_000_000 // len(values)))
    for start in range(0, 2000, batch_size):
        indices = rng.integers(len(values), size=(min(batch_size, 2000 - start), len(values)))
        draws.extend(values[indices].mean(axis=1))
    return {
        "delta": float(values.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def run_fold(args, week, tx, customers, selected):
    train_weeks, val_week, _ = window(week, args.train_weeks)
    train = pd.concat([load_week(w, tx, customers, selected, True, args.seed)[0] for w in train_weeks],
                      ignore_index=True)
    val, val_truth, base, features = load_week(val_week, tx, customers, selected, False, args.seed)
    test, truth, _, _ = load_week(week, tx, customers, selected, False, args.seed)
    history = test.groupby("customer_id")["u_n_tx"].first().reindex(truth.index, fill_value=0)
    scores = pd.DataFrame({"history": pd.cut(history, [-1, 0, 4, np.inf], labels=["0", "1-4", "5+"])})
    results = {}
    for variant, groups in VARIANTS.items():
        cols = base + [c for group in groups for c in features[group]]
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(
            n_estimators=max(args.trees), random_state=args.seed, n_jobs=args.threads)))
        model.fit(train[cols], train["label"], categorical_feature=[c for c in cols if c.startswith("a_")])
        val_map = {}
        for n in args.trees:
            p = model.predict_proba(val[cols], num_iteration=n)[:, 1]
            val_map[n] = ranking_metrics(val, p, val_truth)["MAP"].reindex(val_truth.index, fill_value=0).mean()
        best = max(val_map, key=val_map.get)
        p = model.predict_proba(test[cols], num_iteration=best)[:, 1]
        scores[variant] = ranking_metrics(test, p, truth)["MAP"].reindex(truth.index, fill_value=0)
        results[variant] = {"trees": best, "val_map": val_map[best], "map": scores[variant].mean()}
        print(f"{week} {variant}: {scores[variant].mean():.6f} at {best} trees", flush=True)

    scores["age_gain_text"] = scores["age_text"] - scores["global_text"]
    scores["age_gain_multimodal"] = scores["age_multimodal"] - scores["global_multimodal"]
    scores["age_image_interaction"] = scores["age_gain_multimodal"] - scores["age_gain_text"]
    scores["image_gain_global"] = scores["global_multimodal"] - scores["global_text"]
    scores["image_gain_age"] = scores["age_multimodal"] - scores["age_text"]
    groups = {"all": scores} | dict(tuple(scores.groupby("history", observed=True)))
    rng = np.random.default_rng(args.seed)
    contrasts = list(scores.columns[5:])
    paired = {group: {"n": len(frame), **{
        contrast: paired_interval(frame[contrast].to_numpy(), rng) for contrast in contrasts}}
        for group, frame in groups.items()}
    out = args.output / f"{week}_s{args.seed}"
    scores.to_parquet(out.with_suffix(".parquet"))
    summary = {"test_week": week, "train_weeks": train_weeks, "val_week": val_week,
               "sample": args.sample, "seed": args.seed, "models": results, "paired": paired}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", required=True)
    parser.add_argument("--train-weeks", type=int, default=4)
    parser.add_argument("--trees", nargs="+", type=int, default=[100, 200, 400])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--sample", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.sample <= 1:
        parser.error("--sample must be in (0, 1]")
    args.output.mkdir(parents=True, exist_ok=True)
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.random.default_rng(0).random(len(customers)) < args.sample
    tx = load_transactions()
    for week in args.weeks:
        run_fold(args, week, tx, customers, selected)


if __name__ == "__main__":
    main()
