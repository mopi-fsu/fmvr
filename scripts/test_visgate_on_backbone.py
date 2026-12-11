"""Evaluate a frozen VisGate score as an extra feature in the matched H&M ranker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, SEGMENTS, classify_targets, diagnostic_scores
from hmrec.avp import AVP
from hmrec.backbone import read_nonvisual_pairs
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import TARGET_DAYS, load_articles, load_customers, load_transactions, make_split
from hmrec.evaluate import ranking_metrics

FEATURE = "visgate_score"
TREE_GRID = (100, 200, 400)


def pair_keys(frame):
    return (frame["uid"].to_numpy(dtype=np.int64) << 32) | frame["iid"].to_numpy(dtype=np.int64)


def align_scores(pairs, cache, training):
    """Check that frozen scores refer to the exact same candidate rows."""
    if training:
        key = pd.Index(pair_keys(cache))
        if not key.is_unique:
            raise ValueError("Duplicate frozen scores")
        pos = key.get_indexer(pair_keys(pairs))
        if (pos < 0).any():
            raise ValueError("Some sampled training pairs have no frozen score")
        values = cache[FEATURE].to_numpy()[pos]
    else:
        if not np.array_equal(pair_keys(cache), pair_keys(pairs)):
            raise ValueError("Frozen scores and evaluation candidates differ")
        values = cache[FEATURE].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("The VisGate feature contains nonfinite values")
    return values


def make_week(week, tx, customers, selected, seed, training, frozen):
    pairs = read_nonvisual_pairs(week, selected, training=training, seed=seed)
    cached = pd.read_parquet(frozen / f"{week}_s{seed}_scores.parquet")
    values = align_scores(pairs, cached, training)
    del cached
    if not training:
        pairs["customer_id"] = customers.take(pairs["uid"].to_numpy())
    split = make_split(week, tx=tx)
    users = np.unique(pairs["uid"].to_numpy())
    text = AVP(split, users, emb="fashionclip_text").ranker_features(
        pairs, "global_text", age_conditioned=False)
    return pd.concat([pairs, text.assign(**{FEATURE: values})], axis=1), split.item_ids


def true_counts(tx, week):
    start = pd.Timestamp(week)
    return tx.loc[tx["t_dat"].ge(start) & tx["t_dat"].lt(start + pd.Timedelta(days=TARGET_DAYS))].groupby(
        "customer_id")["article_id"].nunique()


def run(week, seed, threads, frozen, reference, original, output):
    key = f"{week}_s{seed}"
    ref = json.loads((reference / f"{key}.json").read_text())
    model_info = json.loads((frozen / f"s{seed}_settings.json").read_text())
    weeks = [*ref["train_weeks"], ref["val_week"], week]
    if (ref["test_week"] != week or ref["seed"] != seed or ref["sample"] != 1
            or model_info["seed"] != seed or model_info["train_users"] != 0):
        raise ValueError("Expected the full matched reference and full sequence training")
    if (model_info["export_weeks"] != weeks
            or pd.Timestamp(model_info["validation"]) + pd.Timedelta(days=TARGET_DAYS) > pd.Timestamp(weeks[0])):
        raise ValueError("Frozen feature chronology or exported weeks do not match the reference")
    archive = pd.read_parquet(original / f"{key}.parquet").sort_index()
    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)
    frames = []
    for train_week in ref["train_weeks"]:
        frame, _ = make_week(train_week, tx, customers, selected, seed, True, frozen)
        frames.append(frame)
        print(f"{train_week}: {len(frame):,} aligned training pairs", flush=True)
    train = pd.concat(frames, ignore_index=True)
    del frames, frame
    columns = [c for c in train if c not in ID_COLS]
    estimator = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=max(TREE_GRID),
                                                      random_state=seed, n_jobs=threads)))
    estimator.fit(train[columns], train["label"], categorical_feature=[c for c in columns if c.startswith("a_")])
    del train

    val, _ = make_week(ref["val_week"], tx, customers, selected, seed, False, frozen)
    val_truth = true_counts(tx, ref["val_week"])
    val_map = {}
    for n in TREE_GRID:
        p = estimator.predict_proba(val[columns], num_iteration=n)[:, 1]
        val_map[n] = ranking_metrics(val, p, val_truth)["MAP"].reindex(val_truth.index, fill_value=0).mean()
    best = max(val_map, key=val_map.get)
    gain = estimator.booster_.feature_importance(importance_type="gain", iteration=best)
    extra_gain_fraction = float(gain[columns.index(FEATURE)] / gain.sum())
    print(f"{ref['val_week']}: validation MAP@12 {val_map}, chose {best} trees", flush=True)
    del val

    test, catalog = make_week(week, tx, customers, selected, seed, False, frozen)
    target = classify_targets(tx, week, load_articles().set_index("article_id")["product_code"])
    del tx
    counts = archive[[f"n_target_{s}" for s in SEGMENTS]].set_axis(SEGMENTS, axis=1)
    expected = target.groupby(level="customer_id").size()
    if not expected.reindex(counts.index).eq(counts.sum(axis=1)).all() or len(expected) != len(counts):
        raise ValueError("The archived purchase denominators differ")
    p = estimator.predict_proba(test[columns], num_iteration=best)[:, 1]
    per_customer = ranking_metrics(test, p, counts.sum(axis=1)).reindex(counts.index, fill_value=0)
    parts = diagnostic_scores(test, p, target, counts, catalog)
    if not np.allclose(parts.filter(like="contribution_").sum(axis=1), per_customer["MAP"]):
        raise ValueError("New purchase-type scores do not reconcile to the original ranking metric")
    result = archive.join(parts.add_prefix("global_visgate_")).join(per_customer.add_prefix("global_visgate_"))
    output.mkdir(parents=True, exist_ok=True)
    stem = output / key
    result.to_parquet(stem.with_suffix(".parquet"))
    metrics = per_customer.mean().to_dict()
    reference_metrics = {arm: ref["models"][arm]["map"] for arm in ARMS}
    details = {"test_week": week, "seed": seed, "trees": best, "validation": val_map, "test_buyers": len(counts),
               "test_candidates": len(test), "test_candidate_positives": int(test["label"].sum()),
               "frozen_visgate": model_info, "visgate_feature_gain_fraction": extra_gain_fraction,
               "metrics": metrics, "reference_map12": reference_metrics}
    stem.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"{week}: LightGBM + VisGate MAP@12 {metrics['MAP']:.8f}; references {reference_metrics}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", default="2020-09-16")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=12)
    for name in ("frozen", "reference", "original", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    run(a.week, a.seed, a.threads, a.frozen, a.reference, a.original, a.output)
