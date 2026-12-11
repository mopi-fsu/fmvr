"""Tune the age share of the multimodal prior for buyers with 1–4 past purchases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from test_age_visual_prior import read_nonvisual_pairs
from hmrec.avp import AVP
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import load_transactions, make_split
from hmrec.evaluate import ranking_metrics
from hmrec.gpu import rowwise_dot
from train_backbone import window

AGE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def project_blends(df, avp, prefix):
    """Compute all cosine scores from shared dot products and exact blend norms."""
    rows = avp.row.get_indexer(df["uid"].to_numpy())
    items = df["iid"].to_numpy()
    prior, residual = avp.prior_of(avp.uids)
    personal_weight = avp.n / (avp.n + avp.kappa)
    cohort_weight = 1 - personal_weight
    features = {weight: [] for weight in AGE_WEIGHTS}
    for name, p, m, g, vectors in (
        ("sim", avp.P, prior, avp.m_global, avp.E),
        ("res", avp.P_res, residual, avp.m_global_res, avp.R),
    ):
        pdot = rowwise_dot(p, rows, vectors, items)
        mdot = rowwise_dot(m, rows, vectors, items)
        gdot = (vectors @ g)[items]
        personal = pdot / np.maximum(np.linalg.norm(p, axis=1)[rows], 1e-8)
        personal[avp.n[rows] == 0] = np.nan
        personal_col = f"{prefix}_{name}_p"
        df[personal_col] = personal
        for weight in AGE_WEIGHTS:
            blend = (1 - weight) * g + weight * m
            dot = (1 - weight) * gdot + weight * mdot
            profile = personal_weight[:, None] * p + cohort_weight[:, None] * blend
            qdot = personal_weight[rows] * pdot + cohort_weight[rows] * dot
            mcol, qcol = f"{prefix}_{name}_m_{weight}", f"{prefix}_{name}_q_{weight}"
            df[mcol] = (dot / np.maximum(np.linalg.norm(blend, axis=1)[rows], 1e-8)).astype(np.float32)
            df[qcol] = (qdot / np.maximum(np.linalg.norm(profile, axis=1)[rows], 1e-8)).astype(np.float32)
            features[weight].extend([personal_col, mcol, qcol])
    weight_col = f"{prefix}_lambda"
    df[weight_col] = personal_weight[rows]
    for names in features.values():
        names.append(weight_col)
    return features


def load_week(week, tx, training, seed):
    split = make_split(week, tx=tx)
    counts = np.bincount(split.train["uid"], minlength=split.n_users)
    eligible = (counts >= 1) & (counts <= 4)
    pairs = read_nonvisual_pairs(week, eligible, training, seed)
    pairs["customer_id"] = split.user_ids[pairs["uid"].to_numpy()]
    truth = pd.Series({customer: len(items) for customer, items in split.truth.items()
                       if eligible[split.uid_of[customer]]}, dtype=np.int64)
    base = [c for c in pairs.columns if c not in ID_COLS]
    uids = np.unique(pairs["uid"])
    text = project_blends(pairs, AVP(split, uids, emb="fashionclip_text"), "text")
    image = project_blends(pairs, AVP(split, uids), "image")
    columns = {weight: base + text[weight] + image[weight] for weight in AGE_WEIGHTS}
    print(f"{week}: {len(pairs):,} pairs for {len(truth):,} eligible buyers", flush=True)
    return pairs, truth, columns


def score(model, df, truth, columns, trees):
    predictions = model.predict_proba(df[columns], num_iteration=trees)[:, 1]
    return ranking_metrics(df, predictions, truth)["MAP"].reindex(truth.index, fill_value=0)


def run(args):
    train_weeks, val_week, _ = window(args.week, args.train_weeks)
    tx = load_transactions()
    train = pd.concat([load_week(w, tx, True, args.seed)[0] for w in train_weeks], ignore_index=True)
    val, val_truth, columns = load_week(val_week, tx, False, args.seed)
    test, truth, _ = load_week(args.week, tx, False, args.seed)
    del tx
    results = {}
    scores = pd.DataFrame(index=truth.index.rename("customer_id"))
    for weight, cols in columns.items():
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(
            n_estimators=max(args.trees), random_state=args.seed, n_jobs=args.threads)))
        model.fit(train[cols], train["label"], categorical_feature=[c for c in cols if c.startswith("a_")])
        val_map = {n: score(model, val, val_truth, cols, n).mean() for n in args.trees}
        trees = max(val_map, key=val_map.get)
        scores[str(weight)] = score(model, test, truth, cols, trees)
        results[str(weight)] = {"trees": trees, "val_map": val_map[trees],
                                "test_map": scores[str(weight)].mean()}
        print(f"{args.week} age weight {weight:.2f}: {results[str(weight)]}", flush=True)
    chosen = max(results, key=lambda w: results[w]["val_map"])
    scores["tuned"] = scores[chosen]
    out = args.output / f"{args.week}_s{args.seed}"
    scores.to_parquet(out.with_suffix(".parquet"))
    summary = {"test_week": args.week, "training_weeks": train_weeks, "validation_week": val_week,
               "seed": args.seed, "n_buyers": len(scores), "chosen_age_weight": float(chosen), "models": results}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True)
    parser.add_argument("--train-weeks", type=int, default=4)
    parser.add_argument("--trees", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
