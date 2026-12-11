"""Refit LightGBM M1 on equal-budget retrieval pools and measure ranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from diagnose_visual_discovery import SEGMENTS, classify_targets, diagnostic_scores
from hmrec.backbone import with_global_multimodal
from hmrec.classifiers import ID_COLS, LGB_PARAMS, NEG_RATE
from hmrec.data import load_articles, load_customers, load_transactions, make_split
from hmrec.evaluate import ranking_metrics
from test_familiarity_routing import check_target_familiarity, model_inputs
from test_visgate_on_backbone import TREE_GRID, true_counts
from tune_retrieval_budget import cache_path

ARMS = {"baseline": 1, "revised": 2}


def make_week(week, tx, customers, seed, pools, training=False, arms=ARMS):
    file = pq.ParquetFile(cache_path(week))
    with np.load(pools / f"{week}.npz") as masks:
        membership = np.zeros(file.metadata.num_rows, dtype=np.uint8)
        for name, bit in arms.items():
            selected = masks[name]
            if selected.shape != membership.shape:
                raise ValueError(f"Pool and cache lengths differ for {week}")
            membership[selected] |= bit
    cols = [c for c in file.schema.names if not c.startswith(("rank_avp_", "score_avp_", "avp_"))
            and c not in {"customer_id", "article_id", "week", "age_group"}]
    base_ranks = [c for c in cols if c.startswith("rank_")]
    rng = np.random.default_rng(seed)
    frames, flags = [], []
    start = 0
    for batch in file.iter_batches(columns=cols):
        part = membership[start:start + batch.num_rows]
        start += batch.num_rows
        rows = batch.to_pandas()
        keep = part > 0
        if training:
            keep &= rows["label"].eq(1).to_numpy() | (rng.random(len(part)) < NEG_RATE)
        frame = rows.loc[keep].copy()
        frame["n_sources"] = frame[base_ranks].notna().sum(axis=1).astype(np.int8)
        frames.append(frame)
        flags.append(part[keep])
    pairs = pd.concat(frames, ignore_index=True)
    del frames
    flags = np.concatenate(flags)
    if not training:
        pairs["customer_id"] = customers.take(pairs["uid"].to_numpy())
        audit = pd.read_csv(pools / f"{week}_retrieval.csv").iloc[0]
        hit_columns = {"baseline": "base_hits"}
        for name, bit in arms.items():
            keep = (flags & bit) > 0
            hit_column = hit_columns.get(name, f"{name}_hits")
            if keep.sum() != audit["candidates"] or pairs.loc[keep, "label"].sum() != audit[hit_column]:
                raise ValueError(f"Candidate selection and cache labels differ for {week}")
    split = make_split(week, tx=tx)
    data = with_global_multimodal(split, pairs)
    sizes = ", ".join(f"{name} {((flags & bit) > 0).sum():,}" for name, bit in arms.items())
    print(f"{week}: {len(data):,} shared rows, {sizes}", flush=True)
    return data, flags, split.item_ids


def mask_inputs(frame):
    photos = [c for c in frame if c.startswith("global_image_")]
    base = [c for c in frame if c not in ID_COLS and c not in photos]
    return model_inputs(frame, base, photos, "masked_photo")


def make_prepared_week(week, tx, customers, seed, pools, training=False, arms=ARMS):
    """Read shared cutoff-safe Stage 2 features, with paired negative subsampling."""
    file = pq.ParquetFile(pools / f"{week}.parquet")
    rng = np.random.default_rng(seed)
    frames = []
    for batch in file.iter_batches():
        rows = batch.to_pandas()
        if training:
            rows = rows.loc[rows["label"].eq(1) | (rng.random(len(rows)) < NEG_RATE)]
        frames.append(rows)
    data = pd.concat(frames, ignore_index=True)
    del frames
    bits = data.pop("arm_bits").to_numpy()
    articles = None
    if not training:
        data["customer_id"] = customers.take(data["uid"].to_numpy())
        audit = pd.read_csv(pools / f"{week}_retrieval.csv").iloc[0]
        for name, bit in arms.items():
            keep = (bits & bit) > 0
            if keep.sum() != audit[f"{name}_candidates"] or data.loc[keep, "label"].sum() != audit[f"{name}_hits"]:
                raise ValueError(f"Prepared rows do not agree with the candidate audit for {week}")
        articles = np.sort(tx.loc[tx["t_dat"].lt(pd.Timestamp(week)), "article_id"].unique())
    print(f"{week}: loaded {len(data):,} shared prepared rows", flush=True)
    return data, bits, articles


def run(args, arms=ARMS, track_pairs=False, load_week=make_week):
    pa.set_cpu_count(args.threads)
    key = f"{args.week}_s{args.seed}"
    fold = json.loads((args.reference / f"{key}.json").read_text())
    policy = json.loads((args.pools / "policy.json").read_text())
    if (fold["test_week"] != args.week or fold["seed"] != args.seed or fold["sample"] != 1
            or not max(policy["tuning_weeks"]) <= fold["val_week"] < args.week):
        raise ValueError("Expected a full fold with retrieval weights set before the test week")
    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    weeks = [load_week(week, tx, customers, args.seed, args.pools, training=True, arms=arms)[:2]
             for week in fold["train_weeks"]]
    train = pd.concat([frame for frame, flags in weeks], ignore_index=True)
    membership = np.concatenate([flags for frame, flags in weeks])
    del weeks
    models = {}
    for name, bit in arms.items():
        rows = train.loc[(membership & bit) > 0]
        x = mask_inputs(rows)
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=max(TREE_GRID),
                                                      random_state=args.seed, n_jobs=args.threads)))
        model.fit(x, rows["label"], categorical_feature=[c for c in x if c.startswith("a_")])
        models[name] = model
        del rows, x
        print(f"Trained {name}", flush=True)
    del train, membership

    val, flags, _ = load_week(fold["val_week"], tx, customers, args.seed, args.pools, arms=arms)
    val_truth = true_counts(tx, fold["val_week"])
    settings = {}
    for name, bit in arms.items():
        rows = val.loc[(flags & bit) > 0]
        x = mask_inputs(rows)
        scores = {}
        for count in TREE_GRID:
            pred = models[name].predict_proba(x, num_iteration=count)[:, 1]
            scores[count] = float(ranking_metrics(rows, pred, val_truth)["MAP"]
                                  .reindex(val_truth.index, fill_value=0).mean())
        best = max(scores, key=scores.get)
        settings[name] = {"trees": best, "validation_map12": scores}
        print(f"{name}: selected {best} trees", flush=True)
        del x, rows
    del val, flags

    test, flags, articles = load_week(args.week, tx, customers, args.seed, args.pools, arms=arms)
    target = classify_targets(tx, args.week, load_articles().set_index("article_id")["product_code"])
    del tx
    counts = target.groupby(["customer_id", target.rename("segment")]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SEGMENTS, fill_value=0)
    check_target_familiarity(test, target, articles)
    truth = counts.sum(axis=1)
    output = counts.add_prefix("target_")
    positive_ranks = test.loc[test["label"].eq(1), ["uid", "iid", "pair_prod_n_bought"]].copy() if track_pairs else None
    for name, bit in arms.items():
        rows = test.loc[(flags & bit) > 0]
        start = perf_counter()
        pred = models[name].predict_proba(mask_inputs(rows), num_iteration=settings[name]["trees"])[:, 1]
        settings[name]["test_scoring_seconds"] = perf_counter() - start
        settings[name]["test_scored_candidates"] = len(rows)
        metrics = ranking_metrics(rows, pred, truth).reindex(truth.index, fill_value=0)
        pair_ranks = [] if track_pairs else None
        parts = diagnostic_scores(rows, pred, target, counts, articles, pair_ranks)
        if not np.allclose(parts.filter(like="contribution_").sum(axis=1), metrics["MAP"]):
            raise ValueError("Purchase-mode contributions do not reconcile with overall MAP@12")
        output = output.join(metrics.add_prefix(f"{name}_")).join(parts.add_prefix(f"{name}_"))
        if positive_ranks is not None:
            positive_ranks[f"{name}_rank"] = pair_ranks[0].astype("Int16")
            per_buyer = output[f"{name}_ap_{SEGMENTS[-1]}"]
            output[f"{name}_unfamiliar_HR"] = per_buyer.gt(0).astype(float).where(per_buyer.notna())
        settings[name]["metrics"] = metrics.mean().to_dict()
        print(f"{name}: test MAP@12 {metrics['MAP'].mean():.8f}", flush=True)
        del rows
    args.output.mkdir(parents=True, exist_ok=True)
    if positive_ranks is not None:
        positive_ranks = positive_ranks.assign(unfamiliar=positive_ranks.pop("pair_prod_n_bought").eq(0))
        positive_ranks.to_parquet(args.output / f"{key}_positive_ranks.parquet", index=False)
    output.to_parquet(args.output / f"{key}.parquet")
    (args.output / f"{key}.json").write_text(json.dumps({"fold": fold["train_weeks"],
        "week": args.week, "seed": args.seed, "validation": fold["val_week"], "buyers": len(counts),
        "policy": policy["policy"], "settings": settings}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=12)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--fixed-unfamiliar", action="store_true",
                            help="Compare fixed familiar slots and save retrieved purchase ranks")
    experiment.add_argument("--expanded-exploration", action="store_true",
                            help="Compare prepared 170/250 candidate and exploration pools")
    experiment.add_argument("--hybrid-exploration", action="store_true",
                            help="Compare 250-item pools that share the tuned multi-source core")
    for directory in ("pools", "reference", "output"):
        parser.add_argument(f"--{directory}", type=Path, required=True)
    args = parser.parse_args()
    if args.fixed_unfamiliar:
        from select_unfamiliar_slots import METHODS

        run(args, arms={name: 1 << j for j, name in enumerate(METHODS)}, track_pairs=True)
    elif args.expanded_exploration:
        from prepare_expanded_exploration import ARMS as EXPANDED_ARMS

        run(args, arms=EXPANDED_ARMS, track_pairs=True, load_week=make_prepared_week)
    elif args.hybrid_exploration:
        from prepare_expanded_exploration import HYBRID_ARMS

        run(args, arms=HYBRID_ARMS, track_pairs=True, load_week=make_prepared_week)
    else:
        run(args)
