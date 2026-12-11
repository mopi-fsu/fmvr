"""Compare candidate-level familiarity masks on the fixed H&M ranking backbone."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from diagnose_visual_discovery import SEGMENTS, classify_targets, diagnostic_scores
from hmrec.backbone import read_nonvisual_pairs, with_global_multimodal
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import TARGET_DAYS, load_articles, load_customers, load_transactions, make_split
from hmrec.evaluate import ranking_metrics
from test_visgate_on_backbone import FEATURE, TREE_GRID, align_scores, true_counts

ARMS = ("global_visgate", "ungated_hybrid", "masked_photo", "routed_hybrid")


def familiarity(pairs):
    """Determine purchase familiarity from the original pre-cutoff history features."""
    exact = pairs["pair_n_bought"].gt(0).to_numpy()
    familiar = pairs["pair_prod_n_bought"].gt(0).to_numpy()
    if (exact & ~familiar).any():
        raise ValueError("An exact repeat must belong to a familiar product family")
    return exact, familiar


def model_inputs(pairs, columns, photos, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown routing arm {arm}")
    use_photos = arm != "global_visgate"
    use_visgate = arm != "masked_photo"
    keep = columns + (photos if use_photos else []) + ([FEATURE] if use_visgate else [])
    x = pairs[keep].copy(deep=False)
    if arm in ("masked_photo", "routed_hybrid"):
        exact, familiar = familiarity(pairs)
        for col in photos:
            x[col] = x[col].where(~exact)
        if use_visgate:
            x[FEATURE] = x[FEATURE].where(familiar)
    return x


def make_week(week, tx, customer_ids, selected, seed, training, frozen):
    pairs = read_nonvisual_pairs(week, selected, training=training, seed=seed)
    cached = pd.read_parquet(frozen / f"{week}_s{seed}_scores.parquet")
    values = align_scores(pairs, cached, training=training)
    del cached
    if not training:
        pairs["customer_id"] = customer_ids.take(pairs["uid"].to_numpy())
    split = make_split(week, tx=tx)
    features = with_global_multimodal(split, pairs)
    features[FEATURE] = values
    print(f"{week}: {len(features):,} aligned pairs", flush=True)
    return features, split.item_ids


def check_target_familiarity(test, target, article_ids):
    positive = test.loc[test["label"].eq(1)]
    exact, familiar = familiarity(positive)
    keys = pd.MultiIndex.from_arrays([positive["customer_id"], article_ids[positive["iid"].to_numpy()]])
    labels = np.select([exact, familiar], SEGMENTS[:2], default=SEGMENTS[2])
    if not np.array_equal(target.reindex(keys).to_numpy(), labels):
        raise ValueError("Candidate and transaction-history familiarity labels disagree")


def fit_models(train, base, photos, seed, threads):
    models = {}
    for arm in ARMS:
        x = model_inputs(train, base, photos, arm)
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=max(TREE_GRID),
                                                      random_state=seed, n_jobs=threads)))
        model.fit(x, train["label"], categorical_feature=[c for c in x if c.startswith("a_")])
        models[arm] = model
        print(f"Trained {arm}", flush=True)
    return models


def choose_trees(models, validation, truth, base, photos):
    settings = {}
    for arm, model in models.items():
        x = model_inputs(validation, base, photos, arm)
        scores = {}
        for trees in TREE_GRID:
            p = model.predict_proba(x, num_iteration=trees)[:, 1]
            scores[trees] = float(ranking_metrics(validation, p, truth)["MAP"]
                                  .reindex(truth.index, fill_value=0).mean())
        best = max(scores, key=scores.get)
        settings[arm] = {"trees": best, "validation_map12": scores}
        print(f"{arm}: chose {best} trees on validation", flush=True)
    return settings


def run(week, seed, threads, frozen, reference, original, output):
    key = f"{week}_s{seed}"
    ref = json.loads((reference / f"{key}.json").read_text())
    frozen_meta = json.loads((frozen / f"s{seed}_settings.json").read_text())
    weeks = [*ref["train_weeks"], ref["val_week"], week]
    cutoff = pd.Timestamp(frozen_meta["validation"])
    if (ref["test_week"] != week or ref["sample"] != 1 or ref["seed"] != seed
            or frozen_meta["seed"] != seed or frozen_meta["train_users"] != 0
            or frozen_meta["export_weeks"] != weeks
            or cutoff + pd.Timedelta(days=TARGET_DAYS) > pd.Timestamp(weeks[0])):
        raise ValueError("Frozen score metadata does not match the full chronological fold")
    archive = pd.read_parquet(original / f"{key}.parquet").sort_index()
    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)

    train = pd.concat([make_week(w, tx, customers, selected, seed, True, frozen)[0]
                       for w in ref["train_weeks"]], ignore_index=True)
    photos = [c for c in train if c.startswith("global_image_")]
    base = [c for c in train if c not in ID_COLS and c not in photos and c != FEATURE]
    models = fit_models(train, base, photos, seed, threads)
    del train

    val, _ = make_week(ref["val_week"], tx, customers, selected, seed, False, frozen)
    settings = choose_trees(models, val, true_counts(tx, ref["val_week"]), base, photos)
    del val
    test, catalog = make_week(week, tx, customers, selected, seed, False, frozen)
    target = classify_targets(tx, week, load_articles().set_index("article_id")["product_code"])
    del tx
    check_target_familiarity(test, target, catalog)
    counts = archive[[f"n_target_{s}" for s in SEGMENTS]].set_axis(SEGMENTS, axis=1)
    expected = target.groupby(level="customer_id").size()
    if len(expected) != len(counts) or not expected.reindex(counts.index).eq(counts.sum(axis=1)).all():
        raise ValueError("Held-out purchase denominators disagree with the archived comparison")
    for arm, model in models.items():
        x = model_inputs(test, base, photos, arm)
        pred = model.predict_proba(x, num_iteration=settings[arm]["trees"])[:, 1]
        parts = diagnostic_scores(test, pred, target, counts, catalog)
        scores = ranking_metrics(test, pred, counts.sum(axis=1)).reindex(counts.index, fill_value=0)
        if not np.allclose(parts.filter(like="contribution_").sum(axis=1), scores["MAP"]):
            raise ValueError(f"{arm} AP does not reconcile")
        archive = archive.join(parts.add_prefix(f"{arm}_")).join(scores.add_prefix(f"{arm}_"))
        settings[arm]["test_metrics"] = scores.mean().to_dict()
        print(f"{arm}: MAP@12 {scores['MAP'].mean():.8f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / key
    archive.to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps({
        "week": week, "seed": seed, "buyers": len(counts), "candidates": len(test),
        "candidate_positives": int(test["label"].sum()), "settings": settings,
        "visgate_validation_week": frozen_meta["validation"], "visgate_epoch": frozen_meta["best_epoch"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--week", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, default=12)
    for name in ("frozen", "reference", "original", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    run(args.week, args.seed, args.threads, args.frozen, args.reference, args.original, args.output)
