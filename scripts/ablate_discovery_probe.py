"""Retrain the matched photo ranker after removing a concept or a control axis."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, SEGMENTS, classify_targets, diagnostic_scores
from hmrec.avp import AVP, EMB_DIR, _unit
from hmrec.backbone import read_nonvisual_pairs
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import load_articles, load_customers, load_transactions, make_split


def choose_control(axis, concepts, seed):
    """Sample an orthogonal direction with matched mean-squared projection."""
    rng = np.random.default_rng(7300 + seed)
    images = _unit(np.load(EMB_DIR / "fashionclip.npy")).astype(np.float64)
    moment = images.T @ images / len(images)
    basis = np.linalg.qr(concepts.T)[0]
    projector = np.eye(len(axis)) - basis @ basis.T
    moment_orthogonal = projector @ moment @ projector
    eig, vectors = np.linalg.eigh(moment_orthogonal)
    target = axis @ moment @ axis
    high_choices = np.flatnonzero(eig > target)
    if len(high_choices) == 0:
        high_choices = np.array([len(eig) - 1])
    high = vectors[:, rng.choice(high_choices)]
    high_power = high @ moment @ high
    low = projector @ rng.standard_normal(len(axis))
    low -= high * (high @ low)
    low /= np.linalg.norm(low)
    low_power = low @ moment @ low
    if low_power > target:
        candidates = vectors[:, eig < target].T
        candidates = candidates[np.linalg.norm(candidates @ basis, axis=1) < 1e-6]
        low = candidates[rng.integers(len(candidates))]
        low_power = low @ moment @ low
    alpha = np.clip((target - low_power) / (high_power - low_power), 0, 1)
    control = np.sqrt(alpha) * high + np.sqrt(1 - alpha) * low
    return control.astype(np.float32), {"concept_rms": float(np.sqrt(target)),
                                       "control_rms": float(np.sqrt(control @ moment @ control))}


def week_features(week, tx, selected, customers, seed, training, directions):
    pairs = read_nonvisual_pairs(week, selected, training=training, seed=seed)
    if not training:
        pairs["customer_id"] = customers.take(pairs["uid"].to_numpy())
    split = make_split(week, tx=tx)
    users = np.unique(pairs["uid"].to_numpy())
    model = AVP(split, users, emb="fashionclip_text")
    text = model.ranker_features(pairs, "global_text", age_conditioned=False)
    del model
    images = {}
    for name, direction in directions.items():
        model = AVP(split, users, remove_direction=direction)
        images[name] = model.ranker_features(pairs, "global_image", age_conditioned=False)
        del model
    return pd.concat([pairs, text], axis=1), images, split.item_ids


def run(week, seed, threads, reference, original, axes, axis_name, output):
    key = f"{week}_s{seed}"
    meta = json.loads((reference / f"{key}.json").read_text())
    archive = pd.read_parquet(original / f"{key}.parquet")
    file = np.load(axes)
    vector = file["directions"][list(file["names"]).index(axis_name)]
    control, rms = choose_control(vector, file["directions"][:2], seed)
    directions = {"concept_removed": vector, "control_removed": control}
    print(f"{axis_name}: {rms}", flush=True)
    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)
    train_base, image_folds = [], {k: [] for k in directions}
    for w in meta["train_weeks"]:
        base, images, _ = week_features(w, tx, selected, customers, seed, True, directions)
        print(f"{w}: {len(base):,} training pairs", flush=True)
        train_base.append(base)
        for name, values in images.items():
            image_folds[name].append(values)
    train_base = pd.concat(train_base, ignore_index=True)
    test_base, test_images, item_ids = week_features(week, tx, selected, customers, seed, False, directions)
    target = classify_targets(tx, week, load_articles().set_index("article_id")["product_code"])
    del tx
    counts = archive[[f"n_target_{s}" for s in SEGMENTS]].set_axis(SEGMENTS, axis=1)
    if not target.index.get_level_values("customer_id").unique().isin(counts.index).all():
        raise ValueError("Archive customer coverage differs from current targets")
    result = archive.copy()
    print(f"{week}: {len(test_base):,} candidate pairs", flush=True)
    for name, groups in image_folds.items():
        train = pd.concat([train_base, pd.concat(groups, ignore_index=True)], axis=1)
        cols = [c for c in train if c not in ID_COLS]
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=400, random_state=seed, n_jobs=threads)))
        model.fit(train[cols], train["label"], categorical_feature=[c for c in cols if c.startswith("a_")])
        del train
        test = pd.concat([test_base, test_images[name]], axis=1)
        predictions = model.predict_proba(test[cols], num_iteration=meta["models"][ARMS[1]]["trees"])[:, 1]
        scores = diagnostic_scores(test, predictions, target, counts, item_ids)
        result = result.join(scores.add_prefix(name + "_"))
        del test
        print(f"{week}: {name} MAP@12 {scores.filter(like='contribution').sum(axis=1).mean():.8f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output / f"{key}.parquet")
    (output / f"{key}.json").write_text(json.dumps({"axis": axis_name, "seed": seed, "week": week, **rms}) + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--week", required=True)
    args.add_argument("--seed", type=int, required=True)
    args.add_argument("--threads", type=int, default=12)
    for arg in ("reference", "original", "axes", "output"):
        args.add_argument("--" + arg, type=Path, required=True)
    args.add_argument("--axis", choices=("lightness", "pattern"), required=True)
    a = args.parse_args()
    run(a.week, a.seed, a.threads, a.reference, a.original, a.axes, a.axis, a.output)
