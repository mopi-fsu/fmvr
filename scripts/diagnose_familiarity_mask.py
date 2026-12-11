"""Reproduce H&M fits and audit the photo mask, discovery, and tree attributions."""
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
from hmrec.data import load_articles, load_customers, load_transactions, make_split
from test_familiarity_routing import check_target_familiarity, familiarity, model_inputs
from test_visgate_on_backbone import TREE_GRID

ARMS = ("global_text", "global_multimodal", "masked_photo", "scoring_only_mask")
NEW = SEGMENTS[2]
K = 12


def segment_labels(pairs):
    exact, same_family = familiarity(pairs)
    return np.select([exact, same_family], SEGMENTS[:2], default=NEW)


def cosine_distribution(pairs):
    data = pd.DataFrame({"segment": segment_labels(pairs), "purchased": pairs["label"],
                         "personal_image_cosine": pairs["global_image_avp_sim_p"]})
    records = []
    for (segment, label), group in data.groupby(["segment", "purchased"]):
        v = group["personal_image_cosine"].dropna()
        records.append({"segment": segment, "purchased": int(label), "pairs": len(group),
                        "observed_cosines": len(v), "median_cosine": float(v.median()),
                        "p90_cosine": float(v.quantile(.9)), "fraction_cosine_ge_0_9": float(v.ge(.9).mean())})
    return records


def audit_pairs(test, n=1200):
    """Pair retrieved purchases with non-purchases of equal familiarity for the same buyer."""
    rng = np.random.default_rng(611)
    records = []
    for segment, block in test[["uid", "label"]].assign(segment=segment_labels(test)).groupby("segment"):
        positive = block.loc[block["label"].eq(1)]
        if len(positive) > n:
            positive = positive.iloc[rng.choice(len(positive), n, replace=False)]
        negatives = block.loc[block["label"].eq(0) & block["uid"].isin(positive["uid"])]
        groups = negatives.groupby("uid").indices
        for idx, uid in positive["uid"].items():
            if uid in groups:
                neg_idx = negatives.index[rng.choice(groups[uid])]
                records.append((segment, idx, neg_idx))
    return pd.DataFrame(records, columns=["segment", "purchase", "nonpurchase"])


def explain(model, x, columns, trees, audit):
    """Sum feature-wise TreeSHAP within blocks on paired raw-margin differences."""
    idx = np.r_[audit["purchase"].to_numpy(), audit["nonpurchase"].to_numpy()]
    inputs = x.loc[idx]
    c = model.booster_.predict(inputs, pred_contrib=True, num_iteration=trees)
    raw = model.booster_.predict(inputs, raw_score=True, num_iteration=trees)
    if not np.allclose(c.sum(axis=1), raw, atol=1e-7):
        raise ValueError("TreeSHAP did not reconcile with the raw score")
    margins = c[:len(audit), :-1] - c[len(audit):, :-1]
    block = np.array(["photo" if name.startswith("global_image_") else
                      "text" if name.startswith("global_text_") else "behavioral_catalog" for name in columns])
    records = []
    for segment, rows in audit.groupby("segment"):
        for kind in ("behavioral_catalog", "text", "photo"):
            values = margins[rows.index][:, block == kind].sum(axis=1)
            records.append({"segment": segment, "block": kind, "pairs": len(values),
                            "mean_margin": float(values.mean()), "mean_absolute_margin": float(np.abs(values).mean())})
    return records


def split_audit(model, columns, trees):
    dump = model.booster_.dump_model(num_iteration=trees)
    counts = np.zeros(len(columns), dtype=int)
    gain = np.zeros(len(columns), dtype=float)
    numeric = []
    for entry in dump["tree_info"]:
        stack = [entry["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_feature" not in node:
                continue
            j = node["split_feature"]
            counts[j] += 1
            gain[j] += node["split_gain"]
            if columns[j] == "global_image_avp_sim_p" and node["decision_type"] == "<=":
                numeric.append(float(node["threshold"]))
            stack.extend([node["left_child"], node["right_child"]])
    photo = np.array([c.startswith("global_image_") for c in columns])
    return {"photo_split_share": float(counts[photo].sum() / counts.sum()),
            "photo_gain_share": float(gain[photo].sum() / gain.sum()),
            "personal_cosine_splits": len(numeric), "personal_cosine_splits_ge_0_9": sum(t >= .9 for t in numeric)}


def popularity_unexpected(test):
    """Mark retrieved positives outside each buyer's pre-cutoff popularity top 12."""
    ranked = test[["uid", "iid", "label", "i_pop_1w"]].sort_values(
        ["uid", "i_pop_1w", "iid"], ascending=[True, False, True], kind="stable")
    rank = ranked.groupby("uid", sort=False).cumcount() + 1
    return rank.loc[ranked["label"].eq(1)].sort_index().gt(K)


def score(test, pred, target, counts, catalog, unexpected):
    ranks = []
    ap = diagnostic_scores(test, pred, target, counts, catalog, ranks)
    rank = ranks[0]
    if not rank.index.equals(unexpected.index):
        raise ValueError("Popularity reference and model ranked different positives")
    positive = test.loc[rank.index, ["customer_id", "iid"]]
    keys = pd.MultiIndex.from_arrays([positive["customer_id"], catalog[positive["iid"].to_numpy()]])
    new = target.reindex(keys).eq(NEW).to_numpy()
    marked = positive.loc[rank.le(K).to_numpy() & unexpected.to_numpy() & new]
    found = marked.groupby("customer_id").size().reindex(counts.index, fill_value=0)
    r = pd.DataFrame(index=counts.index)
    r["map12"] = ap.filter(like="contribution_").sum(axis=1)
    for segment in SEGMENTS:
        r[f"ap_{segment}"] = ap[f"ap_{segment}"]
    r["new_family_hit_rate12"] = ap[f"ap_{NEW}"].gt(0).where(counts[NEW].gt(0))
    r["unexpected_precision12"] = found / K
    r["unexpected_hit_rate12"] = found.gt(0)
    return r


def run(week, seed, threads, reference, routing, output):
    key = f"{week}_s{seed}"
    ref = json.loads((reference / f"{key}.json").read_text())
    mask = json.loads((routing / f"{key}.json").read_text())
    archived = pd.read_parquet(routing / f"{key}.parquet").sort_index()
    if ref["test_week"] != week or ref["seed"] != seed or ref["sample"] != 1:
        raise ValueError("Expected an archived full ranking fold")
    if mask["week"] != week or mask["seed"] != seed or mask["buyers"] != len(archived):
        raise ValueError("Expected matching mask results")
    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)
    frames = []
    for w in ref["train_weeks"]:
        pairs = read_nonvisual_pairs(w, selected, training=True, seed=seed)
        frames.append(with_global_multimodal(make_split(w, tx=tx), pairs))
        print(f"{w}: {len(pairs):,} training pairs", flush=True)
    train = pd.concat(frames, ignore_index=True)
    del frames, pairs
    photos = [c for c in train if c.startswith("global_image_")]
    base = [c for c in train if c not in ID_COLS and c not in photos]
    cosine = cosine_distribution(train)
    fits = {}
    for arm in ARMS[:3]:
        x = (model_inputs(train, base, photos, arm) if arm == "masked_photo"
             else train[base if arm == "global_text" else base + photos])
        trees = (mask["settings"][arm]["trees"] if arm == "masked_photo"
                 else ref["models"][arm]["trees"])
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=max(TREE_GRID), random_state=seed,
                                                      n_jobs=threads)))
        model.fit(x, train["label"], categorical_feature=[c for c in x if c.startswith("a_")])
        fits[arm] = model, trees
        print(f"Fitted {arm} with its archived {trees}-tree evaluation checkpoint", flush=True)
    del train, x

    pairs = read_nonvisual_pairs(week, selected, training=False, seed=seed)
    pairs["customer_id"] = customers.take(pairs["uid"].to_numpy())
    split = make_split(week, tx=tx)
    test = with_global_multimodal(split, pairs)
    catalog = split.item_ids
    if len(test) != mask["candidates"] or int(test["label"].sum()) != mask["candidate_positives"]:
        raise ValueError("Test candidate pool differs from the archived experiment")
    del split, pairs
    target = classify_targets(tx, week, load_articles().set_index("article_id")["product_code"])
    del tx
    check_target_familiarity(test, target, catalog)
    counts = archived[[f"n_target_{s}" for s in SEGMENTS]].set_axis(SEGMENTS, axis=1)
    if not target.groupby(level="customer_id").size().reindex(counts.index).eq(counts.sum(axis=1)).all():
        raise ValueError("Test purchase denominators differ")
    audit = audit_pairs(test)
    unexpected = popularity_unexpected(test)
    print(f"{week}: {len(test):,} candidates and {len(audit):,} paired explanations", flush=True)
    results, attributions, splits = [], [], []
    for arm in ARMS:
        trained_arm = "global_multimodal" if arm == "scoring_only_mask" else arm
        model, trees = fits[trained_arm]
        x = (model_inputs(test, base, photos, "masked_photo") if arm in ("masked_photo", "scoring_only_mask")
             else test[base if arm == "global_text" else base + photos])
        p = model.predict_proba(x, num_iteration=trees)[:, 1]
        scored = score(test, p, target, counts, catalog, unexpected)
        results.append(scored.add_prefix(arm + "_"))
        if arm != "scoring_only_mask":
            expected = archived[[f"{arm}_contribution_{s}" for s in SEGMENTS]].sum(axis=1)
            if not np.allclose(scored["map12"], expected, atol=1e-10, rtol=0):
                raise ValueError(f"{arm} buyer-level MAP@12 does not reproduce the archive")
            cols = list(x.columns)
            attributions.extend({"arm": arm, **r} for r in explain(model, x, cols, trees, audit))
            splits.append({"arm": arm, **split_audit(model, cols, trees)})
        print(f"{arm}: {scored['map12'].mean():.8f} MAP@12", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / key
    pd.concat(results, axis=1).to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps({"week": week, "seed": seed, "buyers": len(counts),
        "tree_shap": attributions, "splits": splits, "training_cosines": cosine}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--week", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--threads", type=int, default=12)
    for name in ("reference", "routing", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    run(a.week, a.seed, a.threads, a.reference, a.routing, a.output)
