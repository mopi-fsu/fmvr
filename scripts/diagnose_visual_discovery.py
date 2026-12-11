"""Decompose the matched photo lift into repeats, variants, and new product families."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from test_age_visual_prior import ROOT, VARIANTS
from hmrec.backbone import read_nonvisual_pairs, with_global_multimodal
from hmrec.classifiers import ID_COLS, LGB_PARAMS
from hmrec.data import TARGET_DAYS, load_articles, load_customers, load_transactions, make_split

SEGMENTS = ("exact_repeat", "familiar_product_variant", "new_product_family")
ARMS = ("global_text", "global_multimodal")


def classify_targets(tx, cutoff, product):
    """Label distinct purchases against each customer's strictly pre-cutoff history."""
    keys = ["customer_id", "article_id"]
    dates = tx["t_dat"]
    day = pd.Timestamp(cutoff)
    target = tx.loc[dates.ge(day) & dates.lt(day + pd.Timedelta(days=TARGET_DAYS)), keys].drop_duplicates()
    earlier = tx.loc[dates.lt(day) & tx["customer_id"].isin(target["customer_id"].unique()), keys].drop_duplicates()
    target_idx = pd.MultiIndex.from_frame(target[keys])
    exact = target_idx.isin(pd.MultiIndex.from_frame(earlier[keys]))

    earlier["product_code"] = earlier["article_id"].map(product)
    target["product_code"] = target["article_id"].map(product)
    if target["product_code"].isna().any() or earlier["product_code"].isna().any():
        raise ValueError("Missing product codes in the target buyers' histories")
    product_keys = ["customer_id", "product_code"]
    familiar = pd.MultiIndex.from_frame(target[product_keys]).isin(
        pd.MultiIndex.from_frame(earlier[product_keys].drop_duplicates()))
    target["segment"] = np.select([exact, familiar], SEGMENTS[:2], default=SEGMENTS[2])
    return target.set_index(keys)["segment"]


def pool_coverage(test, target, item_ids):
    positives = test.loc[test["label"].eq(1), ["customer_id", "iid"]]
    hits = pd.MultiIndex.from_arrays([positives["customer_id"], item_ids[positives["iid"].to_numpy()]])
    if not hits.is_unique or not hits.isin(target.index).all():
        raise ValueError("Cached positive candidates do not match the target transactions")
    return target.loc[hits].value_counts().reindex(SEGMENTS, fill_value=0)


def diagnostic_scores(test, predictions, target, counts, item_ids, pair_ranks=None):
    """Score fixed ranks and assign each AP term to the segment of its hit."""
    ranked = test[["customer_id", "iid", "label"]].assign(score=predictions)
    ranked = ranked.sort_values(["customer_id", "score"], ascending=[True, False], kind="stable")
    ranked["rank"] = ranked.groupby("customer_id", sort=False).cumcount() + 1
    if pair_ranks is not None:
        pair_ranks.append(ranked.loc[ranked["label"].eq(1), "rank"].sort_index())
    hits = ranked.loc[ranked["rank"].le(12) & ranked["label"].eq(1)].copy()
    keys = pd.MultiIndex.from_arrays([hits["customer_id"], item_ids[hits["iid"].to_numpy()]])
    hits["segment"] = target.reindex(keys).to_numpy()
    if hits["segment"].isna().any():
        raise ValueError("A top-12 hit is missing from the target segments")
    by_customer = hits.groupby("customer_id", sort=False)
    by_segment = hits.groupby(["customer_id", "segment"], sort=False)
    hits["all_precision"] = (by_customer.cumcount() + 1) / hits["rank"]
    hits["segment_precision"] = (by_segment.cumcount() + 1) / hits["rank"]
    parts = hits.groupby(["customer_id", "segment"])[["all_precision", "segment_precision"]].sum()
    all_denominator = counts.sum(axis=1).clip(upper=12)
    scores = pd.DataFrame(index=counts.index)
    for segment in SEGMENTS:
        values = (parts.xs(segment, level="segment").reindex(counts.index, fill_value=0)
                  if segment in parts.index.get_level_values("segment")
                  else pd.DataFrame(0.0, index=counts.index, columns=parts.columns))
        scores[f"contribution_{segment}"] = values["all_precision"] / all_denominator
        segment_denominator = counts[segment].clip(upper=12).replace(0, np.nan)
        scores[f"ap_{segment}"] = values["segment_precision"] / segment_denominator
    return scores


def run(week, seed, threads, reference, output, save_pair_ranks=False):
    meta = json.loads((reference / f"{week}_s{seed}.json").read_text())
    if meta["sample"] != 1 or meta["test_week"] != week or meta["seed"] != seed:
        raise ValueError("Expected an exact full-data factorial reference")
    reference_scores = pd.read_parquet(reference / f"{week}_s{seed}.parquet",
                                       columns=[*ARMS, "history"])
    tx = load_transactions()
    target = classify_targets(tx, week, load_articles().set_index("article_id")["product_code"])
    counts = target.groupby(["customer_id", target.rename("segment")]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=SEGMENTS, fill_value=0)
    counts.index = counts.index.astype(reference_scores.index.dtype)
    pd.testing.assert_index_equal(reference_scores.index.sort_values(), counts.index.sort_values())
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)
    train_frames = []
    for w in meta["train_weeks"]:
        pairs = read_nonvisual_pairs(w, selected, training=True, seed=seed)
        train_frames.append(with_global_multimodal(make_split(w, tx=tx), pairs))
        print(f"{w}: {len(pairs):,} training pairs", flush=True)
    train = pd.concat(train_frames, ignore_index=True)
    del train_frames, pairs

    split = make_split(week, tx=tx)
    del tx
    pairs = read_nonvisual_pairs(week, selected, training=False, seed=seed)
    pairs["customer_id"] = customers.take(pairs["uid"].to_numpy())
    test = with_global_multimodal(split, pairs)
    item_ids = split.item_ids
    del pairs, split
    print(f"{week}: {len(test):,} candidate pairs for {len(counts):,} buyers", flush=True)
    coverage = pool_coverage(test, target, item_ids)
    output_scores = counts.add_prefix("n_target_").copy()
    output_scores["history"] = reference_scores["history"]
    base = [c for c in train if c not in ID_COLS and not c.startswith(("global_text_", "global_image_"))]
    reproduction = {}
    pair_ranks = [] if save_pair_ranks else None
    for arm in ARMS:
        cols = base + [c for group in VARIANTS[arm] for c in train if c.startswith(group + "_")]
        model = lgb.LGBMClassifier(**(LGB_PARAMS | dict(n_estimators=400, random_state=seed, n_jobs=threads)))
        model.fit(train[cols], train["label"], categorical_feature=[c for c in cols if c.startswith("a_")])
        trees = meta["models"][arm]["trees"]
        predictions = model.predict_proba(test[cols], num_iteration=trees)[:, 1]
        scores = diagnostic_scores(test, predictions, target, counts, item_ids, pair_ranks)
        total = scores.filter(like="contribution_").sum(axis=1)
        expected = reference_scores[arm].reindex(total.index)
        max_delta = (total - expected).abs().max()
        map_delta = total.mean() - expected.mean()
        if abs(map_delta) > 1e-7:
            raise ValueError(f"{arm} does not reproduce factorial MAP@12 (delta {map_delta:+.9f})")
        reproduction[arm] = {"trees": trees, "map12": float(total.mean()),
                             "map_delta": float(map_delta), "max_buyer_delta": float(max_delta),
                             "different_buyers": int(((total - expected).abs() > 1e-12).sum())}
        print(f"{arm}: MAP@12 {total.mean():.8f}; original delta {map_delta:+.2g}; "
              f"max per-buyer difference {max_delta:.2g}", flush=True)
        for c in scores:
            output_scores[f"{arm}_{c}"] = scores[c]
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"{week}_s{seed}"
    if save_pair_ranks:
        columns = ["customer_id", "iid", "i_mean_price", "i_pop_1w", "u_n_tx",
                   "global_text_avp_sim_p", "global_text_avp_res_p", "global_text_avp_sim_q"]
        positive_pairs = test.loc[pair_ranks[0].index, columns].copy()
        positive_pairs["article_id"] = item_ids[positive_pairs.pop("iid").to_numpy()]
        keys = pd.MultiIndex.from_frame(positive_pairs[["customer_id", "article_id"]])
        positive_pairs["segment"] = target.reindex(keys).to_numpy()
        for arm, ranks in zip(ARMS, pair_ranks):
            positive_pairs[f"{arm}_rank"] = ranks
        positive_pairs.to_parquet(output / f"{stem.name}_pair_ranks.parquet", index=False)
    output_scores.to_parquet(stem.with_suffix(".parquet"))
    stem.with_suffix(".json").write_text(json.dumps({
        "week": week, "seed": seed, "buyers": len(counts),
        "target": {k: int(v) for k, v in counts.sum().items()},
        "in_pool": {k: int(v) for k, v in coverage.items()},
        "reproduction": reproduction,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--reference", type=Path, default=ROOT / "results/rq2_age_visual/rcc_full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair-ranks", action="store_true")
    args = parser.parse_args()
    run(args.week, args.seed, args.threads, args.reference, args.output, args.pair_ranks)
