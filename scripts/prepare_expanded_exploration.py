"""Build nested 170/250 Stage 1 photo pools and a 250-slot exploration policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from hmrec.avp import AVP, EMB_DIR, PROFILE_WEEKS, _unit, _weights
from hmrec.backbone import featurize_pairs, with_global_multimodal
from hmrec.data import load_articles, make_split
from tune_retrieval_budget import cache_path

ARMS = {"photo170": 1, "photo250": 2, "explore250": 4}
BUDGETS = {"photo170": 170, "photo250": 250, "explore250": 250}
HYBRID_ARMS = {"multisource250": 1, "hybrid250": 2}
HYBRID_BUDGETS = dict.fromkeys(HYBRID_ARMS, 250)
SHORTLIST = 1000
PHOTO_WEIGHT = .25
DEPARTMENT_WEIGHT = .15
FAMILY_CAP = 2


def rank_scores(items, scores):
    order = np.lexsort((items, -scores))
    weights = np.empty(len(items), dtype=np.float32)
    weights[order] = 1. / (60. + np.arange(1, len(items) + 1))
    return weights


def diversify(order, family, slots, occupied=None):
    groups = family[order]
    by_family = np.argsort(groups, kind="stable")
    ids = groups[by_family]
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    ordinal = np.empty(len(ids), dtype=np.int32)
    ordinal[by_family] = np.arange(len(ids)) - np.repeat(starts[:-1], np.diff(starts))
    if occupied is not None:
        existing = np.sort(occupied)
        ordinal += np.searchsorted(existing, groups, side="right") - np.searchsorted(existing, groups)
    within_cap = ordinal < FAMILY_CAP
    preferred = order[within_cap][:slots]
    return np.r_[preferred, order[~within_cap][:slots-len(preferred)]]


def photo_scores(unfamiliar, photo, popularity):
    photo_score = rank_scores(unfamiliar, photo)
    photo_score[~np.isfinite(photo)] = 0
    return rank_scores(unfamiliar, popularity) + PHOTO_WEIGHT * photo_score


def select(unfamiliar, photo, popularity, department_fit, family, familiar_count):
    if familiar_count > 170 or len(unfamiliar) + familiar_count < 250:
        raise ValueError("Cannot fill both budgets with the protected familiar candidates")
    score = photo_scores(unfamiliar, photo, popularity)
    order = np.lexsort((unfamiliar, -score))
    wider = order[:250-familiar_count]
    larger_score = score + DEPARTMENT_WEIGHT * department_fit / 60.
    diverse_order = np.lexsort((unfamiliar, -larger_score))
    diversified = diversify(diverse_order, family, 250-familiar_count)
    return wider[:170-familiar_count], wider, diversified


def hybrid_select(unfamiliar, photo, popularity, department_fit, family, core_families, source_score):
    slots = 250-len(core_families)
    if slots < 0 or slots > len(unfamiliar):
        raise ValueError("Cannot fill 250 slots around the protected core")
    baseline = np.lexsort((unfamiliar, -source_score))[:slots]
    score = photo_scores(unfamiliar, photo, popularity) + DEPARTMENT_WEIGHT * department_fit / 60.
    order = np.lexsort((unfamiliar, -score))
    return baseline, diversify(order, family, slots, occupied=core_families)


def build(args):
    week = args.week
    split = make_split(week)
    old = pq.ParquetFile(cache_path(week))
    weights = json.loads(args.hybrid_policy.read_text())["weights"] if args.hybrid_policy else None
    arms, budgets = (HYBRID_ARMS, HYBRID_BUDGETS) if weights else (ARMS, BUDGETS)
    all_bits = sum(arms.values())
    ranks = [source for source, weight in (weights or {}).items() if weight and source != "pop"]
    original = old.read(columns=["uid", "iid", "pair_prod_n_bought", *[f"rank_{s}" for s in ranks]]).to_pandas()
    with np.load(args.anchor / f"{week}.npz") as saved:
        anchor = saved["revised"]
    if len(anchor) != len(original):
        raise ValueError("Anchor masks do not match the original proposal cache")
    retained = anchor if weights else anchor & original["pair_prod_n_bought"].gt(0).to_numpy()
    source_scores = np.zeros(len(original), dtype=np.float32)
    for source in ranks:
        rank = original[f"rank_{source}"].to_numpy(dtype=np.float32)
        source_scores += np.nan_to_num(weights[source] / (60. + rank), nan=0.)
    original = original[["uid", "iid"]].assign(retain=retained, source_score=source_scores)
    original = original.sort_values("uid", kind="stable")
    users, starts = np.unique(original["uid"].to_numpy(), return_index=True)
    ends = np.r_[starts[1:], len(original)]
    cand_iids = original["iid"].to_numpy()
    retained = original["retain"].to_numpy()
    known_scores = original["source_score"].to_numpy()
    del source_scores
    arts = load_articles().set_index("article_id").reindex(split.item_ids)
    family = pd.factorize(arts["product_code"].to_numpy())[0]
    dept = pd.factorize(arts["department_no"].fillna(-1).to_numpy())[0]
    if (family < 0).any():
        raise ValueError("The catalog is missing product codes")
    user_history = split.train.loc[split.train["uid"].isin(users)]
    history_rows = np.searchsorted(users, user_history["uid"])
    history_items = user_history["iid"].to_numpy()
    known = csr_matrix((np.ones(len(history_rows), dtype=bool), (history_rows, family[history_items])),
                       shape=(len(users), family.max() + 1))
    recent = user_history["t_dat"].ge(split.cutoff - pd.Timedelta(weeks=PROFILE_WEEKS)).to_numpy()
    mass = csr_matrix((_weights(split, user_history.loc[recent]),
                       (history_rows[recent], dept[history_items[recent]])),
                      shape=(len(users), dept.max() + 1)).toarray()
    mass /= np.maximum(mass.max(axis=1, keepdims=True), 1e-8)
    del user_history, history_rows, history_items

    recent_sales = split.train.loc[split.train["t_dat"].ge(split.cutoff - pd.Timedelta(days=7))]
    popularity = np.bincount(recent_sales["iid"], weights=recent_sales["quantity"], minlength=split.n_items)
    popularity_order = np.argsort(-popularity, kind="stable")
    shortlist = popularity_order[:SHORTLIST]
    shortlist = shortlist[popularity[shortlist] > 0]
    lookup = np.full(split.n_items, -1, dtype=np.int32)
    lookup[shortlist] = np.arange(len(shortlist))
    profile = AVP(split, users)
    normalized = _unit(profile.P_res)
    embeddings = profile.R[shortlist].T.copy()
    available = pd.Index((EMB_DIR / "fashionclip_ids.txt").read_text().splitlines())
    has_photo = pd.Index(split.item_ids).isin(available)
    parts = []
    for start in range(0, len(users), 512):
        stop = min(start+512, len(users))
        scores = normalized[start:stop] @ embeddings
        rows = []
        for row in range(start, stop):
            original_items = cand_iids[starts[row]:ends[row]]
            fixed = original_items[retained[starts[row]:ends[row]]]
            proposals = np.union1d(shortlist, original_items)
            known_families = known.indices[known.indptr[row]:known.indptr[row+1]]
            eligible = ~np.isin(family[proposals], known_families)
            if weights:
                eligible &= ~np.isin(proposals, fixed)
            unfamiliar = proposals[eligible]
            positions = lookup[unfamiliar]
            in_shortlist = positions >= 0
            similarities = np.full(len(unfamiliar), -np.inf, dtype=np.float32)
            if normalized[row].any():
                similarities[in_shortlist] = scores[row-start, positions[in_shortlist]]
                similarities[~in_shortlist] = profile.R[unfamiliar[~in_shortlist]] @ normalized[row]
                similarities[~has_photo[unfamiliar]] = -np.inf
            if weights:
                score = np.zeros(len(unfamiliar), dtype=np.float32)
                score[in_shortlist] = weights["pop"] / (61. + positions[in_shortlist])
                in_unfamiliar = np.isin(original_items, unfamiliar)
                positions_in_unfamiliar = np.searchsorted(unfamiliar, original_items[in_unfamiliar])
                score[positions_in_unfamiliar] += known_scores[starts[row]:ends[row]][in_unfamiliar]
                policies = hybrid_select(unfamiliar, similarities, popularity[unfamiliar],
                    mass[row, dept[unfamiliar]], family[unfamiliar], family[fixed], score)
            else:
                policies = select(unfamiliar, similarities, popularity[unfamiliar],
                                  mass[row, dept[unfamiliar]], family[unfamiliar], len(fixed))
            flags = np.zeros(len(unfamiliar), dtype=np.uint8)
            for bit, selected in zip(arms.values(), policies, strict=True):
                flags[selected] |= bit
            use = flags != 0
            row_items = np.r_[fixed, unfamiliar[use]]
            rows.append((row_items, np.r_[np.full(len(fixed), all_bits, np.uint8), flags[use]],
                         np.arange(len(row_items)) < len(fixed)))
        parts.append(pd.DataFrame({"uid": np.repeat(users[start:stop], [len(iids) for iids, _, _ in rows]),
            "iid": np.concatenate([iids for iids, _, _ in rows]),
            "arm_bits": np.concatenate([flags for _, flags, _ in rows]),
            "protected_core": np.concatenate([core for _, _, core in rows])}))
    selected = pd.concat(parts, ignore_index=True)
    del parts, original, cand_iids, profile, normalized, embeddings, mass, known
    print(f"{week}: selected {len(selected):,} unique candidate rows for {len(users):,} buyers", flush=True)

    columns = [name for name in old.schema.names if name.startswith(("score_", "rank_"))
               and not name.startswith(("score_avp_", "rank_avp_"))]
    sources = old.read(columns=["uid", "iid", *columns]).to_pandas()
    selected = selected.merge(sources, on=["uid", "iid"], how="left", validate="one_to_one", sort=False)
    del sources
    ids = selected["iid"].to_numpy()
    new_pop = selected["rank_pop"].isna().to_numpy() & (lookup[ids] >= 0)
    selected.loc[new_pop, "rank_pop"] = lookup[ids[new_pop]] + 1
    selected.loc[new_pop, "score_pop"] = popularity[ids[new_pop]]
    features = featurize_pairs(split, selected, users)
    del selected
    features = features.drop(columns=["customer_id", "article_id", "week", "age_group"])
    core = features.pop("protected_core").to_numpy()
    bits = features["arm_bits"].to_numpy()
    labels = features["label"].eq(1).to_numpy()
    unfamiliar = features["pair_prod_n_bought"].eq(0).to_numpy()
    audit = {"week": week, "buyers": len(users), "stage1_union_rows": len(features),
             "familiar_candidates": int(np.count_nonzero(~unfamiliar)),
             "core_candidates": int(core.sum()), "core_hits": int(np.count_nonzero(core & labels))}
    if not np.all(bits[core] == all_bits) or np.any(~unfamiliar & ~core):
        raise ValueError("Protected core items or familiar items differ")
    if weights and core.sum() != anchor.sum():
        raise ValueError("The combined pool is missing rows from the archival core")
    if not weights and np.any(((bits & 1) > 0) & ((bits & 2) == 0)):
        raise ValueError("The photo budgets must be nested")
    for name, bit in arms.items():
        keep = (bits & bit) > 0
        counts = np.bincount(np.searchsorted(users, features["uid"].to_numpy()[keep]), minlength=len(users))
        if not np.all(counts == budgets[name]):
            raise ValueError(f"Wrong per-buyer budget in {name}")
        audit[f"{name}_candidates"] = int(keep.sum())
        audit[f"{name}_hits"] = int(np.count_nonzero(keep & labels))
        audit[f"{name}_unfamiliar_hits"] = int(np.count_nonzero(keep & labels & unfamiliar))
        codes = family[features["iid"].to_numpy()[keep & unfamiliar]]
        uid = features["uid"].to_numpy()[keep & unfamiliar].astype(np.int64)
        n_distinct = np.unique(uid * (int(family.max()) + 1) + codes).size
        audit[f"{name}_mean_unfamiliar_families"] = n_distinct / len(users)
    contrasts = (("hybrid250", "multisource250"),) if weights else (("photo250", "photo170"), ("explore250", "photo250"))
    for name, ref in contrasts:
        ref_mask = (bits & arms[ref]) > 0
        policy = (bits & arms[name]) > 0
        audit[f"{name}_gained"] = int(np.count_nonzero(policy & ~ref_mask & labels))
        audit[f"{name}_displaced"] = int(np.count_nonzero(ref_mask & ~policy & labels))
    print(f"{week}: candidate audit {audit}", flush=True)
    features = with_global_multimodal(split, features)
    path = args.output / f"{week}.parquet"
    staged = path.with_suffix(".part")
    features.to_parquet(staged, index=False, compression="zstd", compression_level=1, row_group_size=262144)
    staged.replace(path)
    pd.DataFrame([audit]).to_csv(args.output / f"{week}_retrieval.csv", index=False)
    print(f"{week}: wrote the shared M1 features", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--week", required=True)
    p.add_argument("--anchor", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--hybrid-policy", type=Path, help="Tuned multi-source weights for the protected-core comparison")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args)
