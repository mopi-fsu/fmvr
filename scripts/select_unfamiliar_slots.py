"""Compare popularity, co-purchase, and residual photo filling of fixed unfamiliar slots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hmrec.avp import AVP, EMB_DIR, _unit
from hmrec.data import make_split
from hmrec.gpu import rowwise_dot
from tune_retrieval_budget import cache_path

METHODS = ("popularity", "behavior", "photo")
WEIGHTS = (0., .25, .5, 1.)


def ordered(uid, iid, scores):
    return np.lexsort((iid, -scores, uid))


def reciprocal(ranks):
    ranks = np.nan_to_num(ranks, nan=0.).astype(np.float32)
    return np.where(ranks > 0, 1. / (60. + ranks), 0.)


def score_ranks(uid, iid, scores):
    order = ordered(uid, iid, scores)
    users = uid[order]
    breaks = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(order)]
    ranks = np.empty(len(order), dtype=np.uint16)
    ranks[order] = 1 + np.arange(len(order)) - np.repeat(breaks[:-1], np.diff(breaks))
    return ranks


def build(week, anchor, scratch):
    with np.load(anchor / f"{week}.npz") as saved:
        keep = saved["revised"]
    fields = ["uid", "iid", "label", "pair_prod_n_bought", "i_pop_1w", "rank_copurchase"]
    frame = pq.read_table(cache_path(week), columns=fields).to_pandas()
    if len(frame) != len(keep):
        raise ValueError(f"Anchor pool differs from candidate cache on {week}")
    familiar = frame["pair_prod_n_bought"].gt(0).to_numpy()
    fixed = keep & familiar
    unseen = np.flatnonzero(~familiar).astype(np.int32)
    uids = frame["uid"].to_numpy()
    uid, iid = uids[unseen].astype(np.int32), frame["iid"].to_numpy()[unseen].astype(np.int32)
    targets = frame["label"].eq(1).to_numpy()
    pop = frame["i_pop_1w"].fillna(0).to_numpy()[unseen]
    pop_rank = score_ranks(uid, iid, pop)
    co_rank = frame["rank_copurchase"].fillna(0).to_numpy()[unseen].astype(np.uint16)
    budget = np.bincount(uids[keep & ~familiar], minlength=int(uids.max()) + 1).astype(np.uint16)
    del frame, uids

    split = make_split(week)
    users = np.unique(uid)
    profile = AVP(split, users)
    user_rows = np.searchsorted(users, uid)
    residual = rowwise_dot(_unit(profile.P_res), user_rows, profile.R, iid)
    available = pd.Index((EMB_DIR / "fashionclip_ids.txt").read_text().splitlines())
    has_photo = pd.Index(split.item_ids).isin(available)
    evidence = (np.linalg.norm(profile.P_res, axis=1)[user_rows] > 0) & has_photo[iid]
    residual[~evidence] = -np.inf
    image_rank = score_ranks(uid, iid, residual)
    image_rank[~evidence] = 0
    np.savez_compressed(scratch / f"{week}.npz", fixed=fixed, unseen=unseen, uid=uid, iid=iid,
                        targets=targets, budget=budget, popularity=pop_rank, behavior=co_rank,
                        photo=image_rank)
    print(f"{week}: {fixed.sum():,} familiar rows fixed, {budget.sum():,} unfamiliar slots, "
          f"{len(unseen):,} available unfamiliar proposals", flush=True)


class Week:
    def __init__(self, path):
        with np.load(path) as data:
            self.fixed, self.unseen, self.uid, self.iid, self.targets, self.budget = (
                data[name] for name in ("fixed", "unseen", "uid", "iid", "targets", "budget"))
            self.pop, self.co, self.image = (reciprocal(data[name]) for name in METHODS)

    def select(self, co_weight, visual_weight):
        values = self.pop + co_weight * self.co + visual_weight * self.image
        order = ordered(self.uid, self.iid, values)
        users = self.uid[order]
        breaks = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(order)]
        offsets = np.arange(len(order)) - np.repeat(breaks[:-1], np.diff(breaks))
        indices = order[offsets < self.budget[users]]
        if not np.array_equal(np.bincount(self.uid[indices], minlength=len(self.budget)), self.budget):
            raise ValueError("Unfamiliar slots changed for at least one buyer")
        keep = self.fixed.copy()
        keep[self.unseen[indices]] = True
        return keep


def tune(weeks, scratch, output):
    totals = {(co, image): 0 for co in WEIGHTS for image in WEIGHTS}
    rows = []
    for week in weeks:
        data = Week(scratch / f"{week}.npz")
        for co, image in totals:
            chosen = data.select(co, image)
            hits = int(np.count_nonzero(chosen & ~data.fixed & data.targets))
            rows.append(dict(week=week, copurchase_weight=co, photo_weight=image, unfamiliar_hits=hits))
            totals[co, image] += hits
        print(f"{week}: screened {len(totals)} weight pairs", flush=True)
        del data
    co = max(WEIGHTS[1:], key=lambda weight: totals[weight, 0.])
    image = max(WEIGHTS[1:], key=lambda weight: totals[co, weight])
    policy = {"policy": "fixed_familiar_slots", "tuning_weeks": weeks, "anchor": "weighted_retrieval_revised",
              "proposal_universe": "shared_cached_union", "copurchase_weight": co, "photo_weight": image}
    pd.DataFrame(rows).to_csv(output / "validation.csv", index=False)
    (output / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    print(policy, flush=True)


def apply(weeks, scratch, output):
    policy = json.loads((output / "policy.json").read_text())
    co, photo = policy["copurchase_weight"], policy["photo_weight"]
    for week in weeks:
        data = Week(scratch / f"{week}.npz")
        masks = {name: data.select(*weights) for name, weights in
                 zip(METHODS, ((0., 0.), (co, 0.), (co, photo)), strict=True)}
        np.savez_compressed(output / f"{week}.npz", **masks)
        row = {"week": week, "candidates": int(data.fixed.sum() + data.budget.sum()),
               "familiar_candidates": int(data.fixed.sum()), "unfamiliar_candidates": int(data.budget.sum())}
        for name, mask in masks.items():
            row[f"{name}_hits"] = int(np.count_nonzero(mask & data.targets))
            row[f"{name}_unfamiliar_hits"] = int(np.count_nonzero(mask & ~data.fixed & data.targets))
        for left, right in (("popularity", "behavior"), ("behavior", "photo")):
            row[f"{right}_gained"] = int(np.count_nonzero(masks[right] & ~masks[left] & data.targets))
            row[f"{right}_displaced"] = int(np.count_nonzero(masks[left] & ~masks[right] & data.targets))
        pd.DataFrame([row]).to_csv(output / f"{week}_retrieval.csv", index=False)
        print(row, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("build", "tune", "apply"))
    cli.add_argument("--weeks", required=True, nargs="+")
    cli.add_argument("--scratch", required=True, type=Path)
    cli.add_argument("--anchor", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.phase == "build":
        for week in args.weeks:
            build(week, args.anchor, args.scratch)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        (tune if args.phase == "tune" else apply)(args.weeks, args.scratch, args.output)
