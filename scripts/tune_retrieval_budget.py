"""Tune candidate fusion on earlier weeks and apply frozen weights at an equal budget."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from compare_candidate_budgets import INTERIM, ROOT, TARGET_DAYS, rank_weight

CAP = 170
BASE = "nonvisual_equal"
SOURCES = ("repurchase", "same_product", "copurchase", "itemknn", "als", "age_pop",
           "dept_pop", "pop", "avp_nn", "avp_age")
BEHAVIOR = {
    "equal": (1., 1., 1.),
    "history": (1.5, 1., 1.),
    "collaborative": (1., 1.5, 1.),
    "behavior": (1.5, 1.5, 1.),
    "popularity": (1., 1., 1.5),
}
VISUAL = {"off": (0., 0.), "neighbors": (.25, 0.), "both": (.25, .25),
          "neighbors_half": (.5, 0.)}
POLICIES = {BASE: (1.,) * 8 + (0., 0.)}
for behavior, (history, collaborative, popularity) in BEHAVIOR.items():
    for visual, weights in VISUAL.items():
        if (behavior, visual) != ("equal", "off"):
            POLICIES[f"{behavior}_{visual}"] = (
                (history,) * 2 + (collaborative,) * 3 + (popularity,) * 3 + weights
            )
POLICIES["visual_equal_reference"] = (1.,) * 10


def cache_path(week):
    return ROOT / "data/processed/avp" / f"cands_{week}.parquet"


class Week:
    def __init__(self, week):
        fields = {f"rank_{source}" for source in SOURCES}
        file = pq.ParquetFile(cache_path(week))
        ranks = [column for column in file.schema.names if column in fields]
        if ranks != [f"rank_{source}" for source in SOURCES]:
            raise ValueError(f"Unexpected source layout in {week}")
        rows = file.read(columns=["uid", "iid", "label", "pair_n_bought", "pair_prod_n_bought",
                                  *ranks]).to_pandas()
        self.uid, self.iid = (rows[column].to_numpy() for column in ("uid", "iid"))
        self.positives = np.flatnonzero(rows["label"].eq(1))
        exact = rows["pair_n_bought"].to_numpy()[self.positives] > 0
        family = rows["pair_prod_n_bought"].to_numpy()[self.positives] > 0
        self.modes = np.select([exact, family], [0, 1], default=2)
        self.features = rank_weight(rows[ranks])
        base = np.any(self.features[:, :8] > 0, axis=1)
        self.budgets = np.minimum(np.bincount(self.uid[base], minlength=int(self.uid.max()) + 1), CAP)

    def choose(self, weights):
        weights = np.asarray(weights, dtype=np.float32)
        active = weights != 0
        scores = (self.features[:, active] * weights[active]).sum(axis=1)
        eligible = np.flatnonzero(scores > 0)
        chosen = eligible[np.lexsort((self.iid[eligible], -scores[eligible], self.uid[eligible]))]
        users = self.uid[chosen]
        starts = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1]
        offsets = np.arange(len(chosen)) - np.repeat(starts, np.diff(np.r_[starts, len(chosen)]))
        keep = np.zeros(len(scores), dtype=bool)
        keep[chosen[offsets < self.budgets[users]]] = True
        if not np.array_equal(np.bincount(self.uid[keep], minlength=len(self.budgets)), self.budgets):
            raise ValueError("The selected pool changed a buyer's candidate budget")
        return keep

    def audit(self, base, changed, weights):
        was, now = base[self.positives], changed[self.positives]
        gained, displaced = now & ~was, was & ~now
        names = ("exact_repeat", "familiar_product_variant", "new_product_family")
        rows = [{"mode": name, "base_hits": int(was[mode].sum()), "revised_hits": int(now[mode].sum()),
                 "gained": int(gained[mode].sum()), "displaced": int(displaced[mode].sum())}
                for name, mode in [("all", np.ones(len(was), dtype=bool)),
                                   *((name, self.modes == j) for j, name in enumerate(names))]]
        supported = self.features[self.positives] > 0
        base_support = supported[:, :8].sum(axis=1)
        revised_support = (supported & (np.asarray(weights) > 0)).sum(axis=1)
        by_source = []
        for direction, selected, support in (("gained", gained, revised_support),
                                             ("displaced", displaced, base_support)):
            for j, source in enumerate(SOURCES):
                active = weights[j] > 0 if direction == "gained" else j < 8
                has_source = selected & supported[:, j] & active
                by_source.append({"direction": direction, "source": source,
                                  "supported_purchases": int(has_source.sum()),
                                  "sole_source_purchases": int((has_source & (support == 1)).sum())})
        return rows, by_source


def tune(weeks, output):
    results = []
    for week in weeks:
        data = Week(week)
        for name, weights in POLICIES.items():
            keep = data.choose(weights)
            results.append({"week": week, "policy": name, "candidates": int(data.budgets.sum()),
                            "retrieved_purchases": int(keep[data.positives].sum())})
        print(f"{week}: screened {len(POLICIES)} policies", flush=True)
        del data
    frame = pd.DataFrame(results)
    frame.to_csv(output / "validation.csv", index=False)
    totals = frame.groupby("policy", sort=False)["retrieved_purchases"].sum()
    # Test the strongest changed policy against the baseline. Retain the baseline on a tie
    # between deployment choices, while still measuring the changed policy on the holdout.
    best = totals.drop(BASE).idxmax()
    info = {"policy": best, "weights": dict(zip(SOURCES, POLICIES[best], strict=True)),
            "cap": CAP, "tuning_weeks": weeks, "baseline_hits": int(totals[BASE]),
            "selected_hits": int(totals[best])}
    (output / "policy.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)


def prepare(weeks, output, policy_path):
    policy = json.loads(policy_path.read_text())
    weights = [policy["weights"][source] for source in SOURCES]
    if policy["cap"] != CAP:
        raise ValueError("Policy cap does not match the experiment")
    for week in weeks:
        data = Week(week)
        base = data.choose(POLICIES[BASE])
        changed = data.choose(weights)
        np.savez_compressed(output / f"{week}.npz", baseline=base, revised=changed)
        modes, sources = data.audit(base, changed, weights)
        cutoff = pd.Timestamp(week)
        truth = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=["customer_id", "article_id"],
                                filters=[("t_dat", ">=", cutoff),
                                         ("t_dat", "<", cutoff + pd.Timedelta(days=TARGET_DAYS))])
        targets = len(truth.drop_duplicates())
        pd.DataFrame(modes).assign(week=week, candidates=int(base.sum()), target_pairs=targets,
                                   changed_rows=int((changed & ~base).sum())).to_csv(
                                       output / f"{week}_retrieval.csv", index=False)
        pd.DataFrame(sources).assign(week=week).to_csv(output / f"{week}_sources.csv", index=False)
        print(f"{week}: {base.sum():,} pairs per policy; {modes[0]}", flush=True)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="Apply this frozen policy instead of tuning")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.policy is None:
        tune(args.weeks, args.output)
    else:
        prepare(args.weeks, args.output, args.policy)
