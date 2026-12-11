"""Select the discovery quota on earlier weeks and evaluate matched policies."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_age_visual_prior import bootstrap_sums
from test_discovery_retrieval import SEGMENTS, QUOTAS

TRAIN_WEEKS = ("2020-08-12", "2020-08-26")
TEST_WEEKS = ("2020-09-09", "2020-09-16")


def combine(folder, weeks):
    return pd.concat([pd.read_parquet(folder / f"{week}.parquet").assign(week=week) for week in weeks],
                     ignore_index=True)


def count(data, prefix, metric, segments):
    return data[[f"{prefix}_{s}_{metric}" for s in segments]].sum(axis=1)


def summarize(data, policies, partition, bootstrap=False):
    records = []
    rng = np.random.default_rng(67)
    for prefix in policies:
        for s in (*SEGMENTS, "all"):
            segments = SEGMENTS if s == "all" else [s]
            total = data[[f"target_{name}" for name in segments]].sum(axis=1)
            baseline = count(data, "nonvisual", "hits", segments)
            hits, gain, loss = (count(data, prefix, m, segments) for m in ("hits", "gained", "displaced"))
            diff = hits - baseline
            ci_low = ci_high = None
            if bootstrap and prefix != "nonvisual":
                matrix = pd.DataFrame({"diff": diff, "total": total}).groupby(data["customer_id"]).sum().to_numpy()
                draws = bootstrap_sums(matrix, rng)
                ci_low, ci_high = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
            records.append({"partition": partition, "policy": prefix, "segment": s,
                            "buyer_weeks": len(data), "candidates": data["budget"].sum(),
                            "mean_reserved_used": data[f"{prefix}_slots"].mean(),
                            "target_pairs": total.sum(), "retrieved_pairs": hits.sum(),
                            "gained_pairs": gain.sum(), "displaced_pairs": loss.sum(),
                            "recall": hits.sum() / total.sum(), "delta_recall": diff.sum() / total.sum(),
                            "ci95_low": ci_low, "ci95_high": ci_high})
    return pd.DataFrame(records)


def main(folder):
    validation, test = combine(folder, TRAIN_WEEKS), combine(folder, TEST_WEEKS)
    policies = ["nonvisual", *[f"{m}_{q}" for m in ("unrestricted", "unseen_family") for q in QUOTAS]]
    val_results = summarize(validation, policies, "validation")
    selected = max(QUOTAS, key=lambda q: count(validation, f"unseen_family_{q}", "hits", SEGMENTS).sum())
    chosen = ["nonvisual", f"unrestricted_{selected}", f"unseen_family_{selected}"]
    test_results = summarize(test, chosen, "test", bootstrap=True)
    weekly = pd.concat([summarize(test.loc[test["week"].eq(w)], chosen, w) for w in TEST_WEEKS])
    val_results.to_csv(folder / "validation.csv", index=False)
    test_results.to_csv(folder / "test.csv", index=False)
    weekly.to_csv(folder / "weekly_test.csv", index=False)
    print(f"Chosen quota: {selected}. Test comparisons at fixed per-buyer budget.")
    print(test_results.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
