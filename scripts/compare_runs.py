"""Paired bootstrap comparison of trained runs on the test week.

Usage:
    python scripts/compare_runs.py --base avp_backbone_feats --runs avp_full avp_age_only

For each run, the difference in MAP@12 to `--base` over the same customers,
with a 95% customer-bootstrap interval and the share of resamples where the
run is better, overall and by history length and age group.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RES = ROOT / "results" / "backbone"
TEST_WEEK = "2020-09-16"
HIST = ([-1, 0, 4, 19, np.inf], ["0 (cold)", "1-4", "5-19", "20+"])


def paired(diff: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return diff.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975), (means > 0).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default="avp", help="table folder used for customer attributes")
    args = ap.parse_args()

    attrs = pd.read_parquet(ROOT / "data" / "processed" / args.data / f"cands_{TEST_WEEK}.parquet",
                            columns=["customer_id", "u_n_tx", "age_group"]).drop_duplicates("customer_id")
    attrs = attrs.set_index("customer_id")
    attrs["history"] = pd.cut(attrs["u_n_tx"], HIST[0], labels=HIST[1])

    base = pd.read_parquet(RES / f"{args.base}_test_per_customer.parquet")["MAP"]
    rows = []
    for run in args.runs:
        m = pd.read_parquet(RES / f"{run}_test_per_customer.parquet")["MAP"]
        d = (m - base.reindex(m.index)).dropna()
        a = attrs.reindex(d.index)
        groups = [("all", np.ones(len(d), bool))]
        groups += [(f"history {h}", (a["history"] == h).to_numpy()) for h in HIST[1]]
        groups += [(f"age {g}", (a["age_group"] == g).to_numpy()) for g in sorted(a["age_group"].dropna().unique())]
        for name, mask in groups:
            mean, lo, hi, p_better = paired(d.to_numpy()[mask])
            rows.append({"run": run, "group": name, "n": int(mask.sum()),
                         "base_MAP": base.reindex(d.index)[mask].mean(), "diff": mean,
                         "ci_lo": lo, "ci_hi": hi, "P(better)": p_better})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(f"base = {args.base}")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    out.to_csv(RES / f"compare_{args.base}.csv", index=False)


if __name__ == "__main__":
    main()
