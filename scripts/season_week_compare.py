"""Do the season features help at seasonal transitions? (rankers from sw_rank.sbatch)

For each test week: MAP@12 of the AVP + context ranker without season features
(sw_<W>_ns) and with them (sw_<W>_s: last-year lifts + vseason), per-customer
MAP averaged over 3 seeds, paired customer bootstrap of the difference. Joined
with that week's change and last-year direction match from
results/season/weekly_transition.csv (scripts/season_weekly.py).

Usage:  python scripts/season_week_compare.py
Writes results/season/season_weeks.csv and season_weeks.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_runs import paired  # noqa: E402

RES = ROOT / "results" / "backbone"
OUT = ROOT / "results" / "season"
WEEKS = {"2020-08-12": "transition (autumn)", "2020-08-26": "transition (autumn)",
         "2019-12-18": "transition (Christmas)", "2020-01-22": "calm", "2020-02-26": "calm", "2020-09-16": "calm"}
SEEDS = [0, 1, 2]


def seed_mean(tag: str) -> pd.Series:
    return pd.concat([pd.read_parquet(RES / f"{tag}_s{s}_test_per_customer.parquet")["MAP"] for s in SEEDS],
                     axis=1).mean(axis=1)


def main() -> None:
    weekly = pd.read_csv(OUT / "weekly_transition.csv").set_index("week_start")
    rows = []
    for w, kind in WEEKS.items():
        try:
            ns, s = seed_mean(f"sw_{w}_ns"), seed_mean(f"sw_{w}_s")
        except FileNotFoundError as e:
            print(f"{w}: missing {Path(e.filename).name}")
            continue
        d = (s - ns.reindex(s.index)).dropna().to_numpy()
        mean, lo, hi, p = paired(d)
        rows.append({"test_week": w, "kind": kind, "n": len(d), "MAP_no_season": ns.mean(), "MAP_season": s.mean(),
                     "diff": mean, "ci_lo": lo, "ci_hi": hi, "P(better)": p, "rel_diff": mean / ns.mean(),
                     **weekly.loc[w, ["image_change", "image_align", "residual_align", "ptype_change"]].to_dict()})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    out.to_csv(OUT / "season_weeks.csv", index=False)
    if len(out) > 2:
        print(f"corr(image_change, rel_diff) {np.corrcoef(out['image_change'], out['rel_diff'])[0, 1]:+.2f}  "
              f"corr(image_change * align, rel_diff) "
              f"{np.corrcoef(out['image_change'] * out['image_align'], out['rel_diff'])[0, 1]:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in out.iterrows():
        c = "tab:blue" if r["kind"].startswith("transition") else "0.4"
        ax.errorbar(r["image_change"], 100 * r["rel_diff"], fmt="o", color=c,
                    yerr=[[100 * (r["diff"] - r["ci_lo"]) / r["MAP_no_season"]],
                          [100 * (r["ci_hi"] - r["diff"]) / r["MAP_no_season"]]])
        ax.annotate(r["test_week"], (r["image_change"], 100 * r["rel_diff"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set(xlabel="weekly change of the look (image centroid)", ylabel="MAP@12 gain from season features (%)",
           title="Season features by test week (blue: transition)")
    fig.tight_layout()
    fig.savefig(OUT / "season_weeks.png", dpi=150)
    print(f"wrote {OUT / 'season_weeks.csv'}")


if __name__ == "__main__":
    main()
