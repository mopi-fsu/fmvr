"""Simple H&M baselines, and every saved baseline list with the customer's own recent purchases first.

On H&M, "show people what they recently bought" beats the published models, so a
fair comparison gives each model that standard prefix (the usual practice in the
H&M competition): its 12 slots = the customer's distinct purchases of the last 12
weeks (most recent first), then the model's own list, then last week's best sellers.

Heuristics (no training), written as bl_<name> like the models:
    pop          last week's 12 best sellers, the same for everyone
    agepop       last week's best sellers within the customer's age group
    rep_pop      own recent purchases, then pop
    rep_agepop   own recent purchases, then agepop
Models: each results/backbone/bl_<name>_recs.parquet becomes bl_<name>_rp.

Usage:  python scripts/baselines/rescore_repurchase.py [--models vbpr_mm bm3_mm ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))

from bl_eval import RES, TEST, evaluate, truth_and_fill  # noqa: E402
from hmrec.data import AGE_BINS, AGE_LABELS, load_customers, load_transactions  # noqa: E402

WEEKS = 12      # same window the baselines were trained on


def merge(*lists: list[str]) -> list[str]:
    out: list[str] = []
    for lst in lists:
        out += [a for a in lst if a not in out]
    return out[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None, help="default: every bl_*_recs.parquet except _rp ones")
    args = ap.parse_args()

    tx = load_transactions()
    truth, fill = truth_and_fill(tx)
    before = tx[tx["t_dat"] < TEST]
    recent = before[(before["t_dat"] >= TEST - pd.Timedelta(weeks=WEEKS)) & before["customer_id"].isin(truth.keys())]
    recent = recent.sort_values("t_dat", kind="stable")
    rep = {c: list(dict.fromkeys(s.to_numpy()[::-1]))[:12] for c, s in recent.groupby("customer_id")["article_id"]}

    group = pd.cut(load_customers().set_index("customer_id")["age"].astype("float64"), AGE_BINS, labels=AGE_LABELS)
    last = before[before["t_dat"] >= TEST - pd.Timedelta(days=7)]
    last = last.assign(g=group.reindex(last["customer_id"]).to_numpy())
    top_g = {g: d.groupby("article_id")["quantity"].sum().nlargest(12).index.tolist()
             for g, d in last.groupby("g", observed=True)}
    agepop = {c: top_g.get(g, fill) for c, g in group.reindex(list(truth)).items()}

    heuristics = {"pop": {}, "agepop": agepop,
                  "rep_pop": {c: merge(r, fill) for c, r in rep.items()},
                  "rep_agepop": {c: merge(rep.get(c, []), agepop[c]) for c in truth}}
    for name, recs in heuristics.items():
        evaluate(recs, name, {"model": "heuristic", "weeks": WEEKS})

    files = sorted(RES.glob("bl_*_recs.parquet"))
    names = args.models or [f.name[3:-13] for f in files if not f.name[3:-13].endswith("_rp")
                            and f.name[3:-13] not in heuristics]
    for name in names:
        r = pd.read_parquet(RES / f"bl_{name}_recs.parquet")
        model = dict(zip(r["customer_id"], r["recs"].str.split()))
        recs = {c: merge(rep.get(c, []), model.get(c, [])) for c in set(model) | set(rep)}
        evaluate(recs, f"{name}_rp", {"model": name, "prefix": f"own purchases of the last {WEEKS} weeks"})


if __name__ == "__main__":
    main()
