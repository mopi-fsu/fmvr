"""Add feature columns to existing candidate tables without rebuilding them.

Usage:
    python scripts/build_extra_features.py --data avp --name multi_interest
    python scripts/build_extra_features.py --data avp --name context   # and --name vseason
    python scripts/build_extra_features.py --data avp --name tavp      # AVP on description embeddings

Writes data/processed/<name>/feat_<week>.parquet, one row per row of
data/processed/<data>/cands_<week>.parquet, same order. `train_backbone.py
--extra <name>` appends these columns.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec import context, multi_interest  # noqa: E402
from hmrec.avp import AVP, load_embeddings  # noqa: E402
from hmrec.data import load_transactions, make_split  # noqa: E402



def text_avp(split, cand: pd.DataFrame, E, R) -> pd.DataFrame:
    """The AVP features (age prior, profile, shrunk profile, residuals) computed on FashionCLIP
    text embeddings of name + description instead of images; columns tavp_*."""
    a = AVP(split, np.sort(cand["uid"].unique()), emb="fashionclip_text")
    return a.features(cand).rename(columns=lambda c: "t" + c)


BUILDERS = {"multi_interest": multi_interest.features, "context": context.features, "vseason": context.vseason,
            "tavp": text_avp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="avp")
    ap.add_argument("--name", default="multi_interest", choices=list(BUILDERS))
    ap.add_argument("--weeks", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="output folder (default: --name); needed when --data is not avp")
    args = ap.parse_args()

    src = ROOT / "data" / "processed" / args.data
    out = ROOT / "data" / "processed" / (args.out or args.name)
    out.mkdir(parents=True, exist_ok=True)
    weeks = args.weeks or sorted(f.stem[6:] for f in src.glob("cands_*.parquet"))
    tx = load_transactions()
    for w in weeks:
        t0 = time.time()
        cand = pd.read_parquet(src / f"cands_{w}.parquet", columns=["uid", "iid"])
        split = make_split(w, tx=tx)
        E, R = load_embeddings(split.item_ids)
        f = BUILDERS[args.name](split, cand, E, R)
        f.to_parquet(out / f"feat_{w}.parquet", index=False)
        print(f"{w}: {len(f):,} rows  {f.shape[1]} features  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
