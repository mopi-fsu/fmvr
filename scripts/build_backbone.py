"""Build backbone candidate/feature/label tables, one parquet per target week.

Usage:
    python scripts/build_backbone.py                       # default weeks
    python scripts/build_backbone.py --weeks 2020-09-16
    python scripts/build_backbone.py --avp                 # with AVP sources/features
    python scripts/build_backbone.py --avp --graph         # plus the age co-purchase graph
    python scripts/build_backbone.py --avp --emb fashionclip_text --out avp_text   # AVP on descriptions, no images

Writes data/processed/{backbone,avp,graph}/cands_<C>.parquet for each cutoff C.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.backbone import build_week  # noqa: E402
from hmrec.data import load_transactions, make_split  # noqa: E402
from hmrec.evaluate import n_true_items  # noqa: E402

# Four training weeks, the validation week, the test week.
DEFAULT_WEEKS = ["2020-08-12", "2020-08-19", "2020-08-26", "2020-09-02", "2020-09-09", "2020-09-16"]
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", nargs="*", default=DEFAULT_WEEKS)
    ap.add_argument("--avp", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--emb", default="fashionclip", help="item vectors for AVP (fashionclip_text = descriptions)")
    ap.add_argument("--out", default=None, help="table folder (default: graph / avp / backbone)")
    args = ap.parse_args()

    out = PROCESSED / (args.out or ("graph" if args.graph else "avp" if args.avp else "backbone"))
    out.mkdir(parents=True, exist_ok=True)
    tx = load_transactions()
    for w in args.weeks:
        t0 = time.time()
        df = build_week(make_split(w, tx=tx), with_avp=args.avp, with_graph=args.graph, emb=args.emb)
        df.to_parquet(out / f"cands_{w}.parquet", index=False)
        users = df["uid"].nunique()
        recall = df["label"].sum() / n_true_items(w).sum()
        print(f"{w}: {len(df):,} rows  {len(df) / users:.1f} cands/user  {df.shape[1]} cols  "
              f"recall {recall:.4f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
