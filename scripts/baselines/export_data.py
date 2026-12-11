"""Export H&M purchases for the baseline libraries (MMRec, RecBole).

One window for every baseline: the WEEKS weeks before the test cutoff
(2020-09-16). Purchases are deduplicated per (customer, article, day).

MMRec  (LightGCN, BPR, VBPR, FREEDOM)  data/baselines/hm/
    hm_sel.inter    x_label 0 = window before 2020-09-09, 1 = 09-09 week (epoch selection),
                    2 = a small copy of label 1 (MMRec scores "test" every epoch; ours comes later)
    hm_final.inter  x_label 0 = whole window before 2020-09-16 (retrain for the chosen epochs),
                    1/2 = small dummy sets
    image_feat.npy  FashionCLIP image vector per itemID (rows = itemID)
    text_feat.npy   FashionCLIP text vector of name + description per itemID
    items.txt / users.txt   article_id / customer_id per id
RecBole (SASRec)  data/baselines/hm_seq/hm_seq.inter  (user_id, item_id, timestamp), same window.

Usage:  python scripts/baselines/export_data.py [--weeks 12]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.avp import load_embeddings  # noqa: E402
from hmrec.data import load_transactions  # noqa: E402

TEST = pd.Timestamp("2020-09-16")
VAL = pd.Timestamp("2020-09-09")
OUT = ROOT / "data" / "baselines"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=12)
    args = ap.parse_args()
    tx = load_transactions()
    tx = tx[(tx["t_dat"] < TEST) & (tx["t_dat"] >= TEST - pd.Timedelta(weeks=args.weeks))]
    tx = tx[["customer_id", "article_id", "t_dat"]].drop_duplicates().sort_values("t_dat", kind="stable")
    users = np.sort(tx["customer_id"].unique())
    items = np.sort(tx["article_id"].unique())
    u = pd.Index(users).get_indexer(tx["customer_id"])
    i = pd.Index(items).get_indexer(tx["article_id"])
    ts = (tx["t_dat"] - pd.Timestamp("2018-01-01")).dt.days.to_numpy()
    df = pd.DataFrame({"userID": u, "itemID": i, "timestamp": ts})
    print(f"window {args.weeks} weeks: {len(df):,} purchases, {len(users):,} users, {len(items):,} items")

    mm = OUT / "hm"
    mm.mkdir(parents=True, exist_ok=True)
    val = (tx["t_dat"] >= VAL).to_numpy()
    sel = df.assign(x_label=np.where(val, 1, 0))
    sel = pd.concat([sel, sel[val].head(2000).assign(x_label=2)])
    sel.to_csv(mm / "hm_sel.inter", sep="\t", index=False)
    fin = df.assign(x_label=0)
    dummy = fin[val].head(2000)
    pd.concat([fin, dummy.assign(x_label=1), dummy.assign(x_label=2)]).to_csv(mm / "hm_final.inter", sep="\t", index=False)
    E, _ = load_embeddings(items)
    np.save(mm / "image_feat.npy", E.astype(np.float32))
    T, _ = load_embeddings(items, "fashionclip_text")
    np.save(mm / "text_feat.npy", T.astype(np.float32))
    (mm / "items.txt").write_text("\n".join(items))
    (mm / "users.txt").write_text("\n".join(users))

    seq = OUT / "hm_seq"
    seq.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"user_id:token": tx["customer_id"].to_numpy(), "item_id:token": tx["article_id"].to_numpy(),
                        "timestamp:float": ts.astype(float)})
    out.to_csv(seq / "hm_seq.inter", sep="\t", index=False)
    print(f"wrote {mm} and {seq}")


if __name__ == "__main__":
    main()
