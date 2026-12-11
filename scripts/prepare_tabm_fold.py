"""Pack a matched H&M fold for minibatch TabM training and full-pool scoring."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from diagnose_visual_discovery import SEGMENTS
from hmrec.backbone import read_nonvisual_pairs, with_global_multimodal
from hmrec.classifiers import ID_COLS
from hmrec.data import ROOT, load_customers, load_transactions, make_split


def save_array(path, frame, dtype):
    """Stream C-order rows to an array that can be memory-mapped for training."""
    with path.open("wb") as file:
        np.lib.format.write_array_header_2_0(
            file, {"descr": np.dtype(dtype).str, "fortran_order": False, "shape": frame.shape}
        )
        for start in range(0, len(frame), 250_000):
            frame.iloc[start:start + 250_000].to_numpy(dtype=dtype).tofile(file)


def prepare(week, seed, output):
    key = f"{week}_s{seed}"
    reference = json.loads((ROOT / "results/rq2_age_visual/rcc_full" / f"{key}.json").read_text())
    routing = ROOT / "results/familiarity_routing/folds"
    match = json.loads((routing / f"{key}.json").read_text())
    counts = pd.read_parquet(routing / f"{key}.parquet",
                             columns=[f"n_target_{s}" for s in SEGMENTS]).sort_index()
    val = reference["val_week"]
    train = reference["train_weeks"]
    if reference["sample"] != 1.0 or not max(train) < val < week:
        raise ValueError("Expected a full chronological reference fold")

    tx = load_transactions()
    customers = pd.Index(load_customers()["customer_id"])
    selected = np.ones(len(customers), dtype=bool)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = output / "fold.json"
    identity = {"train_weeks": train, "validation_week": val, "test_week": week, "seed": seed}
    schema = None
    if manifest.is_file():
        previous = json.loads(manifest.read_text())
        if any(previous[name] != value for name, value in identity.items()):
            raise ValueError("The existing cache belongs to another fold")
        schema = {name: previous[name] for name in ("numeric", "categorical")}
    stats = {}
    for date in (*train, val, week):
        row_dir = output / date
        ready = row_dir / "ready.json"
        if ready.is_file():
            if schema is None:
                raise ValueError("A completed cache needs its feature manifest")
            stats[date] = json.loads(ready.read_text())
            print(f"{date}: reusing {stats[date]['pairs']:,} prepared pairs", flush=True)
            continue
        split = make_split(date, tx=tx)
        pairs = read_nonvisual_pairs(date, selected, training=date in train, seed=seed)
        rows = with_global_multimodal(split, pairs)
        del pairs
        features = [name for name in rows if name not in ID_COLS]
        categories = [name for name in features if name.startswith("a_")]
        numeric = [name for name in features if name not in categories]
        this_schema = {"numeric": numeric, "categorical": categories}
        if schema is not None and schema != this_schema:
            raise ValueError(f"Feature schema changed in {date}")
        schema = this_schema
        row_dir.mkdir(exist_ok=True)
        save_array(row_dir / "numeric.npy", rows[numeric], np.float32)
        save_array(row_dir / "categorical.npy", rows[categories].fillna(-1), np.int32)
        exact = rows["pair_n_bought"].gt(0).to_numpy()
        familiar = rows["pair_prod_n_bought"].gt(0).to_numpy()
        if (exact & ~familiar).any():
            raise ValueError(f"Invalid exact-repeat flag in {date}")
        np.save(row_dir / "familiarity.npy", np.where(exact, 0, np.where(familiar, 1, 2)).astype(np.int8))
        np.save(row_dir / "label.npy", rows["label"].to_numpy(dtype=np.int8))
        n_positive = int(rows["label"].sum())
        if date not in train:
            np.save(row_dir / "uid.npy", rows["uid"].to_numpy(dtype=np.int32))
            truth = pd.Series({key: len(items) for key, items in split.truth.items()}, name="purchases").sort_index()
            if date == week:
                if len(rows) != match["candidates"] or n_positive != match["candidate_positives"]:
                    raise ValueError("Test pool differs from the archived LightGBM fold")
                pd.testing.assert_index_equal(truth.index, counts.index, check_names=False)
                if not np.array_equal(truth.to_numpy(), counts.sum(axis=1).to_numpy()):
                    raise ValueError("Test purchase totals differ from the archived fold")
                truth = pd.concat([truth, counts], axis=1)
            else:
                truth = truth.to_frame()
            truth.index.name = "customer_id"
            truth["uid"] = customers.get_indexer(truth.index).astype(np.int32)
            truth.reset_index().to_parquet(row_dir / "truth.parquet", index=False)
        stats[date] = {"pairs": len(rows), "positives": n_positive}
        del split, rows, exact, familiar
        if not manifest.is_file():
            manifest.write_text(json.dumps({**identity, **schema}, indent=2) + "\n")
        ready.write_text(json.dumps(stats[date]) + "\n")
        print(f"{date}: {stats[date]['pairs']:,} pairs, {n_positive:,} positives "
              f"({time.monotonic() - started:.0f}s elapsed)", flush=True)
    (output / "prepared.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week", default="2020-09-16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    prepare(options.week, options.seed, options.output)
