"""Summarize matched familiarity-routing folds and paired buyer-level differences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS as REFERENCES, SEGMENTS
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import FACTORIAL_WEEKS, SEEDS
from test_familiarity_routing import ARMS

MODELS = (*REFERENCES, *ARMS)
CONTRASTS = (
    ("global_visgate", "global_text"),
    ("global_multimodal", "global_text"),
    ("masked_photo", "global_multimodal"),
    ("ungated_hybrid", "global_multimodal"),
    ("routed_hybrid", "ungated_hybrid"),
    ("routed_hybrid", "masked_photo"),
    ("routed_hybrid", "global_multimodal"),
)


def load(root, archive):
    weekly = []
    by_seed = {s: [] for s in SEEDS}
    for week in FACTORIAL_WEEKS:
        first = None
        for seed in SEEDS:
            key = f"{week}_s{seed}"
            p = root / key
            details = json.loads(p.with_suffix(".json").read_text())
            ref = json.loads((archive / f"{key}.json").read_text())
            raw = pd.read_parquet(p.with_suffix(".parquet")).sort_index()
            if (details["week"] != week or details["seed"] != seed
                    or details["buyers"] != len(raw) or details["buyers"] != ref["buyers"]
                    or details["candidate_positives"] != sum(ref["in_pool"].values())
                    or not raw.index.is_unique):
                raise ValueError(f"Candidate or customer totals differ in {key}")
            values = {}
            for model in MODELS:
                parts = [f"{model}_contribution_{s}" for s in SEGMENTS]
                values["all", model] = raw[parts].sum(axis=1)
                for segment in SEGMENTS:
                    values[segment, model] = raw[f"{model}_ap_{segment}"]
            frame = pd.DataFrame(values)
            if first is None:
                first = frame
            else:
                pd.testing.assert_index_equal(frame.index, first.index)
                pd.testing.assert_frame_equal(frame.notna(), first.notna())
            for (segment, arm), value in frame.mean().items():
                weekly.append({"week": week, "seed": seed, "segment": segment, "method": arm,
                               "map12": value, "buyers": int(frame[segment, arm].count())})
            by_seed[seed].append(frame)
    return {s: pd.concat(by_seed[s]) for s in SEEDS}, pd.DataFrame(weekly)


def run(root, archive):
    by_seed, weekly = load(root, archive)
    pooled = sum(by_seed.values()) / len(by_seed)
    rng = np.random.default_rng(2032)
    rows, comparisons = [], []
    for segment in ("all", *SEGMENTS):
        frame = pooled[segment].dropna()
        clustered = frame.assign(n=1).groupby(level="customer_id").sum().to_numpy()
        draws = bootstrap_sums(clustered, rng)
        means = frame.mean()
        for model in MODELS:
            seed_means = [f[segment, model].mean() for f in by_seed.values()]
            rows.append({"segment": segment, "method": model, "buyer_weeks": len(frame),
                         "map12": means[model], "seed_sd": np.std(seed_means, ddof=1)})
        for a, b in CONTRASTS:
            i, j = frame.columns.get_loc(a), frame.columns.get_loc(b)
            limits = np.quantile((draws[:, i] - draws[:, j]) / draws[:, -1], [.025, .975])
            deltas = [(f[segment, a] - f[segment, b]).mean() for f in by_seed.values()]
            comparisons.append({"segment": segment, "model_a": a, "model_b": b,
                                "delta_map12": means[a] - means[b], "ci95_low": limits[0],
                                "ci95_high": limits[1], "seed_sd": np.std(deltas, ddof=1)})
    dest = root.parent
    pd.DataFrame(rows).to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(dest / "paired.csv", index=False)
    weekly.to_csv(dest / "weekly.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folds", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    run(args.folds, args.archive)
