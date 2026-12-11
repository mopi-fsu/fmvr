"""Summarize matched visual lift by purchase type, clustering uncertainty by buyer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, SEGMENTS
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import FACTORIAL_WEEKS, SEEDS


def load_folds(directory):
    pooled, by_seed, coverage = [], {seed: [] for seed in SEEDS}, []
    for week in FACTORIAL_WEEKS:
        frames = []
        for seed in SEEDS:
            path = directory / f"{week}_s{seed}"
            j = json.loads(path.with_suffix(".json").read_text())
            f = pd.read_parquet(path.with_suffix(".parquet")).sort_index()
            if j["week"] != week or j["seed"] != seed or j["buyers"] != len(f) or not f.index.is_unique:
                raise ValueError(f"Invalid discovery fold: {path}")
            if seed == SEEDS[0]:
                frame_ref, metadata_ref = f, j
                coverage.extend({"week": week, "segment": s, "target_pairs": j["target"][s],
                                 "candidate_hits": j["in_pool"][s]} for s in SEGMENTS)
            else:
                pd.testing.assert_index_equal(f.index, frame_ref.index)
                pd.testing.assert_frame_equal(f[["history", *[f"n_target_{s}" for s in SEGMENTS]]],
                                              frame_ref[["history", *[f"n_target_{s}" for s in SEGMENTS]]])
                for key in ("target", "in_pool"):
                    if j[key] != metadata_ref[key]:
                        raise ValueError(f"Target counts differ across seeds for {week}")
            frames.append(f)
            by_seed[seed].append(f.assign(week=week))
        values = [c for c in frames[0] if c.startswith(ARMS)]
        mean = frames[0].copy()
        mean[values] = sum(f[values] for f in frames) / len(SEEDS)
        pooled.append(mean.assign(week=week))
    return pd.concat(pooled), pd.concat(
        [f.assign(seed=seed) for seed, frames in by_seed.items() for f in frames]
    ), pd.DataFrame(coverage)


def summarize(scores, seeds):
    rng = np.random.default_rng(0)
    results = []
    for group in ("all", "5+"):
        frame = scores if group == "all" else scores.loc[scores["history"].eq("5+")]
        seed_frame = seeds if group == "all" else seeds.loc[seeds["history"].eq("5+")]
        for metric in ("contribution", "ap"):
            # One common customer resample for the three paired segment estimates.
            diffs = pd.DataFrame({
                s: frame[f"{ARMS[1]}_{metric}_{s}"] - frame[f"{ARMS[0]}_{metric}_{s}"]
                for s in SEGMENTS
            })
            matrix = pd.concat([diffs.fillna(0), diffs.notna().astype(int)], axis=1)
            matrix = matrix.groupby(level="customer_id").sum().to_numpy()
            draws = bootstrap_sums(matrix, rng)
            lows, highs = np.quantile(draws[:, :3] / draws[:, 3:], [.025, .975], axis=0)
            for i, seg in enumerate(SEGMENTS):
                text = f"{ARMS[0]}_{metric}_{seg}"
                image = f"{ARMS[1]}_{metric}_{seg}"
                seed_means = seed_frame.groupby("seed")[[text, image]].mean()
                per_seed_lift = seed_means[image] - seed_means[text]
                results.append({
                    "history": group, "metric": metric, "segment": seg,
                    "buyer_weeks": int(diffs[seg].count()),
                    "target_pairs": int(frame[f"n_target_{seg}"].sum()),
                    "global_text": frame[text].mean(),
                    "global_multimodal": frame[image].mean(),
                    "delta_map12": diffs[seg].mean(),
                    "delta_across_seed_sd": per_seed_lift.std(),
                    "ci95_low": lows[i], "ci95_high": highs[i],
                })
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    scores, seeds, coverage = load_folds(args.directory)
    coverage_total = coverage.groupby("segment", sort=False)[["target_pairs", "candidate_hits"]].sum()
    coverage_total["candidate_recall"] = coverage_total["candidate_hits"] / coverage_total["target_pairs"]
    coverage_total.to_csv(args.directory / "coverage.csv")

    summary = summarize(scores, seeds)
    summary.to_csv(args.directory / "summary.csv", index=False)
    weekly = (seeds.select_dtypes("number").assign(week=seeds["week"].to_numpy())
              .groupby(["week", "seed"]).mean().reset_index())
    weekly.to_csv(args.directory / "weekly.csv", index=False)
    print(coverage_total.round(6).to_string())
    print(summary.round(8).to_string(index=False))


if __name__ == "__main__":
    main()
