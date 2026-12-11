"""Summarize matched final-week TabM and LightGBM runs across three seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
METHODS = {
    "lightgbm_ungated": "global_multimodal",
    "lightgbm_m1": "masked_photo",
    "tabm_ungated": None,
    "tabm_m1": None,
}
SAME_SETTINGS = (
    "test_week", "validation_week", "train_weeks", "numeric", "categorical",
    "tabm_version", "ensemble", "width", "blocks", "batch", "epoch_limit",
    "patience", "test_buyers", "test_pairs",
)


def summarize(results, reference):
    archived = pd.read_csv(reference).query("segment == 'all'")
    archived = archived.set_index(["week", "seed", "method"])["map12"]
    first_settings = None
    seed_scores, seed_contrasts = [], []
    for seed in SEEDS:
        folder = results if seed == 0 else results / f"seed-{seed}"
        settings = json.loads((folder / "settings.json").read_text())
        if settings["seed"] != seed:
            raise ValueError(f"Expected seed {seed} in {folder}")
        if first_settings is None:
            first_settings = settings
        elif any(settings[name] != first_settings[name] for name in SAME_SETTINGS):
            raise ValueError(f"Seed {seed} changed the fold or training settings")

        scores = pd.read_csv(folder / "summary.csv", index_col="method").reindex(METHODS)
        if not np.isfinite(scores["MAP"]).all():
            raise ValueError(f"Missing MAP@12 in seed {seed}")
        for model, method in METHODS.items():
            if method is not None:
                expected = archived.loc[settings["test_week"], seed, method]
                if not np.isclose(scores.loc[model, "MAP"], expected, atol=1e-12, rtol=0):
                    raise ValueError(f"Archived LightGBM mismatch for {model} in seed {seed}")
        seed_scores.append(scores.reset_index().assign(seed=seed))

        paired = pd.read_csv(folder / "paired.csv")
        overall = paired.loc[paired["metric"].eq("MAP")]
        expected = overall["model"].map(scores["MAP"]) - overall["reference"].map(scores["MAP"])
        if not np.allclose(overall["delta"], expected, atol=1e-12, rtol=0):
            raise ValueError(f"Paired MAP@12 differences do not reconcile in seed {seed}")
        if not overall["buyers"].eq(settings["test_buyers"]).all():
            raise ValueError(f"Paired comparison used a different test population in seed {seed}")
        seed_contrasts.append(paired.assign(seed=seed))

    scores = pd.concat(seed_scores, ignore_index=True)
    contrasts = pd.concat(seed_contrasts, ignore_index=True)
    result = scores.groupby("method")["MAP"].agg(mean_map12="mean", seed_sd="std").reindex(METHODS)
    summaries = contrasts.groupby(["model", "reference", "metric"])["delta"].agg(
        mean_delta="mean", seed_sd="std", positive_seeds=lambda v: int(v.gt(0).sum()),
        negative_seeds=lambda v: int(v.lt(0).sum())
    )
    scores.to_csv(results / "scores_3_seeds.csv", index=False)
    result.to_csv(results / "summary_3_seeds.csv")
    contrasts.to_csv(results / "paired_by_seed.csv", index=False)
    summaries.to_csv(results / "contrasts_3_seeds.csv")
    print(scores.pivot(index="method", columns="seed", values="MAP").reindex(METHODS).to_string())
    print(result.to_string())
    print(summaries.xs("MAP", level="metric").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/tabm_reranking_pilot")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/familiarity_routing/weekly.csv")
    args = parser.parse_args()
    summarize(args.results, args.reference)
