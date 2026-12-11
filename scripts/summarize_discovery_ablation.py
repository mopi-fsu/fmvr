"""Report paired MAP@12 effects of concept removal and matched controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_age_visual_prior import bootstrap_sums
from summarize_discovery_retrieval import TEST_WEEKS
from diagnose_visual_discovery import SEGMENTS

MODELS = ("global_text", "global_multimodal", "concept_removed", "control_removed")
CONTRASTS = (("global_multimodal", "global_text"), ("concept_removed", "global_text"),
             ("control_removed", "global_text"), ("global_multimodal", "concept_removed"),
             ("global_multimodal", "control_removed"), ("control_removed", "concept_removed"))


def main(folder):
    weeks = []
    weekly = []
    metadata = []
    for w in TEST_WEEKS:
        seeds = []
        for seed in range(3):
            stem = folder / f"{w}_s{seed}"
            m = json.loads(stem.with_suffix(".json").read_text())
            if (m["week"], m["seed"]) != (w, seed):
                raise ValueError(f"Incorrect ablation metadata for {stem}")
            metadata.append(m)
            raw = pd.read_parquet(stem.with_suffix(".parquet")).sort_index()
            metrics = {}
            for model in MODELS:
                metrics[f"new_family_AP_{model}"] = raw[f"{model}_ap_new_product_family"]
                metrics[f"overall_AP_{model}"] = raw[[f"{model}_contribution_{s}" for s in SEGMENTS]].sum(axis=1)
            f = pd.DataFrame(metrics)
            weekly.append({"week": w, "seed": seed, **f.mean().to_dict()})
            seeds.append(f)
        for f in seeds[1:]:
            pd.testing.assert_index_equal(f.index, seeds[0].index)
        weeks.append(sum(seeds) / len(seeds))
    data = pd.concat(weeks)
    results = []
    rng = np.random.default_rng(81)
    for metric in ("new_family_AP", "overall_AP"):
        d = data[[f"{metric}_{m}" for m in MODELS]].dropna()
        model_scores = d.to_numpy()
        aggregates = d.assign(n=1).groupby(level="customer_id").sum().to_numpy()
        draws = bootstrap_sums(aggregates, rng)
        for a, b in CONTRASTS:
            i, j = MODELS.index(a), MODELS.index(b)
            ci = np.quantile((draws[:, i] - draws[:, j]) / draws[:, -1], [0.025, 0.975])
            results.append({"metric": metric, "model_a": a, "model_b": b, "buyer_weeks": len(d),
                            "mean_a": model_scores[:, i].mean(), "mean_b": model_scores[:, j].mean(),
                            "delta_map12": (model_scores[:, i] - model_scores[:, j]).mean(),
                            "ci95_low": ci[0], "ci95_high": ci[1]})
    summary = pd.DataFrame(results)
    summary.to_csv(folder / "ablation_summary.csv", index=False)
    pd.DataFrame(weekly).to_csv(folder / "ablation_weekly.csv", index=False)
    pd.DataFrame(metadata).to_csv(folder / "ablation_projection_checks.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
