"""Pool the three matched H&M seeds and compare incremental ranker features."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_visual_discovery import ARMS, SEGMENTS
from summarize_age_visual_prior import bootstrap_sums
from summarize_three_seed_results import SEEDS

MODELS = (*ARMS, "global_visgate")
CONTRASTS = ((MODELS[2], MODELS[0]), (MODELS[1], MODELS[0]), (MODELS[2], MODELS[1]))


def run(directory, archive, week):
    data, metadata = [], []
    for seed in SEEDS:
        key = f"{week}_s{seed}"
        details = json.loads((directory / f"{key}.json").read_text())
        reference = json.loads((archive / f"{key}.json").read_text())
        raw = pd.read_parquet(directory / f"{key}.parquet").sort_index()
        if (details["seed"] != seed or details["test_week"] != week or details["test_buyers"] != len(raw)
                or details["test_buyers"] != reference["buyers"]
                or details["test_candidate_positives"] != sum(reference["in_pool"].values())
                or not raw.index.is_unique):
            raise ValueError("Evaluation population or candidate positives differ")
        record = {}
        for model in MODELS:
            record["all", model] = raw.filter(regex=f"^{model}_contribution_").sum(axis=1)
            for segment in SEGMENTS:
                record[segment, model] = raw[f"{model}_ap_{segment}"]
        scores = pd.DataFrame(record)
        for model in ARMS:
            if not np.isclose(scores["all", model].mean(), details["reference_map12"][model], atol=1e-7):
                raise ValueError("Native ranking reference does not reconcile")
        if not np.allclose(scores["all", MODELS[2]], raw["global_visgate_MAP"]):
            raise ValueError("VisGate contribution does not reconcile")
        data.append(scores)
        metadata.append({"seed": seed, "test_buyers": len(raw), "ranker_trees": details["trees"],
                         "visgate_epoch": details["frozen_visgate"]["best_epoch"],
                         "visgate_score_split_gain_fraction": details["visgate_feature_gain_fraction"],
                         **{f"{seg}_{arm}_map12": float(scores[seg, arm].mean())
                            for seg in ("all", *SEGMENTS) for arm in MODELS}})
    for frame in data[1:]:
        pd.testing.assert_index_equal(frame.index, data[0].index)
        pd.testing.assert_frame_equal(frame.notna(), data[0].notna())
    pooled = sum(data) / len(data)
    rng = np.random.default_rng(2028)
    rows = []
    for segment in ("all", *SEGMENTS):
        frame = pooled[segment].dropna()
        draws = bootstrap_sums(frame.to_numpy(), rng) / len(frame)
        for a, b in CONTRASTS:
            point = (frame[a] - frame[b]).mean()
            i, j = frame.columns.get_loc(a), frame.columns.get_loc(b)
            low, high = np.quantile(draws[:, i] - draws[:, j], [0.025, 0.975])
            per_seed = np.array([(f[segment, a] - f[segment, b]).mean() for f in data])
            rows.append({"segment": segment, "model_a": a, "model_b": b, "buyers": len(frame),
                         "map12_a": frame[a].mean(), "map12_b": frame[b].mean(), "delta_map12": point,
                         "ci95_low": low, "ci95_high": high, "seed_sd": per_seed.std(ddof=1),
                         "positive_seeds": int((per_seed > 0).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(directory / "summary.csv", index=False)
    pd.DataFrame(metadata).to_csv(directory / "per_seed.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--week", default="2020-09-16")
    args = p.parse_args()
    run(args.directory, args.archive, args.week)
