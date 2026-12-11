"""Validate concept axes and test their association with positive-pair rank changes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from summarize_discovery_retrieval import TRAIN_WEEKS, TEST_WEEKS
from hmrec.avp import DECAY_DAYS, PROFILE_WEEKS, EMB_DIR, _unit
from hmrec.data import INTERIM, load_articles

VALIDATED_AXES = ("lightness", "pattern")
VALIDATION_LABELS = {
    "lightness": ("perceived_colour_value_name", {"Light", "Dusty Light"}, {"Dark"}),
    "pattern": ("graphical_appearance_name",
                {"All over pattern", "Stripe", "Check", "Dot", "Front print", "Placement print", "Other pattern"},
                {"Solid"}),
}


def catalog_scores(folder):
    file = np.load(folder / "concept_axes.npz")
    ids = (EMB_DIR / "fashionclip_ids.txt").read_text().splitlines()
    embeddings = np.load(EMB_DIR / "fashionclip.npy")
    scores = _unit(embeddings) @ file["directions"].T
    raw = pd.DataFrame(scores, columns=file["names"], index=pd.Index(ids, name="article_id"))
    articles = load_articles().set_index("article_id")
    data = articles.join(raw, how="inner")
    records = []
    for axis, (column, yes, no) in VALIDATION_LABELS.items():
        eligible = data.loc[data[column].isin(yes | no)].assign(y=lambda x: x[column].isin(yes))
        for garment, group in eligible.groupby("product_type_no"):
            n_pos = group["y"].sum()
            n_neg = len(group) - n_pos
            if min(n_pos, n_neg) >= 20:
                records.append({"axis": axis, "type": garment, "positives": n_pos, "negatives": n_neg,
                                "auc": roc_auc_score(group["y"], group[axis])})
    checks = pd.DataFrame(records)
    checks.to_csv(folder / "catalog_validation_by_type.csv", index=False)
    summary = checks.groupby("axis").agg(types=("type", "size"), positives=("positives", "sum"),
                                        negatives=("negatives", "sum"), macro_auc=("auc", "mean"))
    summary.to_csv(folder / "catalog_validation.csv")
    print(summary.to_string(), flush=True)
    # Center each axis within garment type before constructing history profiles.
    keys = data["product_type_no"]
    data[list(VALIDATED_AXES)] -= data.groupby(keys)[list(VALIDATED_AXES)].transform("mean")
    return data[["product_type_no", *VALIDATED_AXES]]


def ranked_pairs(folder, week, scores):
    seeds = [pd.read_parquet(folder / f"{week}_s{s}_pair_ranks.parquet").set_index(["customer_id", "article_id"])
             .sort_index() for s in range(3)]
    base = seeds[0].loc[seeds[0]["segment"].eq("new_product_family")].copy()
    ranks = ["global_text_rank", "global_multimodal_rank"]
    for s in seeds[1:]:
        pd.testing.assert_index_equal(s.index, seeds[0].index)
        if not s["segment"].equals(seeds[0]["segment"]):
            raise ValueError("Pair segments differ across seeds")
    logged = [np.log(s.loc[base.index, ranks]).rename(columns=lambda c: c + "_log") for s in seeds]
    logger = sum(logged) / len(seeds)
    base = base.drop(columns=ranks + ["segment"]).join(logger)
    base["log_rank_gain"] = base["global_text_rank_log"] - base["global_multimodal_rank_log"]
    base = base.reset_index().join(scores, on="article_id")
    cutoff = pd.Timestamp(week)
    tx = pd.read_parquet(INTERIM / "transactions_clean.parquet",
                         columns=["customer_id", "article_id", "quantity", "t_dat"],
                         filters=[("t_dat", ">=", cutoff - pd.Timedelta(weeks=PROFILE_WEEKS)), ("t_dat", "<", cutoff)])
    history = tx.loc[tx["customer_id"].isin(base["customer_id"])].join(scores[list(VALIDATED_AXES)], on="article_id")
    history = history.dropna(subset=list(VALIDATED_AXES))
    weight = history["quantity"] / (1 + (cutoff - history["t_dat"]).dt.days / DECAY_DAYS)
    sums = history[list(VALIDATED_AXES)].mul(weight, axis=0).assign(weight=weight).groupby(history["customer_id"]).sum()
    profiles = sums[list(VALIDATED_AXES)].div(sums["weight"], axis=0).add_prefix("history_")
    base = base.join(profiles, on="customer_id").dropna(subset=[*VALIDATED_AXES, *profiles.columns])
    for axis in VALIDATED_AXES:
        base[f"match_{axis}"] = -(base[axis] - base[f"history_{axis}"]).abs()
    return base.assign(week=week)


def fit(frame, scale, partition):
    frame = frame.copy()
    features = [f"match_{axis}" for axis in VALIDATED_AXES]
    frame["log_price"] = np.log(frame["i_mean_price"].clip(lower=1e-7))
    frame["log_popularity"] = np.log1p(frame["i_pop_1w"])
    frame["log_history"] = np.log1p(frame["u_n_tx"])
    features += ["log_price", "log_popularity", "log_history",
                 "global_text_avp_sim_p", "global_text_avp_res_p", "global_text_avp_sim_q",
                 *VALIDATED_AXES, *[f"history_{a}" for a in VALIDATED_AXES]]
    x = frame[features].copy()
    x[[f"match_{a}" for a in VALIDATED_AXES]] /= scale
    for col in x.columns:
        # Missingness is model input information, especially for historical prices.
        if x[col].isna().any():
            x[f"missing_{col}"] = x[col].isna().astype("float64")
        x[col] = x[col].fillna(x[col].median())
    x["baseline_log_rank"] = frame["global_text_rank_log"]
    x["baseline_log_rank2"] = x["baseline_log_rank"] ** 2
    x = pd.concat([x, pd.get_dummies(frame[["week", "product_type_no"]].astype(str),
                                     drop_first=True, dtype=float)], axis=1)
    x = x.loc[:, x.nunique() > 1].assign(intercept=1.0)
    matrix = x.to_numpy()
    y = frame["log_rank_gain"].to_numpy()
    gram_inv = np.linalg.pinv(matrix.T @ matrix, hermitian=True)
    coef = gram_inv @ (matrix.T @ y)
    resid = y - matrix @ coef
    grouped = pd.DataFrame(matrix * resid[:, None]).groupby(frame["customer_id"].to_numpy()).sum().to_numpy()
    clust = grouped @ gram_inv
    se = np.linalg.norm(clust, axis=0) * np.sqrt(len(clust) / (len(clust) - 1))
    out = []
    for axis in VALIDATED_AXES:
        j = x.columns.get_loc(f"match_{axis}")
        out.append({"partition": partition, "axis": axis, "purchased_pairs": len(x),
                    "buyers": len(clust), "log_rank_gain_per_sd": coef[j],
                    "ci95_low": coef[j] - 1.96 * se[j], "ci95_high": coef[j] + 1.96 * se[j],
                    "p_value": 2 * norm.sf(abs(coef[j] / se[j]))})
    return out


def main(folder, catalog_only, select_only):
    scores = catalog_scores(folder)
    if catalog_only:
        return
    weeks = TRAIN_WEEKS if select_only else (*TRAIN_WEEKS, *TEST_WEEKS)
    pairs = {week: ranked_pairs(folder, week, scores) for week in weeks}
    first = pd.concat([pairs[w] for w in TRAIN_WEEKS], ignore_index=True)
    scale = first[[f"match_{a}" for a in VALIDATED_AXES]].std()
    validation = pd.DataFrame(fit(first, scale, "validation"))
    axis = validation.loc[validation["log_rank_gain_per_sd"].abs().idxmax(), "axis"]
    (folder / "selected_axis.txt").write_text(axis + "\n")
    if select_only:
        print(validation.to_string(index=False))
        print(f"Selected for ablation: {axis}")
        return
    last = pd.concat([pairs[w] for w in TEST_WEEKS], ignore_index=True)
    results = pd.DataFrame([*validation.to_dict("records"), *fit(last, scale, "test"),
                            *[r for week, data in pairs.items() for r in fit(data.reset_index(drop=True), scale, week)]])
    results.to_csv(folder / "rank_associations.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    main(args.folder, args.catalog_only, args.select_only)
