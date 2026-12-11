"""Test visual age-group prediction on later purchases from disjoint customers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rq1_age_visual import META_COLS, ROOT, mean_profile
from hmrec.avp import load_embeddings
from hmrec.data import INTERIM, load_articles, load_customers

START, SPLIT, STOP = map(pd.Timestamp, ("2019-09-18", "2020-03-18", "2020-09-16"))
OUT = ROOT / "results" / "rq2_age_visual" / "rq1_temporal_placebo.csv"


def cohort(tx, ages, item_index, rng):
    tx = tx.loc[tx["customer_id"].isin(ages.index), ["customer_id", "article_id", "t_dat"]]
    recent = (tx.sort_values("t_dat", ascending=False, kind="stable")
              .drop_duplicates(["customer_id", "article_id"]))
    counts = recent["customer_id"].value_counts()
    groups = ages.reindex(counts[counts.ge(5)].index)
    picked = pd.Index(np.concatenate([
        rng.choice(groups.index[groups.eq(group)], 4000, replace=False)
        for group in groups.cat.categories if group != "unknown"
    ]))
    recent = recent[recent["customer_id"].isin(picked)].groupby("customer_id", sort=False).head(5)
    return (picked.get_indexer(recent["customer_id"]), item_index.get_indexer(recent["article_id"]),
            groups.cat.codes.reindex(picked).to_numpy())


def profile(vectors, sample):
    rows, items, y = sample
    return mean_profile(rows, items, vectors, len(y))


def fit(name, train, test, base_train, base_test, vectors=None):
    x, z = base_train, base_test
    if vectors is not None:
        x = np.column_stack([x, profile(vectors, train)])
        z = np.column_stack([z, profile(vectors, test)])
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=0.1, max_iter=1500, tol=0.001).fit(scale.transform(x), train[2])
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError(f"{name} did not converge")
    correct = (model.predict(scale.transform(z)) == test[2]).astype(float)
    print(f"{name}: {correct.mean():.5f} ({model.n_iter_.max()} iterations)", flush=True)
    return correct


def main():
    rng = np.random.default_rng(47)
    ages = load_customers().dropna(subset="age").set_index("customer_id")["age_group"]
    partition = rng.random(len(ages)) < 0.5
    articles = load_articles().set_index("article_id")
    ids = articles.index.to_numpy()
    columns = ["customer_id", "article_id", "t_dat", "price"]
    tx = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=columns,
                         filters=[("t_dat", ">=", START), ("t_dat", "<", SPLIT)])
    price = tx.groupby("article_id")["price"].mean().reindex(ids)
    train = cohort(tx, ages[partition], articles.index, rng)
    del tx
    tx = pd.read_parquet(INTERIM / "transactions_clean.parquet", columns=columns[:3],
                         filters=[("t_dat", ">=", SPLIT), ("t_dat", "<", STOP)])
    test = cohort(tx, ages[~partition], articles.index, rng)
    del tx
    print(f"{len(train[2]):,} training and {len(test[2]):,} test customers", flush=True)

    ptype = articles["product_type_no"].fillna(-1).to_numpy()
    cutpoints = price.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    bands = np.where(price.isna(), -1, np.searchsorted(cutpoints, price.to_numpy(), side="right"))
    strata = pd.DataFrame({"type": ptype, "price_band": bands}).groupby(["type", "price_band"]).indices
    image, _ = load_embeddings(ids)
    text, _ = load_embeddings(ids, "fashionclip_text")
    one_hot = []
    for col in META_COLS:
        code = pd.factorize(articles[col].fillna(-1))[0]
        one_hot.append(sp.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), code))))
    meta = sp.hstack(one_hot).tocsr()
    x = np.column_stack([profile(a, train) for a in (meta, text)])
    z = np.column_stack([profile(a, test) for a in (meta, text)])
    keep = x.std(axis=0) > 0
    x, z = x[:, keep], z[:, keep]

    base = fit("metadata_text", train, test, x, z)
    real = fit("metadata_text_image", train, test, x, z, image)
    placebos = []
    for i in range(5):
        shuffled = np.arange(len(ids))
        for group in strata.values():
            shuffled[group] = rng.permutation(group)
        placebos.append(fit(f"shuffle_{i}", train, test, x, z, image[shuffled]))
    placebo = np.mean(placebos, axis=0)
    summary = [
        {"variant": "metadata_text", "balanced_accuracy": base.mean()},
        {"variant": "metadata_text_image", "balanced_accuracy": real.mean()},
        {"variant": "metadata_text_shuffled_image_mean", "balanced_accuracy": placebo.mean()},
    ]
    for name, values in (("real_minus_text", real - base), ("real_minus_shuffled_image", real - placebo)):
        draws = np.concatenate([
            values[rng.integers(len(values), size=(50, len(values)))].mean(axis=1) for _ in range(40)
        ])
        low, high = np.quantile(draws, [0.025, 0.975])
        summary.append({"variant": name, "balanced_accuracy_delta": values.mean(),
                        "ci95_low": low, "ci95_high": high})
    out = pd.DataFrame(summary)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
