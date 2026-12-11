"""RQ1: do age groups show distinct visual preferences?

Customers: age known and at least MIN_TX purchases in the 52 weeks before the
test cutoff (2020-09-16). Each customer is summarised by the mean of what they
bought, in four spaces:

    meta     shares of product type, colour, pattern, section, garment group,
             index group (what a metadata-only model knows)
    image    mean FashionCLIP vector
    residual mean style residual (image minus product-type mean): look within type
    text     mean FashionCLIP text vector of name + description (what the words say)
    meta+image, meta+residual, meta+text, meta+text+image, meta+text+residual

The key control for the "visual" claim: meta+text+image vs meta+text, i.e. does
the picture tell us about age beyond the catalogue fields and the description?

1. Separability. Multinomial logistic regression predicts the age group
   (5 classes, balanced sample) with 5-fold CV. Balanced accuracy per space;
   paired bootstrap over customers for image vs meta and meta+image vs meta.
   Ridge regression for age as a number (R^2).
2. Group differences. PERMANOVA-style between-group share of variance of the
   customer profiles, against 200 label permutations, overall and within the
   largest product types (customers' mean look within one type, e.g. only
   their trousers). Correlation of centroid distance with age gap.
3. Typical looks. For each group, popular items furthest along the direction
   from the overall centroid to the group's centroid (results/rq1/typical_items.csv).

Usage:  python scripts/rq1_age_visual.py
Writes results/rq1/{separability.csv, permanova.csv, centroid_distance.csv, typical_items.csv}.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.avp import load_embeddings  # noqa: E402
from hmrec.data import AGE_BINS, AGE_LABELS, load_articles, load_customers, load_transactions  # noqa: E402

OUT = ROOT / "results" / "rq1"
CUTOFF = pd.Timestamp("2020-09-16")
MIN_TX = 5
PER_GROUP = 20_000          # balanced sample for the classifiers
N_PERM = 200
N_BOOT = 2000
META_COLS = ["product_type_no", "colour_group_code", "graphical_appearance_no", "section_no",
             "garment_group_no", "index_group_no"]
rng = np.random.default_rng(0)


def mean_profile(rows: np.ndarray, items: np.ndarray, X, n_rows: int):
    """Row-normalised (customers x features) mean of X over each customer's purchases."""
    A = sp.csr_matrix((np.ones(len(rows)), (rows, items)), shape=(n_rows, X.shape[0]))
    A = sp.diags(1 / np.maximum(A.sum(1).A1, 1)) @ A
    P = A @ X
    return P.toarray() if sp.issparse(P) else np.asarray(P)


def separability(feats: dict[str, np.ndarray], y: np.ndarray, age: np.ndarray) -> pd.DataFrame:
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    correct, rows = {}, []
    for name, X in feats.items():
        t0 = time.time()
        pred = np.zeros(len(y), int)
        agep = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=300, C=0.1).fit(sc.transform(X[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(X[te]))
            agep[te] = Ridge(alpha=10.0).fit(sc.transform(X[tr]), age[tr]).predict(sc.transform(X[te]))
        correct[name] = pred == y
        rows.append({"space": name, "dims": X.shape[1], "balanced_acc": balanced_accuracy_score(y, pred),
                     "age_R2": r2_score(age, agep), "age_MAE": np.abs(age - agep).mean()})
        print(f"  {name:14s} dims {X.shape[1]:4d}  balanced acc {rows[-1]['balanced_acc']:.4f}  "
              f"age R2 {rows[-1]['age_R2']:.4f}  MAE {rows[-1]['age_MAE']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    # Paired bootstrap over customers (classes are balanced, so accuracy = balanced accuracy).
    for a, b in [("image", "meta"), ("residual", "meta"), ("meta+image", "meta"), ("meta+residual", "meta"),
                 ("text", "meta"), ("meta+text", "meta"), ("image", "text"),
                 ("meta+text+image", "meta+text"), ("meta+text+residual", "meta+text")]:
        d = correct[a].astype(float) - correct[b]
        boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
        out.loc[out["space"] == a, f"vs_{b}_diff"] = d.mean()
        out.loc[out["space"] == a, f"vs_{b}_ci_lo"] = np.quantile(boots, 0.025)
        out.loc[out["space"] == a, f"vs_{b}_ci_hi"] = np.quantile(boots, 0.975)
    return out


def permanova(X: np.ndarray, g: np.ndarray, k: int) -> dict:
    """Between-group share of total sum of squares, against label permutations."""
    Xc = X - X.mean(0)
    tot = float((Xc ** 2).sum())

    def share(lab: np.ndarray) -> float:
        G = sp.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(k, len(lab)))
        S = np.asarray(G @ Xc)
        return float(((S ** 2).sum(1) / np.maximum(np.bincount(lab, minlength=k), 1)).sum() / tot)

    obs = share(g)
    null = np.array([share(rng.permutation(g)) for _ in range(N_PERM)])
    return {"between_share": obs, "null_mean": null.mean(), "ratio_to_null": obs / null.mean(),
            "z": (obs - null.mean()) / null.std(), "p": (np.sum(null >= obs) + 1) / (N_PERM + 1), "n": len(g)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tx = load_transactions()
    tx = tx[(tx["t_dat"] < CUTOFF) & (tx["t_dat"] >= CUTOFF - pd.Timedelta(weeks=52))]
    items = np.sort(tx["article_id"].unique())
    E, R = load_embeddings(items)
    T, _ = load_embeddings(items, "fashionclip_text")
    cu = load_customers().set_index("customer_id")
    tx = tx[["customer_id", "article_id"]].drop_duplicates()
    n = tx.groupby("customer_id").size()
    age = cu["age"].astype("float64")
    keep = n.index[(n >= MIN_TX).to_numpy() & age.reindex(n.index).notna().to_numpy()]
    tx = tx[tx["customer_id"].isin(keep)]
    cust = pd.Index(keep)
    rows = cust.get_indexer(tx["customer_id"])
    it = pd.Index(items).get_indexer(tx["article_id"])
    a = age.reindex(cust).to_numpy()
    g = pd.cut(a, AGE_BINS, labels=False).astype(int)
    print(f"customers {len(cust):,}  purchases {len(tx):,}  by group {np.bincount(g).tolist()}  ({time.time() - t0:.0f}s)",
          flush=True)

    arts = load_articles().set_index("article_id").reindex(items)
    blocks = []
    for col in META_COLS:
        code = pd.factorize(arts[col].fillna(-1))[0]
        blocks.append(sp.csr_matrix((np.ones(len(items)), (np.arange(len(items)), code))))
    M_item = sp.hstack(blocks).tocsr()

    # 1. Separability on a balanced sample.
    idx = np.concatenate([rng.choice(np.flatnonzero(g == k), min(PER_GROUP, (g == k).sum()), replace=False)
                          for k in range(5)])
    sel = np.isin(rows, idx)
    rmap = pd.Index(idx).get_indexer(rows[sel])
    meta = mean_profile(rmap, it[sel], M_item, len(idx))
    meta = meta[:, meta.std(0) > 0]
    img = mean_profile(rmap, it[sel], E, len(idx))
    res = mean_profile(rmap, it[sel], R, len(idx))
    txt = mean_profile(rmap, it[sel], T, len(idx))
    feats = {"meta": meta, "image": img, "residual": res, "text": txt,
             "meta+image": np.hstack([meta, img]), "meta+residual": np.hstack([meta, res]),
             "meta+text": np.hstack([meta, txt]), "meta+text+image": np.hstack([meta, txt, img]),
             "meta+text+residual": np.hstack([meta, txt, res])}
    print("1. separability (chance = 0.200)", flush=True)
    sep = separability(feats, g[idx], a[idx])
    sep.to_csv(OUT / "separability.csv", index=False)

    # 2. PERMANOVA on all kept customers, and within the largest product types.
    print("2. between-group share of variance", flush=True)
    P_img = mean_profile(rows, it, E, len(cust))
    P_res = mean_profile(rows, it, R, len(cust))
    P_txt = mean_profile(rows, it, T, len(cust))
    perm = []
    sub = rng.choice(len(cust), min(200_000, len(cust)), replace=False)
    for space, P in [("image", P_img), ("residual", P_res), ("text", P_txt)]:
        r = permanova(P[sub], g[sub], 5)
        perm.append({"scope": "all", "space": space, **r})
        print(f"  all  {space:9s} share {r['between_share']:.5f}  x{r['ratio_to_null']:.0f} null  z {r['z']:.0f}  p {r['p']:.4f}", flush=True)
    ptype = arts["product_type_name"].to_numpy()
    top = pd.Series(ptype[it]).value_counts().index[:8]
    for t in top:
        m = ptype[it] == t
        n_t = np.bincount(rows[m], minlength=len(cust))
        ok = np.flatnonzero(n_t >= 2)
        if len(ok) > 100_000:
            ok = rng.choice(ok, 100_000, replace=False)
        mm = m & np.isin(rows, ok)
        rm = pd.Index(ok).get_indexer(rows[mm])
        P = mean_profile(rm, it[mm], E, len(ok))
        r = permanova(P, g[ok], 5)
        perm.append({"scope": t, "space": "image", **r})
        print(f"  {t:14s} share {r['between_share']:.5f}  x{r['ratio_to_null']:.0f} null  p {r['p']:.4f}  n {len(ok):,}",
              flush=True)
    pd.DataFrame(perm).to_csv(OUT / "permanova.csv", index=False)

    # Centroid distances between age groups vs their age gap.
    dist = []
    for space, P in [("image", P_img), ("residual", P_res), ("text", P_txt)]:
        C = np.vstack([P[g == k].mean(0) for k in range(5)])
        C = C - C.mean(0)
        D = np.linalg.norm(C[:, None] - C[None], axis=-1)
        for i in range(5):
            for j in range(i + 1, 5):
                dist.append({"space": space, "a": AGE_LABELS[i], "b": AGE_LABELS[j], "gap": j - i, "dist": D[i, j]})
    dist = pd.DataFrame(dist)
    dist.to_csv(OUT / "centroid_distance.csv", index=False)
    for space, d in dist.groupby("space"):
        print(f"  centroid distance by group gap ({space}): " +
              "  ".join(f"{k}: {v:.4f}" for k, v in d.groupby("gap")["dist"].mean().items())
              + f"   spearman {d[['gap', 'dist']].corr('spearman').iloc[0, 1]:.2f}", flush=True)

    # 3. Typical looks: popular items furthest along (group centroid - overall centroid).
    sales = np.bincount(it, minlength=len(items))
    pop = np.flatnonzero(sales >= 200)
    mu = P_img.mean(0)
    typ = []
    for k in range(5):
        d = P_img[g == k].mean(0) - mu
        d /= np.linalg.norm(d)
        s = E[pop] @ d
        for rank, j in enumerate(pop[np.argsort(-s)[:12]]):
            typ.append({"age_group": AGE_LABELS[k], "rank": rank + 1, "article_id": items[j], "score": s[np.argsort(-s)[rank]],
                        "product_type": arts["product_type_name"].iloc[j], "colour": arts["colour_group_name"].iloc[j],
                        "sales_52w": int(sales[j])})
    pd.DataFrame(typ).to_csv(OUT / "typical_items.csv", index=False)
    print(pd.DataFrame(typ).groupby("age_group")["product_type"].agg(lambda s: ", ".join(s[:6])).to_string())
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
