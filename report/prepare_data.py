"""Create the three H&M parquet inputs used by the experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EVENT = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]


def prepare(raw, output):
    output.mkdir(parents=True, exist_ok=True)
    artifacts = [output / n for n in ("articles.parquet", "customers_clean.parquet", "transactions_clean.parquet")]
    existing = [p for p in artifacts if p.exists()]
    if existing:
        raise FileExistsError(f"Output already contains {existing[0].name}")

    articles = pd.read_csv(raw / "articles.csv", dtype={"article_id": "string", "product_code": "string"})
    articles.to_parquet(artifacts[0], compression="zstd", index=False)
    print(f"{len(articles):,} articles", flush=True)

    customers = pd.read_csv(raw / "customers.csv", dtype={"customer_id": "string", "postal_code": "string"},
                            keep_default_na=False, na_values=[""])
    for name in ("FN", "Active"):
        customers[name] = customers[name].fillna(0).astype("int8")
    news = customers["fashion_news_frequency"].replace({"None": "NONE"})
    customers["fashion_news_frequency"] = news.astype("category")
    customers["club_member_status"] = customers["club_member_status"].astype("category")
    most_common = customers["postal_code"].value_counts().index[0]
    placeholder = customers["postal_code"].eq(most_common).fillna(False)
    customers["postal_code_known"] = ~placeholder
    customers.loc[placeholder, "postal_code"] = pd.NA
    customers["age"] = customers["age"].astype("Int16")
    customers.to_parquet(artifacts[1], compression="zstd", index=False)
    print(f"{len(customers):,} customer records", flush=True)

    transactions = pd.read_csv(raw / "transactions_train.csv", parse_dates=["t_dat"],
                               dtype={"customer_id": "string", "article_id": "string", "price": "float64"})
    transactions["sales_channel_id"] = transactions["sales_channel_id"].astype("int8")
    clean = transactions.groupby(EVENT, as_index=False, sort=False).size().rename(columns={"size": "quantity"})
    if clean["quantity"].sum() != len(transactions):
        raise ValueError("Some transaction records were lost during aggregation")
    clean["quantity"] = clean["quantity"].astype("int16")
    clean.to_parquet(artifacts[2], compression="zstd", index=False)
    print(f"{len(transactions):,} records aggregated to {len(clean):,} events", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=root / "data/raw")
    parser.add_argument("--output", type=Path, default=root / "data/interim")
    args = parser.parse_args()
    prepare(args.raw, args.output)
