"""Train a VisGate reimplementation and evaluate it on H&M's fixed candidate pools.

This adaptation uses 52-week purchase histories, a pretraining window of three
sequence positions, and ID tokens for the Transformer context. The visual gate
fuses the item representations used for scoring. Pretraining uses in-batch
negatives and training uses sampled catalog negatives. Weekly validation MAP@12
selects the checkpoint for the following full weekly holdout.

Model reference: Glisovic et al., https://arxiv.org/abs/2608.10700
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hmrec.data import INTERIM, TARGET_DAYS, load_customers
from hmrec.evaluate import ranking_metrics
from hmrec.seqrec import sequences, vocabulary
from hmrec.visgate import VisGate, freeze_visual_projector

MAX_LEN = 50
HISTORY_WEEKS = 52


def prepare_fold(tx, cutoff, catalog, customers, sample_users):
    truth = tx.loc[tx["t_dat"].ge(cutoff) & tx["t_dat"].lt(cutoff + pd.Timedelta(days=TARGET_DAYS))]
    truth = truth.groupby("customer_id")["article_id"].nunique()
    if sample_users and sample_users < len(truth):
        truth = truth.sample(n=sample_users, random_state=706).sort_index()
    uids = customers.get_indexer(truth.index)
    if (uids < 0).any():
        raise ValueError("Unknown customer in evaluation data")
    truth.index = pd.Index(uids, name="customer_id")
    ids, history, _ = sequences(tx, cutoff, catalog, HISTORY_WEEKS, MAX_LEN - 1,
                                customers=customers.take(uids))
    context = np.zeros((len(uids), MAX_LEN), dtype=np.int64)
    context[:, -1] = len(catalog) + 1
    context[truth.index.get_indexer(customers.get_indexer(ids)), :-1] = history

    path = ROOT / "data/processed/avp" / f"cands_{cutoff:%Y-%m-%d}.parquet"
    file = pq.ParquetFile(path)
    ranks = [c for c in file.schema.names if c.startswith("rank_") and not c.startswith("rank_avp_")]
    pieces = []
    for batch in file.iter_batches(columns=["uid", "iid", "label", *ranks]):
        frame = batch.to_pandas()
        keep = frame[ranks].notna().any(axis=1)
        if sample_users:
            keep &= frame["uid"].isin(uids)
        pieces.append(frame.loc[keep, ["uid", "iid", "label"]])
    candidate = pd.concat(pieces, ignore_index=True).rename(columns={"uid": "customer_id"})
    historical_items = np.sort(tx.loc[tx["t_dat"].lt(cutoff), "article_id"].unique())
    catalog_ix = catalog.get_indexer(historical_items) + 1
    user_rows = truth.index.get_indexer(candidate["customer_id"])
    items = catalog_ix[candidate["iid"].to_numpy()]
    if (user_rows < 0).any() or (items < 1).any():
        raise ValueError("Nonvisual candidate cache does not align with the fold")
    return context, candidate, truth, user_rows, items


@torch.no_grad()
def score_candidates(model, fold, device):
    model.eval()
    history, _, _, rows, items = fold
    autocast = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
        contexts = torch.cat([model.encode(torch.as_tensor(batch, device=device))[:, -1]
                              for batch in np.array_split(history, max(1, (len(history) + 511) // 512))])
        terms = model.item_terms(torch.arange(model.mask_id, device=device))
        scores = np.empty(len(rows), dtype=np.float32)
        for first in range(0, len(rows), 32768):
            last = min(len(rows), first + 32768)
            index = torch.as_tensor(items[first:last], device=device)
            user = torch.as_tensor(rows[first:last], device=device)
            scores[first:last] = model.scores(contexts[user], tuple(t[index] for t in terms)).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite VisGate predictions")
    return scores


def evaluate(model, fold, device):
    _, candidate, truth, _, _ = fold
    scores = score_candidates(model, fold, device)
    return ranking_metrics(candidate, scores, truth).reindex(truth.index, fill_value=0)


def train_epoch(model, x, pool, optimizer, rng, device, batch, n_neg, penalty):
    model.train()
    selected = torch.randperm(len(x), generator=rng)
    losses = []
    autocast = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for idx in selected.split(batch):
        seq = x[idx].to(device)
        valid = seq.ne(0)
        masked = (torch.rand(seq.shape, device=device) < 0.15) & valid
        if not masked.any():
            continue
        targets = seq[masked]
        n = len(targets)
        neg = pool[torch.randint(len(pool), (n_neg,), device=device)]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast):
            context = model.encode(seq.masked_fill(masked, model.mask_id))[masked]
            positive = model.scores(context, model.item_terms(targets))
            shared_terms = tuple(t[None] for t in model.item_terms(neg))
            negatives, decisive, balanced = model.scores(context, shared_terms, regularize=True)
            negatives = negatives.masked_fill(neg[None] == targets[:, None], -torch.inf)
            logits = torch.cat([positive[:, None], negatives], dim=1)
            loss = F.cross_entropy(logits, torch.zeros(n, device=device, dtype=torch.long))
            loss += penalty * (decisive + balanced)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(loss.detach())
    if not losses:
        raise ValueError("No masked interactions in the training epoch")
    return float(torch.stack(losses).mean())


def run(args):
    score_weeks = args.export_weeks or [args.test]
    cutoff = pd.Timestamp(args.validation)
    if any(pd.Timestamp(w) < cutoff + pd.Timedelta(days=TARGET_DAYS) for w in score_weeks):
        raise ValueError("Validation must end before any of the scoring weeks starts")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    started = time.monotonic()
    catalog, visual = vocabulary()
    customers = pd.Index(load_customers()["customer_id"])
    tx = pd.read_parquet(INTERIM / "transactions_clean.parquet",
                         columns=["customer_id", "article_id", "t_dat"])
    _, training, _ = sequences(tx, cutoff, catalog, HISTORY_WEEKS, MAX_LEN)
    training = training[(training > 0).sum(1) >= 2]
    if args.train_users and len(training) > args.train_users:
        chosen = np.random.default_rng(290).choice(len(training), args.train_users, replace=False)
        training = training[chosen]
    pool = torch.as_tensor(np.unique(training[training > 0]), device=device)
    training = torch.from_numpy(training)
    validation = prepare_fold(tx, cutoff, catalog, customers, args.validation_users)
    print(f"{device}: {len(training):,} training sequences, {len(pool):,} training articles, "
          f"{len(validation[2]):,} validation buyers", flush=True)
    model = VisGate(visual, dimension=args.dimension, max_len=MAX_LEN).to(device)
    loss = freeze_visual_projector(model, training, device, args.seed, args.projector_steps)
    print(f"Visual projector completed, final contrastive loss {loss:.4f}", flush=True)
    gate_parameters, core_parameters = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (gate_parameters if "gate" in name else core_parameters).append(parameter)
    optimizer = torch.optim.Adam([
        {"params": core_parameters, "lr": args.lr, "weight_decay": 1e-4},
        {"params": gate_parameters, "lr": 2 * args.lr, "weight_decay": 1e-5},
    ])
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    best, best_epoch, checkpoint = -np.inf, 0, None
    for epoch in range(1, args.epochs + 1):
        beginning = time.monotonic()
        loss = train_epoch(model, training, pool, optimizer, rng, device,
                           args.batch, args.negatives, args.penalty)
        valid = evaluate(model, validation, device)["MAP"].mean()
        print(f"Epoch {epoch}: loss {loss:.5f}, validation MAP@12 {valid:.7f} "
              f"({time.monotonic() - beginning:.1f}s)", flush=True)
        if valid > best:
            best, best_epoch = valid, epoch
            checkpoint = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k != "output"}
    details = {"implementation": "VisGate reimplementation adapted to weekly candidate reranking",
               **settings, "best_epoch": best_epoch, "validation_map12": float(best),
               "training_sequences": len(training)}
    if args.export_weeks:
        del training, validation, pool, optimizer, checkpoint
        for week in score_weeks:
            fold = prepare_fold(tx, pd.Timestamp(week), catalog, customers, sample_users=0)
            pairs = fold[1][["customer_id", "iid"]].rename(columns={"customer_id": "uid"})
            pairs["visgate_score"] = score_candidates(model, fold, device)
            pairs.to_parquet(args.output / f"{week}_s{args.seed}_scores.parquet", index=False)
            print(f"Exported {len(pairs):,} candidate scores for {week}", flush=True)
            del fold, pairs
        details["elapsed_seconds"] = time.monotonic() - started
        (args.output / f"s{args.seed}_settings.json").write_text(json.dumps(details, indent=2) + "\n")
        return

    test = prepare_fold(tx, pd.Timestamp(args.test), catalog, customers, args.test_users)
    result = evaluate(model, test, device)
    result.index = pd.Index(customers.take(result.index), name="customer_id")
    stem = args.output / f"{args.test}_s{args.seed}"
    result.to_parquet(stem.with_suffix(".parquet"))
    details.update(test_buyers=len(result), test_candidates=len(test[1]),
                   test_candidate_positives=int(test[1]["label"].sum()),
                   elapsed_seconds=time.monotonic() - started, metrics=result.mean().to_dict())
    stem.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details["metrics"], sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", default="2020-09-09")
    parser.add_argument("--test", default="2020-09-16")
    parser.add_argument("--export-weeks", nargs="+",
                        help="Export frozen scores for these full weekly candidate pools")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--negatives", type=int, default=64)
    parser.add_argument("--projector-steps", type=int, default=1500)
    parser.add_argument("--validation-users", type=int, default=16000)
    parser.add_argument("--test-users", type=int, default=0)
    parser.add_argument("--train-users", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--penalty", type=float, default=0.01)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
