"""Train HSTU (Zhai et al., ICML'24, "Actions Speak Louder than Words") on H&M.

    python scripts/baselines/run_hstu.py --tag hstu

Model, loss and negative sampler are the official research code
(external/generative-recommenders, generative_recommenders/research), used
unchanged with the frozen amzn-books HSTU config (sequence length 50, 4 blocks,
4 heads, dqk = dv = 16, dropout .5, item dim 64, sampled softmax with 512 local
negatives, temperature .05, l2-normed items, AdamW lr 1e-3). Two shims replace
external dependencies: `gin` (only its decorator is used) and the three fbgemm
jagged-tensor ops, written below in plain PyTorch.

Protocol, as for our SASRec (scripts/baselines/run_recbole.py): the 12-week window
before 2020-09-16 (data/baselines/hm_seq), customers with >= 3 purchases; each
customer's last purchase is held out for validation (the official HSTU eval:
full-catalog ranking of the last item), training sees the rest autoregressively.
Keep the epoch with the best validation NDCG@12 (patience --patience). Then each
test-week buyer's last 50 purchases, with the query time set to the cutoff day,
give the top 12, scored by scripts/baselines/bl_eval.py.

Every epoch checkpoints to results/baselines/hstu_ckpt and the script resumes from
it, so chained 4-hour RCC jobs can finish a long run.
"""
from __future__ import annotations

import argparse
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
sys.path.insert(0, str(ROOT / "external" / "generative-recommenders"))
from hmrec.gpu import torch  # noqa: E402  (borrowed torch, see hmrec/gpu.py)

sys.modules["gin"] = types.SimpleNamespace(configurable=lambda f: f)


def _cumsum(lengths):
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])


def _to_dense(values, offsets, max_lengths, padding_value=0.0):
    off = offsets[0]
    lengths, n = off[1:] - off[:-1], int(max_lengths[0])
    mask = torch.arange(n, device=off.device)[None, :] < lengths[:, None]
    out = values.new_full((len(lengths), n, *values.shape[1:]), padding_value)
    out[mask] = values
    return out


def _to_jagged(dense, offsets):
    off = offsets[0]
    lengths = off[1:] - off[:-1]
    mask = torch.arange(dense.size(1), device=off.device)[None, :] < lengths[:, None]
    return dense[mask], off


torch.ops.fbgemm = types.SimpleNamespace(asynchronous_complete_cumsum=_cumsum,  # type: ignore[attr-defined]
                                         jagged_to_padded_dense=_to_dense, dense_to_jagged=_to_jagged)

from generative_recommenders.research.modeling.sequential.autoregressive_losses import (  # noqa: E402
    LocalNegativesSampler)
from generative_recommenders.research.modeling.sequential.embedding_modules import LocalEmbeddingModule  # noqa: E402
from generative_recommenders.research.modeling.sequential.encoder_utils import hstu_encoder  # noqa: E402
from generative_recommenders.research.modeling.sequential.features import (  # noqa: E402
    movielens_seq_features_from_row)
from generative_recommenders.research.modeling.sequential.input_features_preprocessors import (  # noqa: E402
    LearnablePositionalEmbeddingInputFeaturesPreprocessor)
from generative_recommenders.research.modeling.sequential.losses.sampled_softmax import (  # noqa: E402
    SampledSoftmaxLoss)
from generative_recommenders.research.modeling.sequential.output_postprocessors import (  # noqa: E402
    L2NormEmbeddingPostprocessor)
from generative_recommenders.research.modeling.similarity_utils import get_similarity_function  # noqa: E402

from bl_eval import RES, TEST, evaluate, truth_and_fill  # noqa: E402

DATA = ROOT / "data" / "baselines" / "hm_seq" / "hm_seq.inter"
CKPT = ROOT / "results" / "baselines" / "hstu_ckpt"
L, GR_OUT = 50, 10          # max_sequence_length; train_fn's default gr_output_length
DAY = 86400                 # HSTU buckets time gaps in seconds; H&M has dates only


def rows(seqs: list[np.ndarray], times: list[np.ndarray], drop_last: int, query_time: int | None = None) -> dict:
    """DatasetV2 (chronological) for all users at once: history = up to L items before
    the target, left-aligned and zero-padded; the target is the last kept item, or,
    with query_time, nothing (id 0) at that time."""
    n = len(seqs)
    H, T = np.zeros((n, L), np.int64), np.zeros((n, L), np.int64)
    lens, tid, tts = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for r, (s, t) in enumerate(zip(seqs, times)):
        s, t = (s[:-drop_last], t[:-drop_last]) if drop_last else (s, t)
        if query_time is None:
            s, t, tid[r], tts[r] = s[:-1], t[:-1], s[-1], t[-1]
        else:
            tts[r] = query_time
        s, t = s[-L:], t[-L:]
        H[r, :len(s)], T[r, :len(s)], lens[r] = s, t, len(s)
    return {"historical_ids": H, "historical_timestamps": T, "history_lengths": lens,
            "target_ids": tid, "target_timestamps": tts}


def batch(R: dict, idx: np.ndarray, device) -> tuple:
    row = {k: torch.from_numpy(v[idx]) for k, v in R.items()}
    row["historical_ratings"] = torch.zeros_like(row["historical_ids"])
    row["target_ratings"] = torch.zeros_like(row["target_ids"])
    return movielens_seq_features_from_row(row, device=device, max_output_length=GR_OUT + 1)


def build(n_items: int, device):
    emb = LocalEmbeddingModule(num_items=n_items, item_embedding_dim=64)
    sim, _ = get_similarity_function("DotProduct", 64, 64)
    model = hstu_encoder(
        max_sequence_length=L, max_output_length=GR_OUT + 1, embedding_module=emb, similarity_module=sim,
        input_preproc_module=LearnablePositionalEmbeddingInputFeaturesPreprocessor(
            max_sequence_len=L + GR_OUT + 1, embedding_dim=64, dropout_rate=0.5),
        output_postproc_module=L2NormEmbeddingPostprocessor(embedding_dim=64, eps=1e-6),
        activation_checkpoint=False, verbose=False,
        num_blocks=4, num_heads=4, dqk=16, dv=16, linear_dropout_rate=0.5).to(device)
    sampler = LocalNegativesSampler(num_items=n_items, item_emb=model._embedding_module._item_emb,
                                    all_item_ids=list(range(1, n_items + 1)), l2_norm=True, l2_norm_eps=1e-6).to(device)
    loss = SampledSoftmaxLoss(num_to_sample=512, softmax_temperature=0.05, model=model).to(device)
    return model, sampler, loss


@torch.no_grad()
def top_k(model, sampler, R: dict, device, k: int, bs: int = 2048) -> np.ndarray:
    items = sampler.normalize_embeddings(model.get_item_embeddings(
        torch.arange(model._embedding_module._item_emb.num_embeddings, device=device)))
    out = []
    for s in range(0, len(R["history_lengths"]), bs):
        f, _, _ = batch(R, np.arange(s, min(s + bs, len(R["history_lengths"]))), device)
        q = model.encode(past_lengths=f.past_lengths, past_ids=f.past_ids,
                         past_embeddings=model.get_item_embeddings(f.past_ids), past_payloads=f.past_payloads)
        sc = q @ items.T
        sc[:, 0] = -torch.inf                   # padding id
        out.append(sc.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def ndcg12(top: np.ndarray, target: np.ndarray) -> float:
    hit = top == target[:, None]
    return float((hit / np.log2(np.arange(2, top.shape[1] + 2))).sum(1).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=5, help="epochs without validation gain before stopping")
    ap.add_argument("--batch", type=int, default=128, help="official amzn-books config: 128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="hstu")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke test: batches per epoch")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if (RES / f"bl_{args.tag}.json").exists():
        log(f"bl_{args.tag}.json exists: nothing to do")
        return
    t0, device = time.time(), torch.device("cuda")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True   # enable_tf32 = True

    df = pd.read_csv(DATA, sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    items = np.sort(df["item_id:token"].unique())
    df["iid"] = pd.Index(items).get_indexer(df["item_id:token"]) + 1      # 0 = padding
    df["ts"] = df["timestamp:float"].astype(np.int64) * DAY
    g = df.groupby("user_id:token", sort=True)            # file order is chronological
    users = np.array(list(g.groups))
    seqs = [a for a in g["iid"].agg(lambda s: s.to_numpy())]
    times = [a for a in g["ts"].agg(lambda s: s.to_numpy())]
    keep = np.array([len(s) >= 3 for s in seqs])
    tr = rows([s for s, k in zip(seqs, keep) if k], [t for t, k in zip(times, keep) if k], drop_last=1)
    va = rows([s for s, k in zip(seqs, keep) if k], [t for t, k in zip(times, keep) if k], drop_last=0)
    log(f"{len(items):,} items, {keep.sum():,} training customers ({time.time() - t0:.0f}s)")

    model, sampler, ar_loss = build(len(items), device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=0)
    CKPT.mkdir(parents=True, exist_ok=True)
    ck = CKPT / f"{args.tag}.pt"
    hist, best, best_state, bad, start = [], -1.0, None, 0, 0
    if ck.exists():
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state, hist, best, best_state, bad, start = (
            st["rng"], st["hist"], st["best"], st["best_state"], st["bad"], st["epoch"] + 1)
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        log(f"resumed after epoch {st['epoch']}")
    n = len(tr["history_lengths"])
    for epoch in range(start, args.epochs):
        if bad > args.patience:
            break
        t1, tot = time.time(), 0.0
        model.train()
        order = rng.permutation(n)
        nb = n // args.batch + (n % args.batch > 0) if args.max_batches is None else args.max_batches
        for b in range(nb):                                # train_fn's step, line for line
            f, target_ids, _ = batch(tr, order[b * args.batch:(b + 1) * args.batch], device)
            f.past_ids.scatter_(dim=1, index=f.past_lengths.view(-1, 1), src=target_ids.view(-1, 1))
            opt.zero_grad()
            emb = model.get_item_embeddings(f.past_ids)
            out = model(past_lengths=f.past_lengths, past_ids=f.past_ids, past_embeddings=emb,
                        past_payloads=f.past_payloads)
            sup = f.past_ids
            sampler._item_emb = model._embedding_module._item_emb
            loss, _ = ar_loss(lengths=f.past_lengths, output_embeddings=out[:, :-1, :], supervision_ids=sup[:, 1:],
                              supervision_embeddings=emb[:, 1:, :], supervision_weights=(sup[:, 1:] != 0).float(),
                              negatives_sampler=sampler, **f.past_payloads)
            loss.backward()
            opt.step()
            tot += float(loss)
        model.eval()
        r = ndcg12(top_k(model, sampler, va, device, 12), va["target_ids"])
        hist.append((epoch, r))
        if r > best:
            best, bad = r, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"  epoch {epoch}: loss {tot / nb:.4f}  valid NDCG@12 {r:.5f}  ({time.time() - t1:.0f}s)")
        tmp = ck.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "hist": hist,
                    "best": best, "best_state": best_state, "bad": bad, "epoch": epoch}, tmp)
        tmp.replace(ck)

    model.load_state_dict(best_state)
    model.eval()
    best_epoch = max(hist, key=lambda h: h[1])[0]
    log(f"best epoch {best_epoch}, valid NDCG@12 {best:.5f} ({time.time() - t0:.0f}s)")
    truth, _ = truth_and_fill()
    pos = {u: i for i, u in enumerate(users)}
    todo = [u for u in truth if u in pos]
    te = rows([seqs[pos[u]] for u in todo], [times[pos[u]] for u in todo], drop_last=0,
              query_time=int((TEST - pd.Timestamp("2018-01-01")).days) * DAY)
    top = top_k(model, sampler, te, device, 12)
    recs = {u: items[r - 1].tolist() for u, r in zip(todo, top)}
    evaluate(recs, args.tag, {"model": "HSTU (official research code, amzn-books config)", "best_epoch": best_epoch,
                              "best_valid_ndcg12": best, "history": hist, "seconds": time.time() - t0,
                              "cutoff": str(TEST.date())})
    ck.unlink()


if __name__ == "__main__":
    main()
