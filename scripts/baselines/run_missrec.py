"""Train MISSRec (Wang et al., ACM MM'23) on H&M with its official code (external/MM23-MISSRec).

    python scripts/baselines/run_missrec.py --tag missrec

MISSRec is a multimodal sequential Transformer: items enter as CLIP ViT-B/32 text and
image features (512-d); the encoder reads clustered "interest" tokens, the decoder the
item sequence, and candidate items are scored with a dynamic text/image fusion. We
use FashionCLIP (a CLIP ViT-B/32 fine-tuned on fashion) image vectors and text vectors
of name + description, as for the other multimodal baselines.

Training is the official `finetune.py -mode transductive` without a pre-trained
checkpoint (the repository's script/run01.sh: from scratch on the target domain, with
item IDs); the authors' pre-trained weights are not released. Config: props/MISSRec.yaml
+ props/finetune.yaml unchanged (2 layers, 4 heads, hidden 300, dropout .5, CE over
all items, temperature .07, batch 512, NDCG@10 early stopping with patience 10).

Data, as for our SASRec (scripts/baselines/run_recbole.py): the 12-week window before
2020-09-16, customers with >= 3 purchases, written in the UniSRec format MISSRec
reads: train = every prefix -> next item up to the third-last purchase, valid = the
second-last, test = the last purchase. After training, each test-week buyer's last 50
purchases give the top 12, scored by scripts/baselines/bl_eval.py.

Shims, no other changes: pandas 3's Series.agg(len) (see below); torchpq imports cupy for CUDA kernels; MISSRec only uses its
MinibatchKMeans, whose nearest-centroid step is already plain PyTorch. The kernel
stubs below replace the one kernel it calls (centroid means) with the class's own
CPU formula (compute_centroids_loop), vectorised. NumPy 2 aliases as in run_recbole.py.

Checkpoints every epoch to results/baselines/missrec_ckpt and resumes (4-hour RCC jobs).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MISS = ROOT / "external" / "MM23-MISSRec"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
from hmrec.gpu import torch  # noqa: E402  (borrowed torch, see hmrec/gpu.py)

np.float, np.int, np.bool = float, int, bool                      # removed in NumPy >= 1.24
np.float_, np.complex_, np.unicode_ = np.float64, np.complex128, np.str_
# RecBole takes sequence lengths with Series.agg(len), element-wise in the pandas it
# was written for; pandas 3 returns len(series) instead.
_agg = pd.Series.agg
pd.Series.agg = lambda self, func=None, *a, **kw: self.map(len) if func is len else _agg(self, func, *a, **kw)

_pq = types.ModuleType("torchpq")
_pq.__path__ = [str(MISS / "torchpq")]                           # skip its __init__ (imports cupy)
_kern = types.ModuleType("torchpq.kernels")
for _k in ("MaxSimCuda", "MinBMMCuda", "TopkBMMCuda", "ComputeCentroidsCuda"):
    setattr(_kern, _k, lambda *a, **kw: None)
sys.modules.update({"torchpq": _pq, "torchpq.kernels": _kern})
from torchpq.clustering.MinibatchKMeans import MinibatchKMeans  # noqa: E402


def _centroids(self, data, labels):
    """compute_centroids_loop: mean of each cluster's points, 0 for an empty cluster."""
    sums = torch.zeros(data.shape[0], self.n_clusters, device=data.device, dtype=data.dtype).index_add_(1, labels, data)
    counts = torch.bincount(labels, minlength=self.n_clusters).to(data.dtype)
    return torch.where(counts > 0, sums / counts.clamp(min=1), torch.zeros_like(sums))


MinibatchKMeans.compute_centroids = _centroids
MinibatchKMeans.warmup_kernels = lambda self: None

os.chdir(MISS)                                                    # props/ paths are relative
sys.path.insert(0, str(MISS))
from recbole.config import Config  # noqa: E402
from recbole.data import data_preparation  # noqa: E402
from recbole.data.interaction import Interaction  # noqa: E402
from recbole.utils import init_logger, init_seed  # noqa: E402

from data.dataset import MISSRecDataset  # noqa: E402
from missrec import MISSRec  # noqa: E402
from trainer import MISSRecTrainer  # noqa: E402

from bl_eval import RES, TEST, evaluate, truth_and_fill  # noqa: E402

BL = ROOT / "data" / "baselines"
OUT = BL / "missrec"
CKPT = ROOT / "results" / "baselines" / "missrec_ckpt"
NAME, L = "HM", 50


def export() -> None:
    """UniSRec/MISSRec files: HM.{train,valid,test}.inter, HM.feat1CLS (text), HM.feat3CLS (image)."""
    d = OUT / NAME
    if (d / f"{NAME}.test.inter").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    items = (BL / "hm" / "items.txt").read_text().split("\n")      # row order of the feature files
    np.load(BL / "hm" / "text_feat.npy").astype(np.float32).tofile(d / f"{NAME}.feat1CLS")
    np.load(BL / "hm" / "image_feat.npy").astype(np.float32).tofile(d / f"{NAME}.feat3CLS")
    df = pd.read_csv(BL / "hm_seq" / "hm_seq.inter", sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    df["tok"] = pd.Index(items).get_indexer(df["item_id:token"]).astype(str)
    seqs = df.groupby("user_id:token", sort=True)["tok"].agg(list)  # file order is chronological
    seqs = seqs[seqs.map(len) >= 3]
    files = {s: open(d / f"{NAME}.{s}.inter", "w") for s in ("train", "valid", "test")}
    for f in files.values():
        f.write("user_id:token\titem_id_list:token_seq\titem_id:token\n")
    for u, s in seqs.items():
        for i in range(1, len(s) - 2):
            files["train"].write(f"{u}\t{' '.join(s[max(0, i - L):i])}\t{s[i]}\n")
        files["valid"].write(f"{u}\t{' '.join(s[-2 - L:-2])}\t{s[-2]}\n")
        files["test"].write(f"{u}\t{' '.join(s[-1 - L:-1])}\t{s[-1]}\n")
    for f in files.values():
        f.close()
    print(f"exported {len(seqs):,} customers, {len(items):,} items to {d}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2020, help="RecBole's default seed")
    ap.add_argument("--tag", default="missrec")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (smoke tests)")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    if (RES / f"bl_{args.tag}.json").exists():
        log(f"bl_{args.tag}.json exists: nothing to do")
        return
    t0 = time.time()
    export()
    CKPT.mkdir(parents=True, exist_ok=True)
    best_file, resume, done = CKPT / f"{args.tag}_best.pth", CKPT / f"{args.tag}_resume.pth", CKPT / f"{args.tag}.fitted"
    extra = {k: (int(v) if v.isdigit() else v) for k, v in (s.split("=", 1) for s in args.set)}
    config = Config(model=MISSRec, dataset=NAME, config_file_list=["props/MISSRec.yaml", "props/finetune.yaml"],
                    config_dict={"data_path": str(OUT), "checkpoint_dir": str(CKPT), "seed": args.seed,
                                 "train_stage": "transductive_ft", "show_progress": False, **extra})
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = MISSRecDataset(config)
    log(str(dataset))
    train, valid, _ = data_preparation(config, dataset)
    model = MISSRec(config, train.dataset).to(config["device"])
    trainer = MISSRecTrainer(config, model)
    if not done.exists():
        if resume.exists():                       # our own checkpoint: full unpickling is safe
            _load = torch.load
            torch.load = lambda *a, **kw: _load(*a, **{"weights_only": False, **kw})
            trainer.resume_checkpoint(str(resume))
            torch.load = _load
            log(f"resumed after epoch {trainer.start_epoch - 1}")
        trainer.saved_model_file = str(best_file)
        save = lambda epoch, score: trainer._save_checkpoint(epoch, verbose=False, saved_model_file=str(resume))  # noqa: E731
        trainer.fit(train, valid, saved=True, show_progress=False, callback_fn=save)
        done.touch()
    ck = torch.load(best_file, map_location=config["device"], weights_only=False)
    model.load_state_dict(ck["state_dict"])        # includes that epoch's interest tables (buffers)
    model.eval()
    log(f"best epoch {ck['epoch']}, valid NDCG@10 {ck['best_valid_score']:.5f} ({time.time() - t0:.0f}s)")

    items = np.array((BL / "hm" / "items.txt").read_text().split("\n"))
    truth, _ = truth_and_fill()
    seq = pd.read_csv(BL / "hm_seq" / "hm_seq.inter", sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    seq = seq[seq["user_id:token"].isin(truth.keys())]
    seq["tok"] = pd.Index(items).get_indexer(seq["item_id:token"]).astype(str)
    tok = dataset.field2token_id["item_id"]
    seq["iid"] = seq["tok"].map(tok)
    seq = seq.dropna(subset=["iid"])
    hist = seq.groupby("user_id:token", sort=False)["iid"].agg(lambda s: s.astype(int).tolist()[-L:])
    id2tok = dataset.field2id_token["item_id"]
    users, recs = hist.index.to_numpy(), {}
    with torch.no_grad():
        for s in range(0, len(users), 1024):
            hs = hist.iloc[s:s + 1024].tolist()
            X = np.zeros((len(hs), L), np.int64)
            for r, h in enumerate(hs):
                X[r, :len(h)] = h                      # RecBole: left-aligned, zero padding at the end
            inter = Interaction({"item_id_list": torch.from_numpy(X),
                                 "item_length": torch.tensor([len(h) for h in hs])}).to(config["device"])
            sc = model.full_sort_predict(inter).view(len(hs), -1)
            sc[:, 0] = -np.inf                         # padding id
            top = sc.topk(12, dim=1).indices.cpu().numpy()
            for u, row in zip(users[s:s + 1024], top):
                recs[u] = items[id2tok[row].astype(int)].tolist()
    evaluate(recs, args.tag, {"model": "MISSRec (official code, transductive, no pre-training)",
                              "best_epoch": int(ck["epoch"]), "best_valid_ndcg10": float(ck["best_valid_score"]),
                              "seconds": time.time() - t0, "cutoff": str(TEST.date()), "modalities": "both"})
    for f in (best_file, resume, done):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
