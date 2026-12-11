"""Train a RecBole sequential baseline (github.com/RUCAIBox/RecBole, external/RecBole) on H&M.

    python scripts/baselines/run_recbole.py --model SASRec

RecBole trains on the 12-week window before 2020-09-16 with its standard
leave-one-out split (last purchase = test, second last = validation, early
stopping on NDCG@12) and keeps the best checkpoint. We then feed each test-week
buyer's last 50 purchases before 2020-09-16 and evaluate the top 12 with
scripts/baselines/bl_eval.py. Model code and defaults are RecBole's.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
from hmrec.gpu import torch  # noqa: E402  (borrowed torch, see hmrec/gpu.py)

# RecBole 1.2.1's Config.compatibility_settings aliases np.float = np.float_ etc.;
# NumPy 2 removed the right-hand names, so define them first.
np.float_, np.complex_, np.unicode_ = np.float64, np.complex128, np.str_
sys.path.insert(0, str(ROOT / "external" / "RecBole"))
from recbole.config import Config  # noqa: E402
from recbole.data import create_dataset, data_preparation  # noqa: E402
from recbole.data.interaction import Interaction  # noqa: E402
from recbole.utils import get_model, get_trainer, init_logger, init_seed  # noqa: E402

from bl_eval import RES, TEST, evaluate, truth_and_fill  # noqa: E402

DATA = ROOT / "data" / "baselines"


def value(text: str):
    """Command-line value: int, float (YAML would read 1e-4 as a string) or YAML."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return yaml.safe_load(text)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SASRec")
    ap.add_argument("--set", nargs="*", default=[], help="RecBole config overrides key=value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--resume", default=None, help="RecBole checkpoint (best so far) of a run cut by a time limit")
    args = ap.parse_args()
    if args.resume and (RES / f"bl_{args.tag or args.model.lower()}.json").exists():
        print("result exists: nothing to resume", flush=True)
        return
    t0 = time.time()
    L = 50
    cfg = {"data_path": str(DATA), "checkpoint_dir": str(ROOT / "results" / "baselines" / "saved"),
           "USER_ID_FIELD": "user_id", "ITEM_ID_FIELD": "item_id", "TIME_FIELD": "timestamp",
           "load_col": {"inter": ["user_id", "item_id", "timestamp"]}, "MAX_ITEM_LIST_LENGTH": L,
           "user_inter_num_interval": "[3,inf)", "train_neg_sample_args": None, "loss_type": "CE",
           "eval_args": {"split": {"LS": "valid_and_test"}, "order": "TO", "mode": "full", "group_by": "user"},
           "metrics": ["Recall", "NDCG"], "topk": [12], "valid_metric": "NDCG@12",
           "epochs": 100, "stopping_step": 5, "train_batch_size": 2048, "eval_batch_size": 4096,
           "seed": args.seed, "reproducibility": True, "show_progress": False, "gpu_id": "0",
           **{k: value(v) for k, v in (s.split("=", 1) for s in args.set)}}
    config = Config(model=args.model, dataset="hm_seq", config_dict=cfg)
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    print(dataset, flush=True)
    train, valid, test = data_preparation(config, dataset)
    model = get_model(config["model"])(config, train.dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    if args.resume:
        _load = torch.load                         # our own checkpoint: full unpickling is safe
        torch.load = lambda *a, **kw: _load(*a, **{"weights_only": False, **kw})
        trainer.resume_checkpoint(args.resume)     # continues from that epoch; new bests overwrite it
        torch.load = _load
    best, _ = trainer.fit(train, valid, saved=True, show_progress=False, verbose=True)
    ck = torch.load(trainer.saved_model_file, map_location=config["device"], weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    print(f"best valid NDCG@12 {best:.5f}  ({time.time() - t0:.0f}s)", flush=True)

    # Each test-week buyer's last L purchases before the cutoff, as RecBole item ids.
    truth, _ = truth_and_fill()
    seq = pd.read_csv(DATA / "hm_seq" / "hm_seq.inter", sep="\t", dtype={"user_id:token": str, "item_id:token": str})
    seq = seq[seq["user_id:token"].isin(truth.keys())]
    tok = dataset.field2token_id["item_id"]
    seq["iid"] = seq["item_id:token"].map(tok)
    seq = seq.dropna(subset=["iid"]).sort_values("timestamp:float", kind="stable")
    hist = seq.groupby("user_id:token")["iid"].agg(lambda s: s.astype(int).tolist()[-L:])
    id2tok = dataset.field2id_token["item_id"]
    recs = {}
    users = hist.index.to_numpy()
    with torch.no_grad():
        for s in range(0, len(users), 4096):
            hs = hist.iloc[s:s + 4096].tolist()
            X = np.zeros((len(hs), L), np.int64)
            for r, h in enumerate(hs):
                X[r, :len(h)] = h              # RecBole: left-aligned, zero padding at the end
            inter = Interaction({"item_id_list": torch.from_numpy(X),
                                 "item_length": torch.tensor([len(h) for h in hs])}).to(config["device"])
            sc = model.full_sort_predict(inter).view(len(hs), -1)
            sc[:, 0] = -np.inf                 # padding id
            top = sc.topk(12, dim=1).indices.cpu().numpy()
            for u, row in zip(users[s:s + 4096], top):
                recs[u] = id2tok[row].tolist()
    evaluate(recs, args.tag or args.model.lower(), {"model": args.model, "best_valid_ndcg12": best,
                                                     "seconds": time.time() - t0, "cutoff": str(TEST.date())})


if __name__ == "__main__":
    main()
