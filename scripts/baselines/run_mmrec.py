"""Train an MMRec baseline (github.com/enoche/MMRec, cloned to external/MMRec) on H&M.

    python scripts/baselines/run_mmrec.py --model LightGCN
    python scripts/baselines/run_mmrec.py --model FREEDOM --set dropout=0.8 --grid reg_weight=1e-4,1e-3
    python scripts/baselines/run_mmrec.py --model VBPR --modalities image     # image only, no description

1. Epoch selection: train on the window before 2020-09-09, validate on the
   09-09 week with MMRec's own evaluator (Recall@20, history masked), keep the
   best epoch.
2. Retrain from scratch on the whole window before 2020-09-16 for that many epochs.
3. Score every test-week buyer in the training window (no history masking:
   repurchases count on H&M) and evaluate with scripts/baselines/bl_eval.py.
The model code, losses and defaults are MMRec's; only the data split, the
epoch selection and the final metric are ours.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
MMREC = ROOT / "external" / "MMRec" / "src"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
from hmrec.gpu import torch  # noqa: E402  (borrowed torch, see hmrec/gpu.py)

import types  # noqa: E402

# MMRec imports torchvision only for end-to-end raw-image training (end2end: False here),
# and torchvision is not in the borrowed torch environment: stub the names it imports.
_tv = types.ModuleType("torchvision")
_tv.transforms = types.ModuleType("torchvision.transforms")
_tv.transforms.functional = types.ModuleType("torchvision.transforms.functional")
_tv.transforms.functional.pad = _tv.transforms.functional.resize = None
sys.modules.update({"torchvision": _tv, "torchvision.transforms": _tv.transforms,
                    "torchvision.transforms.functional": _tv.transforms.functional,
                    "lmdb": types.ModuleType("lmdb")})     # also raw-image only

# MMRec's get_sparse_laplacian (MSCA, ...) needs only torch_scatter.scatter_add, to sum edge
# weights into node degrees; torch's index_add_ does exactly that, so no compiled extension.
_ts = types.ModuleType("torch_scatter")
_ts.scatter_add = lambda src, index, dim=0, dim_size=None: torch.zeros(
    (int(index.max()) + 1 if dim_size is None else dim_size, *src.shape[1:]),
    dtype=src.dtype, device=src.device).index_add_(dim, index, src)
sys.modules["torch_scatter"] = _ts

# MMRec's graph models fill scipy dok matrices with the private dok_matrix._update,
# which newer SciPy removed; its storage dict is now dok_matrix._dict.
np.float, np.int = float, int       # MMRec's evaluator uses aliases removed in NumPy 1.24 (np.bool is back in 2.x)
import scipy.sparse as _sp  # noqa: E402
if not hasattr(_sp.dok_matrix, "_update"):
    _sp.dok_matrix._update = lambda self, d: self._dict.update(d)

sys.path.insert(0, str(MMREC))
os.chdir(MMREC)                                # MMRec reads configs/ relative to src/
from utils.configurator import Config  # noqa: E402
from utils.dataloader import EvalDataLoader, TrainDataLoader  # noqa: E402
from utils.dataset import RecDataset  # noqa: E402
from utils.logger import init_logger  # noqa: E402
from utils.utils import get_model, get_trainer, init_seed  # noqa: E402

from bl_eval import TEST, evaluate  # noqa: E402
from hmrec.data import load_transactions  # noqa: E402

DATA = ROOT / "data" / "baselines"


def value(text: str):
    """Command-line value: int, float (YAML would read 1e-4 as a string) or YAML."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return yaml.safe_load(text)

def run_root(tag: str) -> Path:
    """A data folder of our own per run: links to data/baselines/hm/*, so the graphs that
    FREEDOM, SMORE, MSCA, ... cache next to the data (mm_adj_*.pt, image_adj_*.pt) are never
    shared between models, modalities or concurrent jobs."""
    d = DATA / "runs" / tag / "hm"
    d.mkdir(parents=True, exist_ok=True)
    for f in (DATA / "hm").iterdir():
        if f.suffix != ".pt" and not (d / f.name).exists():
            (d / f.name).symlink_to(f)
    return d.parent


def run(model_name: str, inter: str, epochs: int, stopping: int, params: dict, seed: int, text: bool = True,
        tag: str = "default", eval_step: int = 1):
    cfg = {"data_path": str(run_root(tag)) + "/", "inter_file_name": inter, "vision_feature_file": "image_feat.npy",
           "text_feature_file": "text_feat.npy" if text else "none.npy", "gpu_id": 0, "use_gpu": True, "seed": seed, "epochs": epochs,
           "stopping_step": stopping, "valid_metric": "Recall@20", "metrics": ["Recall", "NDCG"], "topk": [20],
           "save_recommended_topk": False, "eval_batch_size": 8192, "eval_step": eval_step, **params}
    config = Config(model_name, "hm", cfg)
    init_logger(config)
    init_seed(seed)
    train_ds, valid_ds, test_ds = RecDataset(config).split()
    for d in (train_ds, valid_ds, test_ds):
        str(d)                                    # MMRec sets inter_num in __str__
    train = TrainDataLoader(config, train_ds, batch_size=config["train_batch_size"], shuffle=True)
    valid = EvalDataLoader(config, valid_ds, additional_dataset=train_ds, batch_size=config["eval_batch_size"])
    test = EvalDataLoader(config, test_ds, additional_dataset=train_ds, batch_size=config["eval_batch_size"])
    train.pretrain_setup()
    model = get_model(config["model"])(config, train).to(config["device"])

    class Trainer(get_trainer()):
        scores: list[float] = []

        def _valid_epoch(self, data):
            s, r = super()._valid_epoch(data)
            if data is valid:
                self.scores.append(s)
                print(f"  epoch {len(self.scores) - 1}: valid Recall@20 {s:.5f}", flush=True)
            return s, r

    trainer = Trainer(config, model)
    trainer.fit(train, valid_data=valid, test_data=test, saved=False, verbose=False)
    return model, config, trainer.scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="MMRec config overrides key=value")
    ap.add_argument("--grid", nargs="*", default=[], help="small grid key=v1,v2 chosen on the validation week")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--modalities", choices=["both", "image"], default="both",
                    help="image + description text (as the models were designed) or image only")
    ap.add_argument("--recent-days", type=int, nargs="*", default=[],
                    help="also evaluate with scoring restricted to items sold in the last d days")
    ap.add_argument("--retrain", type=int, default=None, metavar="N",
                    help="skip selection: retrain N epochs with the --set params (chosen by an earlier job)")
    ap.add_argument("--selected-valid", type=float, default=None, help="with --retrain: that job's valid Recall@20")
    args = ap.parse_args()
    fixed = {k: value(v) for k, v in (s.split("=", 1) for s in args.set)}
    grid = {k: [value(x) for x in v.split(",")] for k, v in (s.split("=", 1) for s in args.grid)}
    text = args.modalities == "both"
    name = args.tag or args.model.lower()
    combos = [dict(zip(grid, vals)) for vals in product(*grid.values())] or [{}]
    t0 = time.time()

    tried = []
    for combo in combos if args.retrain is None else []:
        params = {**fixed, **combo}
        _, _, scores = run(args.model, "hm_sel.inter", args.epochs, args.patience, params, args.seed, text, name)
        best = int(np.argmax(scores))
        tried.append({"params": params, "best_epoch": best, "valid_recall20": scores[best]})
        print(f"{params}: best epoch {best}, valid Recall@20 {scores[best]:.5f} ({time.time() - t0:.0f}s)", flush=True)
    pick = max(tried, key=lambda r: r["valid_recall20"]) if tried else \
        {"params": fixed, "best_epoch": args.retrain - 1, "valid_recall20": args.selected_valid}
    params, best = pick["params"], pick["best_epoch"]
    print(f"chosen {params}, retraining {best + 1} epochs on the full window", flush=True)
    # no validation week in the retrain: evaluate once at the end only (MMRec caps eval_step at epochs)
    model, config, _ = run(args.model, "hm_final.inter", best + 1, 10_000, params, args.seed, text, name, best + 1)

    users = np.array((DATA / "hm" / "users.txt").read_text().split("\n"))
    items = np.array((DATA / "hm" / "items.txt").read_text().split("\n"))
    from bl_eval import truth_and_fill
    tx = load_transactions()
    truth, _ = truth_and_fill(tx)
    uid = {c: i for i, c in enumerate(users)}
    todo = np.array([uid[c] for c in truth if c in uid])
    # Variant "_r<d>": the same scores, restricted to items sold in the last d days
    # before the cutoff (the usual H&M candidate rule; our ranker's candidates are recent too).
    masks = {"": None}
    for d in args.recent_days:
        sold = tx.loc[(tx["t_dat"] < TEST) & (tx["t_dat"] >= TEST - pd.Timedelta(days=d)), "article_id"].unique()
        masks[f"_r{d}"] = torch.from_numpy(~np.isin(items, sold)).to(config["device"])
    recs = {k: {} for k in masks}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(todo), 4096):
            b = torch.from_numpy(todo[s:s + 4096]).to(config["device"])
            sc = model.full_sort_predict([b])
            for k, drop in masks.items():
                top = (sc if drop is None else sc.masked_fill(drop, -torch.inf)).topk(12, dim=1).indices.cpu().numpy()
                for u, row in zip(todo[s:s + 4096], top):
                    recs[k][users[u]] = items[row].tolist()
    for k in masks:
        evaluate(recs[k], name + k, {"model": args.model, "params": params, "best_epoch": best, "grid": tried,
                                     "valid_recall20": pick["valid_recall20"], "seconds": time.time() - t0,
                                     "cutoff": str(TEST.date()), "modalities": args.modalities, "recent_days": int(k[2:]) if k else None})


if __name__ == "__main__":
    main()
