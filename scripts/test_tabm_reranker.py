"""Train TabM photo ablations and evaluate them on a matched H&M fold."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from diagnose_visual_discovery import SEGMENTS
from hmrec.classifiers import LOG_COLS
from hmrec.data import ROOT
from hmrec.evaluate import ranking_metrics
from hmrec.gpu import torch
from summarize_age_visual_prior import bootstrap_sums

from tabm import TabM

ARMS = {"tabm_ungated": False, "tabm_m1": True}
DEVICE = "cuda"


class FeatureTransform:
    """Fit normalization and categorical vocabularies using only training rows."""

    def __init__(self, dirs, names, seed):
        rng = np.random.default_rng(seed)
        samples = []
        self.vocab = None
        for path in dirs:
            numeric = np.load(path / "numeric.npy", mmap_mode="r")
            sampled = rng.choice(len(numeric), min(len(numeric), 65536), replace=False)
            samples.append(numeric[sampled])
            cats = np.load(path / "categorical.npy", mmap_mode="r")
            levels = [np.unique(c[c >= 0]) for c in cats.T]
            self.vocab = levels if self.vocab is None else [
                np.union1d(a, b) for a, b in zip(self.vocab, levels, strict=True)]
        sample = np.concatenate(samples, axis=0)
        log_columns = np.asarray([name in LOG_COLS for name in names])
        sample[:, log_columns] = np.log1p(sample[:, log_columns].clip(min=0))
        sample[~np.isfinite(sample)] = np.nan
        center = np.nan_to_num(np.nanmean(sample, axis=0))
        scale = np.nan_to_num(np.nanstd(sample, axis=0), nan=1.0)
        scale[scale < 1e-6] = 1.0
        self.center = torch.from_numpy(center).to(DEVICE)
        self.scale = torch.from_numpy(scale).to(DEVICE)
        self.log_columns = torch.from_numpy(log_columns).to(DEVICE)
        self.photo_columns = torch.tensor([name.startswith("global_image_") for name in names],
                                          device=DEVICE)
        self.cardinalities = [len(values) + 1 for values in self.vocab]

    def categories(self, raw):
        encoded = np.zeros(raw.shape, dtype=np.int16)
        for col, vocab in enumerate(self.vocab):
            if len(vocab):
                ix = np.searchsorted(vocab, raw[:, col]).clip(max=len(vocab) - 1)
                known = vocab[ix] == raw[:, col]
                encoded[known, col] = ix[known] + 1
        return torch.from_numpy(encoded).to(DEVICE)

    def numerics(self, raw, exact, mask):
        missing = ~torch.isfinite(raw)
        if mask:
            missing = missing | (exact[:, None] & self.photo_columns)
        x = torch.where(self.log_columns, raw.clamp_min(0).log1p(), raw)
        x = torch.where(missing, 0.0, ((x - self.center) / self.scale).clamp(-12.0, 12.0))
        return torch.cat([x, missing], dim=1).to(torch.bfloat16)


class Candidates:
    """Keep reusable features on the GPU and ranking labels on the CPU."""

    def __init__(self, dirs, transform):
        x = [np.load(d / "numeric.npy", mmap_mode="r") for d in dirs]
        n = sum(len(part) for part in x)
        self.numeric = torch.empty((n, x[0].shape[1]), dtype=torch.float32, device=DEVICE)
        self.cat = torch.empty((n, len(transform.vocab)), dtype=torch.int16, device=DEVICE)
        self.transform = transform
        offset = 0
        for path, features in zip(dirs, x, strict=True):
            cats = np.load(path / "categorical.npy", mmap_mode="r")
            for start in range(0, len(features), 250_000):
                end = min(start + 250_000, len(features))
                self.numeric[offset + start:offset + end].copy_(
                    torch.from_numpy(features[start:end].copy()))
                self.cat[offset + start:offset + end] = transform.categories(cats[start:end])
            offset += len(features)
        self.labels = np.concatenate([np.load(d / "label.npy") for d in dirs])
        self.familiarity = np.concatenate([np.load(d / "familiarity.npy") for d in dirs])
        self.exact = torch.from_numpy(self.familiarity == 0).to(DEVICE)

    def __len__(self):
        return len(self.labels)

    def features(self, indices, mask):
        nums = self.transform.numerics(self.numeric[indices], self.exact[indices], mask)
        return nums, self.cat[indices].long()


@torch.inference_mode()
def predict(model, candidates, mask, batch_size):
    model.eval()
    scores = np.empty(len(candidates), dtype=np.float32)
    for start in range(0, len(candidates), batch_size):
        batch = slice(start, min(start + batch_size, len(candidates)))
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            logits = model(*candidates.features(batch, mask)).squeeze(-1)
        scores[batch] = logits.float().sigmoid().mean(dim=1).cpu().numpy()
    return scores


def assess(uid, labels, scores, truth, familiarity=None):
    """Retain the best twelve with the archive's stable tie order."""
    ordered = np.lexsort((-scores, uid))
    ids = uid[ordered]
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ranks = np.arange(len(ids)) - np.repeat(starts, np.diff(np.r_[starts, len(ids)]))
    top = ordered[ranks < 12]
    rows = pd.DataFrame({"customer_id": uid[top], "label": labels[top]})
    counts = truth["purchases"]
    outcome = ranking_metrics(rows, scores[top], counts).reindex(counts.index, fill_value=0.0)
    if familiarity is not None:
        for code, segment in enumerate(SEGMENTS):
            by_segment = truth[f"n_target_{segment}"]
            have = by_segment[by_segment > 0]
            selected = rows["customer_id"].isin(have.index).to_numpy()
            segment_rows = rows.loc[selected].copy()
            segment_rows["label"] *= (familiarity[top[selected]] == code)
            ap = ranking_metrics(segment_rows, scores[top[selected]], have)["MAP"]
            outcome[segment] = ap.reindex(have.index, fill_value=0.0)
    return outcome


def new_model(names, transform, args, seed):
    torch.manual_seed(seed)
    return TabM.make(n_num_features=2 * len(names), cat_cardinalities=transform.cardinalities,
                     d_out=1, k=args.ensemble, n_blocks=3, d_block=args.width,
                     dropout=0.1, arch_type="tabm").to(DEVICE)


def fit(arm, mask, model, train, val, val_ids, val_truth, args, seed, output):
    optimum, best_epoch, stale = -np.inf, 0, 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0003, fused=True)
    labels = torch.from_numpy(train.labels).to(DEVICE, dtype=torch.float32)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    trace = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative = torch.zeros((), device=DEVICE)
        start = time.monotonic()
        order = torch.randperm(len(train), generator=rng, device=DEVICE)
        for step, idx in enumerate(order.split(args.batch)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = model(*train.features(idx, mask)).squeeze(-1)
                y = labels[idx, None].expand_as(logits)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            optimizer.step()
            cumulative += loss.detach() * len(idx)
            if epoch == 1 and step == 0:
                print(f"{arm}: first training batch completed", flush=True)
        prediction = predict(model, val, mask, args.batch)
        score = assess(val_ids, val.labels, prediction, val_truth)["MAP"].mean()
        loss = float(cumulative / len(train))
        if not np.isfinite(loss) or not np.isfinite(score):
            raise ValueError("TabM produced a nonfinite training or validation result")
        trace.append({"arm": arm, "epoch": epoch, "train_bce": loss, "validation_map12": score,
                      "seconds": time.monotonic() - start})
        if score > optimum:
            optimum, best_epoch, stale = score, epoch, 0
            torch.save(model.state_dict(), output / f"{arm}.pt")
        else:
            stale += 1
        print(f"{arm} epoch {epoch}: validation MAP@12 {score:.7f}, "
              f"BCE {loss:.5f}, {trace[-1]['seconds']:.0f}s", flush=True)
        if stale >= args.patience:
            break
    return best_epoch, trace


def compare(outcomes, heldout, output, key):
    columns = ["MAP", *SEGMENTS]
    archive = pd.read_parquet(ROOT / "results/familiarity_routing/folds" / f"{key}.parquet")
    archive = archive.reindex(heldout["customer_id"].to_numpy())
    for model, prefix in [("lightgbm_ungated", "global_multimodal"), ("lightgbm_m1", "masked_photo")]:
        ap = archive[[f"{prefix}_contribution_{s}" for s in SEGMENTS]].sum(axis=1)
        by_mode = archive[[f"{prefix}_ap_{s}" for s in SEGMENTS]].set_axis(SEGMENTS, axis=1)
        scores = by_mode.assign(MAP=ap).set_axis(heldout.index).loc[:, columns]
        outcomes[model] = scores
    pd.DataFrame({name: result.mean() for name, result in outcomes.items()}).T.to_csv(
        output / "summary.csv", index_label="method")
    rng = np.random.default_rng(1821)
    rows = []
    comparisons = (("tabm_m1", "tabm_ungated"), ("tabm_m1", "lightgbm_m1"),
                   ("tabm_ungated", "lightgbm_ungated"), ("lightgbm_m1", "lightgbm_ungated"))
    for a, b in comparisons:
        for metric in columns:
            delta = (outcomes[a][metric] - outcomes[b][metric]).dropna().to_numpy()
            means = bootstrap_sums(delta[:, None], rng).ravel() / len(delta)
            low, high = np.quantile(means, [.025, .975])
            rows.append({"model": a, "reference": b, "metric": metric, "buyers": len(delta),
                         "delta": delta.mean(), "ci95_low": low, "ci95_high": high})
    pd.DataFrame(rows).to_csv(output / "paired.csv", index=False)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    fold = json.loads((args.fold / "fold.json").read_text())
    dates = [args.fold / week for week in fold["train_weeks"]]
    val_dir, test_dir = (args.fold / fold[name] for name in ("validation_week", "test_week"))
    names, seed = fold["numeric"], fold["seed"]
    transform = FeatureTransform(dates, names, seed)
    train = Candidates(dates, transform)
    val = Candidates([val_dir], transform)
    val_ids = np.load(val_dir / "uid.npy", mmap_mode="r")
    val_truth = pd.read_parquet(val_dir / "truth.parquet").set_index("uid")
    print(f"Training on {len(train):,} pairs and validating on {len(val):,} pairs", flush=True)
    trace, selected = [], {}
    for arm, mask in ARMS.items():
        model = new_model(names, transform, args, seed)
        chosen, history = fit(arm, mask, model, train, val, val_ids, val_truth, args, seed, args.output)
        selected[arm] = chosen
        trace.extend(history)
        pd.DataFrame(trace).to_csv(args.output / "validation.csv", index=False)
    del train, val, model
    torch.cuda.empty_cache()
    heldout = pd.read_parquet(test_dir / "truth.parquet").set_index("uid")
    test = Candidates([test_dir], transform)
    test_ids = np.load(test_dir / "uid.npy", mmap_mode="r")
    outputs = {}
    for arm, mask in ARMS.items():
        model = new_model(names, transform, args, seed)
        model.load_state_dict(torch.load(args.output / f"{arm}.pt", weights_only=True))
        prediction = predict(model, test, mask, args.batch)
        outputs[arm] = assess(test_ids, test.labels, prediction, heldout, test.familiarity)
        print(f"{arm}: test MAP@12 {outputs[arm]['MAP'].mean():.7f} at epoch {selected[arm]}", flush=True)
    compare(outputs, heldout, args.output, f"{fold['test_week']}_s{seed}")
    metadata = {**fold, "tabm_version": version("tabm"), "device": torch.cuda.get_device_name(),
                "ensemble": args.ensemble, "width": args.width, "blocks": 3,
                "batch": args.batch, "epoch_limit": args.epochs, "patience": args.patience,
                "selected_epoch": selected, "test_buyers": len(heldout), "test_pairs": len(test)}
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--ensemble", type=int, default=16)
    parser.add_argument("--width", type=int, default=128)
    run(parser.parse_args())
