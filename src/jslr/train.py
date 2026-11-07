"""One entry point for every model: config driven, one run directory per run.

    uv run python -m jslr.train --config configs/gru.yaml --split signer --seed 0
    uv run python -m jslr.train --config configs/gru.yaml --split lopo_all --seed 0
    uv run python -m jslr.train --config configs/dtw_knn.yaml --split lopo:GM

Splits: `signer` (signer-independent, pairs kept together), `lopo:<PREFECTURE>` or `lopo_all` (seven folds),
`cv:<fold>` or `cv_all` (signer-independent 5-fold, every clip tested once).
Each run writes `outputs/runs/<run_id>/` with config.yaml, metrics.json (config, git commit, seed, versions,
accuracies) and per_word.csv. The seed controls the split draw (validation / test pairs) and the model.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from jslr.config import REPO_ROOT, load_paths
from jslr.data.dataset import load_features, standardize_by_signer
from jslr.data.features import SLICES
from jslr.data.splits import check_no_leakage, lopo, signer_independent, signer_kfold
from jslr.evaluate import N_CLASSES, per_word, summarise

PREFECTURES = ["GM", "NR", "NS", "FO", "IS", "TY", "IK"]
CV_FOLDS = 5


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def versions() -> dict:
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "cuda": bool(torch.cuda.is_available())}


def feature_columns(names: list[str]) -> np.ndarray:
    """Column indices of the chosen blocks (pose, dominant_hand, other_hand) in the 98 features."""
    return np.concatenate([np.arange(98)[SLICES[n]] for n in names])


def make_split(meta: pd.DataFrame, split: str, seed: int) -> pd.Series:
    if split == "signer":
        s = signer_independent(meta, seed=seed)
    elif split.startswith("lopo:"):
        s = lopo(meta, split.split(":")[1], seed=seed)
    elif split.startswith("cv:"):
        s = signer_kfold(meta, int(split.split(":")[1]), k=CV_FOLDS, seed=seed)
    else:
        raise ValueError(f"unknown split {split!r}")
    check_no_leakage(meta, s)
    return s


# ---- neural training -------------------------------------------------------------------------------

def fit_neural(cfg: dict, Xtr, ytr, Xva, yva, Xte, seed: int, final: bool = False, return_model: bool = False):
    """Train on (Xtr, ytr), pick the epoch by validation top-1, return test scores and training info.

    `final=True` (final fit on all data, no held-out set): no early stopping or epoch selection, the last epoch is
    kept. `return_model=True` also returns the model and the input standardization (mean, std).
    """
    import torch
    from torch import nn

    from jslr.models.augment import augment
    from jslr.models.conformer import PoseConformer
    from jslr.models.gru import GRUClassifier
    from jslr.models.transformer import PoseTransformer

    tc, mc = cfg["train"], cfg["model"]
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean, std = Xtr.mean(axis=(0, 1)), np.maximum(Xtr.std(axis=(0, 1)), 0.1)   # floor: shoulders are constant
    mean_t, std_t = torch.tensor(mean, device=dev), torch.tensor(std, device=dev)
    to = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xtr_t, Xva_t, Xte_t = to(Xtr), to(Xva), to(Xte)
    ytr_t = torch.tensor(ytr, dtype=torch.long, device=dev)
    d, t = Xtr.shape[2], Xtr.shape[1]
    if mc["kind"] == "gru":
        model = GRUClassifier(d, N_CLASSES, mc["hidden"], mc["layers"], mc["dropout"])
    elif mc["kind"] == "transformer":
        model = PoseTransformer(d, N_CLASSES, t, mc["d_model"], mc["heads"], mc["layers"], mc["dropout"])
    elif mc["kind"] == "conformer":
        model = PoseConformer(d, N_CLASSES, mc["d_model"], mc["heads"], mc["layers"], mc["ffn_dim"], mc["kernel"],
                              mc["dropout"])
    else:
        raise ValueError(mc["kind"])
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = tc["epochs"] * int(np.ceil(len(Xtr) / tc["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=steps, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def scores(X: torch.Tensor) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            out = [model((X[i:i + 512] - mean_t) / std_t).softmax(dim=1) for i in range(0, len(X), 512)]
        return torch.cat(out).cpu().numpy()

    best, best_state, best_epoch, stale, t0 = -1.0, None, 0, 0, time.time()
    history = []
    for epoch in range(tc["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(dev)
        total = 0.0
        for i in range(0, len(perm), tc["batch_size"]):
            idx = perm[i:i + tc["batch_size"]]
            xb = Xtr_t[idx]
            if tc.get("augment"):
                xb = augment(xb, **tc["augment"])
            loss = loss_fn(model((xb - mean_t) / std_t), ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        val = float((scores(Xva_t).argmax(axis=1) == yva).mean())
        history.append({"epoch": epoch + 1, "train_loss": total / len(Xtr), "val_top1": val})
        if final:
            best, best_epoch = val, epoch + 1
            continue
        if val > best:
            best, best_epoch, stale = val, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= tc["patience"]:
                break
    if not final:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch, "epochs_run": len(history), "val_top1": best,
            "seconds": round(time.time() - t0, 1), "final_train_loss": history[-1]["train_loss"],
            "parameters": int(sum(p.numel() for p in model.parameters()))}
    if return_model:
        return scores(Xte_t), info, model, (mean, std)
    return scores(Xte_t), info


def fit_dtw(cfg: dict, Xtr, ytr, Xte) -> tuple[np.ndarray, dict]:
    from jslr.models.dtw_knn import class_scores

    t0 = time.time()
    sc = class_scores(Xte, Xtr, ytr, cfg["model"]["frames"], cfg["model"]["band"])
    return sc, {"seconds": round(time.time() - t0, 1)}


def predictions(scores: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Per test clip: true word, top-1 prediction and the rank of the true word (1 = correct). Local use only:
    the rows are per signer, so do not publish this file."""
    y = meta.item_id.to_numpy() - 1
    rank = 1 + (scores > scores[np.arange(len(y)), y][:, None]).sum(axis=1)
    return meta[["clip_id", "signer_id", "pair_id", "prefecture", "item_id"]].assign(
        pred_item=scores.argmax(axis=1) + 1, rank_of_true=rank)


# ---- one run ---------------------------------------------------------------------------------------

def run_split(cfg: dict, X: np.ndarray, meta: pd.DataFrame, split: str, seed: int, run_dir: Path) -> dict:
    """Train and evaluate on one split; write config.yaml, metrics.json and per_word.csv into `run_dir`."""
    run_dir.mkdir(parents=True, exist_ok=True)
    label = make_split(meta, split, seed)
    cols = feature_columns(cfg["data"]["features"])
    y = meta.item_id.to_numpy() - 1
    tr, va, te = ((label == s).to_numpy() for s in ("train", "val", "test"))
    Xs = X[:, :, cols]
    if cfg["model"]["kind"] == "dtw_knn":
        sc, info = fit_dtw(cfg, Xs[tr], y[tr], Xs[te])
    else:
        sc, info = fit_neural(cfg, Xs[tr], y[tr], Xs[va], y[va], Xs[te], seed)
    test_meta = meta[te].reset_index(drop=True)
    metrics = summarise(sc, test_meta)
    per_word(sc, test_meta).to_csv(run_dir / "per_word.csv", index=False)
    predictions(sc, test_meta).to_csv(run_dir / "predictions.csv", index=False)
    sizes = check_no_leakage(meta, label).to_dict("index")
    result = {"run_id": run_dir.name, "split": split, "seed": seed, "git": git_state(), "versions": versions(),
              "config": cfg, "split_sizes": sizes, "training": info, "metrics": metrics}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    np.save(run_dir / "_scores.npy", sc.astype(np.float32))     # removed by run_all once pooled
    test_meta[["clip_id"]].to_csv(run_dir / "_test_clips.csv", index=False)
    return result


def run(cfg: dict, split: str, seed: int, tag: str = "") -> Path:
    out = load_paths()["output_root"] / "runs"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = cfg["model"]["kind"] + (f"-{cfg['name']}" if cfg.get("name") else "")
    run_dir = out / f"{stamp}_{name}_{split.replace(':', '-')}_s{seed}{tag}"
    X, meta = load_features(cfg["data"]["variant"], cfg["data"].get("rule", "data_dominant"), cfg["data"]["length"])
    if cfg["data"].get("signer_standardize"):
        X = standardize_by_signer(X, meta.signer_id)
    if split not in ("lopo_all", "cv_all"):
        res = run_split(cfg, X, meta, split, seed, run_dir)
        (run_dir / "_scores.npy").unlink()
        (run_dir / "_test_clips.csv").unlink()
        m = res["metrics"]
        print(f"{run_dir.name}: top-1 {m['top1']:.3f}  top-5 {m['top5']:.3f}  ({m['clips']} clips, {m['signers']} signers)")
        return run_dir
    folds, pooled_scores, pooled_meta = {}, [], []
    names = PREFECTURES if split == "lopo_all" else [str(f) for f in range(CV_FOLDS)]
    for pref in names:
        d = run_dir / f"fold_{pref}"
        res = run_split(cfg, X, meta, f"lopo:{pref}" if split == "lopo_all" else f"cv:{pref}", seed, d)
        folds[pref] = res["metrics"] | {"training": res["training"]}
        pooled_scores.append(np.load(d / "_scores.npy"))
        pooled_meta.append(meta.set_index("clip_id").loc[pd.read_csv(d / "_test_clips.csv").clip_id].reset_index())
        (d / "_scores.npy").unlink()
        (d / "_test_clips.csv").unlink()
        print(f"  fold {pref}: top-1 {res['metrics']['top1']:.3f}  top-5 {res['metrics']['top5']:.3f}", flush=True)
    sc, mm = np.concatenate(pooled_scores), pd.concat(pooled_meta, ignore_index=True)
    pooled = summarise(sc, mm)
    per_word(sc, mm).to_csv(run_dir / "per_word.csv", index=False)
    predictions(sc, mm).to_csv(run_dir / "predictions.csv", index=False)
    summary = {"run_id": run_dir.name, "split": split, "seed": seed, "git": git_state(), "versions": versions(),
               "config": cfg, "pooled": pooled,
               "mean_over_folds": {k: float(np.mean([f[k] for f in folds.values()])) for k in ("top1", "top5")},
               "folds": folds}
    (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"{run_dir.name}: mean over folds top-1 {summary['mean_over_folds']['top1']:.3f}  "
          f"top-5 {summary['mean_over_folds']['top5']:.3f}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="signer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="", help="short label added to the run id (e.g. an ablation name)")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. data.variant=raw")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg = copy.deepcopy(cfg)
    for item in a.set:
        key, val = item.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node[p]
        node[last] = yaml.safe_load(val)
    if a.name:
        cfg["name"] = a.name
    run(cfg, a.split, a.seed)


if __name__ == "__main__":
    main()
