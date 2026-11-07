"""Final fit for the demo: the best model by cross-validation, trained on all usable crops.

    uv run python -m jslr.final_model [--config configs/conformer.yaml] [--seed 0]

Saves `outputs/final_model/{weights.pt, normalization.npz, labels.json, config.yaml, info.json}`. There is no held-out
set, so the number of epochs is fixed (the config's `epochs`, near the best epochs seen in CV) and the last epoch is
kept. Its accuracy on its own training data is not an estimate of anything; use the CV and LOPO results for that.
`load_and_predict` rebuilds the model from the saved files.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import yaml

from jslr.config import REPO_ROOT, load_paths
from jslr.data.dataset import load_features, standardize_by_signer
from jslr.train import feature_columns, fit_neural, git_state, versions


def build_model(cfg: dict, n_features: int, length: int, n_classes: int = 100):
    from jslr.models.conformer import PoseConformer
    from jslr.models.gru import GRUClassifier
    from jslr.models.transformer import PoseTransformer

    mc = cfg["model"]
    if mc["kind"] == "gru":
        return GRUClassifier(n_features, n_classes, mc["hidden"], mc["layers"], mc["dropout"])
    if mc["kind"] == "transformer":
        return PoseTransformer(n_features, n_classes, length, mc["d_model"], mc["heads"], mc["layers"], mc["dropout"])
    return PoseConformer(n_features, n_classes, mc["d_model"], mc["heads"], mc["layers"], mc["ffn_dim"], mc["kernel"],
                         mc["dropout"])


def load_and_predict(folder, X: np.ndarray, top: int = 5) -> list[list[tuple[str, float]]]:
    """Top-`top` (word, probability) per clip for features X of shape (N, T, F) built like the training data."""
    import torch

    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    labels = json.loads((folder / "labels.json").read_text())
    z = np.load(folder / "normalization.npz")
    model = build_model(cfg, X.shape[2], X.shape[1], len(labels))
    model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor((X - z["mean"]) / z["std"], dtype=torch.float32)).softmax(dim=1).numpy()
    best = np.argsort(-p, axis=1)[:, :top]
    return [[(labels[str(j)], float(p[i, j])) for j in row] for i, row in enumerate(best)]


def main() -> None:  # pragma: no cover - end-to-end driver
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conformer.yaml")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO_ROOT / a.config).read_text())
    X, meta = load_features(cfg["data"]["variant"], cfg["data"].get("rule", "data_dominant"), cfg["data"]["length"])
    if cfg["data"].get("signer_standardize"):
        X = standardize_by_signer(X, meta.signer_id)
    X = X[:, :, feature_columns(cfg["data"]["features"])]
    y = meta.item_id.to_numpy() - 1
    sub = np.random.default_rng(a.seed).choice(len(X), 512, replace=False)      # monitoring only, not for selection
    _, info, model, (mean, std) = fit_neural(cfg, X, y, X[sub], y[sub], X[sub], a.seed, final=True, return_model=True)
    out = load_paths()["output_root"] / "final_model"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "weights.pt")
    np.savez(out / "normalization.npz", mean=mean, std=std)
    words = meta.drop_duplicates("item_id").sort_values("item_id")
    (out / "labels.json").write_text(json.dumps({str(i - 1): w for i, w in zip(words.item_id, words.word)}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "info.json").write_text(json.dumps({"seed": a.seed, "clips": len(X), "signers": int(meta.signer_id.nunique()),
                                               "git": git_state(), "versions": versions(), **info}, indent=2))
    top1 = float(np.mean([r[0][0] == w for r, w in zip(load_and_predict(out, X[sub]), meta.word.to_numpy()[sub])]))
    print(f"saved {out}; reload check top-1 on {len(sub)} training clips: {top1:.3f} (not an accuracy estimate)")


if __name__ == "__main__":
    main()
