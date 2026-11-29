"""Build the aggregate files the demo ships with. Run once from the repo root:

    python demo/build_assets.py

Reads the local feature cache (outputs/cache/features_norm.npz) and writes only averages:
`demo/assets/mean_skeletons.npz` holds, for each prefecture and word, the mean of the signers' normalised
pose and hand features (64 frames x 98 values). No per-signer data, landmark files or corpus video are copied.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ASSETS = Path(__file__).resolve().parent / "assets"
PREFS = ["GM", "NR", "NS", "FO", "IS", "TY", "IK"]


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    with np.load(OUT / "cache" / "features_norm.npz", allow_pickle=False) as z:
        X, ids = z["X"], z["clip_ids"].astype(str)
    idx = pd.read_csv(OUT / "index" / "clip_index.csv").set_index("clip_id").loc[ids]
    pref, item = idx.prefecture.to_numpy(), idx.item_id.to_numpy() - 1
    mean = np.zeros((len(PREFS), 100, X.shape[1], X.shape[2]), dtype=np.float32)
    n = np.zeros((len(PREFS), 100), dtype=np.int16)
    sig = np.zeros((len(PREFS), 100), dtype=np.int16)
    for pi, p in enumerate(PREFS):
        for w in range(100):
            m = (pref == p) & (item == w)
            n[pi, w] = m.sum()
            sig[pi, w] = idx.signer_id.to_numpy()[m].size and len(set(idx.signer_id.to_numpy()[m]))
            if m.any():
                mean[pi, w] = X[m].mean(axis=0)
    np.savez_compressed(ASSETS / "mean_skeletons.npz", mean=mean.astype(np.float16), n_signers=sig,
                        prefectures=np.array(PREFS))
    fig = OUT / "figures"
    shutil.copy(OUT / "cache" / "variation_dtw_all.csv", ASSETS / "word_variation.csv")   # all 100 words
    shutil.copy(fig / "11_robustness_drop.csv", ASSETS / "lopo_drop.csv")
    shutil.copy(fig / "11_robustness_drop.png", ASSETS / "lopo_drop.png")
    print("signers per cell: min", sig.min(), "median", int(np.median(sig)), "max", sig.max())
    print("empty cells:", int((sig == 0).sum()))


if __name__ == "__main__":
    main()
