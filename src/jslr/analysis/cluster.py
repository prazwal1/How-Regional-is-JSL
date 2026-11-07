"""Prefecture-by-prefecture sign distance and hierarchical clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from jslr.plotting import save_dark

PREFECTURES = ["GM", "NR", "NS", "FO", "IS", "TY", "IK"]


def prefecture_distance(mats: dict[int, tuple[pd.DataFrame, np.ndarray]], prefectures: list[str] = PREFECTURES) -> pd.DataFrame:
    """Mean DTW distance between signers of each pair of prefectures, averaged over words.

    Each word's distances are divided by that word's mean distance first, so every word counts equally
    (slow or long words do not dominate). The diagonal is the within-prefecture distance between signers of
    different pairs (partners sign at the same time and are left out).
    """
    n = len(prefectures)
    acc, cnt = np.zeros((n, n)), np.zeros((n, n))
    for g, D in mats.values():
        D = D / D[np.triu_indices_from(D, 1)].mean()
        pref = g.prefecture.map({p: i for i, p in enumerate(prefectures)}).to_numpy()
        pair = g.pair_id.to_numpy()
        for a in range(n):
            for b in range(a, n):
                m = (pref[:, None] == a) & (pref[None, :] == b)
                if a == b:
                    m &= pair[:, None] != pair[None, :]
                    m &= np.triu(np.ones_like(m, bool), 1)
                if m.any():
                    acc[a, b] += D[m].mean()
                    cnt[a, b] += 1
    M = acc / np.maximum(cnt, 1)
    M = np.triu(M) + np.triu(M, 1).T
    return pd.DataFrame(M, index=prefectures, columns=prefectures)


def cluster(M: pd.DataFrame, method: str = "average") -> np.ndarray:
    """Hierarchical clustering of the off-diagonal prefecture distances (scipy linkage matrix)."""
    return linkage(squareform(M.to_numpy(), checks=False) if np.allclose(np.diag(M), 0) else
                   squareform(M.to_numpy() - np.diag(np.diag(M.to_numpy())), checks=False), method)


def dendrogram_figure(M: pd.DataFrame, path, names: dict[str, str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = names or {}
    fig, ax = plt.subplots(figsize=(6, 3.6))
    dendrogram(cluster(M), labels=[names.get(p, p) for p in M.index], ax=ax, color_threshold=0, above_threshold_color="#2a78d6")
    ax.set_ylabel("mean DTW distance (word-normalised)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    save_dark(fig, path, dpi=150)
    plt.close(fig)
