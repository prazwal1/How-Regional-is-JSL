"""Week 4 driver: DTW variation per word, prefecture clustering, Mantel test (RQ3).

    uv run python -m jslr.analysis.run                       # smoothed features, all inputs
    uv run python -m jslr.analysis.run --variant norm --features dominant_hand --tag domhand

Writes `outputs/figures/09_*.png` and `.csv` (numbers behind each figure). Distances are DTW on clips
downsampled to 32 frames. The primary run uses the smoothed features (landmark noise differs by prefecture,
notebook 06). Scores come with a z-score and an excess over the permutation null, and with a second null that
only permutes prefecture labels among pairs of the same gender and age group.
"""
from __future__ import annotations

import argparse
import hashlib
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from jslr.analysis.age import PREDICTORS, age_band_table, pair_table, regression, signer_matrix
from jslr.analysis.cluster import PREFECTURES, dendrogram_figure, prefecture_distance
from jslr.analysis.mantel import CAPITALS, geographic_distance, mantel
from jslr.analysis.variation import dtw_variation_scores, word_distance_matrices
from jslr.config import load_items, load_paths
from jslr.data.dataset import load_features
from jslr.plotting import PREF_NAMES, apply_style, save_fig
from jslr.train import feature_columns


def matrices(variant: str, features: list[str], frames: int = 32, band: int = 4):
    """Per-word DTW distance matrices, cached on disk under a key that includes the set of clips used."""
    root = load_paths()["output_root"]
    X, meta = load_features(variant)   # final data rule
    key = hashlib.md5("|".join(meta.clip_id).encode()).hexdigest()[:8]
    cache = root / "cache" / f"dtw_words_{variant}_{'-'.join(features)}_{frames}_{band}_{key}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    mats = word_distance_matrices(X[:, :, feature_columns(features)], meta, frames, band)
    cache.write_bytes(pickle.dumps(mats))
    return mats


def word_figure(scores: pd.DataFrame, name: str) -> None:
    apply_style()
    top = scores.sort_values("excess", ascending=False)
    show = pd.concat([top.head(15), top.tail(5)])
    fig, ax = plt.subplots(figsize=(7, 6))
    y = np.arange(len(show))[::-1]
    ax.barh(y, show.excess, color="#2a78d6")
    ax.set_yticks(y, [f"{w} ({c})" for w, c in zip(show.word, show.category)], fontsize=8)
    ax.set_xlabel("variation score minus permutation null mean")
    ax.set_title("Regional variation per word (top 15 and bottom 5)")
    save_fig(fig, name, show[["item_id", "word", "category", "score", "ci_lo", "ci_hi", "excess", "z", "p_fdr", "n_signers"]])
    plt.close(fig)


def category_figure(scores: pd.DataFrame, name: str) -> pd.DataFrame:
    apply_style()
    g = scores.groupby("category").excess.agg(["mean", "std", "size"]).sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(g.index, g["mean"], color="#2a78d6")
    ax.set_ylabel("mean excess variation score")
    ax.set_title("Variation by item category")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, name, g)
    plt.close(fig)
    return g


def geography_figure(M: pd.DataFrame, G: pd.DataFrame, res: dict, name: str) -> None:
    apply_style()
    iu = np.triu_indices(len(M), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    rows = []
    for i, j in zip(*iu):
        a, b = M.index[i], M.index[j]
        ax.scatter(G.iloc[i, j], M.iloc[i, j], color="#2a78d6", s=24)
        rows.append({"a": a, "b": b, "km": G.iloc[i, j], "sign_distance": M.iloc[i, j]})
    ax.set_xlabel("distance between capitals (km)")
    ax.set_ylabel("sign distance (word-normalised DTW)")
    ax.set_title(f"Mantel r = {res['r']:.2f}, one-sided p = {res['p_one_sided']:.3f}")
    save_fig(fig, name, pd.DataFrame(rows))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="norm_smooth")
    ap.add_argument("--features", nargs="+", default=["pose", "dominant_hand", "other_hand"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-perm", type=int, default=1000)
    a = ap.parse_args()
    tag = f"_{a.tag}" if a.tag else ""
    root = load_paths()["output_root"]
    mats = matrices(a.variant, a.features)
    items = load_items().set_index("item_id")
    out = {}
    for strat in (False, True):
        s = dtw_variation_scores(mats, n_perm=a.n_perm, stratified=strat)
        s["word"], s["category"] = s.item_id.map(items.word), s.item_id.map(items.category)
        out[strat] = s
        s.to_csv(root / "cache" / f"variation_dtw{tag}_{'strat' if strat else 'all'}.csv", index=False)
    word_figure(out[False], f"09_variation_by_word{tag}")
    cat = category_figure(out[False], f"09_variation_by_category{tag}")
    M = prefecture_distance(mats)
    dendrogram_figure(M, root / "figures" / f"09_prefecture_dendrogram{tag}.png", PREF_NAMES)
    M.to_csv(root / "figures" / f"09_prefecture_dendrogram{tag}.csv")
    G = geographic_distance(PREFECTURES)
    off = M.to_numpy() - np.diag(np.diag(M.to_numpy()))
    res = {m: mantel(off, G.to_numpy(), m) for m in ("spearman", "pearson")}
    geography_figure(M, G, res["spearman"], f"09_mantel{tag}")
    pd.DataFrame(res).T.to_csv(root / "figures" / f"09_mantel_stats{tag}.csv")
    signers, S = signer_matrix(mats)
    jit = pd.read_csv(root / "cache" / "crop_stats.csv").groupby("signer_id").jitter_smooth.median().rename("jitter")
    signers = signers.merge(jit, left_on="signer_id", right_index=True, how="left")
    table = pair_table(signers, S)
    reg = regression(table, len(signers))
    reg.to_csv(root / "figures" / f"09_age_vs_geography{tag}.csv", index=False)
    specs = {"base": PREDICTORS, "plus_seat": [*PREDICTORS, "same_seat"],
             "plus_seat_and_noise": [*PREDICTORS, "same_seat", "jitter_gap"]}
    spec_rows = [regression(table, len(signers), predictors=p).assign(spec=name) for name, p in specs.items()]
    pd.concat(spec_rows).to_csv(root / "figures" / f"09_regression_specs{tag}.csv", index=False)
    age_band_table(signers, S, table).to_csv(root / "figures" / f"09_age_bands{tag}.csv", index=False)
    print(pd.concat(spec_rows).round(4).to_string(index=False))
    print(f"words significant (FDR 0.05): unstratified {(out[False].p_fdr < .05).sum()}, "
          f"gender+age stratified {(out[True].p_fdr < .05).sum()}")
    e = out[False].excess
    print(f"excess score: median {e.median():.3f}, range {e.min():.3f} to {e.max():.3f}")
    print("correlation of excess, unstratified vs stratified null:", round(out[False].excess.corr(out[True].excess, method="spearman"), 3))
    print(cat.round(4).to_string())
    print("Mantel:", res)
    print(M.round(3).to_string())
    print(CAPITALS["TY"])


if __name__ == "__main__":
    main()
