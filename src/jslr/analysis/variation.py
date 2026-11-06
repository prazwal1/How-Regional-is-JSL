"""First look at regional variation per word: across-prefecture vs within-prefecture distance.

For a word, every signer has one clip. The score is

    mean distance between signers of different prefectures
    ---------------------------------------------------------
    mean distance between signers of the same prefecture but a different pair

so 1 means no regional structure and larger values mean prefectures differ more than people within one.
Partners (same pair) are left out of the within set because they sign at the same time. Significance
comes from permuting the prefecture labels across **pairs**, which keeps the group sizes. Confidence
intervals bootstrap signers. `variation_scores` uses Euclidean distance (the quick first look);
`dtw_variation_scores` uses DTW distances and can restrict the permutation to strata (for example
gender and age group) so that demographic differences between prefectures are not read as regional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances


def _ratio(D: np.ndarray, pref: np.ndarray, pair: np.ndarray) -> float:
    across = pref[:, None] != pref[None, :]
    within = (~across) & (pair[:, None] != pair[None, :])
    if not across.any() or not within.any():
        return float("nan")
    return float(D[across].mean() / D[within].mean())


def word_score(Xw: np.ndarray, pref: np.ndarray, pair: np.ndarray, n_perm: int = 200, n_boot: int = 200,
               rng: np.random.Generator | None = None) -> dict:
    """Score, bootstrap interval and permutation p-value for one word. Xw is (signers, features)."""
    D = pairwise_distances(Xw) / np.sqrt(Xw.shape[1])
    return word_score_D(D, pref, pair, n_perm, n_boot, rng)


def _permute_within(rng: np.random.Generator, strata: np.ndarray | None, n: int) -> np.ndarray:
    """Permutation of range(n), shuffling only inside each stratum (all of them together if None)."""
    if strata is None:
        return rng.permutation(n)
    perm = np.arange(n)
    for s in np.unique(strata):
        members = np.flatnonzero(strata == s)
        perm[members] = rng.permutation(members)
    return perm


def word_score_D(D: np.ndarray, pref: np.ndarray, pair: np.ndarray, n_perm: int = 200, n_boot: int = 200,
                 rng: np.random.Generator | None = None, pair_strata: np.ndarray | None = None) -> dict:
    """As `word_score`, from a distance matrix. `pair_strata` (one label per pair, in sorted pair order)
    restricts the permutation of prefecture labels to pairs of the same stratum."""
    rng = rng or np.random.default_rng(0)
    pair_codes, pair_idx = np.unique(pair, return_inverse=True)
    pref_of_pair = np.array([pref[pair_idx == k][0] for k in range(len(pair_codes))])
    score = _ratio(D, pref, pair_idx)

    null = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = pref_of_pair[_permute_within(rng, pair_strata, len(pref_of_pair))]
        null[i] = _ratio(D, shuffled[pair_idx], pair_idx)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(len(pref), size=len(pref))
        boot[i] = _ratio(D[np.ix_(s, s)], pref[s], pair_idx[s])
    return {"score": score, "ci_lo": float(np.nanpercentile(boot, 2.5)), "ci_hi": float(np.nanpercentile(boot, 97.5)),
            "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "p": float((1 + (null >= score).sum()) / (1 + n_perm)), "n_signers": len(pref)}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Adjusted p-values (false discovery rate) for an array of p-values."""
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def variation_scores(X: np.ndarray, meta: pd.DataFrame, n_perm: int = 200, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Per-word scores for all items. X is (N, T, D); meta has item_id, prefecture, pair_id, signer_id."""
    flat = X.reshape(len(X), -1)
    flat = (flat - flat.mean(axis=0)) / (flat.std(axis=0) + 1e-6)            # every dimension counts equally
    rng = np.random.default_rng(seed)
    rows = []
    for item, g in meta.groupby("item_id"):
        g = g.drop_duplicates("signer_id")
        res = word_score(flat[g.index.to_numpy()], g.prefecture.to_numpy(), g.pair_id.to_numpy(), n_perm, n_boot, rng)
        rows.append({"item_id": item, **res})
    out = pd.DataFrame(rows)
    out["p_fdr"] = benjamini_hochberg(out.p.to_numpy())
    return out


def word_distance_matrices(X: np.ndarray, meta: pd.DataFrame, frames: int = 32, band: int = 4) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    """DTW distance matrix between the signers of every word: {item_id: (signer rows, (n, n) distances)}."""
    from jslr.models.dtw_knn import pairwise_distances as dtw_pairwise

    out = {}
    for item, g in meta.groupby("item_id"):
        g = g.drop_duplicates("signer_id")
        out[int(item)] = (g.reset_index(drop=True), dtw_pairwise(X[g.index.to_numpy()], frames, band))
    return out


def pair_strata(rows: pd.DataFrame) -> np.ndarray:
    """One stratum label per pair (sorted pair order): gender and a coarse age group (under 60, 60 and over)."""
    first = rows.drop_duplicates("pair_id").sort_values("pair_id")
    age = first.age_band.str.extract(r"(\d+)")[0].astype(int)
    return (first.gender.astype(str) + "_" + np.where(age >= 60, "60plus", "under60")).to_numpy()


def dtw_variation_scores(mats: dict[int, tuple[pd.DataFrame, np.ndarray]], n_perm: int = 1000, n_boot: int = 200,
                         seed: int = 0, stratified: bool = False) -> pd.DataFrame:
    """Per-word variation scores from DTW distances, with z-score and excess over the permutation null.

    `excess` = score minus the null mean (what a word shows beyond what label-shuffled pairs show); `z` divides
    that by the null sd. With `stratified` the null permutes prefecture labels only among pairs of the same
    gender and age group, so a demographic difference between prefectures does not count as regional.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for item, (g, D) in mats.items():
        strata = pair_strata(g) if stratified else None
        res = word_score_D(D, g.prefecture.to_numpy(), g.pair_id.to_numpy(), n_perm, n_boot, rng, strata)
        rows.append({"item_id": item, **res, "excess": res["score"] - res["null_mean"],
                     "z": (res["score"] - res["null_mean"]) / res["null_sd"]})
    out = pd.DataFrame(rows)
    out["p_fdr"] = benjamini_hochberg(out.p.to_numpy())
    return out
