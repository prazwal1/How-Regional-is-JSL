"""Variation vs accuracy drop with uncertainty over signers, not only over words.

For each bootstrap replicate, signers are resampled with replacement (the same draw for every word, model and
seed). Both per-word quantities are then recomputed from the resampled signers:

- drop: mean over the resampled signers' clips of (CV correct - LOPO correct), per word;
- variation: the across / within-prefecture DTW ratio of `jslr.analysis.variation`, recomputed on the resampled
  signers (copies of one signer count as the same dialogue pair, so they never form a within-prefecture pair
  with themselves), minus that word's permutation-null mean from the full data (the null is not recomputed:
  an approximation that keeps the bootstrap fast).

The statistic is the Spearman correlation over the 100 words, averaged over seeds. The percentile interval of
that mean is the signer-level interval. A word needs at least 2 resampled prefectures to have a score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def word_structures(mats: dict[int, tuple[pd.DataFrame, np.ndarray]], signer_ids: list[str]) -> dict[int, dict]:
    """Per word: global signer indices, distance matrix and the across / within masks (float)."""
    pos = {s: i for i, s in enumerate(signer_ids)}
    out = {}
    for item, (g, D) in mats.items():
        pref, pair = g.prefecture.to_numpy(), g.pair_id.to_numpy()
        across = (pref[:, None] != pref[None, :]).astype(float)
        within = ((pref[:, None] == pref[None, :]) & (pair[:, None] != pair[None, :])).astype(float)
        out[item] = {"idx": np.array([pos[s] for s in g.signer_id]), "AD": across * D, "A": across,
                     "WD": within * D, "W": within}
    return out


def boot_scores(structs: dict[int, dict], counts: np.ndarray, items: list[int]) -> np.ndarray:
    """Across / within ratio per word for resampled signers (`counts` copies per signer); NaN when undefined."""
    out = np.full(len(items), np.nan)
    for k, item in enumerate(items):
        s = structs[item]
        c = counts[s["idx"]].astype(float)
        w = np.outer(c, c)
        a, b = (w * s["A"]).sum(), (w * s["W"]).sum()
        if a > 0 and b > 0:
            out[k] = ((w * s["AD"]).sum() / a) / ((w * s["WD"]).sum() / b)
    return out


def boot_drops(diff: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per-word mean drop over resampled signers. diff is (signers, words) with NaN where a clip is missing."""
    seen = ~np.isnan(diff)
    num = (counts[:, None] * np.where(seen, diff, 0.0)).sum(axis=0)
    den = (counts[:, None] * seen).sum(axis=0)
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 5:
        return float("nan")
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])


def signer_bootstrap(diffs: dict[tuple[str, int], np.ndarray], signer_pref: np.ndarray, structs: dict[str, dict],
                     null_means: dict[str, np.ndarray], items: list[int], n_boot: int = 2000, seed: int = 0
                     ) -> pd.DataFrame:
    """Mean-over-seeds Spearman with signer-level intervals.

    `diffs[(model, seed)]` is the (signers, words) drop matrix; `structs` and `null_means` are keyed by variation
    version (for example "full", "domhand"). Rows: model x variation x scenario (all signers, or without Gunma
    in the drop only).
    """
    rng = np.random.default_rng(seed)
    n = len(signer_pref)
    models = sorted({m for m, _ in diffs})
    rows = []
    keys = [(m, v, sc) for m in models for v in structs for sc in ("all", "without_GM")]
    reps = {k: [] for k in keys}
    point = {}
    ones = np.ones(n)
    seeds_of = {m: sorted(s for mm, s in diffs if mm == m) for m in models}

    def stat(counts: np.ndarray, model: str, version: str, scenario: str) -> float:
        score = boot_scores(structs[version], counts, items) - null_means[version]
        c = counts * (signer_pref != "GM") if scenario == "without_GM" else counts
        return float(np.nanmean([spearman(score, boot_drops(diffs[(model, s)], c)) for s in seeds_of[model]]))

    for k in keys:
        point[k] = stat(ones, *k)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        for k in keys:
            reps[k].append(stat(counts, *k))
    for k in keys:
        model, version, scenario = k
        per_seed = [spearman(boot_scores(structs[version], ones, items) - null_means[version],
                             boot_drops(diffs[(model, s)], ones * ((signer_pref != "GM") if scenario == "without_GM" else 1)))
                    for s in seeds_of[model]]
        lo, hi = np.nanpercentile(reps[k], [2.5, 97.5])
        rows.append({"model": model, "variation": version, "clips": scenario,
                     **{f"rho_seed{s}": r for s, r in zip(seeds_of[model], per_seed)},
                     "rho_mean_seeds": point[k], "ci_lo_signers": lo, "ci_hi_signers": hi,
                     "boot_share_positive": float(np.mean(np.array(reps[k]) > 0)), "n_boot": n_boot})
    return pd.DataFrame(rows)
