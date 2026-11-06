"""The project hypothesis: words that vary more across regions lose more accuracy on an unseen prefecture.

Per word: variation score (excess over the permutation null, or its z-score) against the accuracy drop
`cv accuracy - LOPO accuracy`, where both accuracies come from the same clips. The cross-validated
signer-independent run tests every clip with its own prefecture present in training; the LOPO run tests
every clip with its prefecture held out. The only difference is the training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def accuracy_drop(cv_per_word: pd.DataFrame, lopo_per_word: pd.DataFrame, metric: str = "top1") -> pd.DataFrame:
    """Per word: cv accuracy, LOPO accuracy and the drop (positive = worse on an unseen prefecture)."""
    m = cv_per_word[["item_id", "word", "n", metric]].merge(lopo_per_word[["item_id", metric]], on="item_id",
                                                           suffixes=("_cv", "_lopo"))
    m["drop"] = m[f"{metric}_cv"] - m[f"{metric}_lopo"]
    return m


def spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman correlation, its two-sided p-value, and a 95% bootstrap interval over words."""
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(len(x), size=len(x))
        boots.append(spearmanr(x[i], y[i])[0])
    return {"rho": float(rho), "p": float(p), "ci_lo": float(np.nanpercentile(boots, 2.5)),
            "ci_hi": float(np.nanpercentile(boots, 97.5)), "n_words": len(x)}


def link(variation: pd.DataFrame, drop: pd.DataFrame, score_col: str = "excess") -> tuple[pd.DataFrame, dict]:
    """Merge variation scores with accuracy drops; correlation of the score with the drop."""
    m = variation[["item_id", score_col]].merge(drop, on="item_id")
    return m, spearman_with_ci(m[score_col].to_numpy(), m["drop"].to_numpy())
