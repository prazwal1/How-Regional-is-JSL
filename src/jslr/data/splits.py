"""Signer-independent and leave-one-prefecture-out (LOPO) splits.

Rules (CLAUDE.md section 9): every split is by signer, and **both signers of a pair stay together**
because they sign simultaneously and could leak into each other. `check_no_leakage` enforces both and
is used by the tests and by the notebooks before any model is trained.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def signer_independent(meta: pd.DataFrame, seed: int = 0, val_frac: float = 0.15, test_frac: float = 0.15) -> pd.Series:
    """Split label ('train', 'val', 'test') per row, stratified by prefecture, pairs kept together.

    Within each prefecture the pairs are shuffled and the first ones go to test, then val (at least one
    pair each), the rest to train. With 7 to 10 pairs per prefecture this is about 67/16/16 by pairs.
    """
    rng = np.random.default_rng(seed)
    label: dict[str, str] = {}
    for _, g in meta.drop_duplicates("pair_id").groupby("prefecture"):
        pairs = list(g.pair_id)
        rng.shuffle(pairs)
        n_test = max(1, _round_half_up(test_frac * len(pairs)))
        n_val = max(1, _round_half_up(val_frac * len(pairs)))
        for i, p in enumerate(pairs):
            label[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return meta.pair_id.map(label).rename("split")


def lopo(meta: pd.DataFrame, heldout: str, seed: int = 0, val_pairs_per_prefecture: int = 1) -> pd.Series:
    """Test = every signer of `heldout`; validation = whole pairs drawn from each other prefecture."""
    rng = np.random.default_rng(seed)
    label = {p: "test" for p in meta.loc[meta.prefecture == heldout, "pair_id"].unique()}
    for pref, g in meta[meta.prefecture != heldout].drop_duplicates("pair_id").groupby("prefecture"):
        pairs = list(g.pair_id)
        rng.shuffle(pairs)
        for i, p in enumerate(pairs):
            label[p] = "val" if i < val_pairs_per_prefecture else "train"
    return meta.pair_id.map(label).rename("split")


def signer_kfold(meta: pd.DataFrame, fold: int, k: int = 5, seed: int = 0) -> pd.Series:
    """Signer-independent cross-validation: fold `fold` is the test set, the next fold is validation.

    Within each prefecture the pairs are shuffled and dealt round-robin into k folds, so every fold has
    pairs from every prefecture and a pair is never split. Every clip is tested exactly once over the k
    folds, which gives per-word accuracies on all signers (the reference for the LOPO accuracy drop).
    """
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    offset = 0
    for _, g in meta.drop_duplicates("pair_id").groupby("prefecture"):
        pairs = list(g.pair_id)
        rng.shuffle(pairs)
        for i, p in enumerate(pairs):
            fold_of[p] = (i + offset) % k    # offset spreads the remainders over folds
        offset += len(pairs)
    f = meta.pair_id.map(fold_of)
    return pd.Series(np.where(f == fold, "test", np.where(f == (fold + 1) % k, "val", "train")),
                     index=meta.index, name="split")


def check_no_leakage(meta: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    """Raise if a signer or a pair appears in more than one split; return a per-split summary."""
    df = meta.assign(split=split.to_numpy())
    for col in ("signer_id", "pair_id"):
        n = df.groupby(col).split.nunique()
        if (n > 1).any():
            raise AssertionError(f"{col} appears in several splits: {list(n[n > 1].index[:5])}")
    return df.groupby("split").agg(crops=("signer_id", "size"), signers=("signer_id", "nunique"),
                                   pairs=("pair_id", "nunique"), prefectures=("prefecture", "nunique"))
