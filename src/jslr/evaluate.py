"""Metrics for the 100-word recognition task: top-1 and top-5, per prefecture, per word.

Scores are (N, 100) arrays where column k is word item_id = k + 1 (higher is better).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_CLASSES = 100


def top_k_hits(scores: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Boolean per sample: true class among the k highest scores. `y` holds class indices 0 to 99."""
    top = np.argsort(-scores, axis=1)[:, :k]
    return (top == y[:, None]).any(axis=1)


def per_word(scores: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per word: item_id, word, n clips, top-1, top-5."""
    y = meta.item_id.to_numpy() - 1
    df = meta[["item_id", "word"]].assign(top1=top_k_hits(scores, y, 1), top5=top_k_hits(scores, y, 5))
    out = df.groupby(["item_id", "word"]).agg(n=("top1", "size"), top1=("top1", "mean"), top5=("top5", "mean"))
    return out.reset_index()


def summarise(scores: np.ndarray, meta: pd.DataFrame) -> dict:
    """Overall, per-prefecture and per-category accuracy, with the number of signers behind each."""
    y = meta.item_id.to_numpy() - 1
    hit1, hit5 = top_k_hits(scores, y, 1), top_k_hits(scores, y, 5)
    df = meta.assign(hit1=hit1, hit5=hit5)
    by = lambda col: {k: {"top1": float(g.hit1.mean()), "top5": float(g.hit5.mean()),
                          "clips": len(g), "signers": int(g.signer_id.nunique())}
                      for k, g in df.groupby(col)}
    return {"top1": float(hit1.mean()), "top5": float(hit5.mean()), "clips": len(df),
            "signers": int(df.signer_id.nunique()), "per_prefecture": by("prefecture"),
            "per_category": by("category")}
