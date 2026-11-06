"""DTW nearest-neighbour baseline on resampled clips (numba, parallel over test clips).

Distance: dynamic time warping with a Sakoe-Chiba band, squared Euclidean cost per frame, on clips
downsampled to `frames` steps. A word's score is minus the distance to its nearest training clip, so
the top-5 list is the five words with the nearest training examples (1-NN per class).
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np
from numba import njit, prange

from jslr.evaluate import N_CLASSES


def downsample(X: np.ndarray, frames: int) -> np.ndarray:
    """(N, T, D) -> (N, frames, D) by averaging equal blocks of frames."""
    t = X.shape[1]
    edges = np.linspace(0, t, frames + 1).round().astype(int)
    return np.stack([X[:, a:b].mean(axis=1) for a, b in pairwise(edges)], axis=1).astype(np.float32)


@njit(cache=True, fastmath=True)
def dtw(a: np.ndarray, b: np.ndarray, band: int) -> float:
    """DTW cost between (T, D) arrays with a Sakoe-Chiba band of half-width `band` frames."""
    t = a.shape[0]
    inf = 1e30
    prev = np.full(t + 1, inf)
    cur = np.full(t + 1, inf)
    prev[0] = 0.0
    for i in range(1, t + 1):
        cur[:] = inf
        for j in range(max(1, i - band), min(t, i + band) + 1):
            c = 0.0
            for k in range(a.shape[1]):
                d = a[i - 1, k] - b[j - 1, k]
                c += d * d
            m = min(prev[j], prev[j - 1], cur[j - 1])
            cur[j] = c + m
        prev, cur = cur, prev
    return prev[t]


@njit(parallel=True, cache=True)
def _class_min(Xte: np.ndarray, Xtr: np.ndarray, ytr: np.ndarray, band: int, n_classes: int) -> np.ndarray:
    out = np.full((Xte.shape[0], n_classes), 1e30)
    for i in prange(Xte.shape[0]):
        for j in range(Xtr.shape[0]):
            d = dtw(Xte[i], Xtr[j], band)
            out[i, ytr[j]] = min(out[i, ytr[j]], d)
    return out


def class_scores(Xte: np.ndarray, Xtr: np.ndarray, ytr: np.ndarray, frames: int = 32, band: int = 4) -> np.ndarray:
    """(N_test, 100) scores: minus the DTW distance (per frame) to the nearest training clip of each word."""
    a, b = downsample(Xte, frames), downsample(Xtr, frames)
    dist = _class_min(np.ascontiguousarray(a), np.ascontiguousarray(b), ytr.astype(np.int64), band, N_CLASSES)
    return -np.sqrt(dist / frames)


@njit(parallel=True, cache=True)
def _pairwise(X: np.ndarray, band: int) -> np.ndarray:
    n = X.shape[0]
    out = np.zeros((n, n))
    for i in prange(n):
        for j in range(i + 1, n):
            d = dtw(X[i], X[j], band)
            out[i, j] = d
            out[j, i] = d
    return out


def pairwise_distances(X: np.ndarray, frames: int = 32, band: int = 4) -> np.ndarray:
    """(N, N) symmetric DTW distances between clips, as root mean squared cost per frame."""
    a = np.ascontiguousarray(downsample(X, frames))
    return np.sqrt(_pairwise(a, band) / frames)
