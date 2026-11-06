"""Mantel test: does sign distance between prefectures follow geographic distance?

With 7 prefectures there are only 7! = 5040 relabellings, so the permutation test is exact (every relabelling
is enumerated, no random sampling).
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Approximate latitude and longitude (degrees) of the prefectural capital cities, rounded to 0.01.
# Source to cite in the report: Geospatial Information Authority of Japan, municipal office locations
# (check the exact values against it before publication; the Mantel result moves little with 0.01 degrees).
CAPITALS = {
    "GM": ("Maebashi", 36.39, 139.06),
    "NR": ("Nara", 34.69, 135.80),
    "NS": ("Nagasaki", 32.75, 129.88),
    "FO": ("Fukuoka", 33.61, 130.42),
    "IS": ("Kanazawa", 36.56, 136.66),
    "TY": ("Toyama", 36.70, 137.21),
    "IK": ("Mito", 36.37, 140.47),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(2 * 6371.0088 * np.arcsin(np.sqrt(a)))


def geographic_distance(prefectures: list[str]) -> pd.DataFrame:
    """Great-circle distance in km between the capitals."""
    M = np.array([[haversine_km(*CAPITALS[a][1:], *CAPITALS[b][1:]) for b in prefectures] for a in prefectures])
    return pd.DataFrame(M, index=prefectures, columns=prefectures)


def mantel(A: np.ndarray, B: np.ndarray, method: str = "spearman") -> dict:
    """Correlation between the off-diagonal entries of A and B, with an exact one-sided permutation p-value
    (share of the n! relabellings of B whose correlation is at least the observed one)."""
    corr = spearmanr if method == "spearman" else pearsonr
    iu = np.triu_indices_from(A, 1)
    r = float(corr(A[iu], B[iu])[0])
    n = len(A)
    count = total = 0
    for perm in permutations(range(n)):
        p = np.array(perm)
        total += 1
        count += float(corr(A[iu], B[np.ix_(p, p)][iu])[0]) >= r - 1e-12
    return {"r": r, "p_one_sided": count / total, "permutations": total, "n_prefectures": n, "method": method}
