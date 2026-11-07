"""Mantel test: does sign distance between prefectures follow geographic distance?

With 7 prefectures there are only 7! = 5040 relabellings, so the permutation test is exact (every relabelling
is enumerated, no random sampling).
"""
from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# Latitude and longitude (degrees) of the prefectural government office buildings (県庁舎).
# Source: Geospatial Information Authority of Japan (GSI), address search service
# https://msearch.gsi.go.jp/address-search/AddressSearch?q=<name>庁舎 , queried 2026-11-06 (the record titled
# "<prefecture>庁舎", with its address code). Values are rounded to 6 decimals. With 7 prefectures this test has
# low power: a non-significant result is weak evidence of no gradient.
CAPITALS = {
    "GM": ("Maebashi", 36.390688, 139.060453),
    "NR": ("Nara", 34.685274, 135.832861),
    "NS": ("Nagasaki", 32.750040, 129.867251),
    "FO": ("Fukuoka", 33.606389, 130.417968),
    "IS": ("Kanazawa", 36.594606, 136.625669),
    "TY": ("Toyama", 36.695265, 137.211305),
    "IK": ("Mito", 36.341737, 140.446824),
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
