"""Does sign distance follow geography or age? Signer-by-signer distances and a small regression.

Every pair of signers gets one distance: the DTW distance averaged over the words both signed, after dividing
each word's distances by that word's mean (every word counts equally). Pairs of partners are dropped (they
sign at the same time). Predictors per pair: same prefecture, age gap in decades, same gender. The regression
is ordinary least squares on the pair table; intervals bootstrap **signers** (resample signers, keep the pairs
among them), because pairs that share a signer are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_SIGNERS = 5   # age bands with fewer signers than this are flagged unreliable


def signer_matrix(mats: dict[int, tuple[pd.DataFrame, np.ndarray]]) -> tuple[pd.DataFrame, np.ndarray]:
    """(signer table, (n, n) mean word-normalised DTW distance over shared words)."""
    signers = pd.concat([g for g, _ in mats.values()]).drop_duplicates("signer_id").sort_values("signer_id").reset_index(drop=True)
    pos = {s: i for i, s in enumerate(signers.signer_id)}
    acc, cnt = np.zeros((len(signers),) * 2), np.zeros((len(signers),) * 2)
    for g, D in mats.values():
        idx = np.array([pos[s] for s in g.signer_id])
        norm = D / D[np.triu_indices_from(D, 1)].mean()
        acc[np.ix_(idx, idx)] += norm
        cnt[np.ix_(idx, idx)] += 1
    return signers, acc / np.maximum(cnt, 1)


def decade(age_band: pd.Series) -> pd.Series:
    return age_band.str.extract(r"(\d+)")[0].astype(int)


def pair_table(signers: pd.DataFrame, S: np.ndarray) -> pd.DataFrame:
    """One row per pair of signers from different dialogue pairs, with the predictors."""
    i, j = np.triu_indices(len(signers), 1)
    s = signers
    age = decade(s.age_band).to_numpy()
    keep = s.pair_id.to_numpy()[i] != s.pair_id.to_numpy()[j]
    i, j = i[keep], j[keep]
    out = pd.DataFrame({"i": i, "j": j, "distance": S[i, j],
                        "same_prefecture": (s.prefecture.to_numpy()[i] == s.prefecture.to_numpy()[j]).astype(float),
                        "age_gap_decades": np.abs(age[i] - age[j]) / 10.0,
                        "same_gender": (s.gender.to_numpy()[i] == s.gender.to_numpy()[j]).astype(float)})
    if "side" in s:        # seat in the frame (odd participant id = right): same seat means the same camera side
        out["same_seat"] = (s.side.to_numpy()[i] == s.side.to_numpy()[j]).astype(float)
    if "jitter" in s:      # difference in a signer's typical landmark jitter (relative units)
        out["jitter_gap"] = np.abs(s.jitter.to_numpy()[i] - s.jitter.to_numpy()[j])
    return out


PREDICTORS = ["same_prefecture", "age_gap_decades", "same_gender"]


def _fit(t: pd.DataFrame, predictors: list[str] = PREDICTORS) -> np.ndarray:
    A = np.column_stack([np.ones(len(t)), t[predictors].to_numpy()])
    return np.linalg.lstsq(A, t.distance.to_numpy(), rcond=None)[0][1:]


def regression(table: pd.DataFrame, n_signers: int, n_boot: int = 500, seed: int = 0,
               predictors: list[str] = PREDICTORS) -> pd.DataFrame:
    """Coefficients (change in word-normalised distance per unit) with signer-bootstrap 95% intervals."""
    coef = _fit(table, predictors)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        count = np.bincount(rng.integers(n_signers, size=n_signers), minlength=n_signers)
        w = count[table.i.to_numpy()] * count[table.j.to_numpy()]     # a pair appears as often as both signers do
        rows = np.repeat(np.arange(len(table)), w)
        boots.append(_fit(table.iloc[rows], predictors))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"predictor": predictors, "coef": coef, "ci_lo": lo, "ci_hi": hi, "n_signers": n_signers,
                         "n_pairs": len(table)})


def age_band_table(signers: pd.DataFrame, S: np.ndarray, table: pd.DataFrame) -> pd.DataFrame:
    """Mean distance between age bands (rows and columns are bands), with signers per band and a reliability flag."""
    d = decade(signers.age_band).to_numpy()
    bands = sorted(set(d))
    t = table.assign(a=d[table.i], b=d[table.j])
    rows = []
    for x in bands:
        for y in bands:
            if y < x:
                continue
            m = ((t.a == x) & (t.b == y)) | ((t.a == y) & (t.b == x))
            n = len(set(signers.signer_id[(d == x) | (d == y)]))
            nx, ny = int((d == x).sum()), int((d == y).sum())
            rows.append({"band_a": f"{x}s", "band_b": f"{y}s", "mean_distance": float(t.distance[m].mean()) if m.any() else np.nan,
                         "n_pairs": int(m.sum()), "signers_a": nx, "signers_b": ny,
                         "unreliable": min(nx, ny) < MIN_SIGNERS, "n_union": n})
    return pd.DataFrame(rows)
