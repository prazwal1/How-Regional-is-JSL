"""DTW variation, prefecture distances, Mantel test and the variation-to-error link on synthetic data."""
import numpy as np
import pandas as pd

from jslr.analysis.cluster import cluster, prefecture_distance
from jslr.analysis.link import accuracy_drop, link, spearman_with_ci
from jslr.analysis.mantel import CAPITALS, geographic_distance, haversine_km, mantel
from jslr.analysis.variation import dtw_variation_scores, pair_strata, word_distance_matrices
from jslr.models.dtw_knn import dtw, pairwise_distances


def make_signers(n_pref=3, pairs=4, shift=0.0, seed=0, T=16, D=6):
    """Clips (signers, T, D) with a prefecture-specific offset of size `shift`; two partners per pair."""
    rng = np.random.default_rng(seed)
    rows, X = [], []
    for p in range(n_pref):
        off = rng.normal(0, shift, (T, D))
        for k in range(pairs):
            base = off + rng.normal(0, 0.5, (T, D))
            for s in range(2):
                rows.append((f"P{p}_{k}_{s}", f"P{p}_{k}", f"P{p}", "F" if k % 2 else "M", "50s" if k < 2 else "70s"))
                X.append(base + rng.normal(0, 0.1, (T, D)))
    return np.array(X, np.float32), pd.DataFrame(rows, columns=["signer_id", "pair_id", "prefecture", "gender", "age_band"])


def test_pairwise_dtw_matches_single_pair_and_is_symmetric():
    X, _ = make_signers()
    D = pairwise_distances(X, frames=16, band=3)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    assert np.isclose(D[0, 5], np.sqrt(dtw(X[0], X[5], 3) / 16), rtol=1e-4)


def test_dtw_variation_detects_planted_structure_and_stratification_runs():
    X1, m1 = make_signers(shift=2.0)
    X2, m2 = make_signers(shift=0.0, seed=3)
    meta = pd.concat([m1.assign(item_id=1), m2.assign(item_id=2)], ignore_index=True)
    mats = word_distance_matrices(np.concatenate([X1, X2]), meta, frames=16, band=3)
    for strat in (False, True):
        res = dtw_variation_scores(mats, n_perm=200, n_boot=20, stratified=strat)
        assert res.loc[0, "excess"] > res.loc[1, "excess"] and res.loc[0, "p"] < 0.05
        assert {"z", "excess", "p_fdr"} <= set(res.columns)
    assert len(pair_strata(m1)) == 12 and set(pair_strata(m1)) == {"F_under60", "F_60plus", "M_under60", "M_60plus"}


def test_prefecture_distance_and_cluster_shape():
    X, meta = make_signers(shift=2.0)
    mats = word_distance_matrices(X, meta.assign(item_id=1), frames=16, band=3)
    M = prefecture_distance(mats, ["P0", "P1", "P2"])
    assert np.allclose(M, M.T)
    assert (np.diag(M) < M.to_numpy()[np.triu_indices(3, 1)].min()).all()   # within is closer than across
    assert cluster(M).shape == (2, 4)


def test_geography_and_mantel():
    assert abs(haversine_km(*CAPITALS["NS"][1:], *CAPITALS["IK"][1:]) - 1010) < 60   # Nagasaki to Mito, about 1,000 km
    G = geographic_distance(list(CAPITALS)).to_numpy()
    res = mantel(G + 0.0, G * 2, "spearman")        # a perfectly monotone relation
    assert res["r"] > 0.999 and res["permutations"] == 5040 and res["p_one_sided"] < 0.001
    rng = np.random.default_rng(0)
    noise = rng.normal(size=G.shape)
    noise = noise + noise.T
    assert mantel(G, noise, "spearman")["p_one_sided"] > 0.01


def test_link_correlates_variation_with_drop():
    rng = np.random.default_rng(0)
    v = pd.DataFrame({"item_id": np.arange(1, 101), "excess": rng.normal(size=100)})
    cv = pd.DataFrame({"item_id": v.item_id, "word": "w", "n": 120, "top1": 0.8})
    lopo = cv.assign(top1=0.8 - 0.1 * v.excess.to_numpy() + rng.normal(0, 0.02, 100))
    drop = accuracy_drop(cv, lopo)
    m, res = link(v, drop)
    assert len(m) == 100 and res["rho"] > 0.8 and res["p"] < 1e-10 and res["ci_lo"] < res["rho"] < res["ci_hi"]
    assert abs(spearman_with_ci(np.arange(50.0), -np.arange(50.0))["rho"] + 1) < 1e-9


def test_link_bootstrap_recovers_a_planted_correlation_and_helpers():
    import numpy as np
    import pandas as pd

    from jslr.analysis import link_bootstrap as L

    rng = np.random.default_rng(0)
    n_signers, items = 40, list(range(1, 31))
    prefs = np.array(["GM", "NR", "NS", "FO"] * 10)
    pair = np.array([f"P{i // 2}" for i in range(n_signers)])
    ids = [f"S{i:02d}" for i in range(n_signers)]
    mats, gap = {}, rng.uniform(0, 2, len(items))                 # word-specific regional gap
    for k, item in enumerate(items):
        g = pd.DataFrame({"signer_id": ids, "prefecture": prefs, "pair_id": pair})
        D = np.abs(rng.normal(1, 0.1, (n_signers, n_signers)))
        D = (D + D.T) / 2 + gap[k] * (prefs[:, None] != prefs[None, :])
        np.fill_diagonal(D, 0)
        mats[item] = (g, D)
    structs = {"full": L.word_structures(mats, ids)}
    ones = np.ones(n_signers)
    score = L.boot_scores(structs["full"], ones, items)
    assert np.isfinite(score).all() and L.spearman(score, gap) > 0.9
    drop = gap[None, :] * 0.1 + rng.normal(0, 0.01, (n_signers, len(items)))
    diffs = {("m", 0): drop, ("m", 1): drop + rng.normal(0, 0.01, drop.shape)}
    out = L.signer_bootstrap(diffs, prefs, structs, {"full": np.ones(len(items))}, items, n_boot=60)
    row = out[(out.clips == "all")].iloc[0]
    assert row.rho_mean_seeds > 0.8 and row.ci_lo_signers > 0.5
    assert np.isnan(L.boot_drops(np.full((3, 2), np.nan), np.ones(3))).all()
