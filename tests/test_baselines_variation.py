import numpy as np
import pandas as pd

from jslr.analysis.variation import benjamini_hochberg, variation_scores, word_score
from jslr.models.baselines import evaluate, flatten, top_k_accuracy


def test_top_k_accuracy():
    proba = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    classes = np.array([0, 1, 2])
    assert top_k_accuracy(proba, classes, np.array([1, 0]), k=1) == 0.0
    assert top_k_accuracy(proba, classes, np.array([1, 0]), k=2) == 0.5
    assert top_k_accuracy(proba, classes, np.array([1, 0]), k=3) == 1.0


def test_baselines_learn_separable_synthetic_classes():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, (5, 4, 6))
    y = np.repeat(np.arange(5), 40)
    X = centres[y] + rng.normal(0, 0.5, (200, 4, 6))
    idx = rng.permutation(200)
    tr, te = idx[:150], idx[150:]
    for kind in ("logreg", "knn", "mlp"):
        r = evaluate(kind, flatten(X[tr]), y[tr], flatten(X[te]), y[te], n_components=10)
        assert r["top1"] > 0.9 and r["top5"] == 1.0, kind


def _synthetic(shift: float, n_pairs_per_pref=4, n_pref=4, dim=30, seed=0):
    rng = np.random.default_rng(seed)
    rows, X = [], []
    for p in range(n_pref):
        offset = rng.normal(0, shift, dim)
        for k in range(n_pairs_per_pref):
            base = offset + rng.normal(0, 1, dim)
            for s in range(2):
                rows.append((f"P{p}_{k}_{s}", f"P{p}_{k}", f"P{p}"))
                X.append(base + rng.normal(0, 0.3, dim))
    meta = pd.DataFrame(rows, columns=["signer_id", "pair_id", "prefecture"])
    return np.array(X), meta


def test_word_score_detects_planted_regional_structure():
    X, meta = _synthetic(shift=2.0)
    strong = word_score(X, meta.prefecture.to_numpy(), meta.pair_id.to_numpy(), n_perm=200, n_boot=50)
    X0, meta0 = _synthetic(shift=0.0, seed=1)
    null = word_score(X0, meta0.prefecture.to_numpy(), meta0.pair_id.to_numpy(), n_perm=200, n_boot=50)
    assert strong["score"] > 1.3 and strong["p"] < 0.02
    assert 0.8 < null["score"] < 1.2 and null["p"] > 0.05
    assert strong["ci_lo"] < strong["score"] < strong["ci_hi"]


def test_variation_scores_one_row_per_word_and_fdr():
    X1, meta1 = _synthetic(shift=2.0)
    X2, meta2 = _synthetic(shift=0.0, seed=2)
    X = np.concatenate([X1, X2])[:, None, :]
    meta = pd.concat([meta1.assign(item_id=1), meta2.assign(item_id=2)], ignore_index=True)
    res = variation_scores(X, meta, n_perm=100, n_boot=20)
    assert list(res.item_id) == [1, 2] and res.loc[0, "score"] > res.loc[1, "score"]
    assert (res.p_fdr >= res.p).all()


def test_benjamini_hochberg_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
