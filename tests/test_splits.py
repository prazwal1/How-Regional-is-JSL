import pandas as pd
import pytest

from jslr.config import load_signers
from jslr.data import splits as S


@pytest.fixture(scope="module")
def meta() -> pd.DataFrame:
    """One row per signer (the real 122), enough to test the group logic."""
    return load_signers()[["signer_id", "pair_id", "prefecture"]].copy()


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_signer_independent_has_no_leakage(meta, seed):
    summary = S.check_no_leakage(meta, S.signer_independent(meta, seed))
    assert set(summary.index) == {"train", "val", "test"}


def test_pairs_stay_together_and_every_prefecture_is_in_every_split(meta):
    split = S.signer_independent(meta, 0)
    assert (meta.assign(split=split).groupby("pair_id").split.nunique() == 1).all()
    assert (meta.assign(split=split).groupby("split").prefecture.nunique() == 7).all()


def test_signer_independent_proportions(meta):
    s = S.check_no_leakage(meta, S.signer_independent(meta, 0))
    share = s.crops / s.crops.sum()
    assert 0.60 < share["train"] < 0.75 and 0.10 < share["val"] < 0.20 and 0.10 < share["test"] < 0.20


def test_split_is_deterministic_and_seed_dependent(meta):
    assert S.signer_independent(meta, 7).equals(S.signer_independent(meta, 7))
    assert not S.signer_independent(meta, 7).equals(S.signer_independent(meta, 8))


@pytest.mark.parametrize("pref", ["GM", "NR", "NS", "FO", "IS", "TY", "IK"])
def test_lopo_tests_exactly_the_heldout_prefecture(meta, pref):
    split = S.lopo(meta, pref, seed=0)
    S.check_no_leakage(meta, split)
    assert set(meta.prefecture[split == "test"]) == {pref}
    assert (split[meta.prefecture == pref] == "test").all()
    assert not (split[meta.prefecture != pref] == "test").any()
    val = meta[split == "val"]
    assert pref not in set(val.prefecture) and val.prefecture.nunique() == 6      # one pair from each other prefecture


def test_leakage_check_catches_a_signer_in_two_splits(meta):
    split = S.signer_independent(meta, 0).copy()
    other = "train" if split.iloc[0] != "train" else "test"
    bad = meta.assign(split=split.to_numpy())
    dup = pd.concat([bad, bad.iloc[[0]].assign(split=other)], ignore_index=True)
    with pytest.raises(AssertionError):
        S.check_no_leakage(dup.drop(columns="split"), dup.split)


def test_leakage_check_catches_a_split_pair(meta):
    split = S.signer_independent(meta, 0).copy()
    pair_rows = meta.index[meta.pair_id == meta.pair_id.iloc[0]]
    split.loc[pair_rows[0]] = "train"
    split.loc[pair_rows[1]] = "test"
    with pytest.raises(AssertionError):
        S.check_no_leakage(meta, split)


def test_signer_kfold_tests_every_clip_once_without_leakage():
    import numpy as np

    from jslr.data.splits import check_no_leakage, signer_kfold

    rows = [(f"{p}_{k:02d}-{k + 1:02d}", f"{p}_{k:02d}-{k + 1:02d}_s{s}", p) for p in ("GM", "NR", "TY")
            for k in range(0, 14, 2) for s in range(2)]
    meta = pd.DataFrame(rows, columns=["pair_id", "signer_id", "prefecture"])
    tested = np.zeros(len(meta), int)
    for f in range(5):
        split = signer_kfold(meta, f, k=5, seed=1)
        check_no_leakage(meta, split)
        assert set(split) == {"train", "val", "test"}
        tested += (split == "test").to_numpy()
    assert (tested == 1).all()
