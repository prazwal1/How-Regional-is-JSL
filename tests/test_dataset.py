import pytest

from jslr.config import load_paths
from jslr.data import dataset as D

ROOT = load_paths()["output_root"]
needs_data = pytest.mark.skipif(not (ROOT / "cache" / "crop_stats.csv").exists(),
                                reason="needs outputs/cache/crop_stats.csv (python -m jslr.data.qc)")


@needs_data
def test_default_rule_is_data_dominant_and_drops_the_absent_signer():
    rows = D.clean_rows()
    assert D.DEFAULT_RULE == "data_dominant"
    assert "TY_14" not in set(rows.signer_id) and rows.signer_id.nunique() == 121
    assert rows.clip_id.is_unique and len(rows) > 11_700


@needs_data
@pytest.mark.parametrize("rule", ["any_hand", "data_dominant", "sheet_dominant"])
def test_known_artifact_is_dropped_under_every_rule(rule):
    assert "NR_01-02_Lex_017_right" not in set(D.clean_rows(rule).clip_id)


@needs_data
def test_rules_are_ordered_by_strictness():
    n = {r: len(D.clean_rows(r)) for r in ("any_hand", "data_dominant", "sheet_dominant")}
    assert n["any_hand"] >= n["data_dominant"] and n["any_hand"] >= n["sheet_dominant"]


@needs_data
def test_handedness_is_resolved_and_sheet_kept_for_reference():
    rows = D.clean_rows()
    assert set(rows.handedness) <= {"left", "right"}
    changed = set(rows[rows.handedness != rows.handedness_sheet].signer_id)
    assert {"IS_14", "IS_08", "IK_10", "GM_14"} <= changed


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        D.clean_rows("nonsense", ROOT)


@needs_data
def test_cached_features_match_the_rows():
    if not (ROOT / "cache" / "features_norm.npz").exists():
        pytest.skip("features not built yet")
    X, meta = D.load_features("norm")
    assert X.shape == (len(meta), 64, 98) and meta.clip_id.is_unique
