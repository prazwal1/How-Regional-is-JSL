import pandas as pd
import pytest

from jslr.config import load_items, load_paths, load_signers
from jslr.data.lex_index import (
    KNOWN_MISSING,
    build_clip_index,
    check_clip_index,
    missing_items,
    parse_clip_name,
)


def test_parse_standard_name():
    p = parse_clip_name("NR_09-10_Lex_087.mp4")
    assert p["pair_id"] == "NR_09-10" and p["item_id"] == 87 and not p["nonstandard_name"]
    assert p["right_signer"] == "NR_09" and p["left_signer"] == "NR_10"   # odd = right of frame


def test_parse_four_digit_typo():
    p = parse_clip_name("GM_05-06_Lex_0100.mp4")
    assert p["item_id"] == 100 and p["nonstandard_name"]


@pytest.mark.parametrize("name", ["GM_05-06_Lex.mp4", "GM_05_06_Lex_001.mp4", "notes.txt"])
def test_parse_rejects_other_names(name):
    assert parse_clip_name(name) is None


def _fake_clips() -> pd.DataFrame:
    rows = [{"clip_path": f"x/{p}_{i}.mp4", "pair_id": p, "prefecture": p[:2], "item_id": i,
                 "right_signer": f"{p[:2]}_{p[3:5]}", "left_signer": f"{p[:2]}_{p[6:8]}",
                 "duration_s": 3.0, "fps": 60.0, "n_frames": 180}
            for p in ("GM_01-02", "IS_13-14") for i in (1, 2, 3)]
    return pd.DataFrame(rows)


def test_two_rows_per_clip_and_unique_ids():
    clips = _fake_clips()
    idx = build_clip_index(clips, load_signers(), load_items())
    assert len(idx) == 2 * len(clips)
    assert idx.clip_id.is_unique
    assert set(idx.side) == {"left", "right"}
    assert idx.handedness.notna().all() and idx.age_group.notna().all()
    # the pinned pipeline's step 3 needs these columns
    for col in ("clip_id", "clip_path", "side", "keyword", "region_code", "signer_id", "handedness", "age_group"):
        assert col in idx.columns


def test_side_follows_participant_parity():
    idx = build_clip_index(_fake_clips(), load_signers(), load_items())
    odd = idx.signer_id.str[-2:].astype(int) % 2 == 1
    assert (idx.side[odd] == "right").all() and (idx.side[~odd] == "left").all()


def test_left_handers_are_marked():
    idx = build_clip_index(_fake_clips(), load_signers(), load_items())
    assert set(idx[idx.pair_id == "IS_13-14"].handedness) == {"left"}   # IS_13 and IS_14 are left-handed


def test_missing_items_finds_gaps():
    clips = pd.DataFrame({"pair_id": ["A"] * 98, "item_id": [i for i in range(1, 101) if i not in (5, 9)]})
    assert missing_items(clips) == [("A", 5), ("A", 9)]


def test_real_index_passes_acceptance_checks():
    path = load_paths()["output_root"] / "index" / "clip_index.csv"
    if not path.exists():
        pytest.skip("run `python -m jslr.data.lex_index` first")
    idx = pd.read_csv(path)
    checks = check_clip_index(idx, len(idx) // 2)
    assert all(checks.values()), checks
    assert len(idx) == 12192 and not (set(zip(idx.pair_id, idx.item_id)) & KNOWN_MISSING)
