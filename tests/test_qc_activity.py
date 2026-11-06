import numpy as np
import pandas as pd

from jslr.data import qc_activity as A
from jslr.data.extract import SRC_OBSERVED


def make_lm(wrist_y: np.ndarray, wrist_x: np.ndarray, t: int = 30) -> dict:
    """Synthetic clip: shoulders 0.2 apart at y = 0.3, right hand follows the given wrist path, left hand still."""
    pose = np.zeros((t, 7, 4), dtype=np.float32)
    pose[:, 1, :2] = [0.6, 0.3]
    pose[:, 2, :2] = [0.4, 0.3]
    right = np.zeros((t, 21, 3), dtype=np.float32)
    right[:, :, 0], right[:, :, 1] = wrist_x[:, None], wrist_y[:, None]
    left = np.full((t, 21, 3), 0.5, dtype=np.float32)
    left[:, :, 1] = 0.55
    src = np.full(t, SRC_OBSERVED, dtype=np.uint8)
    return {"frame_idx": np.arange(t), "pose": pose, "left_hand": left, "right_hand": right, "left_src": src,
            "right_src": src, "stride": np.array(2), "fps_src": np.array(60.0)}


def test_still_hand_in_the_lap_has_no_energy_and_is_below_the_hips():
    lm = make_lm(np.full(30, 0.55), np.full(30, 0.4))      # 0.25 below the shoulders = 1.25 shoulder widths
    s = A.activity_stats(lm, "right")
    assert s["energy_sw_s"] == 0 and s["path_sw"] == 0
    assert np.isclose(s["highest_y"], 1.25, atol=1e-3)


def test_moving_hand_has_energy_in_shoulder_widths_per_second():
    x = 0.4 + 0.02 * np.arange(30)                          # 0.1 shoulder widths per processed frame
    s = A.activity_stats(make_lm(np.full(30, 0.3), x), "right")
    dt = 2 / 60
    assert np.isclose(s["energy_sw_s"], 0.1 / dt, rtol=1e-3)
    assert np.isclose(s["path_sw"], 29 * 0.1, rtol=1e-3)
    assert np.isclose(s["highest_y"], 0.0, atol=1e-3)       # wrist on the shoulder line


def test_flag_needs_low_energy_and_hand_below_the_hips_and_uses_the_more_active_hand():
    base = {"signer_id": "S", "item_id": 1, "dominant_seen": 1.0, "oth_dominant_seen": 1.0}
    rows = [
        {"clip_id": "busy", "energy_sw_s": 5.0, "highest_y": -0.5, "oth_energy_sw_s": 0.0, "oth_highest_y": 1.3},
        {"clip_id": "idle", "energy_sw_s": 0.1, "highest_y": 1.3, "oth_energy_sw_s": 0.1, "oth_highest_y": 1.3},
        {"clip_id": "other_hand", "energy_sw_s": 0.1, "highest_y": 1.3, "oth_energy_sw_s": 5.0, "oth_highest_y": -0.4},
        {"clip_id": "busy2", "energy_sw_s": 5.0, "highest_y": -0.5, "oth_energy_sw_s": 0.0, "oth_highest_y": 1.3},
        {"clip_id": "busy3", "energy_sw_s": 5.0, "highest_y": -0.5, "oth_energy_sw_s": 0.0, "oth_highest_y": 1.3},
    ]
    f = A.flag(pd.DataFrame([{**base, **r} for r in rows])).set_index("clip_id")
    assert list(f.index[f.flagged]) == ["idle"]
    assert f.loc["other_hand", "flag_dominant"] and not f.loc["other_hand", "flagged"]


def test_artifact_and_inactive_lists_are_applied_under_every_rule(tmp_path):
    from jslr.data.dataset import listed

    (tmp_path / "qc").mkdir()
    (tmp_path / "qc" / "excluded_inactive.txt").write_text("# comment\nA_1\n\nB_2\n")
    assert listed(tmp_path, "excluded_inactive.txt") == {"A_1", "B_2"}
    assert listed(tmp_path, "missing.txt") == set()
