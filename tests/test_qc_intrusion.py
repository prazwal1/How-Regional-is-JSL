"""Partner-intrusion flags on synthetic landmarks: one clean sequence and one case per flag."""
import numpy as np
import pandas as pd

from jslr.data import qc_intrusion as q
from jslr.data.extract import SRC_MISSING, SRC_OBSERVED

T, CW, CH = 20, 384.0, 388.0
SHOULDER_PX = 100.0   # shoulder width in the synthetic clips, so 0.5 widths = 50 px


def make_clip(seat_x: float = 0.5) -> dict[str, np.ndarray]:
    """A still signer: shoulders 100 px apart, wrists below them, both hands on the wrists, mid-crop."""
    pose = np.zeros((T, 7, 4), np.float32)
    cx, cy = seat_x, 0.4
    half = SHOULDER_PX / 2 / CW
    pose[:, 1, :2] = (cx + half, cy)   # stored left shoulder (appears on the image right)
    pose[:, 2, :2] = (cx - half, cy)
    pose[:, 5, :2] = (cx + half, 0.7)  # left wrist
    pose[:, 6, :2] = (cx - half, 0.7)  # right wrist
    lm = {"pose": pose, "crop_w": np.int16(CW), "crop_h": np.int16(CH),
          "frame_idx": np.arange(T, dtype=np.int32) * 2,
          "left_src": np.full(T, SRC_OBSERVED, np.uint8), "right_src": np.full(T, SRC_OBSERVED, np.uint8)}
    for hand, wrist in (("left", 5), ("right", 6)):
        pts = np.zeros((T, 21, 3), np.float32)
        pts[:, :, :2] = pose[:, wrist, None, :2] + np.linspace(0, 0.02, 21)[None, :, None]
        pts[:, 0, :2] = pose[:, wrist, :2]
        lm[f"{hand}_hand"] = pts
    return lm


def flags_of(lm: dict[str, np.ndarray], side: str = "left", thr: q.Thresholds = q.DEFAULT_THRESHOLDS):
    return q.frame_flags(q.frame_metrics(lm, side), thr)


def test_clean_sequence_has_no_flags():
    fl = flags_of(make_clip())
    assert not any(v.any() for v in fl.values())
    assert q.flag_rates(fl)["any"] == 0.0


def test_shoulder_width_is_the_unit():
    assert abs(q.shoulder_width_px(make_clip()) - SHOULDER_PX) < 1e-3


def test_body_jump_flags_only_the_jump_frame():
    lm = make_clip(seat_x=0.2)
    for key in ("pose", "left_hand", "right_hand"):
        lm[key][10:, :, 0] += 2 * SHOULDER_PX / CW   # the whole body moves: the tracker switches person at 10
    fl = flags_of(lm)
    assert list(np.flatnonzero(fl["body_jump"])) == [10]
    assert not fl["wrist_mismatch"].any() and not fl["inner_edge"].any()


def test_shoulder_width_change_flags():
    lm = make_clip()
    lm["pose"][5:, 1, 0] += 0.5 * SHOULDER_PX / CW   # width 100 -> 150 px (+50%), midpoint moves only 0.25
    assert list(np.flatnonzero(flags_of(lm)["body_jump"])) == [5]


def test_inner_edge_hand_depends_on_seat():
    lm = make_clip(seat_x=0.8)
    lm["left_hand"][4, :, 0] = 0.97   # near the right edge
    lm["right_hand"][4, :, 0] = 0.97
    assert flags_of(lm, "left")["inner_edge"][4]        # right edge is the inner edge of a left-seat crop
    assert not flags_of(lm, "right")["inner_edge"][4]   # but the outer edge of a right-seat crop
    lm2 = make_clip(seat_x=0.2)
    lm2["left_hand"][7, :, 0] = 0.03
    assert flags_of(lm2, "right")["inner_edge"][7]
    assert not flags_of(lm2, "left")["inner_edge"][7]


def test_hand_beyond_the_crop_edge_counts_as_inner_edge():
    lm = make_clip(seat_x=0.8)
    lm["right_hand"][2, 5, 0] = 1.08   # in the padding, outside the crop
    assert flags_of(lm, "left")["inner_edge"][2]


def test_wrist_mismatch_one_hand_only_and_ignores_missing_hands():
    lm = make_clip()
    lm["left_hand"][3:6, :, 0] += SHOULDER_PX / CW   # left hand model drifts one width from the pose wrist
    fl = flags_of(lm)
    assert list(np.flatnonzero(fl["wrist_mismatch"])) == [3, 4, 5]
    lm["left_src"][3:6] = SRC_MISSING                  # a hand that was not observed cannot mismatch
    assert not flags_of(lm)["wrist_mismatch"].any()


def test_thresholds_scale_and_sensitivity():
    lm = make_clip()
    lm["left_hand"][:, :, 0] += 0.4 * SHOULDER_PX / CW   # 0.4 widths: below 0.5, above 0.25
    assert not flags_of(lm)["wrist_mismatch"].any()
    assert flags_of(lm, thr=q.Thresholds().scaled("wrist_mismatch", 0.5))["wrist_mismatch"].all()
    assert q.Thresholds().scaled("body_jump", 2).width_change == 0.6


def test_status_change_when_flagged_frames_count_as_missing():
    table = pd.DataFrame({"clip_id": ["a", "b"], "handedness": ["right", "right"],
                          "handedness_resolved": ["right", "right"],
                          "obs_left": [0.8, 0.9], "obs_right": [0.9, 0.9],
                          "obs_left_after": [0.6, 0.9], "obs_right_after": [0.65, 0.9]})
    out = q.qc_status_change(table).set_index("rule")
    assert out.loc["any_hand", "crops_changing_status"] == 1
    assert out.loc["any_hand", "changed_clip_ids"] == "a"
    assert out.loc["data_dominant", "crops_passing_after"] == 1
