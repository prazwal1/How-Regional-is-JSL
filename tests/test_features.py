import numpy as np
import pytest

from jslr.data import features as F
from jslr.data.qc import resolve_handedness


def _scene(seed=0, t=12):
    """A right-handed signer facing the camera: shoulders at x = 0.3 (right) and 0.7 (left), y = 0.5."""
    rng = np.random.default_rng(seed)
    pose = np.zeros((t, 7, 4), np.float32)
    base = np.array([[0.5, 0.3], [0.7, 0.5], [0.3, 0.5], [0.8, 0.7], [0.2, 0.7], [0.75, 0.9], [0.25, 0.9]])
    pose[..., :2] = base + rng.normal(0, 0.003, (t, 7, 2))
    left = (0.7 + rng.normal(0, 0.05, (t, 21, 2)) * [1, 1]).astype(np.float32)
    right = (0.3 + rng.normal(0, 0.05, (t, 21, 2))).astype(np.float32)
    src = np.ones(t, np.uint8)
    return {"pose": pose, "left_hand": np.concatenate([left, np.zeros((t, 21, 1), np.float32)], -1),
            "right_hand": np.concatenate([right, np.zeros((t, 21, 1), np.float32)], -1),
            "left_src": src, "right_src": src}


def _transform(lm, angle=0.0, scale=1.0, shift=(0.0, 0.0)):
    c, s = np.cos(angle), np.sin(angle)

    def f(a):
        a = a.copy()
        d = a[..., :2] - 0.5
        a[..., 0] = 0.5 + scale * (c * d[..., 0] - s * d[..., 1]) + shift[0]
        a[..., 1] = 0.5 + scale * (s * d[..., 0] + c * d[..., 1]) + shift[1]
        return a
    return {**lm, "pose": f(lm["pose"]), "left_hand": f(lm["left_hand"]), "right_hand": f(lm["right_hand"])}


def test_shoulders_land_on_the_axis_one_unit_apart():
    feat, _ = F.normalise_clip(_scene(), "right")
    pose = feat[:, F.SLICES["pose"]].reshape(-1, 7, 2)
    dom_sh, other_sh = pose[:, 1].mean(0), pose[:, 2].mean(0)   # dominant (right) shoulder first
    assert np.allclose((dom_sh + other_sh) / 2, 0, atol=0.02)
    assert np.isclose(np.linalg.norm(dom_sh - other_sh), 1.0, atol=0.02)
    assert abs(dom_sh[1] - other_sh[1]) < 0.02


@pytest.mark.parametrize("kw", [{"angle": 0.3}, {"scale": 0.6}, {"shift": (0.1, -0.05)}, {"angle": -0.2, "scale": 1.4}])
def test_normalisation_removes_rotation_scale_and_position(kw):
    a, _ = F.normalise_clip(_scene(), "right")
    b, _ = F.normalise_clip(_transform(_scene(), **kw), "right")
    assert np.allclose(a, b, atol=0.03)


def test_raw_variant_keeps_position():
    a, _ = F.normalise_clip(_scene(), "right", normalise=False)
    b, _ = F.normalise_clip(_transform(_scene(), shift=(0.1, 0)), "right", normalise=False)
    assert not np.allclose(a, b, atol=0.03)


def test_left_hander_mirrored_equals_right_hander():
    """A left-hander making the mirror image of a right-hander's movement gives the same features."""
    lm = _scene()
    mir = {k: v.copy() for k, v in lm.items()}
    for k in ("pose", "left_hand", "right_hand"):
        mir[k][..., 0] = 1 - mir[k][..., 0]
    mir["pose"] = mir["pose"][:, [0, 2, 1, 4, 3, 6, 5]]                       # left and right swap sides
    mir["left_hand"], mir["right_hand"] = mir["right_hand"], mir["left_hand"]   # the hands swap too
    a, _ = F.normalise_clip(lm, "right")
    b, _ = F.normalise_clip(mir, "left")
    assert np.allclose(a, b, atol=0.03)


def test_dominant_hand_slot_follows_handedness():
    lm = _scene()
    feat_r, _ = F.normalise_clip(lm, "right")
    feat_l, _ = F.normalise_clip(lm, "left")
    # same scene, different dominant hand: the two hand blocks swap roles (up to the mirroring)
    assert not np.allclose(feat_r[:, F.SLICES["dominant_hand"]], feat_l[:, F.SLICES["dominant_hand"]], atol=0.05)


def test_missing_shoulders_make_the_clip_unusable():
    lm = _scene()
    lm["pose"][:] = np.nan
    assert F.normalise_clip(lm, "right") is None


def test_fill_nan_time_interpolates_and_holds_edges():
    x = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    x[0] = np.nan
    x[4:6] = np.nan
    x[:, 2] = np.nan                                                          # whole column missing
    y = F.fill_nan_time(x)
    assert np.allclose(y[4:6, 0], [4, 5]) and y[0, 0] == 1 and (y[:, 2] == 0).all()


def test_resample_length_endpoints_and_linearity():
    x = np.linspace(0, 1, 37)[:, None] * np.ones((1, 5))
    y = F.resample(x, 64)
    assert y.shape == (64, 5) and np.isclose(y[0, 0], 0) and np.isclose(y[-1, 0], 1)
    assert np.allclose(y[:, 0], np.linspace(0, 1, 64), atol=1e-6)
    assert F.resample(np.ones((1, 5)), 8).shape == (8, 5)


def test_present_mask_marks_missing_hand_frames():
    lm = _scene()
    lm["right_hand"][3:6] = np.nan
    _, present = F.normalise_clip(lm, "right")
    assert list(present[:, 0][3:6]) == [0, 0, 0] and present[:, 0].sum() == 9 and present[:, 1].all()


def test_resolve_handedness_prefers_clear_data_and_falls_back_to_sheet():
    import pandas as pd
    sheet = pd.DataFrame({"signer_id": ["A", "B", "C", "D"], "handedness": ["right", "right", "left", "right"]})
    est = pd.DataFrame({"signer_id": ["A", "B", "C"], "score": [-1.5, 0.1, -1.0],
                        "data_handedness": ["left", "ambiguous", "left"]})
    res = resolve_handedness(sheet, est)
    assert res["A"] == "left"        # clear data overrules the sheet
    assert res["B"] == "right"       # ambiguous: keep the sheet
    assert res["C"] == "left"        # agrees
    assert res["D"] == "right"       # no estimate: keep the sheet


def test_trim_idle_cuts_the_resting_frames_before_and_after_the_sign():
    t = 40
    lm = _scene(t=t)
    y = np.full(t, 0.95)                      # resting: about 1.1 shoulder widths below the shoulder line
    y[10:30] = 0.3                            # signing: above the shoulders
    for hand in ("left_hand", "right_hand"):
        lm[hand] = lm[hand].copy()
        lm[hand][..., 1] = y[:, None]
    full, _ = F.normalise_clip(lm, "right")
    trimmed, present = F.normalise_clip(lm, "right", trim_idle=True)
    assert len(full) == t and len(trimmed) == len(present) == 20 + 2 * F.TRIM_PAD
