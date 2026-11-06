import numpy as np
import pandas as pd
import pytest

from jslr.config import load_paths
from jslr.data import extract as ex
from jslr.data.features import jitter, smooth


def test_crop_signer_halves_below_banner():
    frame = np.zeros((432, 768, 3), np.uint8)
    frame[:, 384:] = 255                       # right half white
    left, right = ex.crop_signer(frame, "left"), ex.crop_signer(frame, "right")
    assert left.shape == right.shape == (388, 384, 3)
    assert left.max() == 0 and right.min() == 255


def test_unpad_inverts_padding():
    crop = np.zeros((388, 384, 3), np.uint8)
    prepared, px, py = ex.prepare(crop)
    size = (prepared.shape[1], prepared.shape[0])
    target = np.array([[0.25, 0.75, 0.0]], np.float32)             # normalised in the crop
    padded = target.copy()
    padded[:, 0] = (target[:, 0] * 384 + px) / size[0]
    padded[:, 1] = (target[:, 1] * 388 + py) / size[1]
    back = ex._unpad(padded, size, (px, py), (384, 388))
    assert np.allclose(back, target, atol=1e-5)


def test_fill_gaps_fills_short_gaps_only():
    arr = np.ones((12, 21, 3), np.float32)
    arr[:, :, 0] = np.arange(12)[:, None]
    arr[2:4] = np.nan          # gap of 2: filled
    arr[6:10] = np.nan         # gap of 4: longer than MAX_GAP, left
    arr[0] = np.nan            # leading edge: never filled
    src = ex.fill_gaps(arr)
    assert list(src[2:4]) == [ex.SRC_INTERPOLATED] * 2 and np.allclose(arr[2:4, 0, 0], [2, 3])
    assert list(src[6:10]) == [ex.SRC_MISSING] * 4 and np.isnan(arr[6:10]).all()
    assert src[0] == ex.SRC_MISSING and src[1] == ex.SRC_OBSERVED


def _arrays(t=10, observed="right"):
    a = {"pose": np.zeros((t, 7, 4), np.float32), "frame_idx": np.arange(t, dtype=np.int32),
         "crop_w": np.int16(384), "crop_h": np.int16(388)}
    for h in ("left", "right"):
        a[f"{h}_hand"] = np.random.rand(t, 21, 3).astype(np.float32)
        a[f"{h}_src"] = np.full(t, ex.SRC_OBSERVED if h == observed else ex.SRC_MISSING, np.uint8)
    return a


def test_qc_row_uses_the_dominant_hand_of_the_signer():
    a = _arrays(observed="left")
    assert ex.qc_row(a, "left")["dominant_observed"] == 1.0
    assert ex.qc_row(a, "right")["dominant_observed"] == 0.0     # a right-hander whose right hand was lost
    assert ex.qc_row(a, "right")["best_hand_observed"] == 1.0


def test_is_done_checks_version_and_corruption(tmp_path):
    good, old, bad = tmp_path / "g.npz", tmp_path / "o.npz", tmp_path / "b.npz"
    np.savez(good, format_version=np.int16(ex.FORMAT_VERSION))
    np.savez(old, format_version=np.int16(1))      # the pinned pipeline's format
    bad.write_bytes(b"not a zip")
    assert ex.is_done(good) and not ex.is_done(old) and not ex.is_done(bad) and not ex.is_done(tmp_path / "none.npz")


def test_save_npz_is_atomic(tmp_path):
    p = tmp_path / "GM" / "GM_01-02_Lex_001_left.npz"
    ex.save_npz(p, {"format_version": np.int16(ex.FORMAT_VERSION), "x": np.zeros(3)}, {"clip_id": "c"})
    assert ex.is_done(p) and [f.name for f in p.parent.iterdir()] == [p.name]   # no temp file left


def test_smoothing_reduces_jitter_and_keeps_gaps():
    t = np.arange(60)
    clean = np.stack([np.sin(t / 15), np.cos(t / 15)], axis=1)[:, None, :] + np.zeros((1, 21, 1))
    clean = clean + np.linspace(0, 1, 21)[None, :, None]
    noisy = clean + np.random.default_rng(0).normal(0, 0.01, clean.shape)
    noisy[30:33] = np.nan
    sm = smooth(noisy)
    assert jitter(sm) < jitter(noisy)
    assert np.isnan(sm[30:33]).all() and not np.isnan(sm[:30]).any()


LEX_ROOT = load_paths()["lex_video_root"]
INDEX = load_paths()["output_root"] / "index" / "clip_index.csv"


@pytest.mark.skipif(not INDEX.exists(), reason="needs the Lex videos and outputs/index/clip_index.csv")
def test_real_clip_end_to_end_and_resume(tmp_path):
    """Acceptance: hand arrays are (T, 21, 3); a second run skips finished clips."""
    idx = pd.read_csv(INDEX, dtype={"age_group": str})
    pick = idx[(idx.duration_s < 1.5) & (idx.fps > 50)].clip_path.iloc[0]
    rows = idx[idx.clip_path == pick].to_dict("records")
    task = {"clip_path": pick, "rows": rows, "out": str(tmp_path), "stride": 2, "complexity": 1}
    res = ex.process_clip(task)
    assert [r["status"] for r in res] == ["ok", "ok"]
    for r in rows:
        z = np.load(ex.out_path(tmp_path, r["clip_id"]))
        t = len(z["frame_idx"])
        assert t > 10
        assert z["left_hand"].shape == z["right_hand"].shape == (t, 21, 3)
        assert z["pose"].shape == (t, 7, 4) and z["face"].shape == (t, 2, 2)
        assert int(z["format_version"]) == ex.FORMAT_VERSION
        assert z["left_src"].shape == (t,) and set(np.unique(z["left_src"])) <= {0, 1, 2}
    tasks, skipped = ex.build_tasks(pd.DataFrame(rows), tmp_path, 2, 1, overwrite=False)
    assert tasks == [] and skipped == 2


def test_missing_video_is_reported_not_raised(tmp_path):
    rows = [{"clip_id": "XX_01-02_Lex_001_left", "signer_id": "XX_02", "side": "left", "handedness": "right"}]
    res = ex.process_clip({"clip_path": str(tmp_path / "nope.mp4"), "rows": rows, "out": str(tmp_path),
                           "stride": 2, "complexity": 1})
    assert res[0]["status"] == "missing"
