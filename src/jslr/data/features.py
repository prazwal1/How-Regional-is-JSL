"""Loading stored landmarks and turning them into model features.

A clip becomes a (T, 98) array: 7 pose points, then the dominant hand, then the other hand (x and y
of 21 points each), after

1. shoulder normalisation: origin at the shoulder midpoint, shoulder line on the x axis, one unit =
   shoulder width (the pinned pipeline's convention, taken once per clip from the median shoulders
   because the signers sit still and per-frame shoulders are noisy), y grows downward;
2. mirroring left-handers, so every signer's dominant hand lives in the same slot and region;
3. optional smoothing, gap filling over time, and resampling to a fixed length.

No yaw correction (see notebook 04). `normalise=False` gives the raw crop coordinates, for the ablation.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from jslr.data.extract import SRC_OBSERVED, out_path

N_POSE, N_HAND = 7, 21
N_FEATURES = N_POSE * 2 + 2 * N_HAND * 2          # 98
SLICES = {"pose": slice(0, 14), "dominant_hand": slice(14, 56), "other_hand": slice(56, 98)}
# stored pose order: nose, left shoulder, right shoulder, left elbow, right elbow, left wrist, right wrist
_POSE_ORDER = {"right": [0, 2, 1, 4, 3, 6, 5], "left": [0, 1, 2, 3, 4, 5, 6]}   # -> dominant side first


def load_landmarks(path: Path) -> dict[str, np.ndarray]:
    """Load one signer's npz as a plain dict of arrays (see extract.py for the contents)."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def hand_px(lm: dict[str, np.ndarray], hand: str) -> np.ndarray:
    """Hand landmarks (T, 21, 2) in crop pixels, NaN where the hand was not found or filled."""
    xy = lm[f"{hand}_hand"][..., :2] * np.array([float(lm["crop_w"]), float(lm["crop_h"])])
    return np.where((lm[f"{hand}_src"] == SRC_OBSERVED)[:, None, None], xy, np.nan)


def jitter(xy: np.ndarray) -> float:
    """Frame-to-frame noise of a hand: mean second difference of the 21 points, / hand span.

    Only runs of three consecutive observed frames count. It includes real acceleration, so compare
    it between settings on the same clips, not as an absolute noise level.
    """
    vals = []
    for a, b, c in zip(xy, xy[1:], xy[2:]):
        if np.isnan(a).any() or np.isnan(b).any() or np.isnan(c).any():
            continue
        span = max(np.ptp(b[:, 0]), np.ptp(b[:, 1]), 1e-6)
        vals.append(np.linalg.norm(a - 2 * b + c, axis=1).mean() / span)
    return float(np.mean(vals)) if vals else float("nan")


def smooth(xy: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing along time, applied separately to each run of observed frames.

    Window and order are in processed frames (about 30 fps): 7 frames is about 230 ms.
    NaN frames stay NaN, and runs shorter than the window are returned unchanged.
    """
    out = xy.copy()
    valid = ~np.isnan(xy.reshape(len(xy), -1)).any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= window:
            out[start:stop] = savgol_filter(xy[start:stop], window, order, axis=0)
    return out


def shoulder_frame(pose_xy: np.ndarray, frame_wise: bool = False):
    """Origin, angle and scale of the shoulder frame: (centre (K,2), angle (K,), scale (K,)), or None.

    K is 1 (median shoulders over the clip) or T (per frame). The signer's left shoulder appears on the
    image right, so the shoulder vector runs from the right shoulder to the left one.
    """
    left, right = pose_xy[:, 1], pose_xy[:, 2]
    if not frame_wise:
        left, right = np.nanmedian(left, axis=0, keepdims=True), np.nanmedian(right, axis=0, keepdims=True)
    vec = left - right
    scale = np.linalg.norm(vec, axis=1)
    if np.isnan(vec).any() or (scale < 1e-6).any():
        return None
    return (left + right) / 2, np.arctan2(vec[:, 1], vec[:, 0]), scale


def to_signing_space(xy: np.ndarray, centre: np.ndarray, angle: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Map image coordinates (T, n, 2) into the shoulder frame."""
    c, s = np.cos(-angle)[:, None], np.sin(-angle)[:, None]
    d = xy - centre[:, None, :]
    x = c * d[..., 0] - s * d[..., 1]
    y = s * d[..., 0] + c * d[..., 1]
    return np.stack([x, y], axis=-1) / scale[:, None, None]


def fill_nan_time(x: np.ndarray) -> np.ndarray:
    """Fill NaN along time (axis 0) by linear interpolation, holding the nearest value at the edges.

    Columns that are NaN throughout become 0.
    """
    flat = x.reshape(len(x), -1).copy()
    t = np.arange(len(x))
    for j in np.flatnonzero(np.isnan(flat).any(axis=0)):
        ok = ~np.isnan(flat[:, j])
        flat[:, j] = np.interp(t, t[ok], flat[ok, j]) if ok.any() else 0.0
    return flat.reshape(x.shape)


TRIM_ACTIVE_Y = 0.9      # a hand above this many shoulder widths below the shoulder line counts as signing
TRIM_PAD = 6             # frames kept on each side of the signing window (about 0.2 s)


def active_window(hands_xy: dict[str, np.ndarray], observed: dict[str, np.ndarray]) -> tuple[int, int] | None:
    """First and last frame (end exclusive, with padding) in which a hand is above the lap, in shoulder space."""
    n = len(next(iter(hands_xy.values())))
    high = np.zeros(n, dtype=bool)
    for h, pts in hands_xy.items():
        with np.errstate(all="ignore"):
            high |= observed[h] & (np.nanmin(pts[..., 1], axis=1) < TRIM_ACTIVE_Y)
    if not high.any():
        return None
    idx = np.flatnonzero(high)
    return max(0, idx[0] - TRIM_PAD), min(n, idx[-1] + 1 + TRIM_PAD)


def normalise_clip(lm: dict[str, np.ndarray], handedness: str, normalise: bool = True, frame_wise: bool = False,
                   smooth_window: int = 0, trim_idle: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Features (T, 98) and a per-frame hand-present mask (T, 2: dominant, other), or None if unusable."""
    hand = handedness if handedness in _POSE_ORDER else "right"
    other = "left" if hand == "right" else "right"
    pose = lm["pose"][..., :2].copy()
    hands = {h: lm[f"{h}_hand"][..., :2].copy() for h in ("left", "right")}
    present = np.stack([~np.isnan(hands[hand][:, 0, 0]), ~np.isnan(hands[other][:, 0, 0])], axis=1)

    if normalise:
        frame = shoulder_frame(pose, frame_wise)
        if frame is None:
            return None
        pose = to_signing_space(pose, *frame)
        hands = {h: to_signing_space(v, *frame) for h, v in hands.items()}
        window = active_window(hands, {h: lm[f"{h}_src"] == SRC_OBSERVED for h in hands}) if trim_idle else None
        mirror = lambda a: np.stack([-a[..., 0], a[..., 1]], axis=-1)
    else:
        mirror = lambda a: np.stack([1 - a[..., 0], a[..., 1]], axis=-1)
    if hand == "left":
        pose, hands = mirror(pose), {h: mirror(v) for h, v in hands.items()}
    pose = pose[:, _POSE_ORDER[hand]]

    feat = np.concatenate([pose.reshape(len(pose), -1), hands[hand].reshape(len(pose), -1),
                           hands[other].reshape(len(pose), -1)], axis=1)
    feat = fill_nan_time(feat)
    if trim_idle and normalise and window is not None:
        feat, present = feat[window[0]:window[1]], present[window[0]:window[1]]
    if smooth_window and len(feat) >= smooth_window:
        feat = savgol_filter(feat, smooth_window, 2, axis=0)
    return feat.astype(np.float32), present.astype(np.float32)


def resample(x: np.ndarray, length: int = 64) -> np.ndarray:
    """Linear interpolation over normalised time to `length` frames."""
    if len(x) == 1:
        return np.repeat(x, length, axis=0)
    return interp1d(np.linspace(0, 1, len(x)), x, axis=0, kind="linear")(np.linspace(0, 1, length)).astype(np.float32)


def _build_one(task: tuple) -> tuple[np.ndarray, np.ndarray] | None:
    path, handedness, kwargs, length = task
    res = normalise_clip(load_landmarks(Path(path)), handedness, **kwargs)
    if res is None:
        return None
    feat, present = res
    return resample(feat, length), present.mean(axis=0)


def build_dataset(rows: pd.DataFrame, landmarks_root: Path, length: int = 64, workers: int = 8,
                  **kwargs) -> tuple[np.ndarray, pd.DataFrame]:
    """Features for every row (needs clip_id and handedness). Returns X (N, length, 98) and the kept rows.

    Rows whose shoulders were never found are dropped. `kwargs` go to `normalise_clip`.
    """
    tasks = [(str(out_path(landmarks_root, r.clip_id)), r.handedness, kwargs, length) for r in rows.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_build_one, tasks, chunksize=64))
    keep = np.array([r is not None for r in results])
    X = np.stack([r[0] for r in results if r is not None])
    kept = rows[keep].reset_index(drop=True)
    kept[["dominant_present", "other_present"]] = np.stack([r[1] for r in results if r is not None])
    return X, kept
