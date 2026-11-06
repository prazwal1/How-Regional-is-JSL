"""Dry-run hand detection on Lex clips, to decide if the clip resolution is good enough.

Each Lex clip holds both signers in one frame, so a signer is cropped as the left or right half
(below the burned-in caption banner) and run through MediaPipe Holistic. We record aggregate
statistics, not landmarks. Results are per (clip, side, scale).

Detection rate alone is a weak test: Holistic reports hands even when they rest in the lap. So we
also report the rate over the *active* half of frames (arms moving fastest) and the landmark
jitter (second difference of the 21 hand points, relative to hand size). Jitter is the noise
floor of handshape features, and comparing it between scales shows whether resolution limits it.

Uses the legacy `mediapipe.solutions.holistic` API (mediapipe 0.10.x), as the reused pipeline does.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BANNER_FRAC = 44 / 432   # caption banner height as a fraction of frame height (768x432 clips)
POSE_WRISTS = (15, 16)   # MediaPipe pose landmark ids for the left and right wrist


def crop_signer(frame: np.ndarray, side: str, banner_frac: float = BANNER_FRAC) -> np.ndarray:
    """Left or right half of the frame, banner removed. 'right' = odd participant ID."""
    h, w = frame.shape[:2]
    top = int(round(h * banner_frac))
    half = w // 2
    return frame[top:, half:] if side == "right" else frame[top:, :half]


def _xy(lms, w: int, h: int) -> np.ndarray:
    """Landmark list -> (n, 2) array in pixels."""
    return np.array([[p.x * w, p.y * h] for p in lms.landmark])


def _span(xy: np.ndarray) -> float:
    return float(max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])))


def _jitter(frames: list[np.ndarray | None]) -> float:
    """Mean second-difference of a hand over runs of 3 consecutive detected frames, / hand span."""
    d = [np.linalg.norm(a - 2 * b + c, axis=1).mean() / max(_span(b), 1e-6)
         for a, b, c in zip(frames, frames[1:], frames[2:])
         if a is not None and b is not None and c is not None]
    return float(np.mean(d)) if d else float("nan")


def probe_signer(clip_path: str, side: str, scale: float = 1.0, stride: int = 3,
                 t_start: float = 0.0, t_len: float | None = None,
                 banner_frac: float = BANNER_FRAC) -> dict:
    """Run Holistic over one signer's crop; return detection, jitter and hand size statistics.

    stride: process every n-th frame (tracking still works at 20 fps).
    scale: resize factor applied to the crop before detection; sizes are reported at native scale.
    """
    import mediapipe as mp  # imported here so worker processes load it themselves

    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(t_start * fps)
    last = int((t_start + t_len) * fps) if t_len else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    hands: dict[str, list[np.ndarray | None]] = {"left": [], "right": []}
    wrists: list[np.ndarray | None] = []
    pose_ok: list[bool] = []
    idx = first
    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1,
                                        refine_face_landmarks=False) as holistic:
        while idx < last:
            skip = (idx - first) % stride != 0
            ok, frame = (cap.read() if not skip else (cap.grab(), None))
            if not ok:
                break
            idx += 1
            if skip:
                continue
            crop = crop_signer(frame, side, banner_frac)
            if scale != 1.0:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            res = holistic.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            h, w = crop.shape[:2]
            for name, lm in (("left", res.left_hand_landmarks), ("right", res.right_hand_landmarks)):
                hands[name].append(_xy(lm, w, h) / scale if lm is not None else None)
            pose_ok.append(res.pose_landmarks is not None)
            wrists.append(_xy(res.pose_landmarks, w, h)[list(POSE_WRISTS)] / scale
                          if res.pose_landmarks is not None else None)
    cap.release()

    n = len(pose_ok)
    det = {k: np.array([x is not None for x in v]) for k, v in hands.items()}
    dom = "left" if det["left"].sum() >= det["right"].sum() else "right"
    # active frames = half of the frames with the fastest wrist motion (either arm)
    speed = np.zeros(n)
    for i in range(1, n):
        if wrists[i] is not None and wrists[i - 1] is not None:
            speed[i] = np.linalg.norm(wrists[i] - wrists[i - 1], axis=1).max()
    active = speed >= np.median(speed) if n else np.zeros(0, bool)
    spans = [_span(x) for x in hands[dom] if x is not None]
    return {
        "clip_path": clip_path, "side": side, "scale": scale, "frames": n,
        "pose_rate": float(np.mean(pose_ok)) if n else 0.0,
        "mp_left_rate": float(det["left"].mean()) if n else 0.0,
        "mp_right_rate": float(det["right"].mean()) if n else 0.0,
        "dominant_hand_rate": float(max(det["left"].mean(), det["right"].mean())) if n else 0.0,
        "dominant_rate_active": float(det[dom][active].mean()) if active.any() else float("nan"),
        "either_rate_active": float((det["left"] | det["right"])[active].mean()) if active.any() else float("nan"),
        "dominant_jitter": _jitter(hands[dom]),
        "wrist_speed_px": float(np.median(speed[active])) if active.any() else float("nan"),
        "hand_span_px": float(np.median(spans)) if spans else float("nan"),
    }


def _run(task: tuple) -> dict:
    return probe_signer(*task)


def run_dry_run(clip_paths: list[str], scales=(1.0, 2.0), stride: int = 3, workers: int = 8) -> pd.DataFrame:
    """Probe both signers of every clip at each scale, in parallel processes."""
    tasks = [(p, side, s, stride) for p in clip_paths for side in ("left", "right") for s in scales]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_run, tasks, chunksize=1))
    return pd.DataFrame(rows)


def sample_clips(clips: pd.DataFrame, per_prefecture: int = 4, seed: int = 0) -> pd.DataFrame:
    """Stratified sample of ordinary clips: 768x432, ~60 fps, 2-10 s, different pairs and items."""
    ok = clips[(clips.width == 768) & (clips.height == 432) & (clips.fps > 50)
               & clips.duration_s.between(2, 10)]
    picks = []
    for _, g in ok.groupby("prefecture"):
        g = g.sample(frac=1, random_state=seed)
        picks.append(g.drop_duplicates("pair_id").head(per_prefecture))   # one clip per pair
    return pd.concat(picks, ignore_index=True)


def save_peak_overlay(clip_path: str, side: str, out_path: Path, zoom: int = 4) -> None:
    """Landmarks on the peak-motion frame, plus a zoomed view of the most active hand.

    Local inspection only: the image contains a face, so it stays under outputs/debug.
    """
    import mediapipe as mp

    cap = cv2.VideoCapture(clip_path)
    crops, prev, best, best_e = [], None, 0, -1.0
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ok, frame = cap.read()
        if not ok:
            break
        crop = crop_signer(frame, side)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None and (e := float(np.abs(gray - prev).sum())) > best_e:
            best, best_e = i, e
        prev = gray
        if i == best or not crops:
            crops = [crop.copy()]
    cap.release()
    crop = crops[0]
    mp_h, mp_d = mp.solutions.holistic, mp.solutions.drawing_utils
    with mp_h.Holistic(static_image_mode=True, model_complexity=1) as holistic:
        res = holistic.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    raw = crop.copy()
    h, w = crop.shape[:2]
    spec = mp_d.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
    for lm, conn in [(res.pose_landmarks, mp_h.POSE_CONNECTIONS),
                     (res.left_hand_landmarks, mp_h.HAND_CONNECTIONS),
                     (res.right_hand_landmarks, mp_h.HAND_CONNECTIONS)]:
        if lm is not None:
            mp_d.draw_landmarks(crop, lm, conn, spec, spec)
    # zoom on the first detected hand: raw pixels and the same area with landmarks
    hand = res.right_hand_landmarks or res.left_hand_landmarks
    tiles = [crop]
    if hand is not None:
        xy = _xy(hand, w, h)
        cx, cy = xy.mean(axis=0).astype(int)
        r = max(int(_span(xy) * 0.9), 40)
        x0, y0 = max(cx - r, 0), max(cy - r, 0)
        for img in (raw, crop):
            z = cv2.resize(img[y0:cy + r, x0:cx + r], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            tiles.append(cv2.resize(z, (h, h)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.hstack(tiles))
