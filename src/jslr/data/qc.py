"""Quality statistics over all extracted crops, and a data-driven estimate of each signer's handedness.

    uv run python -m jslr.data.qc            # writes outputs/cache/crop_stats.csv (about a minute)

One row per signer crop: detection shares, wrist motion of each hand, hand size, and landmark jitter
before and after smoothing. These feed the exclusion lists and the checks on noise differences between
prefectures (a regional difference in landmark noise would otherwise look like regional variation).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from jslr.data.extract import SRC_INTERPOLATED, SRC_OBSERVED, out_path
from jslr.data.features import hand_px, jitter, load_landmarks, smooth


def _wrist_speed(xy: np.ndarray) -> float:
    """Mean wrist displacement per processed frame (px), over consecutive observed frames."""
    d = np.linalg.norm(np.diff(xy[:, 0, :], axis=0), axis=1)
    return float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")


def crop_stats(task: tuple[str, str, str]) -> dict:
    """Statistics of one signer crop. task = (clip_id, handedness, npz path)."""
    clip_id, handedness, path = task
    z = load_landmarks(Path(path))
    n = len(z["frame_idx"])
    out = {"clip_id": clip_id, "frames": n, "pose_rate": float(np.mean(~np.isnan(z["pose"][:, 0, 0]))) if n else 0.0}
    xy = {}
    for h in ("left", "right"):
        out[f"{h}_observed"] = float(np.mean(z[f"{h}_src"] == SRC_OBSERVED)) if n else 0.0
        out[f"{h}_interpolated"] = float(np.mean(z[f"{h}_src"] == SRC_INTERPOLATED)) if n else 0.0
        xy[h] = hand_px(z, h)
        out[f"{h}_wrist_speed"] = _wrist_speed(xy[h])
    dom = handedness if handedness in xy else "right"
    out["dominant_observed"] = out[f"{dom}_observed"]
    out["best_hand_observed"] = max(out["left_observed"], out["right_observed"])
    d = xy[dom]
    seen = ~np.isnan(d).any(axis=(1, 2))
    if seen.any():
        spans = np.maximum(np.ptp(d[seen][..., 0], axis=1), np.ptp(d[seen][..., 1], axis=1))
        out["hand_span_px"] = float(np.median(spans))
    else:
        out["hand_span_px"] = float("nan")
    out["jitter_raw"] = jitter(d)
    out["jitter_smooth"] = jitter(smooth(d))
    return out


def collect(index: pd.DataFrame, landmarks_root: Path, workers: int = 8) -> pd.DataFrame:
    """Statistics for every crop in the index, joined with its metadata."""
    tasks = [(r.clip_id, r.handedness, str(out_path(landmarks_root, r.clip_id))) for r in index.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(crop_stats, tasks, chunksize=64))
    meta = ["clip_id", "signer_id", "side", "handedness", "item_id", "word", "category", "prefecture", "pair_id",
            "age_band", "gender", "duration_s"]
    return index[meta].merge(pd.DataFrame(rows), on="clip_id")


def estimate_handedness(stats: pd.DataFrame, min_observed: float = 0.7, ambiguous_below: float = 0.3) -> pd.DataFrame:
    """Dominant hand per signer from the data: which wrist moves more, over all their items.

    Uses crops where both hands were observed in at least `min_observed` of the frames. The score is the
    median over items of log2(right wrist speed / left wrist speed): above 0 means the right hand moves
    more. |score| below `ambiguous_below` (a ratio under about 1.23) is labelled 'ambiguous'.
    """
    ok = stats[(stats.left_observed >= min_observed) & (stats.right_observed >= min_observed)
               & (stats.left_wrist_speed > 0) & (stats.right_wrist_speed > 0)].copy()
    ok["log2_ratio"] = np.log2(ok.right_wrist_speed / ok.left_wrist_speed)
    g = ok.groupby("signer_id")
    est = pd.DataFrame({"crops_used": g.size(), "score": g.log2_ratio.median(),
                        "share_right_moves_more": g.log2_ratio.apply(lambda s: float((s > 0).mean()))})
    est["data_handedness"] = np.where(est.score.abs() < ambiguous_below, "ambiguous",
                                      np.where(est.score > 0, "right", "left"))
    return est.reset_index()


def resolve_handedness(signers: pd.DataFrame, est: pd.DataFrame, min_score: float = 0.3) -> pd.Series:
    """Dominant hand per signer: the data-driven value where it is clear, the annotation sheet otherwise.

    Clear means |score| >= `min_score` (a wrist-speed ratio of about 1.23). Signers without an estimate
    (no hands detected) keep the sheet value. Returns a Series indexed by signer_id.
    """
    m = signers[["signer_id", "handedness"]].merge(est[["signer_id", "score", "data_handedness"]], on="signer_id", how="left")
    clear = m.score.abs().ge(min_score) & m.data_handedness.isin(["left", "right"])
    return pd.Series(np.where(clear, m.data_handedness, m.handedness), index=m.signer_id, name="handedness")


def main() -> None:
    from jslr.config import load_paths

    out = load_paths()["output_root"]
    index = pd.read_csv(out / "index" / "clip_index.csv", dtype={"age_group": str})
    stats = collect(index, out)
    dest = out / "cache" / "crop_stats.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(dest, index=False)
    print(f"{len(stats)} crops -> {dest}")


if __name__ == "__main__":
    main()
