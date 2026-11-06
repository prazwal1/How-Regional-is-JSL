"""Summaries of a run of the pinned signing-space pipeline (steps 3 and 4), for comparing it with
our own hand-detection dry run (`hand_probe`).

Reads only the files the pipeline writes: `landmarks/<clip>/landmarks.npz` and
`region_counts/<clip>/region_counts.csv`. Nothing from the pipeline's code is imported.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Region groups follow the pipeline's own grouping (config.REGION_GROUPS) by column-name prefix.
REGION_GROUPS = {
    "central torso": ("upper_torso", "lower_torso"),
    "upper / head periphery": ("p_upper_",),
    "side periphery": ("p_left_", "p_right_"),
    "below torso periphery": ("p_lower_",),
    "extreme periphery": ("ep_",),
}


def _source_shares(sources: np.ndarray) -> dict[str, float]:
    """Share of frames whose hand was observed, interpolated (short gap filled) or missing."""
    n = max(len(sources), 1)
    return {k: float(np.mean(sources == k)) if len(sources) else 0.0
            for k in ("observed", "interpolated", "missing")} | {"frames": n}


def summarize_clip(run_dir: Path, clip_id: str) -> dict:
    """One row of per-clip statistics from the stored landmarks and region counts."""
    npz = np.load(run_dir / "landmarks" / clip_id / "landmarks.npz", allow_pickle=False)
    counts = pd.read_csv(run_dir / "region_counts" / clip_id / "region_counts.csv")
    left, right = _source_shares(npz["left_hand_source"]), _source_shares(npz["right_hand_source"])
    dom, other = (left, right) if left["observed"] >= right["observed"] else (right, left)
    yaw = counts.yaw_deg.abs()
    return {
        "clip_id": clip_id, "frames": int(dom["frames"]),
        "hand_array_shape": tuple(npz["left_hand_xy"].shape[1:]),
        "dominant_observed": dom["observed"], "dominant_interpolated": dom["interpolated"],
        "dominant_missing": dom["missing"], "other_observed": other["observed"],
        "other_interpolated": other["interpolated"], "other_missing": other["missing"],
        "shoulders_ok": float(counts.shoulders_ok.mean()),
        "yaw_used_3d": bool(counts.yaw_used_3d.any()),
        "yaw_median_deg": float(yaw.median()), "yaw_p95_deg": float(yaw.quantile(0.95)),
        "yaw_at_cap": float((yaw >= 34.9).mean()),
        "x_stretch_median": float(np.median(1 / np.maximum(np.cos(np.radians(yaw)), 0.34))),
    }


def region_group_shares(run_dir: Path, clip_id: str) -> dict[str, float]:
    """Share of the dominant hand's counted points that fall in each region group."""
    counts = pd.read_csv(run_dir / "region_counts" / clip_id / "region_counts.csv")
    not_regions = {"present", "source", "points_in_frame", "missing"}
    cols = [c for c in counts.columns
            if c.startswith("dominant_") and c.removeprefix("dominant_") not in not_regions]
    totals = {g: 0.0 for g in REGION_GROUPS}
    for c in cols:
        name = c.removeprefix("dominant_")
        for group, prefixes in REGION_GROUPS.items():
            if any(name == p or name.startswith(p) for p in prefixes):
                totals[group] += float(counts[c].sum())
                break
    grand = sum(totals.values()) or 1.0
    return {g: v / grand for g, v in totals.items()}


def summarize_run(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-clip stats, per-clip region-group shares) for every clip in the run's index."""
    index = pd.read_csv(run_dir / "clips" / "clip_index.csv")
    stats, shares = [], []
    for r in index.itertuples():
        stats.append(summarize_clip(run_dir, r.clip_id))
        shares.append({"clip_id": r.clip_id, **region_group_shares(run_dir, r.clip_id)})
    meta = index[["clip_id", "side", "prefecture", "signer_id", "item_id"]]
    return meta.merge(pd.DataFrame(stats), on="clip_id"), pd.DataFrame(shares).merge(meta, on="clip_id")
