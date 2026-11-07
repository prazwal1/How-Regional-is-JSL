"""Recording-setup check by prefecture: is Gunma (or any prefecture) an outlier in how the crops look?

    uv run python -m jslr.analysis.setup_check

Per crop: shoulder width in pixels, shoulder-midpoint position in the crop, hand span, landmark jitter, clip
duration, and the idle time before the first and after the last moment the hand rises above the lap
(more active hand, `ACTIVE_Y` shoulder widths below the shoulder line). Aggregated to one value per signer,
then to the median over signers per prefecture. A prefecture is flagged when its median lies outside the range
of the other six medians. Per-signer tables are local only; `outputs/figures/12_setup_by_prefecture.csv` is aggregate.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from jslr.data.extract import SRC_OBSERVED, out_path
from jslr.data.features import load_landmarks, shoulder_frame, to_signing_space

ACTIVE_Y = 0.9
METRICS = ["shoulder_px", "shoulder_x", "shoulder_y", "hand_span_px", "jitter_smooth", "duration_s",
           "idle_before_s", "idle_after_s"]


def setup_stats(lm: dict[str, np.ndarray]) -> dict:
    """Shoulder geometry in the crop and idle time before and after signing, for one crop."""
    n = len(lm["frame_idx"])
    cw, ch = float(lm["crop_w"]), float(lm["crop_h"])
    out = dict.fromkeys(["shoulder_px", "shoulder_x", "shoulder_y", "idle_before_s", "idle_after_s"], np.nan)
    frame = shoulder_frame(lm["pose"][..., :2]) if n else None
    if frame is None:
        return out
    left, right = np.nanmedian(lm["pose"][:, 1, :2], axis=0), np.nanmedian(lm["pose"][:, 2, :2], axis=0)
    out["shoulder_px"] = float(np.linalg.norm((left - right) * [cw, ch]))
    out["shoulder_x"], out["shoulder_y"] = (float(v) for v in (left + right) / 2)
    high = np.zeros(n, dtype=bool)
    for h in ("left", "right"):
        pts = to_signing_space(lm[f"{h}_hand"][..., :2], *frame)
        high |= (lm[f"{h}_src"] == SRC_OBSERVED) & (np.nanmin(pts[..., 1], axis=1) < ACTIVE_Y)
    dt = float(lm["stride"]) / float(lm["fps_src"])
    if high.any():
        idx = np.flatnonzero(high)
        out["idle_before_s"], out["idle_after_s"] = idx[0] * dt, (n - 1 - idx[-1]) * dt
    return out


def _one(task: tuple[str, str]) -> dict:
    clip_id, path = task
    return {"clip_id": clip_id, **setup_stats(load_landmarks(Path(path)))}


def collect(rows: pd.DataFrame, root: Path, stats: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Per-crop setup table: landmark-based columns joined with hand span, jitter and duration from crop_stats."""
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, [(c, str(out_path(root, c))) for c in rows.clip_id], chunksize=64))
    keep = stats[["clip_id", "hand_span_px", "jitter_smooth", "duration_s"]]
    return rows[["clip_id", "signer_id", "prefecture"]].merge(pd.DataFrame(res), on="clip_id").merge(keep, on="clip_id")


def by_prefecture(table: pd.DataFrame) -> pd.DataFrame:
    """Median over signers (of each signer's median) per prefecture, with outlier flags and Gunma vs the rest."""
    per_signer = table.groupby(["prefecture", "signer_id"])[METRICS].median().reset_index()
    med = per_signer.groupby("prefecture")[METRICS].median()
    n = per_signer.groupby("prefecture").size().rename("n_signers")
    rows = []
    for m in METRICS:
        for p in med.index:
            others = med.drop(p)[m]
            outside = not (others.min() <= med.loc[p, m] <= others.max())
            a = per_signer[per_signer.prefecture == p][m].dropna()
            b = per_signer[per_signer.prefecture != p][m].dropna()
            pval = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
            rows.append({"metric": m, "prefecture": p, "median": med.loc[p, m], "n_signers": int(n[p]),
                         "outside_range_of_others": outside, "p_vs_rest": pval})
    return pd.DataFrame(rows)


def main() -> None:  # pragma: no cover - end-to-end driver
    from jslr.config import load_paths
    from jslr.data.dataset import clean_rows

    root = load_paths()["output_root"]
    stats = pd.read_csv(root / "cache" / "crop_stats.csv")
    table = collect(clean_rows(root=root), root, stats)
    table.to_csv(root / "qc" / "setup_per_crop.csv", index=False)             # per signer: local only
    res = by_prefecture(table)
    res.to_csv(root / "figures" / "12_setup_by_prefecture.csv", index=False)
    wide = res.pivot(index="prefecture", columns="metric", values="median")[METRICS]
    pd.set_option("display.width", 200)
    print(wide.round(3).to_string())
    print(res[res.outside_range_of_others].assign(median=lambda d: d["median"].round(3)).to_string(index=False))


if __name__ == "__main__":
    main()
