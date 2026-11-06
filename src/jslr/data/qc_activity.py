"""Signing-activity check: crops in which the signer may not be signing at all.

    uv run python -m jslr.data.qc_activity

Per crop, in shoulder widths (shoulder frame of `features.py`, median shoulders over the clip):

- path length: summed displacement of the dominant wrist between consecutive observed frames;
- motion energy: the same displacement per second (mean wrist speed), so detection gaps do not matter;
- highest point: the smallest y of any observed dominant-hand landmark (y grows downward, the shoulder
  line is y = 0, so negative means above the shoulders).

The hip line is not stored (the pose set stops at the wrists), so it is estimated from the shoulders:
`HIP_Y` shoulder widths below the shoulder line. Adult shoulder-to-hip distance is roughly 1.1 to 1.4
shoulder widths, but resting wrists sit at about 1.1 to 1.3 in these recordings, so a hip line at 1.2 or
more cuts through the resting hands. The default is 1.0, chosen after looking at the contact sheets (all
crops flagged at 1.0 show a signer sitting idle while the partner signs); `sensitivity` reports 1.0, 1.2
and 1.4. This is an assumption, not a measurement.

A crop is flagged when its motion energy is below `ENERGY_FRACTION` of that signer's median AND its
hand never rises above the hip line. Flags are a prompt to look at frames (contact sheets), not a verdict.
Per-signer outputs are local only.

Two versions are computed. `flag_dominant` is the specified rule (dominant hand only). The contact sheets
showed it also flags crops where the signer signs with the other hand (one-handed signs, hand at the face)
while the dominant hand rests in the lap, which is signing. `flagged`, the version used for decisions,
therefore uses the more active hand: energy is the larger of the two hands' energies, and the highest point is
the higher of the two hands.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from jslr.data.extract import SRC_OBSERVED, out_path
from jslr.data.features import load_landmarks, shoulder_frame, to_signing_space

HIP_Y = 1.0
ENERGY_FRACTION = 0.25


def activity_stats(lm: dict[str, np.ndarray], hand: str) -> dict:
    """Path length, motion energy and highest point of one crop's dominant hand, in shoulder widths."""
    nan = {"path_sw": np.nan, "energy_sw_s": np.nan, "highest_y": np.nan, "dominant_seen": 0.0}
    n = len(lm["frame_idx"])
    frame = shoulder_frame(lm["pose"][..., :2]) if n else None
    if frame is None:
        return nan
    seen = lm[f"{hand}_src"] == SRC_OBSERVED
    out = {**nan, "dominant_seen": float(seen.mean())}
    if not seen.any():
        return out
    pts = to_signing_space(lm[f"{hand}_hand"][..., :2], *frame)            # (T, 21, 2)
    out["highest_y"] = float(np.nanmin(pts[seen][..., 1]))
    wrist = pts[:, 0]
    both = seen[1:] & seen[:-1]
    if both.any():
        d = np.linalg.norm(np.diff(wrist, axis=0), axis=1)[both]
        dt = float(lm["stride"]) / float(lm["fps_src"])
        out["path_sw"] = float(d.sum())
        out["energy_sw_s"] = float(d.mean() / dt)
    return out


def _one(task: tuple[str, str, str]) -> dict:
    clip_id, hand, path = task
    lm = load_landmarks(Path(path))
    other = "left" if hand == "right" else "right"
    oth = {f"oth_{k}": v for k, v in activity_stats(lm, other).items()}
    return {"clip_id": clip_id, **activity_stats(lm, hand), **oth}


def collect(rows: pd.DataFrame, root: Path, workers: int = 8) -> pd.DataFrame:
    """Activity statistics for rows with clip_id and handedness (resolved dominant hand)."""
    tasks = [(r.clip_id, r.handedness, str(out_path(root, r.clip_id))) for r in rows.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, tasks, chunksize=64))
    return rows.merge(pd.DataFrame(res), on="clip_id")


def flag(table: pd.DataFrame, hip_y: float = HIP_Y, fraction: float = ENERGY_FRACTION) -> pd.DataFrame:
    """Add energy ratios and the flags: `flag_dominant` (specified rule) and `flagged` (more active hand)."""
    t = table.copy()
    t["signer_median_energy"] = t.groupby("signer_id").energy_sw_s.transform("median")
    t["energy_ratio"] = t.energy_sw_s / t.signer_median_energy
    t["flag_dominant"] = (t.energy_ratio < fraction) & (t.highest_y > hip_y)
    t["energy_best"] = t[["energy_sw_s", "oth_energy_sw_s"]].max(axis=1)
    t["highest_best"] = t[["highest_y", "oth_highest_y"]].min(axis=1)
    med = t.groupby("signer_id").energy_best.transform("median")
    t["energy_ratio_best"] = t.energy_best / med
    t["flagged"] = (t.energy_ratio_best < fraction) & (t.highest_best > hip_y)
    return t


def sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    """Number of flagged crops under other hip-line and energy settings."""
    rows = []
    for hip in (1.0, 1.2, 1.4):
        for frac in (0.15, ENERGY_FRACTION, 0.35):
            f = flag(table, hip, frac)
            rows.append({"hip_y": hip, "energy_fraction": frac, "flag_dominant": int(f.flag_dominant.sum()),
                         "flagged": int(f.flagged.sum())})
    return pd.DataFrame(rows)


def clustering(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Where the flags sit: by prefecture, by signer, by item range (position in the session)."""
    f = t.assign(item_band=pd.cut(t.item_id, [0, 20, 40, 60, 80, 100], labels=["1-20", "21-40", "41-60", "61-80", "81-100"]))
    agg = {"crops": ("clip_id", "size"), "flagged": ("flagged", "sum")}
    by_pref = f.groupby("prefecture").agg(**agg)
    by_signer = f.groupby("signer_id").agg(**agg, prefecture=("prefecture", "first"))
    by_item = f.groupby("item_band", observed=True).agg(**agg)
    for d in (by_pref, by_signer, by_item):
        d["rate"] = d.flagged / d.crops
    return {"prefecture": by_pref, "signer": by_signer.sort_values("flagged", ascending=False), "item_band": by_item}


def write_list(path: Path, clip_ids: list[str], header: str) -> None:
    path.write_text(f"# {header}\n" + "\n".join(sorted(clip_ids)) + "\n")


def pick_for_sheets(t: pd.DataFrame, n_flag: int = 16, n_ok: int = 4, seed: int = 0) -> pd.DataFrame:
    """16 flagged crops, spread over signers (lowest energy ratio first), and 4 random unflagged ones."""
    flagged = t[t.flagged].sort_values("energy_ratio_best")
    chosen = flagged.groupby("signer_id").head(2).head(n_flag)
    if len(chosen) < n_flag:
        chosen = pd.concat([chosen, flagged.drop(chosen.index)]).head(n_flag)
    ok = t[~t.flagged & t.energy_ratio_best.notna()].sample(n_ok, random_state=seed)
    return pd.concat([chosen.assign(kind="flagged"), ok.assign(kind="unflagged")])


def contact_sheets(picked: pd.DataFrame, index: pd.DataFrame, root: Path, out_dir: Path) -> list[Path]:
    """Mid-clip frames with landmarks: one sheet of flagged crops, one of unflagged (local only)."""
    import cv2

    from jslr.data.qc_intrusion import draw_frame

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = index.set_index("clip_id")
    paths = []
    for kind, cols in (("flagged", 4), ("unflagged", 2)):
        imgs = []
        for r in picked[picked.kind == kind].itertuples():
            lm = load_landmarks(out_path(root, r.clip_id))
            cap = f"{r.clip_id} ratio={r.energy_ratio_best:.2f} high={r.highest_best:.2f}"
            imgs.append(draw_frame(meta.loc[r.clip_id, "clip_path"], lm, len(lm["frame_idx"]) // 2,
                                   meta.loc[r.clip_id, "side"], cap))
        blank = np.zeros_like(imgs[0])
        grid = [np.hstack((imgs + [blank] * cols)[i:i + cols]) for i in range(0, len(imgs), cols)]
        path = out_dir / f"contact_{kind}_{len(imgs)}.jpg"
        cv2.imwrite(str(path), np.vstack(grid), [cv2.IMWRITE_JPEG_QUALITY, 85])
        paths.append(path)
    return paths


def main() -> None:  # pragma: no cover - end-to-end driver
    from jslr.config import load_paths
    from jslr.data.dataset import clean_rows

    root = load_paths()["output_root"]
    rows = clean_rows("data_dominant", root, with_activity_exclusions=False)
    table = flag(collect(rows, root))
    table.to_csv(root / "qc" / "activity_per_crop.csv", index=False)          # per signer: local only
    for name, d in clustering(table).items():
        d.to_csv(root / "qc" / f"activity_by_{name}.csv")
    sensitivity(table).to_csv(root / "qc" / "activity_sensitivity.csv", index=False)
    index = pd.read_csv(root / "index" / "clip_index.csv", dtype={"age_group": str})
    paths = contact_sheets(pick_for_sheets(table), index, root, root / "debug" / "activity")
    n = int(table.flagged.sum())
    write_list(root / "qc" / "excluded_inactive.txt", table[table.flagged].clip_id.tolist(),
               "Crops where the signer is idle (qc_activity, contact sheets checked); excluded under every rule")
    print(f"dominant-hand rule flags {int(table.flag_dominant.sum())}")
    print(f"{n} of {len(table)} crops flagged ({100 * n / len(table):.2f}%); sheets: {[str(p) for p in paths]}")


if __name__ == "__main__":
    main()
