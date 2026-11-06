"""Partner-intrusion check: does the other signer's body or hand leak into a signer's crop?

    uv run python -m jslr.data.qc_intrusion          # writes outputs/qc/intrusion_*.csv (a few minutes)

Each Lex clip is a side-by-side video cut into a left and a right half, and no partner mask is used
(CLAUDE.md, notebook 04). If MediaPipe locks onto the partner, three symptoms show up in the stored
landmarks. All distances are in shoulder widths (the clip's median shoulder width, so the thresholds
are scale-free):

1. `wrist_mismatch`: a detected hand's wrist (hand point 0) is further than 0.5 shoulder widths from the
   matching pose wrist. The hand model and the pose model then follow different people.
2. `body_jump`: between two consecutive processed frames the shoulder midpoint moves more than 0.5
   shoulder widths, or the shoulder width changes by more than 30%. The body tracker switched person.
3. `inner_edge`: any keypoint of an observed hand lies within 5% of the crop width of the inner edge
   (the edge that faces the partner: right edge of a left-seat crop, left edge of a right-seat crop).

Coordinates (format v2, see extract.py): x and y are normalised to the unpadded crop, so the crop
covers x, y in [0, 1] (crop_w x crop_h pixels, 384 x 388 for 768 x 432 video) and the 15% border padding
that MediaPipe saw lies at negative values and values above 1. Pose order: nose, left shoulder, right
shoulder, left elbow, right elbow, left wrist, right wrist (left means the signer's own left).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from jslr.data.extract import SRC_OBSERVED, out_path
from jslr.data.features import load_landmarks

FLAGS = ("wrist_mismatch", "body_jump", "inner_edge")
POSE_WRIST = {"left": 5, "right": 6}   # rows of the stored pose array
L_SHOULDER, R_SHOULDER = 1, 2


@dataclass(frozen=True)
class Thresholds:
    wrist_mismatch: float = 0.5   # shoulder widths
    body_jump: float = 0.5        # shoulder widths per processed frame
    width_change: float = 0.30    # relative change of shoulder width per processed frame
    inner_edge: float = 0.05      # share of the crop width

    def scaled(self, flag: str, factor: float) -> Thresholds:
        """Copy with one flag's threshold(s) multiplied by `factor` (body_jump scales both its rules)."""
        if flag == "body_jump":
            return replace(self, body_jump=self.body_jump * factor, width_change=self.width_change * factor)
        return replace(self, **{flag: getattr(self, flag) * factor})


DEFAULT_THRESHOLDS = Thresholds()


def shoulder_width_px(lm: dict[str, np.ndarray]) -> float:
    """Median shoulder width of the clip in crop pixels (NaN if the shoulders were never found)."""
    scale = np.array([float(lm["crop_w"]), float(lm["crop_h"])])
    d = (lm["pose"][:, L_SHOULDER, :2] - lm["pose"][:, R_SHOULDER, :2]) * scale
    w = np.linalg.norm(d, axis=1)
    return float(np.nanmedian(w)) if np.isfinite(w).any() else float("nan")


def frame_metrics(lm: dict[str, np.ndarray], side: str) -> dict[str, np.ndarray]:
    """Raw per-frame metrics, each of length T, NaN where undefined (frame 0 has no previous frame).

    wrist_dist_{left,right}: hand wrist to pose wrist, shoulder widths (observed hands only)
    shoulder_move: shoulder-midpoint displacement from the previous frame, shoulder widths
    width_change: relative change of shoulder width from the previous frame
    wrist_speed: faster of the two observed wrists' displacement from the previous frame, shoulder widths
                 (context only, not a flag: fast signing can move a hand away from a smoothed pose wrist)
    inner_margin: distance of the nearest observed hand keypoint to the inner edge, share of crop width
                  (negative: beyond the crop edge, in the padding)
    """
    w, h = float(lm["crop_w"]), float(lm["crop_h"])
    scale = np.array([w, h])
    unit = shoulder_width_px(lm)
    pose = lm["pose"][..., :2] * scale
    n = len(pose)
    out: dict[str, np.ndarray] = {}
    for hand in ("left", "right"):
        seen = lm[f"{hand}_src"] == SRC_OBSERVED
        wrist = lm[f"{hand}_hand"][:, 0, :2] * scale
        d = np.linalg.norm(wrist - pose[:, POSE_WRIST[hand]], axis=1) / unit
        out[f"wrist_dist_{hand}"] = np.where(seen, d, np.nan)
    mid = (pose[:, L_SHOULDER] + pose[:, R_SHOULDER]) / 2
    width = np.linalg.norm(pose[:, L_SHOULDER] - pose[:, R_SHOULDER], axis=1)
    move = np.full(n, np.nan)
    change = np.full(n, np.nan)
    if n > 1:
        move[1:] = np.linalg.norm(np.diff(mid, axis=0), axis=1) / unit
        change[1:] = np.abs(width[1:] / width[:-1] - 1)
    out["shoulder_move"], out["width_change"] = move, change
    speed = np.full(n, np.nan)
    for hand in ("left", "right"):
        wrist = lm[f"{hand}_hand"][:, 0, :2] * scale
        seen = lm[f"{hand}_src"] == SRC_OBSERVED
        v = np.full(n, np.nan)
        if n > 1:
            v[1:] = np.where(seen[1:] & seen[:-1], np.linalg.norm(np.diff(wrist, axis=0), axis=1) / unit, np.nan)
        speed = np.fmax(speed, v)
    out["wrist_speed"] = speed
    margins = []
    for hand in ("left", "right"):
        seen = lm[f"{hand}_src"] == SRC_OBSERVED
        x = lm[f"{hand}_hand"][..., 0]
        m = (1 - x.max(axis=1)) if side == "left" else x.min(axis=1)
        margins.append(np.where(seen, m, np.nan))
    with np.errstate(all="ignore"):
        both = np.stack(margins)
        out["inner_margin"] = np.where(np.isnan(both).all(axis=0), np.nan, np.nanmin(np.where(np.isnan(both), np.inf, both), axis=0))
    return out


def frame_flags(metrics: dict[str, np.ndarray], thr: Thresholds = DEFAULT_THRESHOLDS) -> dict[str, np.ndarray]:
    """Boolean per-frame flags (and `any`) from the raw metrics. NaN never flags."""
    with np.errstate(invalid="ignore"):
        wm = (metrics["wrist_dist_left"] > thr.wrist_mismatch) | (metrics["wrist_dist_right"] > thr.wrist_mismatch)
        bj = (metrics["shoulder_move"] > thr.body_jump) | (metrics["width_change"] > thr.width_change)
        ie = metrics["inner_margin"] < thr.inner_edge
    flags = {"wrist_mismatch": wm, "body_jump": bj, "inner_edge": ie}
    flags["any"] = wm | bj | ie
    return flags


def flag_rates(flags: dict[str, np.ndarray]) -> dict[str, float]:
    """Share of frames flagged, per flag and for any flag."""
    n = max(len(flags["any"]), 1)
    return {k: float(v.sum()) / n for k, v in flags.items()}


def observed_share(lm: dict[str, np.ndarray], flags: dict[str, np.ndarray] | None = None) -> dict[str, float]:
    """Share of frames each hand is observed, with flagged frames (any flag) counted as missing."""
    keep = np.ones(len(lm["frame_idx"]), bool) if flags is None else ~flags["any"]
    n = max(len(keep), 1)
    return {h: float(((lm[f"{h}_src"] == SRC_OBSERVED) & keep).sum()) / n for h in ("left", "right")}


def crop_task(task: tuple[str, str, str]) -> dict:
    """Worker: raw metrics of one crop. task = (clip_id, side, npz path)."""
    clip_id, side, path = task
    lm = load_landmarks(Path(path))
    metrics = frame_metrics(lm, side)
    base = observed_share(lm)
    return {"clip_id": clip_id, "metrics": {k: v.astype(np.float32) for k, v in metrics.items()},
            "observed": base, "frames": len(lm["frame_idx"]),
            "unit_px": shoulder_width_px(lm),
            "src": {h: lm[f"{h}_src"] for h in ("left", "right")}}


def collect(index: pd.DataFrame, root: Path, workers: int = 8) -> dict[str, dict]:
    """Raw metrics for every crop in `index`, keyed by clip_id."""
    tasks = [(r.clip_id, r.side, str(out_path(root, r.clip_id))) for r in index.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        return {r["clip_id"]: r for r in ex.map(crop_task, tasks, chunksize=64)}


def crop_table(index: pd.DataFrame, raw: dict[str, dict], thr: Thresholds = DEFAULT_THRESHOLDS) -> pd.DataFrame:
    """One row per crop: flag rates, and observed share before and after dropping flagged frames."""
    rows = []
    for r in index.itertuples():
        d = raw[r.clip_id]
        fl = frame_flags(d["metrics"], thr)
        rate = flag_rates(fl)
        keep = ~fl["any"]
        n = max(d["frames"], 1)
        after = {h: float(((d["src"][h] == SRC_OBSERVED) & keep).sum()) / n for h in ("left", "right")}
        rows.append({"clip_id": r.clip_id, **{f"rate_{k}": v for k, v in rate.items()},
                     "obs_left": d["observed"]["left"], "obs_right": d["observed"]["right"],
                     "obs_left_after": after["left"], "obs_right_after": after["right"],
                     "frames": d["frames"]})
    meta = ["clip_id", "signer_id", "side", "handedness", "handedness_resolved", "prefecture", "pair_id", "item_id"]
    return index[meta].merge(pd.DataFrame(rows), on="clip_id")


SCALES = (0.5, 1.0, 2.0)
GROUP_FLAGS = (*FLAGS, "any")
BASELINE_SIGNER = "TY_13"   # right seat, empty left chair: no partner can leak into this crop


def _pooled(table: pd.DataFrame) -> dict[str, float]:
    """Frame-weighted flag rates of a set of crops, plus the share of crops with any flagged frame."""
    frames = table.frames.sum()
    out = {f"rate_{k}": float((table[f"rate_{k}"] * table.frames).sum() / frames) if frames else float("nan")
           for k in GROUP_FLAGS}
    out["crops_with_any_flag"] = float((table.rate_any > 0).mean()) if len(table) else float("nan")
    return out


def summary_rows(table: pd.DataFrame, groups: dict[str, pd.Series]) -> pd.DataFrame:
    """Pooled rates for named crop masks, one row per group."""
    rows = []
    for name, mask in groups.items():
        t = table[mask]
        rows.append({"group": name, "n_crops": len(t), "n_signers": t.signer_id.nunique(),
                     "frames": int(t.frames.sum()), **_pooled(t)})
    return pd.DataFrame(rows)


def build_groups(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Crop masks for the report: overall, seat, prefecture, seat x handedness, and the no-partner control."""
    g: dict[str, pd.Series] = {"overall": pd.Series(True, index=table.index)}
    for seat in ("left", "right"):
        g[f"seat={seat}"] = table.side == seat
    for pref in sorted(table.prefecture.unique()):
        g[f"prefecture={pref}"] = table.prefecture == pref
        for seat in ("left", "right"):
            g[f"prefecture={pref}, seat={seat}"] = (table.prefecture == pref) & (table.side == seat)
    for seat in ("left", "right"):
        for hand in ("left", "right"):
            g[f"seat={seat}, handedness={hand}"] = (table.side == seat) & (table.handedness_resolved == hand)
    base = table.signer_id == BASELINE_SIGNER
    g[f"no-partner baseline ({BASELINE_SIGNER}, right seat)"] = base
    g[f"right seat excluding {BASELINE_SIGNER}"] = (table.side == "right") & ~base
    return g


def mann_whitney(table: pd.DataFrame, a: pd.Series, b: pd.Series, label: str, by_signer: bool) -> list[dict]:
    """Mann-Whitney U on per-crop (or per-signer mean) flag rates, with rank-biserial effect size.

    Effect size r = 2U/(n_a n_b) - 1 for group a against b: 0 is no difference, +1 means every a is
    above every b. Crops of one signer are not independent, so the per-signer version is the safer test.
    """
    from scipy.stats import mannwhitneyu

    rows = []
    for k in GROUP_FLAGS:
        col = f"rate_{k}"
        xa, xb = table.loc[a, ["signer_id", col]], table.loc[b, ["signer_id", col]]
        if by_signer:
            xa, xb = xa.groupby("signer_id")[col].mean(), xb.groupby("signer_id")[col].mean()
        else:
            xa, xb = xa[col], xb[col]
        if len(xa) < 2 or len(xb) < 2 or pd.concat([xa, xb]).nunique() < 2:
            continue
        u = mannwhitneyu(xa, xb, alternative="two-sided")
        rows.append({"comparison": label, "level": "signer" if by_signer else "crop", "flag": k,
                     "n_a": len(xa), "n_b": len(xb), "mean_a": float(xa.mean()), "mean_b": float(xb.mean()),
                     "U": float(u.statistic), "p": float(u.pvalue),
                     "effect_rank_biserial": float(2 * u.statistic / (len(xa) * len(xb)) - 1)})
    return rows


def sensitivity(index: pd.DataFrame, raw: dict[str, dict]) -> pd.DataFrame:
    """Pooled rates when one flag's threshold is multiplied by 0.5 and 2 (the others stay as they are)."""
    rows = []
    for flag in FLAGS:
        for scale in SCALES:
            t = crop_table(index, raw, Thresholds().scaled(flag, scale))
            for name, mask in (("overall", t.side.notna()), ("seat=left", t.side == "left"),
                               ("seat=right", t.side == "right"),
                               (f"no-partner baseline ({BASELINE_SIGNER}, right seat)", t.signer_id == BASELINE_SIGNER)):
                rows.append({"flag": flag, "scale": scale, "group": name, **_pooled(t[mask])})
    return pd.DataFrame(rows)


def qc_status_change(table: pd.DataFrame, threshold: float = 0.70) -> pd.DataFrame:
    """Crops that pass the 70% rule now but fail it once flagged frames are treated as missing.

    Rules as in dataset.py: `any_hand` (current default), `data_dominant` (resolved handedness) and
    `sheet_dominant` (annotation sheet handedness).
    """
    def dominant(hand: pd.Series, sfx: str) -> pd.Series:
        return pd.Series(np.where(hand == "left", table[f"obs_left{sfx}"], table[f"obs_right{sfx}"]), index=table.index)

    rules = {
        "any_hand": lambda sfx: table[[f"obs_left{sfx}", f"obs_right{sfx}"]].max(axis=1),
        "data_dominant": lambda sfx: dominant(table.handedness_resolved, sfx),
        "sheet_dominant": lambda sfx: dominant(table.handedness, sfx),
    }
    rows = []
    for rule, fn in rules.items():
        before, after = fn("") >= threshold, fn("_after") >= threshold
        changed = before & ~after
        rows.append({"rule": rule, "crops_passing_before": int(before.sum()), "crops_passing_after": int(after.sum()),
                     "crops_changing_status": int(changed.sum()),
                     "changed_clip_ids": ";".join(table.clip_id[changed].tolist())})
    return pd.DataFrame(rows)


def bootstrap_rate(table: pd.DataFrame, mask: pd.Series, flag: str, n_boot: int = 1000, seed: int = 0):
    """Pooled flag rate with a 95% interval bootstrapped over signers (not crops): (rate, lo, hi, n_signers)."""
    t = table[mask].assign(count=lambda d: d[f"rate_{flag}"] * d.frames)
    per = t.groupby("signer_id").agg(count=("count", "sum"), frames=("frames", "sum"))
    cnt, fr = per["count"].to_numpy(), per["frames"].to_numpy()
    rate = float(cnt.sum() / fr.sum())
    if len(per) < 2:
        return rate, float("nan"), float("nan"), len(per)
    picks = np.random.default_rng(seed).integers(0, len(per), size=(n_boot, len(per)))
    lo, hi = np.percentile(cnt[picks].sum(axis=1) / fr[picks].sum(axis=1), [2.5, 97.5])
    return rate, float(lo), float(hi), len(per)


def seat_figure(table: pd.DataFrame, fig_path: Path) -> pd.DataFrame:
    """Aggregated flag rates by seat with signer-bootstrap intervals (no signer ids in the figure)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {"left seat": table.side == "left", "right seat": table.side == "right",
              "right seat, no partner": table.signer_id == BASELINE_SIGNER}
    rows = []
    for gname, mask in groups.items():
        for flag in GROUP_FLAGS:
            r, lo, hi, n = bootstrap_rate(table, mask, flag)
            rows.append({"group": gname, "flag": flag, "rate": r, "ci_lo": lo, "ci_hi": hi,
                         "n_signers": n, "n_crops": int(mask.sum()), "frames": int(table.frames[mask].sum())})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(GROUP_FLAGS), figsize=(11, 3.6))
    colors = ["#2a78d6", "#e8693a", "#7a7a7a"]
    for ax, flag in zip(axes, GROUP_FLAGS):
        d = df[df.flag == flag]
        x = np.arange(len(d))
        ax.bar(x, d.rate * 100, color=colors, width=0.7)
        ax.errorbar(x, d.rate * 100, yerr=[(d.rate - d.ci_lo) * 100, (d.ci_hi - d.rate) * 100], fmt="none",
                    ecolor="black", capsize=3, lw=1)
        ax.set_xticks(x, ["left", "right", "no partner\n(1 signer)"], fontsize=8)
        ax.set_title(flag.replace("_", " "), fontsize=10)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("frames flagged (%)")
    fig.suptitle("Partner-intrusion flags by seat (95% CI over signers; thresholds 0.5, 0.5/30%, 5%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    df.to_csv(fig_path.with_suffix(".csv"), index=False)
    return df


def distribution_figure(index: pd.DataFrame, raw: dict[str, dict], fig_path: Path,
                        thr: Thresholds = DEFAULT_THRESHOLDS) -> pd.DataFrame:
    """Histograms of the raw metrics with the thresholds (solid) and 0.5x / 2x (dotted); returns percentiles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def gather(keys: list[str], ids: pd.Series) -> np.ndarray:
        v = np.concatenate([raw[c]["metrics"][k] for c in ids for k in keys])
        return v[np.isfinite(v)]

    panels = [("wrist to pose wrist (shoulder widths)", ["wrist_dist_left", "wrist_dist_right"], thr.wrist_mismatch),
              ("shoulder-midpoint move per frame (sh. widths)", ["shoulder_move"], thr.body_jump),
              ("relative shoulder-width change per frame", ["width_change"], thr.width_change),
              ("hand margin to inner edge (share of crop width)", ["inner_margin"], thr.inner_edge)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    stats: list[tuple[str, np.ndarray]] = []
    for ax, (title, keys, t) in zip(axes, panels):
        if keys == ["inner_margin"]:
            for seat, color in (("left", "#2a78d6"), ("right", "#e8693a")):
                v = gather(keys, index.clip_id[index.side == seat])
                ax.hist(v, bins=80, color=color, alpha=0.6, label=f"{seat} seat")
                stats.append((f"inner_margin ({seat} seat)", v))
            ax.legend(fontsize=7)
        else:
            v = gather(keys, index.clip_id)
            ax.hist(v, bins=100, color="#2a78d6")
            stats.append((keys[0] if len(keys) == 1 else "wrist_dist", v))
        ax.axvline(t, color="red", lw=1.2)
        for f in (0.5, 2):
            ax.axvline(t * f, color="red", lw=1, ls=":")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("frames (log scale)")
    fig.suptitle("Raw intrusion metrics; red line = threshold, dotted = 0.5x and 2x", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    pcts = [0.1, 1, 5, 50, 95, 99, 99.9]
    out = pd.DataFrame([{"metric": n, "n_frames": len(v), **{f"p{p}": float(np.percentile(v, p)) for p in pcts},
                         "min": float(v.min()), "max": float(v.max())} for n, v in stats])
    out.to_csv(fig_path.with_suffix(".csv"), index=False)
    return out


# ---- contact sheets (local only: they contain corpus video frames) --------------------------------

def _severity(metrics: dict[str, np.ndarray], thr: Thresholds) -> dict[str, np.ndarray]:
    """Per-frame severity per flag, as a multiple of the threshold (above 1 means flagged)."""
    with np.errstate(invalid="ignore"):
        wrist = np.fmax(metrics["wrist_dist_left"], metrics["wrist_dist_right"]) / thr.wrist_mismatch
        jump = np.fmax(metrics["shoulder_move"] / thr.body_jump, metrics["width_change"] / thr.width_change)
        edge = 1 + (thr.inner_edge - metrics["inner_margin"]) / thr.inner_edge
    return {"wrist_mismatch": wrist, "body_jump": jump, "inner_edge": edge}


def pick_frames(index: pd.DataFrame, raw: dict[str, dict], thr: Thresholds = DEFAULT_THRESHOLDS,
                per_flag: int = 4, n_clean: int = 4, seed: int = 0) -> list[dict]:
    """12 most extreme frames (the 4 most severe per flag, distinct crops) and 4 unflagged frames.

    A frame whose severity is not above 1 is not flagged: it is the nearest miss and is labelled so.
    """
    picks: list[dict] = []
    used: set[str] = set()
    for flag in FLAGS:
        cand = []
        for c in index.clip_id:
            sev = _severity(raw[c]["metrics"], thr)[flag]
            if np.isfinite(sev).any():
                t = int(np.nanargmax(sev))
                cand.append((float(sev[t]), c, t))
        cand.sort(reverse=True)
        taken = 0
        for sev, c, t in cand:
            if c in used:
                continue
            used.add(c)
            picks.append({"kind": flag, "clip_id": c, "t": t, "severity": sev, "flagged": sev > 1})
            taken += 1
            if taken == per_flag:
                break
    rng = np.random.default_rng(seed)
    free = index[~index.clip_id.isin(used)]
    for seat in ("left", "right"):
        for c in rng.choice(free[free.side == seat].clip_id.to_numpy(), n_clean // 2, replace=False):
            m = raw[c]["metrics"]
            seen = np.flatnonzero(~frame_flags(m)["any"] & np.isfinite(m["inner_margin"]))
            picks.append({"kind": "unflagged", "clip_id": str(c), "t": int(rng.choice(seen)) if len(seen) else 0,
                          "severity": float("nan"), "flagged": False})
    return picks


def draw_frame(clip_path: str, lm: dict[str, np.ndarray], t: int, side: str, caption: str) -> np.ndarray:
    """The full video frame with this crop's pose and hand landmarks, its crop box, and a caption.

    Green box: the crop. Orange strip: the 5% inner-edge zone. Cyan: pose. Red / magenta: left / right hand.
    """
    import cv2

    from jslr.data.extract import BANNER_FRAC

    cap = cv2.VideoCapture(clip_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(lm["frame_idx"][t]))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {lm['frame_idx'][t]} of {clip_path}")
    fh, fw = frame.shape[:2]
    top, half = round(fh * BANNER_FRAC), fw // 2
    x0 = half if side == "right" else 0
    cw, ch = float(lm["crop_w"]), float(lm["crop_h"])

    def px(a: np.ndarray) -> np.ndarray:
        return np.stack([a[..., 0] * cw + x0, a[..., 1] * ch + top], axis=-1)

    def pt(p: np.ndarray) -> tuple[int, int]:
        return int(p[0]), int(p[1])

    cv2.rectangle(frame, (x0, top), (x0 + int(cw) - 1, top + int(ch) - 1), (0, 255, 0), 1)
    zone = int(0.05 * cw)
    xs = (x0 + int(cw) - 1 - zone, x0 + int(cw) - 1) if side == "left" else (x0, x0 + zone)
    cv2.rectangle(frame, (xs[0], top), (xs[1], top + int(ch) - 1), (0, 165, 255), 1)
    pose = px(lm["pose"][t, :, :2])
    for a, b in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
        if np.isfinite(pose[[a, b]]).all():
            cv2.line(frame, pt(pose[a]), pt(pose[b]), (255, 255, 0), 1)
    for p in pose:
        if np.isfinite(p).all():
            cv2.circle(frame, pt(p), 3, (255, 255, 0), -1)
    for hand, color in (("left", (0, 0, 255)), ("right", (255, 0, 255))):
        if lm[f"{hand}_src"][t] == 1:
            for p in px(lm[f"{hand}_hand"][t, :, :2]):
                cv2.circle(frame, pt(p), 2, color, -1)
    cv2.putText(frame, caption, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def contact_sheets(index: pd.DataFrame, raw: dict[str, dict], root: Path, out_dir: Path,
                   thr: Thresholds = DEFAULT_THRESHOLDS) -> list[Path]:
    """Write two JPG sheets (12 extreme frames, 4 unflagged frames) and return their paths."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = index.set_index("clip_id")
    sheets: dict[str, list[np.ndarray]] = {"flagged_12": [], "unflagged_4": []}
    for pk in pick_frames(index, raw, thr):
        c = pk["clip_id"]
        lm = load_landmarks(out_path(root, c))
        label = "unflagged" if pk["kind"] == "unflagged" else (
            f"{pk['kind']} x{pk['severity']:.2f}" + ("" if pk["flagged"] else " (below threshold)"))
        img = draw_frame(meta.loc[c, "clip_path"], lm, pk["t"], meta.loc[c, "side"], f"{c} t={pk['t']} {label}")
        sheets["unflagged_4" if pk["kind"] == "unflagged" else "flagged_12"].append(img)
    paths = []
    for name, imgs in sheets.items():
        cols = 4 if name == "flagged_12" else 2
        blank = np.zeros_like(imgs[0])
        rows = [np.hstack((imgs + [blank] * cols)[i:i + cols]) for i in range(0, len(imgs), cols)]
        path = out_dir / f"contact_{name}.jpg"
        cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(path)
    return paths


def load_index(root: Path) -> pd.DataFrame:
    """Clip index without the absent-signer crops and the black-video crops, with resolved handedness."""
    from jslr.config import load_signers
    from jslr.data.qc import estimate_handedness, resolve_handedness

    index = pd.read_csv(root / "index" / "clip_index.csv", dtype={"age_group": str})
    absent = set((root / "qc" / "absent_signer_crops.txt").read_text().split())
    black = {f"TY_11-12_Lex_{i:03d}_{s}" for i in (67, 71) for s in ("left", "right")}
    index = index[~index.clip_id.isin(absent | black)].reset_index(drop=True)
    resolved = resolve_handedness(load_signers(), estimate_handedness(pd.read_csv(root / "cache" / "crop_stats.csv")))
    index["handedness_resolved"] = index.signer_id.map(resolved)
    return index


def main() -> None:  # pragma: no cover - end-to-end driver, checked by running it
    from jslr.config import load_paths

    root = load_paths()["output_root"]
    index = load_index(root)
    raw = collect(index, root)
    table = crop_table(index, raw)
    table.to_csv(root / "qc" / "intrusion_per_crop.csv", index=False)

    base = table.signer_id == BASELINE_SIGNER
    left, right = table.side == "left", table.side == "right"
    parts = [
        summary_rows(table, build_groups(table)).assign(table="rates"),
        summary_rows(table, {s: table.signer_id == s for s in sorted(table.signer_id.unique())}).assign(table="per_signer"),
        summary_rows(table, {p: table.pair_id == p for p in sorted(table.pair_id.unique())}).assign(table="per_pair"),
        pd.DataFrame([r for by in (False, True) for r in mann_whitney(table, left, right, "left seat vs right seat", by)]
                     + mann_whitney(table, right & ~base, base, "right seat with partner vs no-partner baseline", False)
                     ).assign(table="mann_whitney"),
        sensitivity(index, raw).assign(table="sensitivity"),
        qc_status_change(table).assign(table="qc_status"),
    ]
    pd.concat(parts, ignore_index=True).to_csv(root / "qc" / "intrusion_summary.csv", index=False)
    seat_figure(table, root / "figures" / "08_intrusion_by_seat.png")
    distribution_figure(index, raw, root / "figures" / "08_intrusion_metric_distributions.png")
    paths = contact_sheets(index, raw, root, root / "debug" / "intrusion")
    print("\n".join(["contact sheets (local only):", *map(str, paths)]))


if __name__ == "__main__":
    main()
