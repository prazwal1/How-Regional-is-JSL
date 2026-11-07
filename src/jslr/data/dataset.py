"""One place for the data-selection rules and for loading features.

Rules (final, 2026-11-06, see reports/DATA_DECISIONS.md):
- signers who are not in the video (no pose found, TY_14) are always dropped;
- exclusion rule for crops, `DEFAULT_RULE`:
    "data_dominant"  keep when the data-derived dominant hand is seen in 70% of frames (default),
    "any_hand"       keep a crop when at least one hand is seen in 70% of frames (sensitivity variant),
    "sheet_dominant" the plan's original rule, using the annotation sheet's handedness;
- under every rule, crops listed in qc/excluded_artifacts.txt (known recording artifacts) and
  qc/excluded_inactive.txt (confirmed non-signing crops, from `qc_activity`) are dropped;
- handedness: data-driven where the score magnitude is at least 0.3, the annotation sheet otherwise
  (`resolve_handedness`).

Features are cached under outputs/cache/ with a fingerprint of the clips and handedness, so they are
rebuilt automatically when a rule changes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from jslr.config import load_paths, load_signers
from jslr.data.features import build_dataset
from jslr.data.qc import estimate_handedness, resolve_handedness

DEFAULT_RULE = "data_dominant"
THRESHOLD = 0.70
VARIANTS = {
    "norm": {},                            # shoulder-normalised, left-handers mirrored
    "norm_smooth": {"smooth_window": 7},   # the same, smoothed over 7 frames (about 230 ms)
    "raw": {"normalise": False},           # raw crop coordinates, for the ablation
    "norm_trim": {"trim_idle": True},      # shoulder-normalised, idle time before and after the sign cut off
}


def listed(root: Path, name: str) -> set[str]:
    """Clip ids in a qc list file (one per line, # comments); empty when the file does not exist."""
    path = root / "qc" / name
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def clean_rows(rule: str = DEFAULT_RULE, root: Path | None = None, with_activity_exclusions: bool = True) -> pd.DataFrame:
    """Index rows (one per signer crop) that pass the rule, with the resolved handedness.

    Columns of the clip index plus `handedness_sheet` (the sheet's value, kept for reference).
    """
    root = root or load_paths()["output_root"]
    idx = pd.read_csv(root / "index" / "clip_index.csv", dtype={"age_group": str})
    stats = pd.read_csv(root / "cache" / "crop_stats.csv")
    resolved = resolve_handedness(load_signers(), estimate_handedness(stats))

    present = stats.groupby("signer_id").pose_rate.median()
    present = present[present >= 0.05].index
    if rule == "any_hand":
        ok = stats.best_hand_observed >= THRESHOLD
    elif rule == "sheet_dominant":
        ok = stats.dominant_observed >= THRESHOLD
    elif rule == "data_dominant":
        hand = stats.signer_id.map(resolved)
        seen = np.where(hand == "left", stats.left_observed, stats.right_observed)
        ok = pd.Series(seen >= THRESHOLD, index=stats.index)
    else:
        raise ValueError(f"unknown rule {rule!r}; use any_hand, data_dominant or sheet_dominant")
    drop = listed(root, "excluded_artifacts.txt")
    if with_activity_exclusions:
        drop |= listed(root, "excluded_inactive.txt")
    keep = stats[ok & stats.signer_id.isin(present) & ~stats.clip_id.isin(drop)].clip_id
    rows = idx[idx.clip_id.isin(keep)].reset_index(drop=True)
    rows["handedness_sheet"] = rows.handedness
    rows["handedness"] = rows.signer_id.map(resolved)
    return rows


def _fingerprint(rows: pd.DataFrame, length: int, kwargs: dict) -> str:
    key = "|".join(rows.clip_id + ":" + rows.handedness) + f"|{length}|{sorted(kwargs.items())}"
    return hashlib.md5(key.encode()).hexdigest()


def load_features(variant: str = "norm", rule: str = DEFAULT_RULE, length: int = 64,
                  workers: int = 8) -> tuple[np.ndarray, pd.DataFrame]:
    """Features X (N, length, 98) and the matching metadata rows, built once and cached."""
    root = load_paths()["output_root"]
    rows = clean_rows(rule, root)
    kwargs = VARIANTS[variant]
    suffix = "" if rule == DEFAULT_RULE and length == 64 else f"_{rule}_T{length}"
    cache = root / "cache" / f"features_{variant}{suffix}.npz"
    fp = _fingerprint(rows, length, kwargs)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if "fingerprint" in z.files and str(z["fingerprint"]) == fp:
                ids = z["clip_ids"]
                return z["X"], rows.set_index("clip_id").loc[ids].reset_index()
    X, kept = build_dataset(rows, root, length=length, workers=workers, **kwargs)
    np.savez_compressed(cache, X=X, clip_ids=kept.clip_id.to_numpy().astype(str), fingerprint=np.asarray(fp))
    return X, kept


def standardize_by_signer(X: np.ndarray, signer_ids: np.ndarray | pd.Series, floor: float = 0.05) -> np.ndarray:
    """Z-score every feature over one signer's own clips and frames (mean 0, sd 1 per signer and feature).

    Removes each signer's offset and scale (seat, camera framing, body size, signing-space habits) before
    modelling. It uses only the signer's own clips, including a held-out signer's, so it is a per-signer
    adaptation and is not available for a single new clip. `floor` stops near-constant features (the shoulders)
    from blowing up.
    """
    ids = np.asarray(signer_ids)
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(ids):
        m = ids == s
        mean = X[m].mean(axis=(0, 1))
        std = np.maximum(X[m].std(axis=(0, 1)), floor)
        out[m] = (X[m] - mean) / std
    return out
