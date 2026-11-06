"""Index the Lex clips: one row per (pair, item) video file, with optional video metadata.

Layout on disk (JSL-Lexicon_video):
    <NN_Prefecture>/<PAIR>/<PAIR>_Lex_<item>.mp4     per-item clips, both signers in one frame
    <NN_Prefecture>/undivided/<PAIR>_Lex.mp4         whole 100-item session (not indexed here)
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

# `GM_05-06_Lex_0100.mp4` exists on disk (typo for item 100), so accept 3 or 4 digits.
CLIP_RE = re.compile(r"^([A-Z]{2})_(\d{2})-(\d{2})_Lex_(\d{3,4})\.mp4$")

# Items missing from the corpus release (manual, footnote 2).
KNOWN_MISSING = {("NR_01-02", 67), ("NR_01-02", 69), ("NR_01-02", 75), ("NR_09-10", 87)}


def parse_clip_name(name: str) -> dict | None:
    """Split a clip filename into prefecture, pair, participant numbers and item. None if no match."""
    m = CLIP_RE.match(name)
    if m is None:
        return None
    pref, p1, p2, item = m.groups()
    return {
        "prefecture": pref,
        "pair_id": f"{pref}_{p1}-{p2}",
        "right_signer": f"{pref}_{p1}",   # odd participant sits on the right of the frame
        "left_signer": f"{pref}_{p2}",
        "item_id": int(item),
        "nonstandard_name": len(item) != 3,
    }


def scan_lex_clips(root: Path) -> pd.DataFrame:
    """List all per-item Lex clips under `root` (the `undivided/` session videos are skipped)."""
    rows = []
    for path in sorted(root.glob("*/*/*.mp4")):
        if path.parent.name == "undivided":
            continue
        info = parse_clip_name(path.name)
        if info is None:
            raise ValueError(f"Unrecognised Lex filename: {path}")
        rows.append({**info, "clip_path": str(path), "size_mb": path.stat().st_size / 1e6})
    return pd.DataFrame(rows)


def _probe_one(path: str) -> tuple[float, float, float, float]:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return 0.0, 0.0, 0.0, 0.0
        return cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), \
            cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()


def probe_clips(clips: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Add width, height, fps, n_frames, duration_s read from the video headers (no decoding)."""
    with ThreadPoolExecutor(workers) as ex:
        meta = list(ex.map(_probe_one, clips.clip_path))
    out = clips.copy()
    out[["width", "height", "fps", "n_frames"]] = meta
    out["duration_s"] = out.n_frames / out.fps.where(out.fps > 0)
    return out


def missing_items(clips: pd.DataFrame) -> list[tuple[str, int]]:
    """(pair, item) combinations with no file, across all pairs found on disk."""
    have = set(zip(clips.pair_id, clips.item_id))
    return sorted((p, i) for p in clips.pair_id.unique() for i in range(1, 101) if (p, i) not in have)


def build_clip_index(clips: pd.DataFrame, signers: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Two rows per clip (left and right signer), with the columns the pinned pipeline's step 3
    expects (`clip_id, clip_path, side, keyword, region_code, signer_id, handedness, age_group`)
    plus ours (item, word, category, prefecture, pair, age band, gender, clip timing).
    """
    meta = signers.set_index("signer_id")
    rows = []
    for side, col in (("right", "right_signer"), ("left", "left_signer")):
        part = clips.assign(side=side, signer_id=clips[col])
        rows.append(part)
    idx = pd.concat(rows, ignore_index=True)
    idx["clip_id"] = (idx.pair_id + "_Lex_" + idx.item_id.astype(int).map("{:03d}".format) + "_" + idx.side)
    idx["keyword"], idx["region_code"] = "LEX", ""
    idx["handedness"] = idx.signer_id.map(meta.handedness)
    idx["age_group"] = idx.signer_id.map(meta.age_decade).astype("Int64").astype(str)
    idx["age_band"] = idx.signer_id.map(meta.age_band)
    idx["gender"] = idx.signer_id.map(meta.gender)
    idx = idx.merge(items[["item_id", "word", "category"]], on="item_id", how="left")
    cols = ["clip_id", "clip_path", "side", "keyword", "region_code", "signer_id", "handedness", "age_group",
            "item_id", "word", "category", "prefecture", "pair_id", "age_band", "gender",
            "duration_s", "fps", "n_frames"]
    return idx[cols].sort_values(["pair_id", "item_id", "side"]).reset_index(drop=True)


def check_clip_index(index: pd.DataFrame, n_clips: int) -> dict[str, bool]:
    """Acceptance checks from the project plan; all values should be True."""
    gaps = {(p, i) for p, i in KNOWN_MISSING}
    present = set(zip(index.pair_id, index.item_id))
    return {
        "two rows per clip": len(index) == 2 * n_clips,
        "clip_id unique": index.clip_id.is_unique,
        "known Nara gaps absent": not (gaps & present),
        "every signer has metadata": bool(index[["handedness", "age_group", "gender"]].notna().all().all()),
        "122 signers": index.signer_id.nunique() == 122,
        "side matches seat (odd participant = right)": bool(
            (index.signer_id.str[-2:].astype(int) % 2 == (index.side == "right").astype(int)).all()),
    }


def main() -> None:
    """Write outputs/index/clip_index.csv from the cached clip table (notebook 02) and check it."""
    from jslr.config import load_items, load_paths, load_signers

    out = load_paths()["output_root"]
    cache = out / "cache" / "lex_clips.csv"
    clips = pd.read_csv(cache) if cache.exists() else probe_clips(scan_lex_clips(load_paths()["lex_video_root"]))
    index = build_clip_index(clips, load_signers(), load_items())
    dest = out / "index" / "clip_index.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(dest, index=False, encoding="utf-8-sig")
    checks = check_clip_index(index, len(clips))
    print(f"{len(index)} rows -> {dest}")
    for name, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()