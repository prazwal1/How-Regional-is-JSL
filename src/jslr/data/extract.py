"""Landmark extraction for the Lex clips (stored format version 2).

Our wrapper around the ideas of the pinned pipeline's step 3, changed where the Lex data needs it
(see notebook 04): all 21 points per hand with z, every second frame (about 30 fps), signers cropped
on the fly from the per-item clip (no half videos on disk), no person masking, no yaw (applied later,
in features). The preprocessing (15% border padding, contrast 1.15, brightness +8) is the pipeline's.

One task = one clip file; both signers are processed in a single pass over the video. Results are
written atomically as `<out>/landmarks/<PREFECTURE>/<clip_id>.npz`, so a rerun skips finished clips and
an interrupted run never leaves a half-written file. One row per signer crop goes to `<out>/logs/`.

    uv run python -m jslr.data.extract --limit 50 --workers 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FORMAT_VERSION = 2   # the pinned pipeline's files are version 1 (6 hand points, xy only)
BANNER_FRAC = 44 / 432
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]   # nose, shoulders, elbows, wrists (MediaPipe pose ids)
FACE_IDS = [152, 10]                      # chin, top of head (MediaPipe face mesh ids)
N_HAND = 21
PAD_RATIO, CONTRAST, BRIGHTNESS = 0.15, 1.15, 8
MAX_GAP = 3   # fill hand/pose gaps up to this many processed frames (about 100 ms at 30 fps)
SRC_MISSING, SRC_OBSERVED, SRC_INTERPOLATED = 0, 1, 2
LOG_COLUMNS = ["clip_id", "signer_id", "status", "message", "frames", "seconds", "pose_rate",
               "left_observed", "right_observed", "dominant_observed", "best_hand_observed",
               "left_interpolated", "right_interpolated", "hand_span_px"]


def crop_signer(frame: np.ndarray, side: str) -> np.ndarray:
    """Left or right half of the frame below the caption banner ('right' = odd participant)."""
    h, w = frame.shape[:2]
    top, half = round(h * BANNER_FRAC), w // 2
    return frame[top:, half:] if side == "right" else frame[top:, :half]


def prepare(crop: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad with the edge pixels and stretch contrast, as the pinned pipeline does."""
    py, px = round(crop.shape[0] * PAD_RATIO), round(crop.shape[1] * PAD_RATIO)
    padded = cv2.copyMakeBorder(crop, py, py, px, px, cv2.BORDER_REPLICATE)
    return cv2.convertScaleAbs(padded, alpha=CONTRAST, beta=BRIGHTNESS), px, py


def _pick(lms, ids: list[int], dims: int, visibility: bool = False) -> np.ndarray | None:
    """Selected landmarks as (len(ids), dims[+1]) array, or None when the part was not detected."""
    if lms is None:
        return None
    pts = lms.landmark
    cols = dims + int(visibility)
    out = np.full((len(ids), cols), np.nan, dtype=np.float32)
    for row, i in enumerate(ids):
        p = pts[i]
        vals = [p.x, p.y, p.z][:dims] if dims == 3 else [p.x, p.y]
        if visibility:
            vals.append(p.visibility)
        out[row] = vals
    return out


def _unpad(arr: np.ndarray | None, size: tuple[int, int], pad: tuple[int, int], crop: tuple[int, int]):
    """Padded-frame normalised x, y back to normalised coordinates of the unpadded crop."""
    if arr is None:
        return None
    out = arr.copy()
    out[..., 0] = (out[..., 0] * size[0] - pad[0]) / crop[0]
    out[..., 1] = (out[..., 1] * size[1] - pad[1]) / crop[1]
    return out


def _stack(seq: list[np.ndarray | None], shape: tuple[int, ...]) -> np.ndarray:
    out = np.full((len(seq), *shape), np.nan, dtype=np.float32)
    for i, a in enumerate(seq):
        if a is not None:
            out[i] = a
    return out


def fill_gaps(arr: np.ndarray, max_gap: int = MAX_GAP) -> np.ndarray:
    """Linearly fill NaN runs of at most `max_gap` frames between two observed frames, in place.

    Returns the per-frame source code (missing / observed / interpolated). Edges are never filled.
    """
    observed = ~np.isnan(arr.reshape(len(arr), -1)).any(axis=1)
    src = np.where(observed, SRC_OBSERVED, SRC_MISSING).astype(np.uint8)
    idx = np.flatnonzero(observed)
    for a, b in itertools.pairwise(idx):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            for k in range(1, gap + 1):
                w = k / (gap + 1)
                arr[a + k] = (1 - w) * arr[a] + w * arr[b]
            src[a + 1:b] = SRC_INTERPOLATED
    return src


def extract_clip(clip_path: str, sides=("left", "right"), stride: int = 2, model_complexity: int = 1) -> dict:
    """Run Holistic over both signers of one clip. Returns {side: dict of arrays}."""
    import mediapipe as mp

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    models = {s: mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=model_complexity, smooth_landmarks=True,
        refine_face_landmarks=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) for s in sides}
    acc = {s: {"pose": [], "face": [], "left": [], "right": []} for s in sides}
    frame_idx, i = [], 0
    try:
        while True:
            if i % stride:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx.append(i)
            i += 1
            for s in sides:
                crop = crop_signer(frame, s)
                ch, cw = crop.shape[:2]
                prepared, px, py = prepare(crop)
                size, pad = (prepared.shape[1], prepared.shape[0]), (px, py)
                res = models[s].process(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB))
                a = acc[s]
                a["pose"].append(_unpad(_pick(res.pose_landmarks, POSE_IDS, 3, True), size, pad, (cw, ch)))
                a["face"].append(_unpad(_pick(res.face_landmarks, FACE_IDS, 2), size, pad, (cw, ch)))
                a["left"].append(_unpad(_pick(res.left_hand_landmarks, list(range(N_HAND)), 3), size, pad, (cw, ch)))
                a["right"].append(_unpad(_pick(res.right_hand_landmarks, list(range(N_HAND)), 3), size, pad, (cw, ch)))
    finally:
        cap.release()
        for m in models.values():
            m.close()

    out = {}
    for s in sides:
        a = acc[s]
        arrs = {"pose": _stack(a["pose"], (len(POSE_IDS), 4)), "face": _stack(a["face"], (len(FACE_IDS), 2)),
                "left_hand": _stack(a["left"], (N_HAND, 3)), "right_hand": _stack(a["right"], (N_HAND, 3))}
        arrs["left_src"] = fill_gaps(arrs["left_hand"])
        arrs["right_src"] = fill_gaps(arrs["right_hand"])
        fill_gaps(arrs["pose"])
        fill_gaps(arrs["face"])
        arrs.update(frame_idx=np.asarray(frame_idx, dtype=np.int32), fps_src=np.float32(fps),
                    stride=np.int16(stride), crop_w=np.int16(cw if frame_idx else 0),
                    crop_h=np.int16(ch if frame_idx else 0), format_version=np.int16(FORMAT_VERSION))
        out[s] = arrs
    return out


def qc_row(arrs: dict, handedness: str) -> dict:
    """Detection summary of one signer crop, used for the 70% dominant-hand exclusion rule."""
    n = max(len(arrs["frame_idx"]), 1)
    obs = {h: float(np.mean(arrs[f"{h}_src"] == SRC_OBSERVED)) for h in ("left", "right")}
    interp = {h: float(np.mean(arrs[f"{h}_src"] == SRC_INTERPOLATED)) for h in ("left", "right")}
    dom = handedness if handedness in obs else "right"
    pts = arrs[f"{dom}_hand"][arrs[f"{dom}_src"] == SRC_OBSERVED]
    span = float("nan")
    if len(pts):
        w, h = float(arrs["crop_w"]), float(arrs["crop_h"])
        xy = pts[..., :2] * np.array([w, h])
        span = float(np.median(np.maximum(np.ptp(xy[..., 0], axis=1), np.ptp(xy[..., 1], axis=1))))
    return {"frames": n, "pose_rate": float(np.mean(~np.isnan(arrs["pose"][:, 0, 0]))),
            "left_observed": obs["left"], "right_observed": obs["right"], "dominant_observed": obs[dom],
            "best_hand_observed": max(obs.values()), "left_interpolated": interp["left"],
            "right_interpolated": interp["right"], "hand_span_px": span}


def out_path(root: Path, clip_id: str) -> Path:
    return root / "landmarks" / clip_id[:2] / f"{clip_id}.npz"


def is_done(path: Path) -> bool:
    """A finished file of the current format version (corrupt or old files count as not done)."""
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            return int(z["format_version"]) == FORMAT_VERSION
    except Exception:  # noqa: BLE001 - unreadable file: redo it
        return False


def save_npz(path: Path, arrs: dict, meta: dict) -> None:
    """Write atomically: temp file in the same folder, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, meta_json=np.asarray(json.dumps(meta, default=str)), **arrs)
    os.replace(tmp, path)


def process_clip(task: dict) -> list[dict]:
    """Extract both signers of one clip file and save them. Never raises; one result per signer."""
    t0 = time.time()
    rows = task["rows"]
    base = {c: "" for c in LOG_COLUMNS}
    try:
        path = Path(task["clip_path"])
        if not path.exists():
            return [{**base, "clip_id": r["clip_id"], "signer_id": r["signer_id"], "status": "missing",
                     "message": str(path)} for r in rows]
        sides = tuple(r["side"] for r in rows)
        arrs = extract_clip(str(path), sides, stride=task["stride"], model_complexity=task["complexity"])
        results = []
        for r in rows:
            a = arrs[r["side"]]
            meta = {k: r[k] for k in ("clip_id", "signer_id", "side", "handedness", "item_id", "word",
                                      "prefecture", "pair_id", "age_band", "gender")}
            meta.update(stride=task["stride"], complexity=task["complexity"], source=str(path))
            save_npz(out_path(Path(task["out"]), r["clip_id"]), a, meta)
            results.append({**base, "clip_id": r["clip_id"], "signer_id": r["signer_id"], "status": "ok",
                            "seconds": round((time.time() - t0) / len(rows), 2), **qc_row(a, r["handedness"])})
        return results
    except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run
        return [{**base, "clip_id": r["clip_id"], "signer_id": r["signer_id"], "status": "failed",
                 "message": f"{type(e).__name__}: {e}"} for r in rows]


def _limit_threads() -> None:
    """One thread per worker: OpenCV and BLAS default to all cores and would fight each other."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    cv2.setNumThreads(1)


def build_tasks(index: pd.DataFrame, out: Path, stride: int, complexity: int, overwrite: bool) -> tuple[list[dict], int]:
    """One task per clip file with the signer rows that still need extracting. Longest clips first."""
    tasks, skipped = [], 0
    for clip_path, g in index.groupby("clip_path", sort=False):
        todo = g if overwrite else g[~g.clip_id.map(lambda c: is_done(out_path(out, c)))]
        skipped += len(g) - len(todo)
        if len(todo):
            tasks.append({"clip_path": clip_path, "rows": todo.to_dict("records"), "out": str(out),
                          "stride": stride, "complexity": complexity,
                          "duration": float(g.duration_s.iloc[0]) if "duration_s" in g else 0.0})
    tasks.sort(key=lambda t: -t["duration"])
    return tasks, skipped


def run(index: pd.DataFrame, out: Path, workers: int = 8, stride: int = 2, complexity: int = 1,
        overwrite: bool = False, log_name: str = "extract_log.csv", report_every: int = 25) -> pd.DataFrame:
    """Extract every clip in `index` that is not done yet; returns the log rows of this run."""
    out = Path(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log_path = out / "logs" / log_name
    tasks, skipped = build_tasks(index, out, stride, complexity, overwrite)
    print(f"{len(index)} signer crops: {sum(len(t['rows']) for t in tasks)} to extract, {skipped} already done; "
          f"{workers} workers, stride {stride}", flush=True)
    results: list[dict] = []
    t0 = time.time()
    if not tasks:
        return pd.DataFrame(columns=LOG_COLUMNS)
    ctx = multiprocessing.get_context("spawn")   # MediaPipe state does not survive fork
    new_log = not log_path.exists() or log_path.stat().st_size == 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_limit_threads) as pool, \
            open(log_path, "a", encoding="utf-8", newline="") as log:
        if new_log:
            log.write(",".join(LOG_COLUMNS) + "\n")
        futures = {pool.submit(process_clip, t): t for t in tasks}
        for n, fut in enumerate(as_completed(futures), start=1):
            try:
                rows = fut.result()
            except Exception as e:  # noqa: BLE001 - a worker died outright
                rows = [{**{c: "" for c in LOG_COLUMNS}, "clip_id": r["clip_id"], "signer_id": r["signer_id"],
                         "status": "failed", "message": f"worker died: {type(e).__name__}: {e}"}
                        for r in futures[fut]["rows"]]
            pd.DataFrame(rows, columns=LOG_COLUMNS).to_csv(log, header=False, index=False)
            log.flush()
            results += rows
            if n % report_every == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"[{n}/{len(tasks)}] {el:.0f}s elapsed, {n / el:.2f} clips/s, "
                      f"eta {(len(tasks) - n) / (n / el) / 60:.0f} min", flush=True)
    res = pd.DataFrame(results, columns=LOG_COLUMNS)
    elapsed = time.time() - t0
    counts = {s: int((res.status == s).sum()) for s in ("ok", "failed", "missing")}
    print(f"done in {elapsed:.0f}s: ok={counts['ok']} failed={counts['failed']} missing={counts['missing']}")
    summary = {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(elapsed, 1), "workers": workers,
               "stride": stride, "complexity": complexity, "crops": len(res), **counts,
               "crops_per_hour": round(len(res) / elapsed * 3600, 1)}
    (out / "logs" / f"{Path(log_name).stem}_last_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    from jslr.config import load_paths

    ap = argparse.ArgumentParser(description="Extract Lex landmarks (format version 2).")
    ap.add_argument("--index", type=Path, help="clip_index.csv (default: outputs/index/clip_index.csv)")
    ap.add_argument("--out", type=Path, help="output root (default: outputs/)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2, help="process every n-th frame (2 = about 30 fps)")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--prefectures", nargs="*", default=[], help="only these codes, e.g. GM NR")
    ap.add_argument("--clip-list", type=Path, help="text file of clip_ids to process, one per line")
    ap.add_argument("--limit", type=int, default=0, help="at most this many clip files (0 = all)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--log-name", default="extract_log.csv")
    ap.add_argument("--report-every", type=int, default=25, help="print progress every n clip files")
    args = ap.parse_args(argv)

    out = args.out or load_paths()["output_root"]
    index = pd.read_csv(args.index or out / "index" / "clip_index.csv", dtype={"age_group": str})
    if args.prefectures:
        index = index[index.prefecture.isin([p.upper() for p in args.prefectures])]
    if args.clip_list:
        index = index[index.clip_id.isin(set(args.clip_list.read_text().split()))]
    if args.limit:
        keep = index.clip_path.drop_duplicates().head(args.limit)
        index = index[index.clip_path.isin(keep)]
    res = run(index, out, args.workers, args.stride, args.complexity, args.overwrite, args.log_name,
              args.report_every)
    return 0 if res.empty or (res.status == "ok").all() else 2


if __name__ == "__main__":
    raise SystemExit(main())
