"""Smoke test of the pinned nii-jsl-corpus-pipelines on a few Lex clips (steps 3 and 4 only).

1. Crop both signers of 9 clips (4 prefectures, taken from the hand dry-run sample) with ffmpeg
   and write the clip index the pipeline expects.
2. Run their step 3 (landmarks, no person mask) and step 4 (signing-space regions), timed.
3. Write small summaries to outputs/cache/ so notebook 04 can run without the raw outputs.

The raw run lives in outputs/pipeline_test/ and can be deleted; rerun this script to recreate it.
Needs outputs/cache/lex_clips.csv and hand_dry_run.csv (notebooks 02 and 03). About 3 minutes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pandas as pd

from jslr.config import REPO_ROOT, load_signers
from jslr.data.pipeline_compare import summarize_run

PIPE = REPO_ROOT / "third_party" / "nii-jsl-corpus-pipelines" / "signing-space-analysis-pipeline"
OUT = REPO_ROOT / "outputs" / "pipeline_test"
CACHE = REPO_ROOT / "outputs" / "cache"
BANNER, W, H = 44, 768, 432   # caption banner height and clip size (px)
WORKERS = 4


def build_test_input() -> pd.DataFrame:
    """Crop signer halves below the banner and write clips/clip_index.csv."""
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(CACHE / "lex_clips.csv")
    signers = load_signers().set_index("signer_id")
    dry = pd.read_csv(CACHE / "hand_dry_run.csv").drop_duplicates("clip_path")
    sample = dry.merge(clips[["clip_path", "prefecture", "pair_id", "item_id", "right_signer", "left_signer"]],
                       on="clip_path")
    picks = pd.concat([sample[sample.prefecture == p].head(2) for p in ["GM", "NS", "TY", "IK"]])
    noisy = clips[(clips.pair_id == "TY_05-06") & (clips.item_id == 53)]   # noisiest dry-run crop
    picks = pd.concat([picks, noisy]).drop_duplicates("clip_path")
    rows = []
    for r in picks.itertuples():
        for side, sid in (("left", r.left_signer), ("right", r.right_signer)):
            clip_id = f"{r.pair_id}_Lex_{r.item_id:03d}_{side}"
            dst = OUT / "clips" / f"{clip_id}.mp4"
            x = 0 if side == "left" else W // 2
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", r.clip_path, "-an",
                            "-vf", f"crop={W // 2}:{H - BANNER}:{x}:{BANNER}",
                            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", str(dst)], check=True)
            rows.append({"clip_id": clip_id, "clip_path": str(dst), "side": side, "keyword": "LEX", "region_code": "",
                             "signer_id": sid, "handedness": "right", "age_group": str(int(signers.loc[sid].age_decade)),
                             "item_id": r.item_id, "prefecture": r.prefecture})
    index = pd.DataFrame(rows)
    index.to_csv(OUT / "clips" / "clip_index.csv", index=False, encoding="utf-8-sig")
    return index


def run_step(script: str, *args: str) -> float:
    """Run one pipeline step in a subprocess; returns elapsed seconds."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    t = time.time()
    subprocess.run([sys.executable, str(PIPE / script), str(OUT), *args], check=True, env=env,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.time() - t


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    index = build_test_input()
    t3 = run_step("step3_extract_landmarks.py", "--no-person-mask", "--workers", str(WORKERS), "--overwrite")
    t4 = run_step("step4_region_counts.py", "--overwrite")
    stats, shares = summarize_run(OUT)
    stats.to_csv(CACHE / "pipeline_test_clips.csv", index=False)
    shares.to_csv(CACHE / "pipeline_test_regions.csv", index=False)
    pipe_commit = (PIPE.parent / "PINNED.md").read_text(encoding="utf-8").split("Commit: ")[1].split()[0]
    (CACHE / "pipeline_test_timing.json").write_text(json.dumps({
        "pipeline_commit": pipe_commit, "crops": len(index), "workers": WORKERS,
        "step3_seconds": round(t3, 1), "step4_seconds": round(t4, 1),
        "mean_frames_per_crop": float(stats.frames.mean()), "fps": 60}, indent=2), encoding="utf-8")
    print(f"{len(index)} crops; step3 {t3:.0f}s with {WORKERS} workers, step4 {t4:.0f}s")


if __name__ == "__main__":
    main()
