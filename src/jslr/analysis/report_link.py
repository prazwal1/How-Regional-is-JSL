"""Variation vs accuracy drop, from finished runs.

    uv run python -m jslr.analysis.report_link --model gru

Takes the newest `cv_all` and `lopo_all` runs of the model (seed 0 unless `--seed`), joins their per-word accuracy
with the DTW variation scores (`outputs/cache/variation_dtw<tag>_<all|strat>.csv`, from `jslr.analysis.run`), and
writes `outputs/figures/10_link_<model>.png` and `.csv` plus `10_link_<model>_stats.csv`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from jslr.analysis.link import accuracy_drop, link
from jslr.config import load_paths
from jslr.plotting import apply_style, save_fig


def newest_run(runs: Path, model: str, split: str, seed: int, name: str = "") -> Path:
    label = model + (f"-{name}" if name else "")
    found = sorted(d for d in runs.glob(f"*_{label}_{split}_s{seed}") if (d / "metrics.json").exists())
    if not found:
        raise FileNotFoundError(f"no finished {split} run for {label} seed {seed} in {runs}")
    return found[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = load_paths()["output_root"]
    cv, lo = (newest_run(root / "runs", a.model, s, a.seed) for s in ("cv_all", "lopo_all"))
    cvw, low = pd.read_csv(cv / "per_word.csv"), pd.read_csv(lo / "per_word.csv")
    stats, merged = [], None
    for metric in ("top1", "top5"):
        drop = accuracy_drop(cvw, low, metric)
        for strat in ("all", "strat"):
            var = pd.read_csv(root / "cache" / f"variation_dtw{a.tag}_{strat}.csv")
            for col in ("excess", "z", "score"):
                m, res = link(var, drop, col)
                stats.append({"metric": metric, "null": strat, "score": col, **res})
                if (metric, strat, col) == ("top1", "all", "excess"):
                    merged = m
    pd.DataFrame(stats).to_csv(root / "figures" / f"10_link_{a.model}_stats.csv", index=False)
    apply_style()
    main = next(s for s in stats if (s["metric"], s["null"], s["score"]) == ("top1", "all", "excess"))
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.scatter(merged.excess, merged["drop"] * 100, s=18, color="#2a78d6")
    ax.axhline(0, color="#898781", lw=1)
    ax.set_xlabel("regional variation (score minus permutation null)")
    ax.set_ylabel("top-1 drop on an unseen prefecture (points)")
    ax.set_title(f"{a.model}: rho = {main['rho']:.2f} [{main['ci_lo']:.2f}, {main['ci_hi']:.2f}], n = {main['n_words']} words")
    save_fig(fig, f"10_link_{a.model}", merged)
    plt.close(fig)
    summary = {"model": a.model, "cv_run": cv.name, "lopo_run": lo.name,
               "cv_top1": json.loads((cv / "metrics.json").read_text())["pooled"]["top1"],
               "lopo_top1": json.loads((lo / "metrics.json").read_text())["pooled"]["top1"]}
    print(summary)
    print(pd.DataFrame(stats).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
