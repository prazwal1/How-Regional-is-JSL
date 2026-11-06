"""Seeds, signer-level bootstraps and the Gunma-excluded link, from saved `predictions.csv` files.

    uv run python -m jslr.analysis.robustness

Uses every finished `cv_all` and `lopo_all` run with a `predictions.csv` (seeds 0 to 2). Writes
`outputs/figures/11_robustness_*.csv` (aggregates only, no per-signer rows). Predictions are per signer: local only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from jslr.config import load_paths
from jslr.plotting import PREF_NAMES, PREF_ORDER, apply_style, save_fig

MODELS = ("gru", "transformer")


def load_runs(runs, model: str, split: str) -> dict[int, pd.DataFrame]:
    out = {}
    for d in sorted(runs.glob(f"*_{model}_{split}_s*")):
        if (d / "metrics.json").exists() and (d / "predictions.csv").exists():
            out[int(d.name.rsplit("_s", 1)[1])] = pd.read_csv(d / "predictions.csv")  # newest per seed wins
    return out


def correct(p: pd.DataFrame, k: int = 1) -> np.ndarray:
    return (p.rank_of_true.to_numpy() <= k).astype(float)


def paired(cv: pd.DataFrame, lo: pd.DataFrame) -> pd.DataFrame:
    m = cv.merge(lo, on="clip_id", suffixes=("_cv", "_lo"))
    return pd.DataFrame({"clip_id": m.clip_id, "signer_id": m.signer_id_cv, "prefecture": m.prefecture_cv,
                         "item_id": m.item_id_cv, "cv1": correct(cv.set_index("clip_id").loc[m.clip_id].reset_index()),
                         "lo1": correct(lo.set_index("clip_id").loc[m.clip_id].reset_index()),
                         "cv5": correct(cv.set_index("clip_id").loc[m.clip_id].reset_index(), 5),
                         "lo5": correct(lo.set_index("clip_id").loc[m.clip_id].reset_index(), 5)})


def signer_bootstrap(d: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `col` per clip with a 95% interval from resampling signers."""
    g = d.groupby("signer_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(g), size=(n_boot, len(g)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(b, [2.5, 97.5])


def drop_boot(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    d = d.assign(dr=d.cv1 - d.lo1)
    return signer_bootstrap(d, "dr", n_boot, seed)


def word_link(d: pd.DataFrame, var: pd.DataFrame, col: str = "excess") -> tuple[float, float, int]:
    w = d.assign(dr=d.cv1 - d.lo1).groupby("item_id").dr.mean().rename("drop").reset_index()
    m = var[["item_id", col]].merge(w, on="item_id")
    rho, p = spearmanr(m[col], m["drop"])
    return float(rho), float(p), len(m)


def drop_figure(boot: pd.DataFrame) -> None:
    """Drop from CV to LOPO per held-out prefecture, both models, with signer-bootstrap intervals."""
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = {"gru": "#2a78d6", "transformer": "#eb6834"}
    for k, model in enumerate(MODELS):
        b = boot[boot.model == model].set_index("group").reindex(["all", *PREF_ORDER])
        x = np.arange(len(b)) + (k - 0.5) * 0.28
        ax.errorbar(x, b["drop"] * 100, yerr=[(b["drop"] - b.ci_lo) * 100, (b.ci_hi - b["drop"]) * 100],
                    fmt="o", ms=5, lw=1.4, color=colors[model], label=model)
    ax.axhline(0, color="#898781", lw=1)
    ax.set_xticks(range(8), ["All", *(PREF_NAMES[p] for p in PREF_ORDER)], rotation=30)
    ax.set_ylabel("top-1 drop on an unseen prefecture (points)")
    ax.set_title("Cost of an unseen prefecture, mean of 3 seeds")
    ax.legend()
    save_fig(fig, "11_robustness_drop", boot)
    plt.close(fig)


def link_figure(merged: pd.DataFrame, model: str, rho: float, p: float) -> None:
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.scatter(merged.excess, merged["drop"] * 100, s=18, color="#2a78d6")
    ax.axhline(0, color="#898781", lw=1)
    ax.set_xlabel("regional variation (score minus permutation null)")
    ax.set_ylabel("top-1 drop on an unseen prefecture (points)")
    ax.set_title(f"{model}, mean of 3 seeds: rho = {rho:.2f}, n = {len(merged)} words")
    save_fig(fig, f"11_link_{model}_3seeds", merged)
    plt.close(fig)


def main() -> None:
    root = load_paths()["output_root"]
    runs, fig = root / "runs", root / "figures"
    var = pd.read_csv(root / "cache" / "variation_dtw_all.csv")
    seeds_rows, link_rows, boot_rows = [], [], []
    for model in MODELS:
        cvs, los = load_runs(runs, model, "cv_all"), load_runs(runs, model, "lopo_all")
        common = sorted(set(cvs) & set(los))
        pairs = {s: paired(cvs[s], los[s]) for s in common}
        for s, d in pairs.items():
            r = {"model": model, "seed": s, "cv_top1": d.cv1.mean(), "lopo_top1": d.lo1.mean(),
                 "cv_top5": d.cv5.mean(), "lopo_top5": d.lo5.mean()}
            r["drop_top1"] = r["cv_top1"] - r["lopo_top1"]
            seeds_rows.append(r)
            for label, sub in (("all", d), ("without_GM", d[d.prefecture != "GM"])):
                rho, p, n = word_link(sub, var)
                link_rows.append({"model": model, "seed": s, "clips": label, "rho": rho, "p": p, "n_words": n})
        # seed-averaged per-clip correctness, then bootstrap over signers
        avg = pairs[common[0]].copy()
        for c in ("cv1", "lo1"):
            avg[c] = np.mean([pairs[s].set_index("clip_id").loc[avg.clip_id, c].to_numpy() for s in common], axis=0)
        m, lo_, hi = drop_boot(avg)
        boot_rows.append({"model": model, "group": "all", "n_signers": avg.signer_id.nunique(), "drop": m,
                          "ci_lo": lo_, "ci_hi": hi})
        for pref, sub in avg.groupby("prefecture"):
            m, lo_, hi = drop_boot(sub)
            boot_rows.append({"model": model, "group": pref, "n_signers": sub.signer_id.nunique(), "drop": m,
                              "ci_lo": lo_, "ci_hi": hi})
        for label, sub in (("all", avg), ("without_GM", avg[avg.prefecture != "GM"])):
            rho, p, n = word_link(sub, var)
            link_rows.append({"model": model, "seed": "mean of seeds", "clips": label, "rho": rho, "p": p, "n_words": n})
            if label == "all":
                w = sub.assign(dr=sub.cv1 - sub.lo1).groupby("item_id").dr.mean().rename("drop").reset_index()
                link_figure(var[["item_id", "excess"]].merge(w, on="item_id"), model, rho, p)
    seeds = pd.DataFrame(seeds_rows)
    summ = seeds.groupby("model")[["cv_top1", "lopo_top1", "cv_top5", "lopo_top5", "drop_top1"]].agg(["mean", "std"])
    seeds.to_csv(fig / "11_robustness_seeds.csv", index=False)
    summ.to_csv(fig / "11_robustness_seed_summary.csv")
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(fig / "11_robustness_drop_bootstrap.csv", index=False)
    drop_figure(boot)
    pd.DataFrame(link_rows).to_csv(fig / "11_robustness_link.csv", index=False)
    pd.set_option("display.width", 200)
    print(seeds.round(4).to_string(index=False))
    print((summ * 100).round(2).to_string())
    print(pd.DataFrame(boot_rows).round(4).to_string(index=False))
    print(pd.DataFrame(link_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
