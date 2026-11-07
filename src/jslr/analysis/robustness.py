"""Seeds, signer-level bootstraps and the link tests, from saved `predictions.csv` files.

    uv run python -m jslr.analysis.robustness

Uses every finished `cv_all` and `lopo_all` run of gru, transformer and conformer (plain names, so the
sensitivity runs with `--name` are not mixed in) that has a `predictions.csv`, for seeds 0 to 2. Writes
`outputs/figures/11_*` and `13_*` (aggregates only, no per-signer rows). Predictions are per signer: local only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from jslr.analysis import link_bootstrap as LB
from jslr.config import load_paths
from jslr.plotting import PREF_NAMES, PREF_ORDER, apply_style, save_fig

MODELS = ("gru", "transformer", "conformer")
COLORS = {"gru": "#2a78d6", "transformer": "#eb6834", "conformer": "#1baf7a"}


def load_runs(runs, label: str, split: str) -> dict[int, pd.DataFrame]:
    """Newest finished run per seed for `label` (model name plus optional `-name`) and split."""
    out = {}
    for d in sorted(runs.glob(f"*_{label}_{split}_s*")):
        if (d / "metrics.json").exists() and (d / "predictions.csv").exists():
            out[int(d.name.rsplit("_s", 1)[1])] = pd.read_csv(d / "predictions.csv")
    return out


def paired(cv: pd.DataFrame, lo: pd.DataFrame) -> pd.DataFrame:
    """One row per clip tested in both runs: top-1 and top-5 correctness under CV and LOPO."""
    m = cv[["clip_id", "signer_id", "prefecture", "item_id", "rank_of_true"]].merge(
        lo[["clip_id", "rank_of_true"]], on="clip_id", suffixes=("_cv", "_lo"))
    return pd.DataFrame({"clip_id": m.clip_id, "signer_id": m.signer_id, "prefecture": m.prefecture,
                         "item_id": m.item_id, "cv1": (m.rank_of_true_cv <= 1).astype(float),
                         "lo1": (m.rank_of_true_lo <= 1).astype(float),
                         "cv5": (m.rank_of_true_cv <= 5).astype(float), "lo5": (m.rank_of_true_lo <= 5).astype(float)})


def signer_bootstrap(d: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `col` per clip with a 95% interval from resampling signers."""
    g = d.groupby("signer_id")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(len(g), size=(n_boot, len(g)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(b, [2.5, 97.5])


def drop_boot(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    return signer_bootstrap(d.assign(dr=d.cv1 - d.lo1), "dr", n_boot, seed)


def word_drop(d: pd.DataFrame) -> pd.Series:
    return d.assign(dr=d.cv1 - d.lo1).groupby("item_id").dr.mean().rename("drop")


def word_link(d: pd.DataFrame, var: pd.DataFrame, col: str = "excess") -> tuple[float, float, int]:
    m = var[["item_id", col]].merge(word_drop(d).reset_index(), on="item_id")
    rho, p = spearmanr(m[col], m["drop"])
    return float(rho), float(p), len(m)


def diff_matrix(d: pd.DataFrame, signers: list[str], items: list[int]) -> np.ndarray:
    """(signers, words) matrix of mean (CV - LOPO) correctness, NaN where the clip does not exist."""
    t = d.assign(dr=d.cv1 - d.lo1).pivot_table(index="signer_id", columns="item_id", values="dr")
    return t.reindex(index=signers, columns=items).to_numpy()


def drop_figure(boot: pd.DataFrame) -> None:
    """Drop from CV to LOPO per held-out prefecture, all models, with signer-bootstrap intervals."""
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    models = [m for m in MODELS if m in set(boot.model)]
    for k, model in enumerate(models):
        b = boot[boot.model == model].set_index("group").reindex(["all", *PREF_ORDER])
        x = np.arange(len(b)) + (k - (len(models) - 1) / 2) * 0.24
        ax.errorbar(x, b["drop"] * 100, yerr=[(b["drop"] - b.ci_lo) * 100, (b.ci_hi - b["drop"]) * 100],
                    fmt="o", ms=5, lw=1.4, color=COLORS[model], label=model)
    ax.axhline(0, color="#898781", lw=1)
    ax.set_xticks(range(8), ["All", *(PREF_NAMES[p] for p in PREF_ORDER)], rotation=30)
    ax.set_ylabel("top-1 drop on an unseen prefecture (points)")
    ax.set_title("Cost of an unseen prefecture, mean of 3 seeds")
    ax.legend()
    save_fig(fig, "11_robustness_drop", boot)
    plt.close(fig)


def link_figure(merged: pd.DataFrame, model: str, rho: float) -> None:
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.scatter(merged.excess, merged["drop"] * 100, s=18, color=COLORS[model])
    ax.axhline(0, color="#898781", lw=1)
    ax.set_xlabel("regional variation (score minus permutation null)")
    ax.set_ylabel("top-1 drop on an unseen prefecture (points)")
    ax.set_title(f"{model}, mean of 3 seeds: rho = {rho:.2f}, n = {len(merged)} words")
    save_fig(fig, f"11_link_{model}_3seeds", merged)
    plt.close(fig)


def main() -> None:
    from jslr.analysis.run import matrices

    root = load_paths()["output_root"]
    runs, fig = root / "runs", root / "figures"
    variations = {"full": pd.read_csv(root / "cache" / "variation_dtw_all.csv")}
    if (root / "cache" / "variation_dtw_domhand_all.csv").exists():
        variations["domhand"] = pd.read_csv(root / "cache" / "variation_dtw_domhand_all.csv")
    seeds_rows, link_rows, boot_rows = [], [], []
    diffs, avg_by_model = {}, {}
    for model in MODELS:
        cvs, los = load_runs(runs, model, "cv_all"), load_runs(runs, model, "lopo_all")
        common = sorted(set(cvs) & set(los))
        if not common:
            continue
        pairs = {s: paired(cvs[s], los[s]) for s in common}
        for s, d in pairs.items():
            r = {"model": model, "seed": s, "cv_top1": d.cv1.mean(), "lopo_top1": d.lo1.mean(),
                 "cv_top5": d.cv5.mean(), "lopo_top5": d.lo5.mean()}
            seeds_rows.append({**r, "drop_top1": r["cv_top1"] - r["lopo_top1"]})
            for vname, var in variations.items():
                for label, sub in (("all", d), ("without_GM", d[d.prefecture != "GM"])):
                    rho, p, n = word_link(sub, var)
                    link_rows.append({"model": model, "variation": vname, "seed": s, "clips": label,
                                      "rho": rho, "p": p, "n_words": n})
        avg = pairs[common[0]].copy()
        for c in ("cv1", "lo1"):
            avg[c] = np.mean([pairs[s].set_index("clip_id").loc[avg.clip_id, c].to_numpy() for s in common], axis=0)
        avg_by_model[model] = avg
        for group, sub in [("all", avg), *avg.groupby("prefecture")]:
            m, lo_, hi = drop_boot(sub)
            boot_rows.append({"model": model, "group": group, "n_signers": sub.signer_id.nunique(), "drop": m,
                              "ci_lo": lo_, "ci_hi": hi})
        for vname, var in variations.items():
            for label, sub in (("all", avg), ("without_GM", avg[avg.prefecture != "GM"])):
                rho, p, n = word_link(sub, var)
                link_rows.append({"model": model, "variation": vname, "seed": "mean of seeds", "clips": label,
                                  "rho": rho, "p": p, "n_words": n})
        full = variations["full"]
        merged = full[["item_id", "excess"]].merge(word_drop(avg).reset_index(), on="item_id")
        link_figure(merged, model, word_link(avg, full)[0])
        diffs.update({(model, s): d for s, d in pairs.items()})

    seeds = pd.DataFrame(seeds_rows)
    summ = seeds.groupby("model")[["cv_top1", "lopo_top1", "cv_top5", "lopo_top5", "drop_top1"]].agg(["mean", "std"])
    seeds.to_csv(fig / "11_robustness_seeds.csv", index=False)
    summ.to_csv(fig / "11_robustness_seed_summary.csv")
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(fig / "11_robustness_drop_bootstrap.csv", index=False)
    drop_figure(boot)
    pd.DataFrame(link_rows).to_csv(fig / "11_robustness_link.csv", index=False)

    # signer-level bootstrap of the link, for each variation version
    some = next(iter(diffs.values()))
    signers = sorted(some.signer_id.unique())
    items = sorted(variations["full"].item_id)
    signer_pref = np.array([some.set_index("signer_id").loc[s, "prefecture"].iloc[0] for s in signers])
    diff_mats = {k: diff_matrix(d, signers, items) for k, d in diffs.items()}
    structs, nulls = {}, {}
    for vname, feats in (("full", ["pose", "dominant_hand", "other_hand"]), ("domhand", ["dominant_hand"])):
        if vname not in variations:
            continue
        mats = matrices("norm_smooth", feats)
        structs[vname] = LB.word_structures(mats, signers)
        v = variations[vname].set_index("item_id").loc[items]
        nulls[vname] = v.null_mean.to_numpy()
    out = LB.signer_bootstrap(diff_mats, signer_pref, structs, nulls, items)
    out.to_csv(fig / "13_link_signer_bootstrap.csv", index=False)
    pd.set_option("display.width", 220)
    print(seeds.round(4).to_string(index=False))
    print((summ * 100).round(2).to_string())
    print(boot.round(4).to_string(index=False))
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
