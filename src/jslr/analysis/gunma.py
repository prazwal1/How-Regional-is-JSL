"""Why does Gunma lose so much on an unseen prefecture: recording setup, or signing?

    uv run python -m jslr.analysis.gunma

1. Drop (CV minus LOPO top-1) per prefecture for the baseline Transformer and for variants that remove a setup
   effect: per-signer feature standardization (`sigstd`), idle time before and after the sign cut off (`trim`),
   and the any_hand data rule (`anyhand`). Intervals bootstrap signers. If Gunma's drop shrinks a lot when a setup
   effect is removed, the setup was the cause; if not, signing.
2. Is Gunma's loss concentrated on the high-variation words? Per word, the Gunma-only drop against the variation
   score (Spearman), and the Gunma drop in the top and bottom quartile of variation words, against other prefectures.

Writes `outputs/figures/14_gunma_*.csv` (aggregates only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from jslr.analysis.robustness import MODELS, drop_boot, load_runs, paired
from jslr.config import load_paths

VARIANTS = {"transformer": "baseline", "transformer-sigstd": "per-signer standardization",
            "transformer-trim": "idle time trimmed", "transformer-anyhand": "any_hand rule"}


def drop_by_prefecture(runs, label: str, seed: int = 0) -> pd.DataFrame:
    cv, lo = load_runs(runs, label, "cv_all").get(seed), load_runs(runs, label, "lopo_all").get(seed)
    if cv is None or lo is None:
        return pd.DataFrame()
    d = paired(cv, lo)
    rows = []
    for group, sub in [("all", d), *d.groupby("prefecture")]:
        m, lo_, hi = drop_boot(sub)
        rows.append({"variant": VARIANTS.get(label, label), "group": group, "n_signers": sub.signer_id.nunique(),
                     "cv_top1": sub.cv1.mean(), "lopo_top1": sub.lo1.mean(), "drop": m, "ci_lo": lo_, "ci_hi": hi})
    return pd.DataFrame(rows)


def concentration(runs, var: pd.DataFrame) -> pd.DataFrame:
    """Gunma-only and other-prefecture drop against the variation score, per model (mean over seeds)."""
    rows = []
    q_hi, q_lo = var.excess.quantile(0.75), var.excess.quantile(0.25)
    for model in MODELS:
        cvs, los = load_runs(runs, model, "cv_all"), load_runs(runs, model, "lopo_all")
        common = sorted(set(cvs) & set(los))
        if not common:
            continue
        ds = [paired(cvs[s], los[s]) for s in common]
        d = ds[0].copy()
        for c in ("cv1", "lo1"):
            d[c] = np.mean([x.set_index("clip_id").loc[d.clip_id, c].to_numpy() for x in ds], axis=0)
        d = d.merge(var[["item_id", "excess"]], on="item_id")
        for label, sub in (("Gunma", d[d.prefecture == "GM"]), ("other prefectures", d[d.prefecture != "GM"])):
            per_word = sub.assign(dr=sub.cv1 - sub.lo1).groupby("item_id").agg(dr=("dr", "mean"), excess=("excess", "first"))
            rho, p = spearmanr(per_word.excess, per_word.dr)
            hi, lo = sub[sub.excess >= q_hi], sub[sub.excess <= q_lo]
            rows.append({"model": model, "group": label, "rho_variation_vs_drop": rho, "p": p,
                         "drop_top_quartile_words": float((hi.cv1 - hi.lo1).mean()),
                         "drop_bottom_quartile_words": float((lo.cv1 - lo.lo1).mean()), "n_words": len(per_word)})
    return pd.DataFrame(rows)


def main() -> None:
    root = load_paths()["output_root"]
    runs, fig = root / "runs", root / "figures"
    table = pd.concat([drop_by_prefecture(runs, label) for label in VARIANTS], ignore_index=True)
    table.to_csv(fig / "14_gunma_drop_by_prefecture.csv", index=False)
    var = pd.read_csv(root / "cache" / "variation_dtw_all.csv")
    conc = concentration(runs, var)
    conc.to_csv(fig / "14_gunma_by_variation.csv", index=False)
    pd.set_option("display.width", 200)
    wide = table.pivot(index="group", columns="variant", values="drop") * 100
    print(wide.round(1).to_string())
    print(conc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
