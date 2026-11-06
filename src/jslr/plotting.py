"""Shared figure style for notebooks and the presentation.

Palette: first 7 categorical slots of the validated default palette (light surface #fcfcfb,
all adjacent pairs pass the CVD and normal-vision checks). Slots are bound to prefectures in
the manual's order, so a prefecture keeps its colour in every figure. Three slots are below 3:1
contrast, so figures always add direct labels or numbers and never rely on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from jslr.config import REPO_ROOT

FIG_DIR = REPO_ROOT / "outputs" / "figures"

PREF_ORDER = ["GM", "NR", "NS", "FO", "IS", "TY", "IK"]
PREF_NAMES = {"GM": "Gunma", "NR": "Nara", "NS": "Nagasaki", "FO": "Fukuoka",
              "IS": "Ishikawa", "TY": "Toyama", "IK": "Ibaraki"}
PREF_COLORS = dict(zip(PREF_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                    "#e87ba4", "#008300", "#6250d6"]))
GENDER_COLORS = {"F": "#eb6834", "M": "#2a78d6"}

INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SURFACE = "#fcfcfb"

# Single-hue sequential ramp (blue 100 -> 700) for magnitudes such as counts.
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "jslr_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def apply_style() -> None:
    """Thin marks, recessive grid, no top/right spines, text in ink not series colour."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": 110, "savefig.dpi": 200,
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    })


def save_fig(fig: plt.Figure, name: str, data: pd.DataFrame | None = None) -> Path:
    """Save PNG (and the numbers behind it as CSV) to outputs/figures/<name>.*."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    if data is not None:
        data.to_csv(FIG_DIR / f"{name}.csv", index=True)
    return path
