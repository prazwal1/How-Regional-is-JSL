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


DARK_BG, DARK_INK, DARK_MUTED, DARK_GRID = "#16212E", "#E6EDF3", "#8FA1B3", "#2B3A4C"
DARK_MAP = {"#2a78d6": "#1FA595", "#eb6834": "#D9772B"}   # slide colours: teal and orange


def _mapped(color) -> str | None:
    """The dark-theme colour for a light-theme colour, or None when it should be kept."""
    try:
        return DARK_MAP.get(mpl.colors.to_hex(color).lower())
    except (ValueError, TypeError):
        return None


def _recolor_rgba(arr) -> list | None:
    """Recoloured RGBA rows for a collection's colour array, or None if nothing maps."""
    if arr is None or len(arr) == 0:
        return None
    out, changed = [], False
    for c in arr:
        m = _mapped(c)
        out.append(mpl.colors.to_rgba(m, c[3]) if m else tuple(c))
        changed |= m is not None
    return out if changed else None


def to_dark(fig: plt.Figure) -> None:
    """Recolour a finished figure in place for dark slides: background, text, grid, and the two slide colours."""
    fig.set_facecolor(DARK_BG)
    for t in fig.findobj(mpl.text.Text):
        t.set_color(DARK_INK)
    for ax in fig.axes:
        ax.set_facecolor(DARK_BG)
        for sp in ax.spines.values():
            sp.set_color(DARK_GRID)
        ax.tick_params(colors=DARK_MUTED)
        ax.grid(True, color=DARK_GRID, linewidth=0.8)
        for line in ax.get_lines():
            m = _mapped(line.get_color())
            if m:
                line.set_color(m)
            m = _mapped(line.get_markerfacecolor())
            if m:
                line.set_markerfacecolor(m)
                line.set_markeredgecolor(m)
        for coll in ax.collections:
            fc, ec = _recolor_rgba(coll.get_facecolor()), _recolor_rgba(coll.get_edgecolor())
            if fc:
                coll.set_facecolor(fc)
            if ec:
                coll.set_edgecolor(ec)
        for patch in ax.patches:
            m = _mapped(patch.get_facecolor())
            if m:
                patch.set_facecolor(m)
        leg = ax.get_legend()
        if leg:
            for t in leg.get_texts():
                t.set_color(DARK_INK)


def save_dark(fig: plt.Figure, path: Path, **kw) -> Path:
    """Write the dark-theme twin `<name>_dark.png` of a figure already saved at `path` (recolours `fig` in place)."""
    to_dark(fig)
    dark = path.with_name(path.stem + "_dark.png")
    fig.savefig(dark, facecolor=DARK_BG, **kw)
    return dark


def save_fig(fig: plt.Figure, name: str, data: pd.DataFrame | None = None) -> Path:
    """Save PNG, its dark-theme twin `_dark.png` (for slides) and the numbers behind it as CSV to outputs/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    if data is not None:
        data.to_csv(FIG_DIR / f"{name}.csv", index=True)
    save_dark(fig, path, bbox_inches="tight")
    return path
