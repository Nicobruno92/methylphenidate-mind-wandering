"""
Plotting utilities for the EEG markers analysis pipeline.

Provides create_raincloud_plot and save_figure with the same interface and
visual style as Analysis/05_behavioral/utils/plotting.py.
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import ptitprince as pt

from .config import DPI, TREATMENT_PALETTE

# ── Defaults (mirrors behavioral/config.yaml) ────────────────────────────────

_DEFAULT_FIGSIZE: Tuple[int, int] = (12, 8)

_RAINCLOUD: Dict = {
    "bw": 0.5,
    "width_viol": 0.6,
    "alpha": 0.65,
    "dodge": True,
    "pointplot": True,
    "move": 0.2,
}


# =============================================================================
# Public functions
# =============================================================================

def save_figure(fig: plt.Figure, path: str) -> None:
    """Save a matplotlib figure as PNG and SVG.

    Parameters
    ----------
    fig:
        Figure to save.
    path:
        Base file path (any extension is stripped before adding .png / .svg).
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    base = path.rsplit(".", 1)[0] if "." in os.path.basename(path) else path
    fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")


def create_raincloud_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
    title: str,
    ylabel: str,
    xlabel: str = "",
    palette: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    significance: Optional[Dict[str, float]] = None,
    connect_subjects: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """Create a standardized raincloud plot.

    Parameters
    ----------
    data:
        Plotting dataframe.
    x:
        Categorical variable for the x-axis.
    y:
        Continuous variable for the y-axis.
    hue:
        Grouping variable (e.g. ``"treatment"``). Pass ``None`` for no grouping.
    title:
        Plot title.
    ylabel:
        Y-axis label.
    xlabel:
        X-axis label.
    palette:
        Color list. Defaults to a single purple or the treatment palette.
    ax:
        Existing axes. If None, a new figure is created.
    figsize:
        Figure size. Defaults to (12, 8).
    save_path:
        Base path to save PNG + SVG. Extension is stripped if present.
    significance:
        Unused; kept for API compatibility with behavioral plotting.
    connect_subjects:
        Draw subject-level lines between treatment conditions (requires
        a ``subject`` column in data).

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
    """
    if palette is None:
        palette = ["#7570b3"] if hue is None else TREATMENT_PALETTE
    if figsize is None:
        figsize = _DEFAULT_FIGSIZE

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    rc = _RAINCLOUD
    pt.RainCloud(
        x=x,
        y=y,
        hue=hue,
        data=data,
        ax=ax,
        palette=palette,
        bw=rc["bw"],
        width_viol=rc["width_viol"],
        alpha=rc["alpha"],
        dodge=rc["dodge"],
        pointplot=rc["pointplot"],
        move=rc["move"],
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    if ax.get_legend() is not None and hue is not None:
        ax.legend(title=hue.capitalize(), fontsize=10, title_fontsize=11)

    # Subject-level connecting lines (treatment × mental state plots)
    if connect_subjects and "subject" in data.columns and hue is not None:
        x_categories = (
            list(data[x].cat.categories)
            if hasattr(data[x], "cat")
            else sorted(data[x].unique())
        )
        hue_values = (
            list(data[hue].cat.categories)
            if hasattr(data[hue], "cat")
            else sorted(data[hue].unique())
        )
        if "Placebo" in hue_values and "Methylphenidate" in hue_values:
            hue_values = ["Placebo", "Methylphenidate"]

        if len(hue_values) == 2:
            x_offset_hue0, x_offset_hue1 = 0.18, 0.22
            for cat_idx, x_cat in enumerate(x_categories):
                cat_data = data[data[x] == x_cat]
                for subj in cat_data["subject"].unique():
                    subj_data = cat_data[cat_data["subject"] == subj]
                    has0 = len(subj_data[subj_data[hue] == hue_values[0]]) > 0
                    has1 = len(subj_data[subj_data[hue] == hue_values[1]]) > 0
                    if has0 and has1:
                        y0 = subj_data[subj_data[hue] == hue_values[0]][y].mean()
                        y1 = subj_data[subj_data[hue] == hue_values[1]][y].mean()
                        if pd.notna(y0) and pd.notna(y1):
                            ax.plot(
                                [cat_idx + x_offset_hue0, cat_idx + x_offset_hue1],
                                [y0, y1],
                                color="#AAAAAA", alpha=0.25, linewidth=0.4, zorder=0,
                            )

    plt.tight_layout()

    if save_path:
        save_figure(fig, save_path)

    return fig, ax
