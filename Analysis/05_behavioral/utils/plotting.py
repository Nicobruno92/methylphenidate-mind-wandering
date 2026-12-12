"""
Shared plotting utilities for the behavioral analysis pipeline.

All reusable visualization functions live here.
Config values are imported from config.py (which loads config.yaml).
"""

import functools
import os
import re
import warnings
from typing import List, Tuple, Optional, Dict, Sequence

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.text as mtext
import matplotlib.patheffects as mpatheffects
import pandas as pd
import numpy as np
import ptitprince as pt

# Suppress ptitprince/seaborn FutureWarnings about deprecated parameters
warnings.filterwarnings("ignore", category=FutureWarning, module="ptitprince")
warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

from .config import (
    TREATMENT_PALETTE, DEFAULT_FIGSIZE, DPI, RAINCLOUD_DEFAULTS, COLORS,
    KEY_MENTAL_STATES,
    FOREST_PLOT_FIGSIZE, FOREST_PLOT_POINT_SIZE, FOREST_PLOT_LINE_WIDTH,
    FOREST_PLOT_COLORS, FOREST_PLOT_MARKERS, FOREST_PLOT_ALPHA,
    FOREST_PLOT_EFFECT_PALETTE, FOREST_PLOT_TREATMENT_ALPHA,
    FOREST_PLOT_STEPPED_FIGSIZE, FOREST_PLOT_SHOW_FORMULA,
    FOREST_PLOT_SHOW_LL, FOREST_PLOT_SHOW_LRT,
    LABEL_TREATMENT_MAP, LABEL_MENTAL_STATE_MAP, LABEL_TASK_MAP,
    LABEL_INTERACTION_SEP, LABEL_EFFECT_TYPE_COLORS,
    CORRECTION_ALPHA,
    PAIRED_PLOT_FOREST_POINT_SIZE, PAIRED_PLOT_FOREST_LINE_WIDTH,
)

# about-task's positional NPG slot (npg_2, "#4DBBD5") is identical to the
# Methylphenidate treatment color, so every mental-state palette below
# overrides it explicitly rather than reassigning positions (which would
# cascade into every other state's color).
ABOUT_TASK_COLOR: str = "#D3B5E5"  # pastel violet, unique across the project palette

# Row-label abbreviations for create_combined_horizontal_lmm_plot y-ticks
# (user-specified, max 3 chars).
TREATMENT_ABBREV: Dict[str, str] = {
    "Methylphenidate": "MPH",
    "Placebo": "PCB",
}
MENTAL_STATE_ABBREV: Dict[str, str] = {
    "on-task": "OT",
    "about-task": "AbT",
    "distracted": "DIS",
    "deliberate": "dMW",
    "spontaneous": "sMW",
    "blank": "MB",
}


def get_significance_symbol(p_value: float) -> str:
    """Convert p-value to significance symbol."""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "ns"


def add_significance_bars(
    ax: plt.Axes,
    x_positions: List[int],
    y_max: float,
    significance_dict: Dict[str, float],
    x_labels: List[str],
    bar_height: float = 0.02,
    text_offset: float = 0.01
) -> None:
    """
    Add significance bars and asterisks to a plot.
    
    Parameters
    ----------
    ax : plt.Axes
        Axes to add significance bars to.
    x_positions : List[int]
        X positions of the categories.
    y_max : float
        Maximum y value for positioning bars.
    significance_dict : Dict[str, float]
        Dictionary mapping category names to p-values.
    x_labels : List[str]
        Labels for x-axis categories.
    bar_height : float
        Height increment for each significance bar.
    text_offset : float
        Offset for text above bars.
    """
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    bar_height = y_range * bar_height
    text_offset = y_range * text_offset
    
    current_y = y_max + bar_height
    
    for i, (x_pos, label) in enumerate(zip(x_positions, x_labels)):
        if label in significance_dict:
            p_val = significance_dict[label]
            symbol = get_significance_symbol(p_val)
            
            if symbol != "ns":
                # Draw horizontal line
                ax.plot([x_pos - 0.2, x_pos + 0.2], [current_y, current_y], 
                       'k-', linewidth=1.5)
                
                # Add asterisk
                ax.text(x_pos, current_y + text_offset, symbol,
                       ha='center', va='bottom', fontsize=17, fontweight='bold')
                
                current_y += bar_height * 1.5


def create_raincloud_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    xlabel: str = "Mental State",
    palette: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[int, int] = None,
    save_path: Optional[str] = None,
    significance: Optional[Dict[str, float]] = None,
    connect_subjects: bool = False,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a standardized raincloud plot with optional significance markers.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    x : str
        Categorical variable for x-axis (e.g. 'probe_response').
    y : str
        Continuous variable for y-axis (e.g. 'proportion').
    hue : str
        Grouping variable (e.g. 'treatment', 'belief').
    title : str
        Plot title.
    ylabel : str
        Label for the y-axis.
    xlabel : str, optional
        Label for the x-axis.
    palette : List[str], optional
        Color palette. Defaults to TREATMENT_PALETTE from config.
    ax : plt.Axes, optional
        Existing axes. If None, a new figure is created.
    figsize : Tuple[int, int], optional
        Figure size. Defaults to DEFAULT_FIGSIZE from config.
    save_path : str, optional
        Base path to save the figure (PNG + SVG). Extension is stripped.
    significance : Dict[str, float], optional
        Dictionary mapping category names to p-values for significance markers.
    connect_subjects : bool, optional
        If True, draw thin gray lines connecting individual subjects between conditions.
        Requires 'ID' column in data. Default is True.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    return create_violin_scatter_plot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        title=title,
        ylabel=ylabel,
        xlabel=xlabel,
        palette=palette,
        ax=ax,
        figsize=figsize,
        save_path=save_path,
        significance=significance,
        connect_subjects=connect_subjects,
    )


def _draw_half_violin(
    ax: plt.Axes,
    values: np.ndarray,
    x_pos: float,
    width: float = 0.32,
    color: str = "#4DBBD5",
    alpha: float = 0.50,
    bw: float = 0.5,
    hatch: Optional[str] = None,
) -> None:
    """
    Draw a left-facing half violin using Gaussian KDE at a given x position.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    values : np.ndarray
        1-D array of data values (NaNs are removed internally).
    x_pos : float
        X coordinate of the violin spine (right edge of the density fill).
    width : float
        Maximum leftward extent of the violin from x_pos.
    color : str
        Fill and outline colour.
    alpha : float
        Fill transparency.
    bw : float
        Bandwidth passed to scipy.stats.gaussian_kde.
    hatch : str, optional
        Hatch pattern (e.g. ``"//"``) for Placebo. None → solid fill (MPH).
    """
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return

    span = values.max() - values.min()
    if span == 0:
        return

    kde = gaussian_kde(values, bw_method=bw)
    y_pad = span * 0.08
    y_range = np.linspace(values.min() - y_pad, values.max() + y_pad, 300)
    density = kde(y_range)
    density = density / density.max() * width  # normalise to requested width

    # Filled body extending leftward from the spine
    ax.fill_betweenx(y_range, x_pos - density, x_pos,
                     facecolor=color, alpha=alpha, linewidth=0, zorder=2,
                     hatch=hatch, edgecolor=color if hatch else "none")
    # KDE outline
    ax.plot(x_pos - density, y_range, color=color, linewidth=1.0, alpha=0.9, zorder=2)
    # Spine
    ax.vlines(x_pos, y_range[0], y_range[-1],
              colors=color, linewidth=0.5, alpha=0.4, zorder=2)


def create_violin_scatter_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: Optional[str],
    title: str,
    ylabel: str,
    xlabel: str = "Mental State",
    palette: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    significance: Optional[Dict[str, float]] = None,
    connect_subjects: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Half-violin (KDE, left-facing) + jittered scatter (right of spine) + mean line.

    Each x-category has:
    - A half violin coloured per category (overall distribution).
    - Scatter points to the right of the spine, coloured by hue if present.
    - A line connecting per-group means across categories.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot.
    x : str
        Categorical variable for x-axis.
    y : str
        Continuous variable for y-axis.
    hue : str or None
        Grouping variable (e.g. 'treatment'). None = no grouping.
    title : str
        Plot title.
    ylabel : str
        Y-axis label.
    xlabel : str, optional
        X-axis label.
    palette : List[str], optional
        Colour palette. Defaults to TREATMENT_PALETTE when hue is set,
        otherwise cycles through NPG colours per x-category.
    ax : plt.Axes, optional
        Existing axes; new figure created if None.
    figsize : Tuple[int, int], optional
        Figure size. Defaults to DEFAULT_FIGSIZE.
    save_path : str, optional
        Base path to save PNG + SVG (extension stripped automatically).
    significance : Dict[str, float], optional
        Category → p-value mapping for significance bars.
    connect_subjects : bool, optional
        Unused; kept for API compatibility with create_raincloud_plot.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
    """
    if figsize is None:
        figsize = DEFAULT_FIGSIZE
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Ordered x categories
    if hasattr(data[x], "cat") and data[x].cat.ordered:
        x_order = [c for c in data[x].cat.categories if c in data[x].values]
    else:
        x_order = sorted(data[x].unique())
    n_x = len(x_order)

    # Layout constants
    VIOL_WIDTH = 0.32   # violin extends this far leftward from spine
    SCAT_OFF = 0.08     # scatter centre rightward from spine
    SCAT_JIT = 0.05     # ± horizontal jitter for scatter
    MEAN_S = 60         # mean-dot marker size

    # Alpha values: index 0 = Placebo, index 1 = MPH
    ALPHA_VIOL = [0.28, 0.68]
    ALPHA_SCAT = [0.40, 0.82]

    rng = np.random.default_rng(42)
    npg_colors = list(COLORS.values())
    about_task_idx = x_order.index("about-task") if "about-task" in x_order else None

    # --- Colour setup ---
    if hue is not None:
        hue_order = sorted(data[hue].unique())
        if "Placebo" in hue_order and "Methylphenidate" in hue_order:
            hue_order = ["Placebo", "Methylphenidate"]
        is_treatment_hue = "Placebo" in hue_order and "Methylphenidate" in hue_order
        # Colors come from x-category (mental state), not from hue (treatment)
        cat_colors = [npg_colors[i % len(npg_colors)] for i in range(n_x)]
        if about_task_idx is not None:
            cat_colors[about_task_idx] = ABOUT_TASK_COLOR  # avoid MPH collision
    else:
        hue_order = []
        is_treatment_hue = False
        if palette is None:
            cat_colors = [npg_colors[i % len(npg_colors)] for i in range(n_x)]
            if about_task_idx is not None:
                cat_colors[about_task_idx] = ABOUT_TASK_COLOR  # avoid MPH collision
        else:
            pal = list(palette)
            cat_colors = [pal[i % len(pal)] for i in range(n_x)]

    # --- Violins + scatter ---
    for i, x_cat in enumerate(x_order):
        x_pos = float(i)
        cat_color = cat_colors[i]

        if hue is not None:
            # MPH: solid fill + filled dots; Placebo: hatched fill + hollow dots
            for j, hue_val in enumerate(hue_order):
                hue_vals = data[(data[x] == x_cat) & (data[hue] == hue_val)][y].dropna().values
                if len(hue_vals) < 3:
                    continue
                is_placebo = is_treatment_hue and (hue_val == "Placebo")
                _draw_half_violin(ax, hue_vals, x_pos,
                                  width=VIOL_WIDTH, color=cat_color, alpha=ALPHA_VIOL[j],
                                  hatch="//" if is_placebo else None)
                jit = rng.uniform(-SCAT_JIT, SCAT_JIT, len(hue_vals))
                if is_placebo:
                    ax.scatter(x_pos + SCAT_OFF + jit, hue_vals,
                               facecolors="none", edgecolors=cat_color, alpha=ALPHA_SCAT[j],
                               s=22, zorder=3, linewidths=0.8)
                else:
                    ax.scatter(x_pos + SCAT_OFF + jit, hue_vals,
                               color=cat_color, alpha=ALPHA_SCAT[j],
                               s=22, zorder=3, edgecolor="none", linewidth=0)
        else:
            cat_vals = data[data[x] == x_cat][y].dropna().values
            _draw_half_violin(ax, cat_vals, x_pos,
                              width=VIOL_WIDTH, color=cat_color, alpha=0.50)
            jit = rng.uniform(-SCAT_JIT, SCAT_JIT, len(cat_vals))
            ax.scatter(x_pos + SCAT_OFF + jit, cat_vals,
                       color=cat_color, alpha=0.75,
                       s=22, zorder=3, edgecolor="none", linewidth=0)

    # --- Mean lines and dots ---
    if hue is not None:
        for j, hue_val in enumerate(hue_order):
            alpha_line = ALPHA_SCAT[j]
            is_placebo = is_treatment_hue and (hue_val == "Placebo")
            mean_xs, mean_ys, mean_cols = [], [], []
            for i, x_cat in enumerate(x_order):
                vals = data[(data[x] == x_cat) & (data[hue] == hue_val)][y].dropna()
                if len(vals) > 0:
                    mean_xs.append(i + SCAT_OFF)
                    mean_ys.append(float(vals.mean()))
                    mean_cols.append(cat_colors[i])
            if len(mean_xs) > 1:
                ax.plot(mean_xs, mean_ys, color="#444444",
                        linewidth=2.0, alpha=alpha_line, zorder=4)
            for mx, my, mc in zip(mean_xs, mean_ys, mean_cols):
                if is_placebo:
                    ax.scatter(mx, my, facecolors="none", edgecolors=mc, s=MEAN_S,
                               zorder=5, alpha=min(alpha_line + 0.15, 1.0), linewidths=1.5)
                else:
                    ax.scatter(mx, my, color=mc, s=MEAN_S, zorder=5,
                               alpha=min(alpha_line + 0.15, 1.0),
                               edgecolor="white", linewidth=1.5)
    else:
        mean_xs, mean_ys = [], []
        for i, x_cat in enumerate(x_order):
            vals = data[data[x] == x_cat][y].dropna()
            if len(vals) > 0:
                mean_xs.append(i + SCAT_OFF)
                mean_ys.append(float(vals.mean()))
        if len(mean_xs) > 1:
            ax.plot(mean_xs, mean_ys, color="#333333",
                    linewidth=2.0, alpha=0.85, zorder=4)
        for mx, my, i in zip(mean_xs, mean_ys, range(n_x)):
            ax.scatter(mx, my, color=cat_colors[i], s=MEAN_S, zorder=5,
                       edgecolor="white", linewidth=1.5)

    # --- Axis formatting ---
    ax.set_xticks(range(n_x))
    ax.set_xticklabels(x_order, fontsize=15)
    ax.set_xlim(-VIOL_WIDTH - 0.15, n_x - 1 + SCAT_OFF + SCAT_JIT + 0.20)
    ax.set_title(title, fontsize=17, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if hue is not None:
        from matplotlib.patches import Patch
        legend_handles = []
        for j, hue_val in enumerate(hue_order):
            is_pcb = is_treatment_hue and (hue_val == "Placebo")
            if is_pcb:
                legend_handles.append(
                    Patch(facecolor="none", edgecolor="#555555", hatch="//", label=hue_val)
                )
            else:
                legend_handles.append(
                    Patch(facecolor="#555555", alpha=ALPHA_VIOL[j], label=hue_val)
                )
        ax.legend(handles=legend_handles, title=hue.capitalize(),
                  fontsize=14, title_fontsize=15)

    if significance is not None and len(significance) > 0:
        x_labels = [tick.get_text() for tick in ax.get_xticklabels()]
        x_positions = list(range(len(x_labels)))
        y_max = data[y].max() * 1.05
        add_significance_bars(ax=ax, x_positions=x_positions, y_max=y_max,
                              significance_dict=significance, x_labels=x_labels)
        ylim = ax.get_ylim()
        ax.set_ylim(ylim[0], ylim[1] * 1.15)

    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        base = save_path.rsplit(".", 1)[0] if "." in os.path.basename(save_path) else save_path
        fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
        fig.savefig(f"{base}.svg", bbox_inches="tight")

    return fig, ax


def save_figure(fig: plt.Figure, path: str) -> None:
    """
    Save a matplotlib figure to PNG and SVG.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    path : str
        Base file path (extension will be replaced with .png and .svg).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    base = path.rsplit(".", 1)[0] if "." in os.path.basename(path) else path
    fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")


def _annotate_formula(ax: plt.Axes, formula_str: str) -> None:
    """Render a small italic formula label below the x-axis of a forest panel."""
    ax.text(
        0.01, -0.07,
        formula_str,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=8,
        style="italic",
        color="#777777",
        clip_on=False,
        fontfamily="monospace",
    )


def create_forest_plot(
    data: pd.DataFrame,
    estimate_col: str = "estimate",
    se_col: str = "se",
    label_col: str = "mental_state",
    effect_type_col: Optional[str] = "effect_type",
    pvalue_col: Optional[str] = "pvalue",
    significance_threshold: float = 0.05,
    title: str = "Forest Plot",
    xlabel: str = "Estimate (95% CI)",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    show_legend: bool = True,
    group_by_effect: bool = True,
    custom_colors: Optional[Dict[str, str]] = None,
    ax: Optional[plt.Axes] = None,
    formula_str: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a forest plot showing estimates with confidence intervals.

    Mental states are displayed on the Y-axis, estimates on the X-axis.
    Different effect types (main, interaction) are shown with different colors/markers.
    Significant effects are shown with full opacity, non-significant with reduced opacity.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the model results. Must have estimate and SE columns.
    estimate_col : str
        Column name for point estimates.
    se_col : str
        Column name for standard errors (used to compute 95% CI).
    label_col : str
        Column name for Y-axis labels (typically mental states).
    effect_type_col : str, optional
        Column name for effect type (e.g., 'main', 'interaction').
        If None, all effects are treated as the same type.
    pvalue_col : str, optional
        Column name for p-values. Used to determine significance styling.
    significance_threshold : float
        P-value threshold for significance (default 0.05).
    title : str
        Plot title.
    xlabel : str
        X-axis label.
    figsize : Tuple[int, int], optional
        Figure size. Defaults to FOREST_PLOT_FIGSIZE from config.
    save_path : str, optional
        Path to save the figure (PNG + SVG).
    show_legend : bool
        Whether to show the legend.
    group_by_effect : bool
        If True, group and color by effect type. If False, use single color.
    custom_colors : Dict[str, str], optional
        Custom color mapping for effect types. Overrides config colors.
    ax : plt.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    formula_str : str, optional
        Model formula displayed as a small italic annotation below the x-axis.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    if figsize is None:
        figsize = FOREST_PLOT_FIGSIZE
    
    if ax is None:
        if group_by_effect and effect_type_col and effect_type_col in data.columns:
            fig, ax = plt.subplots(figsize=(figsize[0] + 2, figsize[1]))  # Add 2 inches for legend
        else:
            fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    
    # Filter out rows with missing estimates
    plot_data = data.dropna(subset=[estimate_col]).copy()
    
    if len(plot_data) == 0:
        ax.text(0.5, 0.5, "No data to display", ha='center', va='center',
                transform=ax.transAxes, fontsize=16)
        ax.set_title(title, fontsize=17, fontweight='bold')
        if save_path:
            save_figure(fig, save_path)
        return fig, ax
    
    # Compute 95% CI
    if se_col in plot_data.columns:
        plot_data["ci_lower"] = plot_data[estimate_col] - 1.96 * plot_data[se_col]
        plot_data["ci_upper"] = plot_data[estimate_col] + 1.96 * plot_data[se_col]
    else:
        plot_data["ci_lower"] = plot_data[estimate_col]
        plot_data["ci_upper"] = plot_data[estimate_col]
    
    # Determine significance: CI not crossing 0 = significant
    # This is more accurate than p-value alone for visual representation
    ci_does_not_cross_zero = (plot_data["ci_lower"] > 0) | (plot_data["ci_upper"] < 0)
    
    if pvalue_col and pvalue_col in plot_data.columns:
        pvals = plot_data[pvalue_col]
        if isinstance(pvals, pd.DataFrame):
            pvals = pvals.iloc[:, 0]
        pval_significant = pvals < significance_threshold
        # Use CI-based significance (more visually consistent)
        plot_data["is_significant"] = ci_does_not_cross_zero
    else:
        plot_data["is_significant"] = ci_does_not_cross_zero
    
    # Color mapping
    colors = custom_colors if custom_colors else FOREST_PLOT_COLORS
    effect_color_map = {
        "main": colors.get("main_effect", "#2E86AB"),
        "main_effect": colors.get("main_effect", "#2E86AB"),
        "main_treatment": colors.get("treatment_effect", "#DE237B"),
        "treatment": colors.get("treatment_effect", "#DE237B"),
        "interaction": colors.get("interaction_effect", "#F18F01"),
        "moderator": colors.get("moderator_effect", "#9AC529"),
        "main_guess": colors.get("moderator_effect", "#9AC529"),
        "main_adhd": colors.get("moderator_effect", "#9AC529"),
        "main_depth": colors.get("moderator_effect", "#9AC529"),
    }
    
    # Marker mapping
    marker_map = {
        "main": FOREST_PLOT_MARKERS.get("main", "o"),
        "main_effect": FOREST_PLOT_MARKERS.get("main", "o"),
        "main_treatment": FOREST_PLOT_MARKERS.get("treatment", "D"),
        "treatment": FOREST_PLOT_MARKERS.get("treatment", "D"),
        "interaction": FOREST_PLOT_MARKERS.get("interaction", "s"),
        "moderator": FOREST_PLOT_MARKERS.get("main", "o"),
        "main_guess": FOREST_PLOT_MARKERS.get("main", "o"),
        "main_adhd": FOREST_PLOT_MARKERS.get("main", "o"),
        "main_depth": FOREST_PLOT_MARKERS.get("main", "o"),
    }
    
    # Get unique labels for Y-axis positioning
    unique_labels = plot_data[label_col].unique()
    label_to_y = {label: i for i, label in enumerate(unique_labels)}
    
    # Plot null effect line
    ax.axvline(x=0, color=colors.get("null_line", "#666666"), 
               linestyle='--', linewidth=1, zorder=1, alpha=0.7)
    
    # Group by effect type if requested
    if group_by_effect and effect_type_col and effect_type_col in data.columns:
        # Group by effect type - different colors and markers with vertical dodge
        effect_types = plot_data[effect_type_col].unique()
        n_effects = len(effect_types)
        
        # Calculate dodge offset for vertical separation
        dodge_amount = 0.15  # Vertical offset between effect types
        effect_offsets = {et: (i - (n_effects - 1) / 2) * dodge_amount 
                         for i, et in enumerate(effect_types)}
        
        # Create legend handles
        legend_handles = []
        
        for effect_type in effect_types:
            effect_data = plot_data[plot_data[effect_type_col] == effect_type]
            
            # Get color and marker for this effect type
            color = effect_color_map.get(effect_type, colors.get("main_effect", "#2E86AB"))
            marker = marker_map.get(effect_type, FOREST_PLOT_MARKERS.get("main", "o"))
            y_offset = effect_offsets[effect_type]
            
            for _, row in effect_data.iterrows():
                y_pos = label_to_y[row[label_col]] + y_offset
                is_sig = row["is_significant"]
                alpha = FOREST_PLOT_ALPHA.get("significant", 1.0) if is_sig else FOREST_PLOT_ALPHA.get("non_significant", 0.5)
                linestyle = '-' if is_sig else '--'
                
                # Plot CI line
                ax.plot([row["ci_lower"], row["ci_upper"]], [y_pos, y_pos], 
                       color=color, linestyle=linestyle, linewidth=2.5, alpha=alpha, zorder=2)
                
                # Plot estimate point with larger size and visible edge
                ax.scatter(row[estimate_col], y_pos, s=150, 
                          color=color, marker=marker, alpha=alpha, 
                          edgecolors='black', linewidths=1.5, zorder=3)
            
            # Legend handle
            legend_handles.append(
                plt.Line2D([0], [0], marker=marker, color='w', 
                          markerfacecolor=color, markersize=12,
                          markeredgecolor='black', markeredgewidth=1.5,
                          label=effect_type.replace("_", " ").title())
            )
        
        # Don't show effect type legend here - will be combined with significance legend below
    else:
        # Single effect type - use default color
        color = colors.get("main_effect", "#2E86AB")
        marker = FOREST_PLOT_MARKERS.get("main", "o")
        
        for _, row in plot_data.iterrows():
            y_pos = label_to_y[row[label_col]]
            is_sig = row["is_significant"]
            alpha = FOREST_PLOT_ALPHA.get("significant", 1.0) if is_sig else FOREST_PLOT_ALPHA.get("non_significant", 0.5)
            linestyle = '-' if is_sig else '--'
            
            ax.hlines(y=y_pos, xmin=row["ci_lower"], xmax=row["ci_upper"],
                     color=color, linewidth=FOREST_PLOT_LINE_WIDTH,
                     alpha=alpha, linestyle=linestyle, zorder=2)
            
            ax.scatter(row[estimate_col], y_pos, s=FOREST_PLOT_POINT_SIZE,
                      color=color, marker=marker, alpha=alpha,
                      edgecolors='white', linewidths=0.5, zorder=3)
    
    # Set Y-axis labels
    ax.set_yticks(range(len(unique_labels)))
    ax.set_yticklabels(unique_labels, fontsize=15)

    # Styling
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_title(title, fontsize=17, fontweight='bold')
    if formula_str:
        _annotate_formula(ax, formula_str)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle=':')

    # Add combined legend (effect types + significance)
    if show_legend:
        # Significance indicators
        sig_line = plt.Line2D([0], [0], color='gray', linestyle='-', 
                              linewidth=2.5, label='p < 0.05')
        nonsig_line = plt.Line2D([0], [0], color='gray', linestyle='--', 
                                 linewidth=2.5, alpha=0.5, label='p ≥ 0.05')
        
        # Combine effect type handles (if any) with significance handles
        if group_by_effect and effect_type_col and effect_type_col in data.columns and 'legend_handles' in locals():
            # Use 2 columns for better space usage
            n_effect_types = len(legend_handles)
            all_handles = legend_handles + [sig_line, nonsig_line]
            ncols = 2 if n_effect_types > 2 else 1
        else:
            all_handles = [sig_line, nonsig_line]
            ncols = 1
        
        # Position legend outside plot area to avoid overlap
        ax.legend(handles=all_handles, loc='upper left', bbox_to_anchor=(1.02, 1),
                 framealpha=0.95, fontsize=14, ncol=1,
                 borderaxespad=0, edgecolor='gray', fancybox=False)
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig, ax


def create_forest_plot_from_gee(
    gee_results: pd.DataFrame,
    save_path: str,
    title: str = "GEE Treatment Effects",
    estimate_col: str = "estimate",
    se_col: str = "se",
    label_col: str = "coefficient",
    pvalue_col: str = "pvalue",
    **kwargs
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a forest plot from GEE results DataFrame.
    
    Extracts treatment effects (coefficients containing 'treatment') and
    creates a forest plot with proper significance styling.
    
    Parameters
    ----------
    gee_results : pd.DataFrame
        DataFrame with GEE results (from R companion script).
    save_path : str
        Path to save the figure.
    title : str
        Plot title.
    estimate_col : str
        Column name for estimates.
    se_col : str
        Column name for standard errors.
    label_col : str
        Column name for labels.
    pvalue_col : str
        Column name for p-values.
    **kwargs
        Additional arguments passed to create_forest_plot().
    
    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    # Filter to treatment effects only
    treatment_effects = gee_results[
        gee_results[label_col].str.contains("treatment", case=False, na=False)
    ].copy()
    
    if len(treatment_effects) == 0:
        # If no treatment effects found, use all rows
        treatment_effects = gee_results.copy()
    
    # Extract mental state from coefficient name
    # e.g., "treatmentMethylphenidate:2" -> mental state index -> mental state name
    # GEE reorders levels so on-task is LAST (reference category)
    # New order: about-task(1), distracted(2), deliberate(3), spontaneous(4), blank(5), on-task(ref)
    INDEX_TO_STATE = {
        "1": "about-task",
        "2": "distracted",
        "3": "deliberate", 
        "4": "spontaneous",
        "5": "blank"
    }
    
    if "mental_state" not in treatment_effects.columns:
        def extract_mental_state(coef_name):
            if ":" in str(coef_name):
                idx = coef_name.split(":")[-1]
                return INDEX_TO_STATE.get(idx, idx)
            return str(coef_name)
        
        treatment_effects["mental_state"] = treatment_effects[label_col].apply(extract_mental_state)
    
    return create_forest_plot(
        data=treatment_effects,
        estimate_col=estimate_col,
        se_col=se_col,
        label_col="mental_state",
        pvalue_col=pvalue_col,
        title=title,
        save_path=save_path,
        group_by_effect=False,
        **kwargs
    )


def create_forest_plot_from_csv(
    csv_path: str,
    output_path: str,
    estimate_col: str = "estimate",
    se_col: str = "se",
    label_col: str = "coefficient",
    effect_type_col: Optional[str] = "effect_type",
    pvalue_col: str = "pvalue",
    title: Optional[str] = None,
    filter_effects: Optional[List[str]] = None,
    **kwargs
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a forest plot from a CSV file containing model results.
    
    Convenience wrapper for create_forest_plot() that reads data from CSV.
    Useful for generating consistent forest plots from R GEE outputs.

    Parameters
    ----------
    csv_path : str
        Path to CSV file with model results.
    output_path : str
        Path to save the forest plot.
    estimate_col : str
        Column name for estimates.
    se_col : str
        Column name for standard errors.
    label_col : str
        Column name for Y-axis labels.
    effect_type_col : str, optional
        Column name for effect type.
    pvalue_col : str
        Column name for p-values.
    title : str, optional
        Plot title. If None, derived from filename.
    filter_effects : list, optional
        List of effect types to include (e.g., ["treatment", "interaction"]).
    **kwargs
        Additional arguments passed to create_forest_plot().

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    data = pd.read_csv(csv_path)
    
    # Filter by effect type if specified
    if filter_effects and effect_type_col in data.columns:
        data = data[data[effect_type_col].isin(filter_effects)].copy()
    
    # Map coefficient indices to mental state names
    # GEE reorders levels so on-task is LAST (reference category)
    # New order: about-task(1), distracted(2), deliberate(3), spontaneous(4), blank(5), on-task(ref)
    INDEX_TO_STATE = {
        "1": "about-task",
        "2": "distracted",
        "3": "deliberate", 
        "4": "spontaneous",
        "5": "blank"
    }
    
    def extract_mental_state(coef_name):
        """Extract mental state name from coefficient like 'treatmentMethylphenidate:2'"""
        if ":" in str(coef_name):
            idx = coef_name.split(":")[-1]
            return INDEX_TO_STATE.get(idx, idx)
        return str(coef_name)
    
    # Create readable labels
    if "mental_state" not in data.columns:
        data["mental_state"] = data[label_col].apply(extract_mental_state)
    
    if title is None:
        title = os.path.basename(csv_path).replace(".csv", "").replace("_", " ").title()
    
    return create_forest_plot(
        data=data,
        estimate_col=estimate_col,
        se_col=se_col,
        label_col="mental_state",
        effect_type_col=effect_type_col,
        pvalue_col=pvalue_col,
        title=title,
        save_path=output_path,
        **kwargs
    )


def create_combined_forest_plot(
    csv_paths: List[str],
    titles: List[str],
    output_path: str,
    filter_effects_list: Optional[List[List[str]]] = None,
    main_title: str = "Combined Forest Plot",
    use_corrected_pvalue: bool = True,
    figsize: Optional[Tuple[int, int]] = None,
    formula_str: Optional[str] = None,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Create a combined forest plot with multiple panels from different CSV files.
    
    Parameters
    ----------
    csv_paths : List[str]
        List of paths to CSV files with model results.
    titles : List[str]
        List of titles for each panel.
    output_path : str
        Path to save the combined figure.
    filter_effects_list : List[List[str]], optional
        List of effect type filters for each panel.
    main_title : str
        Main title for the combined figure.
    use_corrected_pvalue : bool
        If True, use pvalue_corrected for significance styling.
    figsize : Tuple[int, int], optional
        Figure size. If None, calculated based on number of panels.
    formula_str : str, optional
        Model formula shown as a small italic annotation at the bottom of the figure.

    Returns
    -------
    Tuple[plt.Figure, List[plt.Axes]]
        The figure and list of axes objects.
    """
    n_panels = len(csv_paths)
    
    if figsize is None:
        figsize = (8, 4 * n_panels)
    
    fig, axes = plt.subplots(n_panels, 1, figsize=figsize)
    if n_panels == 1:
        axes = [axes]
    
    # Map coefficient indices to mental state names
    INDEX_TO_STATE = {
        "1": "about-task",
        "2": "distracted",
        "3": "deliberate", 
        "4": "spontaneous",
        "5": "blank"
    }
    
    def extract_mental_state(coef_name):
        if ":" in str(coef_name):
            idx = coef_name.split(":")[-1]
            return INDEX_TO_STATE.get(idx, idx)
        return str(coef_name)
    
    for i, (csv_path, title, ax) in enumerate(zip(csv_paths, titles, axes)):
        if not os.path.exists(csv_path):
            ax.text(0.5, 0.5, f"File not found:\n{csv_path}",
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=16, fontweight='bold')
            continue

        data = pd.read_csv(csv_path)

        # Filter by effect type if specified
        if filter_effects_list and i < len(filter_effects_list) and filter_effects_list[i]:
            if 'effect_type' in data.columns:
                data = data[data['effect_type'].isin(filter_effects_list[i])].copy()

        if len(data) == 0:
            ax.text(0.5, 0.5, "No data after filtering",
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=16, fontweight='bold')
            continue
        
        # Extract mental state names
        data["mental_state"] = data["coefficient"].apply(extract_mental_state)
        
        # Determine p-value column
        pval_col = "pvalue_corrected" if use_corrected_pvalue and "pvalue_corrected" in data.columns else "pvalue"
        
        # Calculate CI if not present
        if "ci_lower" not in data.columns:
            data["ci_lower"] = data["estimate"] - 1.96 * data["se"]
            data["ci_upper"] = data["estimate"] + 1.96 * data["se"]
        
        # Plot each effect
        y_positions = list(range(len(data)))
        
        for j, (_, row) in enumerate(data.iterrows()):
            is_sig = row[pval_col] < 0.05 if pd.notna(row[pval_col]) else False
            color = FOREST_PLOT_COLORS["significant"] if is_sig else FOREST_PLOT_COLORS["non_significant"]
            linestyle = "-" if is_sig else "--"
            alpha = 1.0 if is_sig else 0.5
            
            # CI line
            ax.plot([row["ci_lower"], row["ci_upper"]], [j, j],
                   color=color, linestyle=linestyle, linewidth=FOREST_PLOT_LINE_WIDTH, alpha=alpha)
            
            # Point estimate
            ax.scatter(row["estimate"], j, color=color, s=FOREST_PLOT_POINT_SIZE,
                      marker="o", zorder=10, alpha=alpha)
        
        # Reference line at 0
        ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        
        # Labels
        ax.set_yticks(y_positions)
        ax.set_yticklabels(data["mental_state"].tolist())
        ax.set_xlabel("Estimate (95% CI)", fontsize=14)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    
    # Add legend to first panel
    sig_patch = mpatches.Patch(color=FOREST_PLOT_COLORS["significant"], label='p < 0.05')
    nonsig_patch = mpatches.Patch(color=FOREST_PLOT_COLORS["non_significant"], alpha=0.5, label='p ≥ 0.05')
    axes[0].legend(handles=[sig_patch, nonsig_patch], loc='upper right', fontsize=12)

    fig.suptitle(main_title, fontsize=17, fontweight='bold', y=1.02)
    if formula_str:
        fig.text(0.01, 0.005, formula_str, ha="left", va="bottom",
                 fontsize=8, style="italic", color="#777777", fontfamily="monospace")
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)

    save_figure(fig, output_path)

    return fig, axes


def create_forest_plot_by_effect(
    csv_path: str,
    output_path: str,
    title: str = "GEE Effects by Mental State",
    effect_palette: Optional[Dict[str, str]] = None,
    use_corrected_pvalue: bool = True,
    figsize: Optional[Tuple[int, int]] = None,
    exclude_intercepts: bool = True,
    formula_str: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a single forest plot with all effects colored by effect type (hue).

    Shows treatment, moderator (depth/adhd), and interaction effects in one panel
    with different colors for each effect type.

    Parameters
    ----------
    csv_path : str
        Path to CSV file with GEE model results.
    output_path : str
        Path to save the figure.
    title : str
        Plot title.
    effect_palette : Dict[str, str], optional
        Color palette mapping effect types to colors. If None, uses config colors.
    use_corrected_pvalue : bool
        If True, use pvalue_corrected for significance styling.
    figsize : Tuple[int, int], optional
        Figure size.
    exclude_intercepts : bool
        If True, exclude intercept terms from plot.
    formula_str : str, optional
        Model formula displayed as a small italic annotation below the x-axis.

    Returns
    -------
    Tuple[plt.Figure, plt.Axes]
        The figure and axes objects.
    """
    if not os.path.exists(csv_path):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f"File not found:\n{csv_path}", 
               ha='center', va='center', transform=ax.transAxes)
        return fig, ax
    
    data = pd.read_csv(csv_path)
    
    # Exclude intercepts if requested
    if exclude_intercepts and 'effect_type' in data.columns:
        data = data[data['effect_type'] != 'intercept'].copy()
    
    if len(data) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No data to plot", ha='center', va='center', transform=ax.transAxes)
        return fig, ax
    
    # Map coefficient indices to mental state names
    INDEX_TO_STATE = {
        "1": "about-task",
        "2": "distracted",
        "3": "deliberate", 
        "4": "spontaneous",
        "5": "blank"
    }
    
    def extract_mental_state(coef_name):
        if ":" in str(coef_name):
            idx = coef_name.split(":")[-1]
            return INDEX_TO_STATE.get(idx, idx)
        return str(coef_name)
    
    data["mental_state"] = data["coefficient"].apply(extract_mental_state)
    
    # Default effect palette from config
    if effect_palette is None:
        effect_palette = FOREST_PLOT_EFFECT_PALETTE
    
    # Determine p-value column
    pval_col = "pvalue_corrected" if use_corrected_pvalue and "pvalue_corrected" in data.columns else "pvalue"
    
    # Calculate CI if not present
    if "ci_lower" not in data.columns:
        data["ci_lower"] = data["estimate"] - 1.96 * data["se"]
        data["ci_upper"] = data["estimate"] + 1.96 * data["se"]
    
    # Get unique mental states and effect types
    mental_states = data["mental_state"].unique()
    effect_types = [et for et in data["effect_type"].unique() if et != "intercept"]
    
    n_states = len(mental_states)
    n_effects = len(effect_types)
    
    if figsize is None:
        figsize = (10, max(6, n_states * 0.8))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Y positions: group by mental state, offset by effect type
    y_offset = 0.25  # Offset between effects within same mental state
    y_positions = {}
    
    for i, state in enumerate(mental_states):
        base_y = i * (n_effects + 0.5)  # Leave gap between mental states
        for j, effect in enumerate(effect_types):
            y_positions[(state, effect)] = base_y + j * y_offset
    
    # Plot each effect
    for _, row in data.iterrows():
        state = row["mental_state"]
        effect = row["effect_type"]
        
        if effect == "intercept":
            continue
        
        y = y_positions.get((state, effect))
        if y is None:
            continue
        
        is_sig = row[pval_col] < 0.05 if pd.notna(row[pval_col]) else False
        color = effect_palette.get(effect, "#888888")
        alpha = 1.0 if is_sig else 0.4
        linestyle = "-" if is_sig else "--"
        
        # CI line
        ax.plot([row["ci_lower"], row["ci_upper"]], [y, y],
               color=color, linestyle=linestyle, linewidth=2.5, alpha=alpha)
        
        # Point estimate
        marker = "o" if is_sig else "s"
        ax.scatter(row["estimate"], y, color=color, s=80,
                  marker=marker, zorder=10, alpha=alpha, edgecolors='white', linewidths=0.5)
    
    # Reference line at 0
    ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    
    # Y-axis labels (mental states)
    state_y_positions = [i * (n_effects + 0.5) + (n_effects - 1) * y_offset / 2 for i in range(n_states)]
    ax.set_yticks(state_y_positions)
    ax.set_yticklabels(mental_states, fontsize=15)

    # Add horizontal separators between mental states
    for i in range(1, n_states):
        sep_y = i * (n_effects + 0.5) - 0.3
        ax.axhline(sep_y, color='lightgray', linestyle='-', linewidth=0.5, alpha=0.5)

    ax.set_xlabel("Estimate (95% CI)", fontsize=15)
    ax.set_title(title, fontsize=17, fontweight='bold')
    if formula_str:
        _annotate_formula(ax, formula_str)
    ax.grid(axis='x', alpha=0.3)

    # Legend
    legend_handles = []
    for effect in effect_types:
        color = effect_palette.get(effect, "#888888")
        label = effect.replace("_", " ").title()
        patch = mpatches.Patch(color=color, label=label)
        legend_handles.append(patch)
    
    # Add significance indicator to legend
    sig_line = plt.Line2D([0], [0], color='black', linestyle='-', linewidth=2, label='p < 0.05')
    nonsig_line = plt.Line2D([0], [0], color='gray', linestyle='--', linewidth=2, alpha=0.5, label='p ≥ 0.05')
    legend_handles.extend([sig_line, nonsig_line])
    
    ax.legend(handles=legend_handles, loc='upper right', fontsize=13)
    
    # Adjust y-axis limits
    ax.set_ylim(-0.5, n_states * (n_effects + 0.5) - 0.2)
    ax.invert_yaxis()
    
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    save_figure(fig, output_path)
    
    return fig, ax


def parse_effect_type_from_coefficient(coef_name: str) -> str:
    """
    Parse effect type from LMM coefficient name.
    
    Handles statsmodels coefficient naming conventions like:
    - 'treatment[T.Placebo]' -> 'treatment'
    - 'C(probe_response, Treatment(...))[T.about-task]' -> 'mental_state'
    - 'mental_state[T.about-task]' -> 'mental_state'
    - 'treatment[T.Placebo]:mental_state[T.about-task]' -> 'interaction'
    - 'task[T.visual]' -> 'task'
    - 'Intercept' -> 'intercept'
    - 'Group Var' -> 'random'
    """
    coef_lower = coef_name.lower()
    
    # Check for interaction first
    if ":" in coef_lower:
        return "interaction"
    
    # task[T.xxx] but NOT mental_state[T.about-task] or similar
    if "task[t." in coef_lower and "mental_state" not in coef_lower:
        return "task"
    if "treatment" in coef_lower:
        return "treatment"
    if "belief" in coef_lower:
        return "belief"
    if "probe_response" in coef_lower or "mental_state" in coef_lower:
        return "mental_state"
    if "depth" in coef_lower:
        return "depth"
    if "adhd" in coef_lower:
        return "adhd"
    
    return "other"


def extract_level_from_coefficient(coef_name: str) -> str:
    """
    Extract the level name from a coefficient for labeling.
    
    Examples:
    - 'treatment[T.Placebo]' -> 'Placebo'
    - 'C(probe_response, Treatment(...))[T.about-task]' -> 'about-task'
    - 'treatment[T.Placebo]:C(probe_response, ...)[T.distracted]' -> 'Placebo × distracted'
    """
    import re
    
    # Find all [T.XXX] patterns
    matches = re.findall(r'\[T\.([^\]]+)\]', coef_name)
    
    if not matches:
        # Try simple coefficient names
        if coef_name in ["Intercept", "Group Var"]:
            return coef_name
        return coef_name.split("[")[0] if "[" in coef_name else coef_name
    
    if len(matches) == 1:
        return matches[0]
    else:
        # Interaction: join with ×
        return " × ".join(matches)


def create_forest_plot_faceted(
    data: pd.DataFrame,
    output_path: str,
    estimate_col: str = "estimate",
    se_col: str = "se",
    pvalue_col: str = "pvalue_corrected",
    measure_col: str = "measure",
    coefficient_col: str = "coefficient",
    title: str = "LMM Effects",
    effect_palette: Optional[Dict[str, str]] = None,
    exclude_effects: Optional[List[str]] = None,
    figsize_per_facet: Tuple[float, float] = (10, 4),
    formula_str: Optional[str] = None,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Create a faceted forest plot with one panel per effect type.

    Automatically parses coefficient names to determine effect types
    and creates separate facets for: mental_state, treatment, task, interaction.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with LMM results (must have estimate, se, pvalue columns).
    output_path : str
        Path to save the figure.
    estimate_col : str
        Column name for estimates.
    se_col : str
        Column name for standard errors.
    pvalue_col : str
        Column name for p-values (corrected preferred).
    measure_col : str
        Column name for measure/DV identifier.
    coefficient_col : str
        Column name for coefficient names.
    title : str
        Main title for the figure.
    effect_palette : Dict[str, str], optional
        Color palette for effect types.
    exclude_effects : List[str], optional
        Effect types to exclude (e.g., ['intercept', 'random']).
    formula_str : str, optional
        Model formula shown as a small italic annotation at the bottom of the figure.
    figsize_per_facet : Tuple[float, float]
        Size per facet panel.
    
    Returns
    -------
    Tuple[plt.Figure, List[plt.Axes]]
        The figure and list of axes.
    """
    if exclude_effects is None:
        exclude_effects = ["intercept", "random"]
    
    # Parse effect types
    data = data.copy()
    data["effect_type"] = data[coefficient_col].apply(parse_effect_type_from_coefficient)
    data["level_label"] = data[coefficient_col].apply(extract_level_from_coefficient)
    
    # Filter out excluded effects
    data = data[~data["effect_type"].isin(exclude_effects)]
    
    if len(data) == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No effects to plot", ha='center', va='center')
        return fig, [ax]
    
    # Calculate CI
    if "ci_lower" not in data.columns:
        data["ci_lower"] = data[estimate_col] - 1.96 * data[se_col]
        data["ci_upper"] = data[estimate_col] + 1.96 * data[se_col]
    
    # Get unique effect types and measures
    effect_types = [et for et in data["effect_type"].unique() if et not in exclude_effects]
    measures = data[measure_col].unique()
    
    # Default palette
    if effect_palette is None:
        effect_palette = FOREST_PLOT_EFFECT_PALETTE.copy()
        effect_palette.update({
            "mental_state": COLORS.get("green", "#9AC529"),
            "treatment": COLORS.get("lblue", "#42B9B2"),
            "belief": COLORS.get("lblue", "#42B9B2"),
            "task": COLORS.get("orange", "#F38A31"),
            "interaction": COLORS.get("pink", "#DE237B"),
        })
    
    n_facets = len(effect_types)
    fig, axes = plt.subplots(n_facets, 1, figsize=(figsize_per_facet[0], figsize_per_facet[1] * n_facets))
    
    if n_facets == 1:
        axes = [axes]
    
    for ax_idx, effect_type in enumerate(effect_types):
        ax = axes[ax_idx]
        effect_data = data[data["effect_type"] == effect_type].copy()
        
        # Create label: if single measure, just show level; otherwise measure + level
        n_measures = data[measure_col].nunique()
        if n_measures == 1:
            effect_data["plot_label"] = effect_data["level_label"]
        else:
            effect_data["plot_label"] = effect_data.apply(
                lambda row: f"{row[measure_col].replace('_', ' ').title()}: {row['level_label']}", 
                axis=1
            )
        
        # Sort by measure then level
        effect_data = effect_data.sort_values([measure_col, "level_label"])
        
        color = effect_palette.get(effect_type, "#888888")
        
        for i, (_, row) in enumerate(effect_data.iterrows()):
            is_sig = row[pvalue_col] < 0.05 if pd.notna(row[pvalue_col]) else False
            alpha = 1.0 if is_sig else 0.4
            linestyle = "-" if is_sig else "--"
            
            # CI line
            ax.plot([row["ci_lower"], row["ci_upper"]], [i, i],
                   color=color, linestyle=linestyle, linewidth=2.5, alpha=alpha)
            
            # Point estimate
            marker = "o" if is_sig else "s"
            ax.scatter(row[estimate_col], i, color=color, s=80,
                      marker=marker, zorder=10, alpha=alpha, edgecolors='white', linewidths=0.5)
        
        # Reference line
        ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
        
        # Labels
        ax.set_yticks(range(len(effect_data)))
        ax.set_yticklabels(effect_data["plot_label"].tolist(), fontsize=13)
        ax.set_xlabel("Estimate (95% CI)", fontsize=14)
        ax.set_title(f"{effect_type.replace('_', ' ').title()} Effects", fontsize=16, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        # Add legend to first panel
        if ax_idx == 0:
            sig_line = plt.Line2D([0], [0], color='black', linestyle='-', linewidth=2, label='p < 0.05')
            nonsig_line = plt.Line2D([0], [0], color='gray', linestyle='--', linewidth=2, alpha=0.5, label='p ≥ 0.05')
            ax.legend(handles=[sig_line, nonsig_line], loc='upper right', fontsize=12)

    fig.suptitle(title, fontsize=17, fontweight='bold', y=1.02)
    if formula_str:
        fig.text(0.01, 0.005, formula_str, ha="left", va="bottom",
                 fontsize=8, style="italic", color="#777777", fontfamily="monospace")
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)

    save_figure(fig, output_path)

    return fig, axes


# =============================================================================
# LABEL CLEANING — raw model coefficients → publication-ready labels
# =============================================================================


# GEE mental-state index → name.  Index 1-5 maps to the non-reference
# categories in the canonical order (on-task is the reference/last level).
_GEE_INDEX_TO_STATE: Dict[str, str] = {
    "1": "about-task",
    "2": "distracted",
    "3": "deliberate",
    "4": "spontaneous",
    "5": "blank",
}

# Fixed display order for mental states (on-task is reference → absent)
MENTAL_STATE_DISPLAY_ORDER: List[str] = [
    "about-task", "distracted", "deliberate", "spontaneous", "blank",
]


def _is_gee_numeric_index(token: str) -> bool:
    """Return True if *token* is a single-digit GEE mental-state index."""
    return bool(re.fullmatch(r"[1-5]", token.strip()))


def classify_effect_type_lmm(coefficient: str) -> str:
    """
    Classify an LMM or GEE coefficient string into an effect type.

    Parameters
    ----------
    coefficient : str
        Raw coefficient name from the model (Python or R output).

    Returns
    -------
    str
        One of: ``'intercept'``, ``'treatment'``, ``'mental_state'``,
        ``'task'``, ``'interaction'``, ``'moderator'``.

    Notes
    -----
    GEE coefficients from R carry a trailing ``:N`` index
    (``"treatmentMethylphenidate:1"``).  These are classified as
    ``'treatment'`` (not ``'interaction'``) because the index encodes
    the mental-state category, not a true interaction with another
    predictor.
    """
    c = coefficient.lower()

    # Intercepts — Python and R flavours
    if "intercept" in c or "group var" in c:
        return "intercept"

    # GEE numeric suffix only (e.g. "treatmentMethylphenidate:1")
    # Detect: ends with ":{digit}" and has no other colon segments
    parts = coefficient.split(":")
    if len(parts) == 2 and _is_gee_numeric_index(parts[-1]):
        prefix = parts[0].lower()
        if "treatment" in prefix:
            return "treatment"
        if "task" in prefix:
            return "task"
        # Any other single-predictor with GEE index → moderator
        return "moderator"

    # True interaction (multiple meaningful parts, not just a GEE index)
    if ":" in coefficient:
        return "interaction"

    if "task" in c and "mental_state" not in c:
        return "task"
    if "treatment" in c:
        return "treatment"
    if "probe_response" in c or "mental_state" in c:
        return "mental_state"
    return "moderator"


def clean_coefficient_label(
    coefficient: str,
    treatment_map: Optional[Dict[str, str]] = None,
    state_map: Optional[Dict[str, str]] = None,
    task_map: Optional[Dict[str, str]] = None,
    interaction_sep: Optional[str] = None,
) -> str:
    """
    Turn a raw model coefficient into a clean, readable label.

    Handles statsmodels bracket notation (``treatment[T.Placebo]``),
    ``C(var, Treatment(...))[T.level]`` syntax, and R-style coefficient
    names (``treatmentMethylphenidate:2``).

    Parameters
    ----------
    coefficient : str
        Raw coefficient string from the model.
    treatment_map : dict, optional
        Overrides for treatment labels.  Falls back to config.
    state_map : dict, optional
        Overrides for mental-state labels.  Falls back to config.
    task_map : dict, optional
        Overrides for task labels.  Falls back to config.
    interaction_sep : str, optional
        String used between interaction terms (default from config).

    Returns
    -------
    str
        Publication-ready label.

    Examples
    --------
    >>> clean_coefficient_label("treatment[T.Placebo]")
    'Placebo'
    >>> clean_coefficient_label(
    ...     "treatment[T.Placebo]:mental_state[T.spontaneous]"
    ... )
    'Placebo × Spontaneous'
    """
    if treatment_map is None:
        treatment_map = LABEL_TREATMENT_MAP
    if state_map is None:
        state_map = LABEL_MENTAL_STATE_MAP
    if task_map is None:
        task_map = LABEL_TASK_MAP
    if interaction_sep is None:
        interaction_sep = LABEL_INTERACTION_SEP

    # Direct match in any of the maps
    if coefficient in treatment_map:
        return treatment_map[coefficient]
    if coefficient in task_map:
        return task_map[coefficient]

    # GEE numeric-index suffix: "prefix:N" where N ∈ {1..5}
    # These encode mental-state categories, not true interactions.
    # "treatmentMethylphenidate:1"      → state name only ("About-task")
    # "adhd_severityhigh:treatment:1"   → "High Adhd × MPH (about-task)"
    # This check must come BEFORE the generic ":" interaction handler.
    if ":" in coefficient:
        parts = coefficient.split(":")
        if _is_gee_numeric_index(parts[-1]):
            state_raw = _GEE_INDEX_TO_STATE.get(parts[-1].strip(), parts[-1])
            state_clean = state_map.get(state_raw, state_raw.title())
            prefix_parts = parts[:-1]

            if len(prefix_parts) == 1:
                prefix_raw = prefix_parts[0].strip()
                # If the only prefix is the treatment term, just show state
                if "treatment" in prefix_raw.lower():
                    return state_clean
                # Otherwise show "Prefix (state)"
                prefix_clean = clean_coefficient_label(
                    prefix_raw, treatment_map, state_map, task_map, interaction_sep,
                )
                return f"{prefix_clean} ({state_raw})"
            else:
                # Multi-part prefix: clean each and join, then append state
                prefix_clean_parts = [
                    clean_coefficient_label(
                        p.strip(), treatment_map, state_map, task_map, interaction_sep,
                    )
                    for p in prefix_parts
                ]
                prefix_clean = interaction_sep.join(prefix_clean_parts)
                return f"{prefix_clean} ({state_raw})"

    # Statsmodels interaction (bracket notation, no numeric suffix)
    if ":" in coefficient:
        parts = coefficient.split(":")
        cleaned = [
            clean_coefficient_label(
                p.strip(), treatment_map, state_map, task_map,
                interaction_sep,
            )
            for p in parts
        ]
        return interaction_sep.join(cleaned)

    # Statsmodels bracket notation: extract [T.LEVEL]
    bracket_match = re.findall(r'\[T\.([^\]]+)\]', coefficient)
    if bracket_match:
        level = bracket_match[-1]
        if level.lower() in {k.lower() for k in state_map}:
            for k, v in state_map.items():
                if k.lower() == level.lower():
                    return v
        return level

    # R-style coefficient without brackets (direct map lookup)
    for raw, clean in treatment_map.items():
        if coefficient == raw:
            return clean

    # Last resort: title-case and replace underscores
    return coefficient.replace("_", " ").title()


# =============================================================================
# STEPPED FOREST PLOT — canonical shared implementation
# =============================================================================


def create_stepped_forest_plot(
    results: pd.DataFrame,
    title: str,
    lrt_results: Optional[pd.DataFrame] = None,
    formula_strings: Optional[Dict[str, str]] = None,
    effect_type_colors: Optional[Dict[str, str]] = None,
    figsize_per_panel: Optional[Tuple[int, int]] = None,
    significance_threshold: float = CORRECTION_ALPHA,
    show_formula: bool = FOREST_PLOT_SHOW_FORMULA,
    show_ll: bool = FOREST_PLOT_SHOW_LL,
    show_lrt: bool = FOREST_PLOT_SHOW_LRT,
    model_order: Optional[List[str]] = None,
) -> Optional[plt.Figure]:
    """
    Create a stepped (M0 / M1 / M2) forest plot with horizontal panels.

    This is the **canonical** implementation used by all LMM and GEE
    analysis pipelines.  Each model gets its own panel, arranged
    left-to-right.  Effects are colored by type, with significant
    effects drawn as solid bright lines and non-significant effects as
    dashed, semi-transparent lines.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked model results.  Required columns:

        * ``coefficient`` — raw coefficient name
        * ``estimate`` — point estimate (beta)
        * ``se`` — standard error
        * ``model`` — model identifier (e.g. ``"M0_treatment"``)

        Optional columns:

        * ``pvalue_corrected`` / ``pvalue`` — used for significance
        * ``effect_type`` — if absent, inferred via
          :func:`classify_effect_type_lmm`
        * ``ci_lower``, ``ci_upper`` — if absent, computed as
          estimate ± 1.96 × SE

    lrt_results : pd.DataFrame, optional
        Model-comparison table with columns ``comparison``
        (``"M1_vs_M0"`` / ``"M2_vs_M1"``), ``chi2``, ``df``,
        ``pvalue``, and optionally ``ll_null`` / ``ll_alt``,
        ``alt_model``.
    formula_strings : dict, optional
        Mapping ``{model_name: formula_str}`` to display the tested
        formula in each panel title.
    effect_type_colors : dict, optional
        ``{effect_type: hex_color}``.  Defaults to config.
    figsize_per_panel : tuple, optional
        ``(width, height)`` per panel.  Defaults to config.
    significance_threshold : float
        Alpha level for styling (default from ``config.yaml``).
    show_formula : bool
        Whether to display the formula in panel titles.
    show_ll : bool
        Whether to display Log-Likelihood values.
    show_lrt : bool
        Whether to display LRT statistics.

    Returns
    -------
    matplotlib.figure.Figure or None
        The figure, or ``None`` if there is nothing to plot.
    """
    # -- Filter out non-plottable rows -----------------------------------
    # "Intercept", "Intercept:1"…":5" (GEE), "Group Var" are never plotted.
    is_intercept = (
        results["coefficient"].str.contains("intercept", case=False, na=False)
        | results["coefficient"].str.contains("group var", case=False, na=False)
    )
    effects = results[~is_intercept].copy()
    # Also drop any row already classified as intercept
    if "effect_type" in effects.columns:
        effects = effects[effects["effect_type"] != "intercept"].copy()
    if effects.empty:
        return None

    # -- Resolve models present in data ----------------------------------
    if model_order is not None:
        # Keep only models that actually appear in the data (preserving caller order)
        _available = set(effects["model"].unique())
        model_order = [m for m in model_order if m in _available]
    else:
        # Canonical 4-panel order: M0_treatment | M0_mindstate | M1 | M2.
        # M0_mindstate is the exploratory mental-state-only baseline added
        # to test whether treatment adds explanatory power once mental_state
        # is in the model. Filtered out automatically if absent from data
        # (older runs that pre-date the M0_mindstate addition still work).
        model_order = [
            m for m in [
                "M0_treatment", "M0_mindstate",
                "M1_additive", "M2_interaction",
            ]
            if m in effects["model"].unique()
        ]
        # Fallback: any model names present, sorted
        if not model_order:
            model_order = sorted(effects["model"].unique())
    n_models = len(model_order)
    if n_models == 0:
        return None

    # -- Defaults --------------------------------------------------------
    if effect_type_colors is None:
        effect_type_colors = LABEL_EFFECT_TYPE_COLORS
    if figsize_per_panel is None:
        figsize_per_panel = FOREST_PLOT_STEPPED_FIGSIZE

    # Compute effect_type if missing
    if "effect_type" not in effects.columns:
        effects["effect_type"] = effects["coefficient"].apply(
            classify_effect_type_lmm
        )

    # Compute CIs if missing
    if "ci_lower" not in effects.columns:
        effects["ci_lower"] = effects["estimate"] - 1.96 * effects["se"]
        effects["ci_upper"] = effects["estimate"] + 1.96 * effects["se"]

    # Pick p-value column
    pval_col = (
        "pvalue_corrected"
        if "pvalue_corrected" in effects.columns
        else "pvalue"
    )

    # -- Build figure (1 row, n_models columns) --------------------------
    fig_w = figsize_per_panel[0] * n_models
    fig_h = figsize_per_panel[1]
    fig, axes = plt.subplots(
        1, n_models, figsize=(fig_w, fig_h), sharey=False,
    )
    if n_models == 1:
        axes = [axes]

    # Effect-type ordering within each panel
    _etype_order = {
        "treatment": 0, "mental_state": 1, "task": 2,
        "moderator": 3, "interaction": 4, "other": 5,
    }

    # Canonical mental-state sort key (GEE labels already cleaned to
    # state names; LMM bracket names extracted below)
    _state_sort: Dict[str, int] = {
        s: i for i, s in enumerate(MENTAL_STATE_DISPLAY_ORDER)
    }

    def _state_sort_key(coef: str) -> int:
        """Return sort position of the mental-state embedded in *coef*."""
        coef_l = coef.lower()
        # GEE numeric suffix ":N"
        m = re.search(r":([1-5])$", coef)
        if m:
            state = _GEE_INDEX_TO_STATE.get(m.group(1), "")
            return _state_sort.get(state, 99)
        # Statsmodels bracket [T.LEVEL]
        m2 = re.search(r"\[T\.([^\]]+)\]", coef)
        if m2:
            return _state_sort.get(m2.group(1).lower(), 99)
        # Plain state name substring
        for state, idx in _state_sort.items():
            if state in coef_l:
                return idx
        return 99

    # -- Resolve descriptive winner of the two M0 baselines (if reported) --
    # winner_M0_aic / winner_M0_bic are stamped per-row by run_stepped_lmm.
    # They describe which baseline fits better by ΔAIC/ΔBIC (rule of thumb
    # |Δ| > 2). NOT a test — used only to draw a thick coloured border
    # around the winning panel as a quick visual cue.
    winner_aic = winner_bic = ""
    if lrt_results is not None and not lrt_results.empty:
        if "winner_M0_aic" in lrt_results.columns:
            vals = lrt_results["winner_M0_aic"].dropna().unique()
            winner_aic = str(vals[0]) if len(vals) == 1 else ""
        if "winner_M0_bic" in lrt_results.columns:
            vals = lrt_results["winner_M0_bic"].dropna().unique()
            winner_bic = str(vals[0]) if len(vals) == 1 else ""

    for ax_idx, model in enumerate(model_order):
        ax = axes[ax_idx]
        md = effects[effects["model"] == model].copy()

        # Primary sort: effect type, secondary sort: mental-state order
        md["_etype_sort"] = (
            md["effect_type"].map(_etype_order).fillna(6).astype(int)
        )
        md["_state_sort"] = md["coefficient"].apply(_state_sort_key)
        md = md.sort_values(
            ["_etype_sort", "_state_sort", "coefficient"],
        ).reset_index(drop=True)

        # -- Plot each coefficient ---------------------------------------
        for i, (_, row) in enumerate(md.iterrows()):
            est = row["estimate"]
            ci_lo = row["ci_lower"]
            ci_hi = row["ci_upper"]
            p = row.get(pval_col, np.nan)
            is_sig = p < significance_threshold if pd.notna(p) else False

            color = effect_type_colors.get(
                row.get("effect_type", "other"), "#666666",
            )
            alpha = 1.0 if is_sig else 0.4
            ls = "-" if is_sig else "--"
            marker = "o" if is_sig else "s"

            # CI line
            ax.plot(
                [ci_lo, ci_hi], [i, i],
                color=color, linestyle=ls, linewidth=2.5, alpha=alpha,
            )
            # Point estimate
            ax.scatter(
                est, i, color=color, s=100, marker=marker,
                zorder=10, alpha=alpha,
                edgecolors="black", linewidths=1,
            )

        # -- Null-effect line and axis labels ----------------------------
        ax.axvline(0, color="#666666", linestyle="--", linewidth=1,
                   alpha=0.7)

        # Clean y-tick labels
        labels = [
            clean_coefficient_label(row["coefficient"])
            for _, row in md.iterrows()
        ]
        ax.set_yticks(range(len(md)))
        ax.set_yticklabels(labels, fontsize=13)
        ax.set_xlabel("Estimate β (95% CI)", fontsize=15)

        # -- Panel title: model name + formula + LRT + LL ----------------
        title_lines = [
            model.replace("_", " ").title()
        ]

        # formula rendered separately below the panel (not as bold title line)

        if lrt_results is not None and not lrt_results.empty:
            # -- Resolve all LRT rows that *land* in this panel --------------
            # A panel can host multiple LRT annotations when several null
            # models are tested against the same alt model (e.g. M1_additive
            # is the alt model for both M1_vs_M0 — mental-state main effect —
            # and M1_vs_M0_mindstate — treatment main effect, exploratory).
            # We collect every row whose alt_model matches this panel and
            # whose χ²/p-value are populated (the AIC-only row for the two
            # M0 baselines is surfaced separately below).
            lrt_rows_for_panel: List[pd.Series] = []
            prev_model = model_order[ax_idx - 1] if ax_idx > 0 else None
            has_alt_col = "alt_model" in lrt_results.columns

            if ax_idx > 0:
                if has_alt_col:
                    # Modern path: pick every LRT row whose alt_model is this
                    # panel and has a populated p-value. If none qualify (e.g.
                    # the M0_mindstate panel hosts only the AIC-only row), we
                    # leave lrt_rows_for_panel empty — do NOT fall through to
                    # the legacy lookup, which would attach the wrong LRT to
                    # this panel.
                    candidates = lrt_results[
                        lrt_results["alt_model"] == model
                    ].copy()
                    valid_lrt = candidates[candidates["pvalue"].notna()]
                    # Order non-exploratory rows first so the canonical LRT
                    # appears above any exploratory ones in the panel title.
                    if "exploratory" in valid_lrt.columns:
                        is_explor = (
                            valid_lrt["exploratory"]
                            .fillna(False).astype(bool)
                        )
                        valid_lrt = pd.concat(
                            [valid_lrt[~is_explor], valid_lrt[is_explor]],
                            ignore_index=True,
                        )
                    lrt_rows_for_panel = [
                        r for _, r in valid_lrt.iterrows()
                    ]
                else:
                    # Legacy path: tables without alt_model come from the old
                    # 3-panel runs. Use the canonical M1_vs_M0 / M2_vs_M1
                    # mapping or null_model lookup as before.
                    if "null_model" in lrt_results.columns and prev_model is not None:
                        legacy = lrt_results[
                            lrt_results["null_model"] == prev_model
                        ]
                        if not legacy.empty:
                            lrt_rows_for_panel.append(legacy.iloc[0])
                    if not lrt_rows_for_panel:
                        _comp_map = {
                            "M1_additive": "M1_vs_M0",
                            "M2_interaction": "M2_vs_M1",
                        }
                        comp_name = _comp_map.get(model)
                        if comp_name:
                            legacy = lrt_results[
                                lrt_results["comparison"] == comp_name
                            ]
                            if not legacy.empty:
                                lrt_rows_for_panel.append(legacy.iloc[0])

            # -- LRT title lines (one per row collected above) ---------------
            if show_lrt:
                for r in lrt_rows_for_panel:
                    chi2 = r.get("chi2", np.nan)
                    pval = r.get("pvalue", np.nan)
                    df_val = r.get("df", np.nan)
                    if pd.notna(pval) and pd.notna(chi2) and pd.notna(df_val):
                        p_str = (
                            f"p={pval:.3f}" if pval >= 0.001 else "p<0.001"
                        )
                        sig_mark = (
                            "*" if pval < significance_threshold else ""
                        )
                        null_label = str(r.get("null_model", "")).replace(
                            "M0_", "M0_"
                        )  # keep as-is, just defensive
                        is_explor = bool(r.get("exploratory", False))
                        tag = " (exploratory)" if is_explor else ""
                        prefix = (
                            f"LRT vs {null_label}"
                            if null_label else "LRT"
                        )
                        title_lines.append(
                            f"{prefix}: χ²({int(df_val)})="
                            f"{chi2:.2f}, {p_str}{sig_mark}{tag}"
                        )

            # -- ΔAIC / ΔBIC line for the M0_mindstate panel ----------------
            # The two M0 baselines are NOT nested, so they are compared via
            # AIC/BIC, not LRT. The dedicated row in lrt_results carries
            # delta_aic / delta_bic; we surface it here as an exploratory
            # annotation on the M0_mindstate panel.
            if model == "M0_mindstate" and "comparison" in lrt_results.columns:
                aic_row = lrt_results[
                    lrt_results["comparison"] == "M0_mindstate_vs_M0_treatment"
                ]
                if not aic_row.empty:
                    d_aic = aic_row["delta_aic"].values[0] if "delta_aic" in aic_row.columns else np.nan
                    d_bic = aic_row["delta_bic"].values[0] if "delta_bic" in aic_row.columns else np.nan
                    if pd.notna(d_aic) and pd.notna(d_bic):
                        title_lines.append(
                            f"ΔAIC={d_aic:+.2f}, ΔBIC={d_bic:+.2f} "
                            f"vs M0_treatment (exploratory)"
                        )

            # -- LL line (every panel) --------------------------------------
            if show_ll:
                # Use the first row landing on this panel for ll_alt; for
                # the very first panel we look up ll_null from any LRT row
                # that uses this model as null_model.
                if ax_idx == 0:
                    if "null_model" in lrt_results.columns:
                        ref = lrt_results[
                            lrt_results["null_model"] == model
                        ]
                    else:
                        ref = lrt_results[
                            lrt_results["comparison"] == "M1_vs_M0"
                        ]
                    if not ref.empty and "ll_null" in ref.columns:
                        llf = ref["ll_null"].dropna()
                        if not llf.empty:
                            short = model.split("_")[0]
                            title_lines.append(
                                f"LL({short})={llf.values[0]:.2f}"
                            )
                elif lrt_rows_for_panel:
                    r = lrt_rows_for_panel[0]
                    if "ll_alt" in r.index and pd.notna(r["ll_alt"]):
                        short = model.split("_")[0]
                        title_lines.append(
                            f"LL({short})={r['ll_alt']:.2f}"
                        )

        # -- Winner-of-M0 highlight (descriptive, exploratory) --------------
        # Thick coloured border on the M0 baseline that fits better by ΔAIC,
        # plus a "★ Best baseline" tag in the title.  The tag also reports
        # whether BIC agrees, since BIC penalises complexity more strongly.
        is_winner_panel = bool(
            winner_aic
            and winner_aic != "tie"
            and model == winner_aic
        )
        if is_winner_panel:
            agree = (winner_bic == winner_aic)
            star_tag = "★ Best baseline (AIC"
            star_tag += " & BIC)" if agree else f", BIC: {winner_bic or 'n/a'})"
            title_lines.append(star_tag)

        ax.set_title(
            "\n".join(title_lines), fontsize=15, fontweight="bold",
        )
        if show_formula and formula_strings and model in formula_strings:
            _annotate_formula(ax, formula_strings[model])
        ax.grid(axis="x", alpha=0.3)
        ax.invert_yaxis()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if is_winner_panel:
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(3.0)
                ax.spines[side].set_color("#1f77b4")

    # -- Legend on last panel ---------------------------------------------
    _seen = {}
    legend_handles = []
    for _, row in effects.iterrows():
        et = row.get("effect_type", "other")
        if et not in _seen and et != "intercept":
            _seen[et] = True
            c = effect_type_colors.get(et, "#666666")
            legend_handles.append(
                mpatches.Patch(
                    color=c,
                    label=et.replace("_", " ").title(),
                )
            )
    # Significance indicators
    legend_handles.append(
        plt.Line2D(
            [0], [0], color="gray", linestyle="-",
            linewidth=2.5, label="p < 0.05",
        )
    )
    legend_handles.append(
        plt.Line2D(
            [0], [0], color="gray", linestyle="--",
            linewidth=2.5, alpha=0.4, label="p ≥ 0.05",
        )
    )
    axes[-1].legend(
        handles=legend_handles, loc="lower right",
        fontsize=12, framealpha=0.9,
    )

    # tight_layout() does not know about fig.suptitle (it only reasons about
    # axes/subplot content), and the fixed subplots_adjust(top=0.98) below
    # pushes every panel almost to the figure's top edge regardless — so a
    # suptitle placed at y=1.02 (outside the axes area) had no reserved
    # room and visually collided with the panel titles for any title long
    # enough to wrap or sit close to the top (e.g. the binomial-GLMM forest
    # titles, longer than the original LMM ones this layout was tuned for).
    # rect=(0, 0, 1, 0.92) reserves the top 8% of the figure for the
    # suptitle BEFORE tight_layout lays out the panels, so panel content
    # never reaches into that band; the suptitle itself is then placed
    # inside that reserved band (y=0.97), not above the figure entirely.
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.97)
    plt.tight_layout(pad=0.5, rect=(0, 0, 1, 0.92))
    plt.subplots_adjust(left=0.05, right=0.98, bottom=0.05)
    return fig


def get_significance_from_gee(csv_path: str, use_corrected: bool = True) -> Dict[str, float]:
    """
    Extract significance p-values from GEE results CSV for use in raincloud plots.
    
    Parameters
    ----------
    csv_path : str
        Path to GEE results CSV file.
    use_corrected : bool
        If True, use Bonferroni-corrected p-values.
    
    Returns
    -------
    Dict[str, float]
        Dictionary mapping mental state names to p-values.
    """
    if not os.path.exists(csv_path):
        return {}
    
    data = pd.read_csv(csv_path)
    
    # Map coefficient indices to mental state names
    INDEX_TO_STATE = {
        "1": "about-task",
        "2": "distracted",
        "3": "deliberate", 
        "4": "spontaneous",
        "5": "blank"
    }
    
    pval_col = "pvalue_corrected" if use_corrected and "pvalue_corrected" in data.columns else "pvalue"
    
    significance = {}
    for _, row in data.iterrows():
        coef = row.get("coefficient", "")
        if "treatment" in str(coef).lower() and ":" in str(coef):
            # Extract mental state from coefficient like "treatmentMethylphenidate:1"
            idx = coef.split(":")[-1]
            mental_state = INDEX_TO_STATE.get(idx, idx)
            if pd.notna(row[pval_col]):
                significance[mental_state] = row[pval_col]
    
    return significance


def create_spaghetti_grid(
    df: pd.DataFrame,
    y_col: str,
    ylabel: str,
    title: str,
    treatment_col: str = "treatment",
    states: Optional[List[str]] = None,
) -> plt.Figure:
    """
    2×3 grid of per-subject paired spaghetti plots — one panel per mental state.

    Each subject is drawn as a thin line connecting their Placebo and
    Methylphenidate values, with jittered scatter dots at each endpoint.
    A thick coloured marker shows the group mean ± 95 % CI.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: probe_response, ID, treatment_col, y_col.
        Aggregated to subject means via pivot_table (aggfunc="mean") so
        probe-level data is also accepted.
    y_col : str
        Column to plot on the y-axis.
    ylabel : str
        Y-axis label.
    title : str
        Overall figure suptitle.
    treatment_col : str
        Column containing treatment labels (default "treatment").
    states : list of str, optional
        Mental states to include, in panel order. Defaults to KEY_MENTAL_STATES.

    Returns
    -------
    plt.Figure
    """
    if states is None:
        states = KEY_MENTAL_STATES

    state_labels = {
        "on-task": "On-task", "about-task": "About-task",
        "distracted": "Distracted", "deliberate": "Deliberate",
        "spontaneous": "Spontaneous", "blank": "Blank",
    }
    treatment_order = ["Placebo", "Methylphenidate"]
    treatment_tick_labels = ["Placebo", "MPH"]
    color_placebo, color_mph = TREATMENT_PALETTE[0], TREATMENT_PALETTE[1]

    ncols = 3
    nrows = int(np.ceil(len(states) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 4.0))
    axes_flat = axes.flatten() if nrows * ncols > 1 else [axes]

    rng = np.random.default_rng(seed=42)

    for i, state in enumerate(states):
        ax = axes_flat[i]
        state_df = df[df["probe_response"] == state].copy()

        wide = state_df.pivot_table(
            index="ID",
            columns=treatment_col,
            values=y_col,
            aggfunc="mean",
        )

        # Per-subject connecting lines
        for subj in wide.index:
            pcb = wide.loc[subj].get("Placebo", np.nan)
            mph = wide.loc[subj].get("Methylphenidate", np.nan)
            if pd.notna(pcb) and pd.notna(mph):
                ax.plot([0, 1], [pcb, mph], color="#BBBBBB", lw=0.7,
                        alpha=0.45, zorder=1)

        # Per-treatment jittered scatter and mean ± 95 % CI
        for j, (trt, color) in enumerate(
            zip(treatment_order, [color_placebo, color_mph])
        ):
            if trt not in wide.columns:
                continue
            vals = wide[trt].dropna()
            jitter = rng.uniform(-0.06, 0.06, size=len(vals))
            ax.scatter(
                np.full(len(vals), j) + jitter, vals,
                color=color, alpha=0.40, s=26, zorder=2,
            )
            if len(vals) >= 2:
                mean_v = vals.mean()
                sem_v = vals.sem()
                ax.plot(j, mean_v, "D", color=color, ms=9, zorder=5,
                        markeredgecolor="white", markeredgewidth=0.8)
                ax.errorbar(j, mean_v, yerr=1.96 * sem_v, color=color,
                            lw=2.5, capsize=5, capthick=2, zorder=5)

        ax.set_title(state_labels.get(state, state), fontsize=15,
                     fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(treatment_tick_labels, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(states), nrows * ncols):
        axes_flat[j].set_visible(False)

    handles = [
        mpatches.Patch(color=color_placebo, label="Placebo"),
        mpatches.Patch(color=color_mph, label="MPH"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=14, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


def create_barplot_scatter_plot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    significance: Optional[Dict[str, str]] = None,
    key_mental_states: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create barplot with individual scatter points and connecting lines.
    
    Alternative to raincloud showing mean ± SEM with paired subject lines.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis (categorical, typically mental state)
    y : str
        Column for y-axis (numeric, typically proportion)
    hue : str
        Column for grouping/color (typically treatment)
    title : str
        Plot title
    ylabel : str
        Y-axis label
    significance : dict, optional
        Significance markers per x category
    key_mental_states : list, optional
        Order of mental states. If None, uses KEY_MENTAL_STATES from config.
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Order of mental states
    states_order = key_mental_states if key_mental_states else KEY_MENTAL_STATES
    x_order = [s for s in states_order if s in data[x].unique()]
    
    # Bar plot with error bars (mean ± SEM)
    sns.barplot(
        data=data, x=x, y=y, hue=hue,
        order=x_order,
        palette=TREATMENT_PALETTE,
        alpha=0.6,
        ci=68,
        capsize=0.1,
        ax=ax,
        zorder=2
    )
    
    # Draw connecting lines and scatter points with aligned positions
    if "ID" in data.columns:
        treatments = data[hue].unique()
        if len(treatments) == 2:
            rng = np.random.default_rng(42)
            
            dodge_width = 0.4
            x_offset = dodge_width / 2
            jitter_range = 0.1
            
            pos_data = []
            
            for i, state in enumerate(x_order):
                state_data = data[data[x] == state]
                
                for subj in state_data["ID"].unique():
                    subj_state_data = state_data[state_data["ID"] == subj]
                    subj_treatments = subj_state_data[hue].unique()
                    
                    for trt in subj_treatments:
                        trt_data = subj_state_data[subj_state_data[hue] == trt]
                        if len(trt_data) > 0:
                            y_val = trt_data[y].iloc[0]
                            base_x = i - x_offset if trt == treatments[0] else i + x_offset
                            jittered_x = base_x + rng.uniform(-jitter_range, jitter_range)
                            
                            pos_data.append({
                                'ID': subj,
                                'state': state,
                                'treatment': trt,
                                'x': jittered_x,
                                'y': y_val,
                                'state_idx': i
                            })
            
            pos_df = pd.DataFrame(pos_data)
            
            # Draw connecting lines
            for subj in pos_df['ID'].unique():
                subj_data = pos_df[pos_df['ID'] == subj]
                if len(subj_data) == 2:
                    sorted_data = subj_data.sort_values('x')
                    ax.plot(sorted_data['x'].values, sorted_data['y'].values,
                            color='grey', alpha=0.25, linewidth=0.7, zorder=2.5)
            
            # Draw scatter points
            for trt_idx, trt in enumerate(treatments):
                trt_data = pos_df[pos_df['treatment'] == trt]
                color = TREATMENT_PALETTE[trt_idx % len(TREATMENT_PALETTE)]
                ax.scatter(trt_data['x'], trt_data['y'], 
                          c=color, alpha=0.7, s=50, zorder=3, 
                          edgecolors='white', linewidth=0.5)
        else:
            # Fallback: regular stripplot
            sns.stripplot(
                data=data, x=x, y=y, hue=hue,
                order=x_order,
                palette=TREATMENT_PALETTE,
                dodge=True,
                jitter=0.15,
                alpha=0.7,
                size=7,
                ax=ax,
                zorder=3
            )
    
    # Significance markers
    if significance:
        y_max = data[y].max()
        y_range = data[y].max() - data[y].min()
        
        for i, state in enumerate(x_order):
            if state in significance:
                stars = significance[state]
                if stars:
                    x_pos = i
                    y_pos = y_max + 0.05 * y_range
                    ax.plot([x_pos - 0.2, x_pos + 0.2], [y_pos, y_pos], 
                            'k-', linewidth=1.5)
                    ax.text(x_pos, y_pos + 0.02 * y_range, stars, 
                            ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_xlabel("Mental State", fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = list(dict.fromkeys(labels))
    if len(unique_labels) >= 2:
        ax.legend(handles[:2], unique_labels[:2], title="Treatment", 
                  loc='upper right', frameon=True)
    
    plt.xticks(rotation=0)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig


def create_barplot_scatter_by_treatment(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    significance: Optional[Dict[str, str]] = None,
    key_mental_states: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create barplot with X=treatment, grouped by mental state (hue).
    
    Alternative view showing each treatment with mental states as hue.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis (typically treatment)
    y : str
        Column for y-axis (numeric, typically proportion)
    hue : str
        Column for grouping/color (typically mental state)
    title : str
        Plot title
    ylabel : str
        Y-axis label
    significance : dict, optional
        Significance markers per x category
    key_mental_states : list, optional
        Order of mental states for hue legend
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Order of mental states for hue
    states_order = key_mental_states if key_mental_states else KEY_MENTAL_STATES
    hue_order = [s for s in states_order if s in data[hue].unique()]
    
    # Bar plot with error bars
    mental_state_colors = list(COLORS.values())[:len(hue_order)]
    if "about-task" in hue_order:
        mental_state_colors[hue_order.index("about-task")] = ABOUT_TASK_COLOR  # avoid MPH collision
    sns.barplot(
        data=data, x=x, y=y, hue=hue,
        hue_order=hue_order,
        palette=mental_state_colors,
        alpha=0.6,
        ci=68,
        capsize=0.1,
        ax=ax,
        zorder=2
    )
    
    # Scatter points
    sns.stripplot(
        data=data, x=x, y=y, hue=hue,
        hue_order=hue_order,
        palette=mental_state_colors,
        dodge=True,
        jitter=0.15,
        alpha=0.6,
        size=5,
        ax=ax,
        zorder=3
    )
    
    # Add connecting lines between means of same mental state across treatments
    treatment_levels = list(data[x].unique())
    if hasattr(data[x], 'cat'):
        treatment_levels = list(data[x].cat.categories)
    elif all(t in treatment_levels for t in ["Methylphenidate", "Placebo"]):
        treatment_levels = ["Methylphenidate", "Placebo"]
    
    n_hues = len(hue_order)
    bar_width = 0.8 # Default seaborn bar width
    
    for i, ms in enumerate(hue_order):
        x_coords = []
        y_coords = []
        for j, trt in enumerate(treatment_levels):
            subset = data[(data[x] == trt) & (data[hue] == ms)]
            if not subset.empty:
                val = subset[y].mean()
                if not np.isnan(val):
                    offset = (i - (n_hues - 1) / 2) * (bar_width / n_hues)
                    x_coords.append(j + offset)
                    y_coords.append(val)
        
        if len(x_coords) > 1:
            # Draw lines on top (zorder=4)
            ax.plot(x_coords, y_coords, color=mental_state_colors[i], 
                    linestyle='-', linewidth=2.5, alpha=0.9, zorder=4)
            
            # Draw mean markers as diamonds (zorder=5)
            ax.scatter(x_coords, y_coords, color=mental_state_colors[i], 
                       marker='D', s=50, edgecolor='white', linewidth=1.0, 
                       alpha=1.0, zorder=5)
    
    # Significance markers
    if significance:
        y_max = data[y].max()
        y_range = data[y].max() - data[y].min()
        
        treatments = data[x].unique()
        for i, trt in enumerate(treatments):
            if trt in significance:
                stars = significance[trt]
                if stars:
                    x_pos = i
                    y_pos = y_max + 0.05 * y_range
                    ax.plot([x_pos - 0.2, x_pos + 0.2], [y_pos, y_pos], 
                            'k-', linewidth=1.5)
                    ax.text(x_pos, y_pos + 0.02 * y_range, stars, 
                            ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_xlabel("Treatment", fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = list(dict.fromkeys(labels))
    ax.legend(handles[:len(hue_order)], unique_labels[:len(hue_order)], 
              title="Mental State", loc='upper right', frameon=True)
    
    plt.xticks(rotation=0)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig


def create_boxplot_by_treatment(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    significance: Optional[Dict[str, str]] = None,
    key_mental_states: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create boxplot with X=treatment, grouped by mental state (hue).
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis (typically treatment)
    y : str
        Column for y-axis (numeric, typically proportion)
    hue : str
        Column for grouping/color (typically mental state)
    title : str
        Plot title
    ylabel : str
        Y-axis label
    significance : dict, optional
        Significance markers per x category
    key_mental_states : list, optional
        Order of mental states for hue legend
        
    Returns
    -------
    plt.Figure
    """
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Order of mental states for hue
    states_order = key_mental_states if key_mental_states else KEY_MENTAL_STATES
    hue_order = [s for s in states_order if s in data[hue].unique()]
    
    # Box plot
    mental_state_colors = list(COLORS.values())[:len(hue_order)]
    if "about-task" in hue_order:
        mental_state_colors[hue_order.index("about-task")] = ABOUT_TASK_COLOR  # avoid MPH collision
    sns.boxplot(
        data=data, x=x, y=y, hue=hue,
        hue_order=hue_order,
        palette=mental_state_colors,
        width=0.7,
        ax=ax,
        zorder=2,
        showfliers=False
    )
    
    # Scatter points
    sns.stripplot(
        data=data, x=x, y=y, hue=hue,
        hue_order=hue_order,
        palette=mental_state_colors,
        dodge=True,
        jitter=0.15,
        alpha=0.6,
        size=5,
        ax=ax,
        zorder=3
    )
    
    # Add connecting lines between means of same mental state across treatments
    treatment_levels = list(data[x].unique())
    # Try to keep the order seen on the plot
    if hasattr(data[x], 'cat'):
        treatment_levels = list(data[x].cat.categories)
    elif all(t in treatment_levels for t in ["Methylphenidate", "Placebo"]):
        treatment_levels = ["Methylphenidate", "Placebo"]
    
    n_hues = len(hue_order)
    box_width = 0.7
    
    for i, ms in enumerate(hue_order):
        x_coords = []
        y_coords = []
        for j, trt in enumerate(treatment_levels):
            # Mean of the proportion for this mental state and treatment
            subset = data[(data[x] == trt) & (data[hue] == ms)]
            if not subset.empty:
                val = subset[y].mean()
                if not np.isnan(val):
                    # Offset for this hue level (matches seaborn's dodge logic)
                    offset = (i - (n_hues - 1) / 2) * (box_width / n_hues)
                    x_coords.append(j + offset)
                    y_coords.append(val)
        
        if len(x_coords) > 1:
            # Draw lines on top of boxes and points (zorder=4)
            ax.plot(x_coords, y_coords, color=mental_state_colors[i], 
                    linestyle='-', linewidth=2.5, alpha=0.9, zorder=4)
            
            # Draw mean markers as diamonds (zorder=5)
            ax.scatter(x_coords, y_coords, color=mental_state_colors[i], 
                       marker='D', s=50, edgecolor='white', linewidth=1.0, 
                       alpha=1.0, zorder=5)
    
    # Significance markers
    if significance:
        y_max = data[y].max()
        y_range = data[y].max() - data[y].min()
        
        treatments = data[x].unique()
        for i, trt in enumerate(treatments):
            if trt in significance:
                stars = significance[trt]
                if stars:
                    x_pos = i
                    y_pos = y_max + 0.05 * y_range
                    ax.plot([x_pos - 0.2, x_pos + 0.2], [y_pos, y_pos], 
                            'k-', linewidth=1.5)
                    ax.text(x_pos, y_pos + 0.02 * y_range, stars, 
                            ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_xlabel("Treatment", fontsize=14, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # Legend
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = list(dict.fromkeys(labels))
    ax.legend(handles[:len(hue_order)], unique_labels[:len(hue_order)], 
              title="Mental State", loc='upper right', frameon=True)
    
    plt.xticks(rotation=0)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    
    return fig


def create_boxplot_with_strip(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    title: str,
    ylabel: str,
    significance: Optional[Dict[str, str]] = None,
    key_mental_states: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create a dual-panel plot: top boxplot with strip and bottom delta barplot.

    Top: Boxes colored by mental state (NPG); MPH solid, Placebo hatched.
    Bottom: Barplot showing Mean(Methylphenidate) - Mean(Placebo) for each state.

    Parameters
    ----------
    data : pd.DataFrame
        Data to plot
    x : str
        Column for x-axis (categorical mental states)
    y : str
        Column for y-axis (numeric, e.g. proportion)
    hue : str
        Column for treatment grouping (MPH solid, Placebo hatched)
    title : str
        Plot title
    ylabel : str
        Y-axis label
    significance : dict, optional
        Significance markers per x category
    key_mental_states : list, optional
        Order of mental states.
    """
    from matplotlib.patches import Patch

    # === Plot configuration — every size lives here, nothing hardcoded below ===
    MM_PER_IN = 25.4
    CONFIG = {
        # canvas, mm — full double-column width; 6 categories need the room
        # for "deliberate"/"spontaneous" tick labels without colliding
        "width_mm": 180.0,
        "height_mm": 118.0,
        "height_ratios": [3.0, 1.1],
        "hspace": 0.06,
        "xtick_rotation_deg": 20.0,  # avoids collision between long state names

        # type, pt
        "font_axis_title_pt": 11.0,
        "font_tick_pt": 9.0,
        "font_legend_pt": 9.0,
        "font_legend_title_pt": 9.5,
        "font_sig_pt": 11.0,

        # geometry
        "box_offset": 0.20,
        "box_width": 0.34,
        "scatter_jitter": 0.065,
        "scatter_size": 10,
        "delta_bar_width": 0.55,
        "delta_jitter": 0.09,
    }

    fig, (ax_main, ax_delta) = plt.subplots(
        2, 1,
        figsize=(CONFIG["width_mm"] / MM_PER_IN, CONFIG["height_mm"] / MM_PER_IN),
        sharex=True,
        gridspec_kw={'height_ratios': CONFIG["height_ratios"], 'hspace': CONFIG["hspace"]},
    )

    states_order = key_mental_states if key_mental_states else KEY_MENTAL_STATES
    x_order = [s for s in states_order if s in data[x].unique()]
    n_x = len(x_order)

    # Placebo first (light), MPH second (dark)
    hue_order = (["Placebo", "Methylphenidate"]
                 if "Placebo" in data[hue].unique()
                 else sorted(data[hue].unique()))

    # NPG colors per mental state
    npg_colors = list(COLORS.values())
    cat_colors = [npg_colors[i % len(npg_colors)] for i in range(n_x)]
    if "about-task" in x_order:
        cat_colors[x_order.index("about-task")] = ABOUT_TASK_COLOR  # avoid MPH collision

    # Alpha encoding — Placebo lighter/hollow, MPH darker/filled
    ALPHA_BOX = [0.20, 0.62]
    ALPHA_SCAT = [0.35, 0.75]
    ALPHA_LINE = [0.55, 0.90]

    BOX_OFFSET = CONFIG["box_offset"]
    BOX_WIDTH = CONFIG["box_width"]
    SCAT_JIT = CONFIG["scatter_jitter"]

    rng = np.random.default_rng(42)

    # --- TOP PANEL: Boxplots — MPH solid, Placebo hatched ---
    for i, state in enumerate(x_order):
        cat_color = cat_colors[i]
        for j, trt in enumerate(hue_order):
            vals = data[(data[x] == state) & (data[hue] == trt)][y].dropna().values
            if len(vals) == 0:
                continue
            is_placebo = (trt == "Placebo")
            x_center = i + (j * 2 - 1) * BOX_OFFSET
            box_fc = "none" if is_placebo else cat_color
            ax_main.boxplot(
                vals,
                positions=[x_center],
                widths=BOX_WIDTH,
                patch_artist=True,
                showfliers=False,
                zorder=2,
                boxprops=dict(facecolor=box_fc,
                              alpha=ALPHA_BOX[j] if not is_placebo else 1.0,
                              edgecolor=cat_color, linewidth=0.8,
                              hatch="//" if is_placebo else None),
                medianprops=dict(color=cat_color, linewidth=2.0),
                whiskerprops=dict(color=cat_color,
                                  alpha=min(ALPHA_BOX[j] + 0.2, 1.0), linewidth=0.9),
                capprops=dict(color=cat_color,
                              alpha=min(ALPHA_BOX[j] + 0.2, 1.0), linewidth=0.9),
            )

    # --- TOP PANEL: Scatter points + lines ---
    pos_data = []
    for i, state in enumerate(x_order):
        cat_color = cat_colors[i]
        for j, trt in enumerate(hue_order):
            mask = (data[x] == state) & (data[hue] == trt)
            vals = data[mask][y].dropna().values
            if len(vals) == 0:
                continue
            is_placebo = (trt == "Placebo")
            x_center = i + (j * 2 - 1) * BOX_OFFSET
            jit = rng.uniform(-SCAT_JIT, SCAT_JIT, len(vals))
            x_jit = x_center + jit
            if is_placebo:
                ax_main.scatter(x_jit, vals, facecolors="none", edgecolors=cat_color,
                                alpha=ALPHA_SCAT[j], s=CONFIG["scatter_size"], zorder=3,
                                linewidths=0.7)
            else:
                ax_main.scatter(x_jit, vals,
                                color=cat_color, alpha=ALPHA_SCAT[j],
                                s=CONFIG["scatter_size"], zorder=3, edgecolor="none", linewidth=0)
            if "ID" in data.columns:
                ids = data[mask]["ID"].values
                for sid, xv, yv in zip(ids, x_jit, vals):
                    pos_data.append({'ID': sid, 'state': state, 'treatment': trt,
                                     'x': float(xv), 'y': float(yv)})

    if pos_data:
        pos_df = pd.DataFrame(pos_data)
        for state in x_order:
            state_df = pos_df[pos_df['state'] == state]
            for sid in state_df['ID'].unique():
                subj_df = state_df[state_df['ID'] == sid].sort_values('x')
                if len(subj_df) == 2:
                    ax_main.plot(subj_df['x'].values, subj_df['y'].values,
                                 color='#999999', alpha=0.13, linewidth=0.5, zorder=2.5)

    # --- TOP PANEL: Mean connecting lines (white halo keeps them legible over strips) ---
    for j, trt in enumerate(hue_order):
        if trt not in data[hue].unique():
            continue
        mean_xs, mean_ys = [], []
        for i, state in enumerate(x_order):
            vals = data[(data[x] == state) & (data[hue] == trt)][y].dropna()
            if len(vals) > 0:
                mean_xs.append(i + (j * 2 - 1) * BOX_OFFSET)
                mean_ys.append(float(vals.mean()))
        if len(mean_xs) > 1:
            ax_main.plot(mean_xs, mean_ys, color="white",
                         linewidth=3.4, alpha=0.9, zorder=3.8, solid_capstyle="round")
            ax_main.plot(mean_xs, mean_ys, color="#2A2A2A",
                         linewidth=1.6, alpha=ALPHA_LINE[j], zorder=4,
                         linestyle="-" if trt == "Methylphenidate" else "--",
                         solid_capstyle="round", dash_capstyle="round")

    # --- TOP PANEL: Significance markers ---
    if significance:
        y_max = data[y].max()
        y_range = data[y].max() - data[y].min()
        for i, state in enumerate(x_order):
            if state in significance:
                pval = significance[state]
                # Convert p-value to symbol if it's a number
                if isinstance(pval, (float, int, np.number)):
                    stars = get_significance_symbol(float(pval))
                else:
                    stars = str(pval)

                if stars and stars != "ns":
                    y_pos = y_max + 0.05 * y_range
                    ax_main.plot([i - 0.3, i + 0.3], [y_pos, y_pos], color="#333333", linewidth=1.0)
                    ax_main.text(i, y_pos + 0.012 * y_range, stars,
                                 ha='center', va='bottom',
                                 fontsize=CONFIG["font_sig_pt"], fontweight='bold', color="#333333")

    # --- BOTTOM PANEL: Within-subject Delta Barplot ---
    delta_means = []
    if "ID" in data.columns:
        # Compute deltas per subject
        for i, state in enumerate(x_order):
            state_deltas = []
            state_color = cat_colors[i]
            
            # Pivot data for this state to get MTH and PCB for each subject
            state_data = data[data[x] == state]
            pivot = state_data.pivot_table(index="ID", columns=hue, values=y).dropna()
            
            if "Methylphenidate" in pivot.columns and "Placebo" in pivot.columns:
                pivot["delta"] = pivot["Methylphenidate"] - pivot["Placebo"]
                state_deltas = pivot["delta"].values
                mean_delta = pivot["delta"].mean()
            else:
                mean_delta = 0
                
            delta_means.append(mean_delta)
            
            # Plot individual subject points, jittered behind the bar
            if len(state_deltas) > 0:
                jit = rng.uniform(-CONFIG["delta_jitter"], CONFIG["delta_jitter"], len(state_deltas))
                ax_delta.scatter(np.repeat(i, len(state_deltas)) + jit, state_deltas,
                                 facecolors="none", edgecolors=state_color, alpha=0.55,
                                 s=CONFIG["scatter_size"], zorder=2, linewidths=0.6)

            # Mean as a filled bar — reads at a glance against the point cloud
            ax_delta.bar(i, mean_delta, color=state_color, edgecolor=state_color,
                         linewidth=1.0, width=CONFIG["delta_bar_width"], zorder=3, alpha=0.75)
    else:
        # Fallback if ID is not present
        for state in x_order:
            mth_mean = data[(data[x] == state) & (data[hue] == "Methylphenidate")][y].mean()
            pcb_mean = data[(data[x] == state) & (data[hue] == "Placebo")][y].mean()
            delta_means.append(mth_mean - pcb_mean if not (np.isnan(mth_mean) or np.isnan(pcb_mean)) else 0)
        ax_delta.bar(range(n_x), delta_means, color=cat_colors, edgecolor=cat_colors,
                     linewidth=1.0, width=CONFIG["delta_bar_width"], zorder=3, alpha=0.75)

    ax_delta.axhline(0, color='#333333', linewidth=0.8, zorder=1)
    ax_delta.set_ylabel(r"$\Delta$ (MTH$-$PCB)", fontsize=CONFIG["font_axis_title_pt"], fontweight='bold')
    ax_delta.tick_params(axis='y', labelsize=CONFIG["font_tick_pt"])

    # Set shared formatting
    ax_main.set_ylabel(ylabel, fontsize=CONFIG["font_axis_title_pt"], fontweight='bold')
    ax_main.tick_params(axis='y', labelsize=CONFIG["font_tick_pt"])
    ax_main.spines["top"].set_visible(False)
    ax_main.spines["right"].set_visible(False)
    ax_main.spines["bottom"].set_visible(False)
    ax_main.tick_params(bottom=False)

    ax_delta.set_xticks(range(n_x))
    ax_delta.set_xticklabels(x_order, fontsize=CONFIG["font_tick_pt"],
                              rotation=CONFIG["xtick_rotation_deg"], ha="right",
                              rotation_mode="anchor")
    ax_delta.set_xlabel("Mental State", fontsize=CONFIG["font_axis_title_pt"], fontweight='bold')
    ax_delta.spines["top"].set_visible(False)
    ax_delta.spines["right"].set_visible(False)

    ax_main.set_xlim(-0.55, n_x - 0.45)
    ax_main.margins(y=0.08)

    # Legend — MPH solid, Placebo hatched — placed above the panel, out of the data area
    legend_handles = []
    for j, trt in enumerate(hue_order):
        if trt == "Placebo":
            legend_handles.append(
                Patch(facecolor="none", edgecolor="#555555", hatch="//", label=trt)
            )
        else:
            legend_handles.append(
                Patch(facecolor="#555555", alpha=ALPHA_BOX[j], label=trt)
            )
    ax_main.legend(handles=legend_handles, title="Treatment",
                   fontsize=CONFIG["font_legend_pt"], title_fontsize=CONFIG["font_legend_title_pt"],
                   loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2,
                   frameon=False, columnspacing=1.2, handlelength=1.6)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(hspace=CONFIG["hspace"], top=0.90)

    return fig

def create_combined_gee_plot(
    props: pd.DataFrame,
    gee_df: pd.DataFrame,
    treatment_var: str = "treatment",
    state_order: Optional[List[str]] = None,
    reference: str = "on-task",
    condition_labels: Optional[List[str]] = None,
    effect_type: str = "treatment",
    model_name: Optional[str] = None
) -> plt.Figure:
    """
    Generate a figure with three panels that tells the complete story of the
    GEE analysis of mental states.
    
    Panel A: Dumbbell plot of proportions
    Panel B: OR Forest plot
    Panel C: Normalized composition stacked bar
    """
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    import seaborn as sns
    
    if state_order is None:
        state_order = ['on-task', 'about-task', 'distracted',
                       'deliberate', 'spontaneous', 'blank']
    
    if condition_labels is None:
        unique_vals = set(props[treatment_var].dropna().unique())
        if "Placebo" in unique_vals and "Methylphenidate" in unique_vals:
            # Canonical order: Placebo first (hollow/hatch), MPH second (solid/filled)
            condition_labels = ["Placebo", "Methylphenidate"]
        elif len(unique_vals) == 2:
            condition_labels = sorted(unique_vals)
        else:
            condition_labels = ["Placebo", "Methylphenidate"]

    # --- Prepare data ---
    c1_stats = {}
    c2_stats = {}
    
    c1_label, c2_label = condition_labels[0], condition_labels[1]
    
    for state in state_order:
        c1_data = props[(props[treatment_var] == c1_label) & (props['probe_response'] == state)]['proportion']
        c2_data = props[(props[treatment_var] == c2_label) & (props['probe_response'] == state)]['proportion']
        
        c1_stats[state] = {'mean': float(c1_data.mean()) if not c1_data.empty else 0.0, 
                           'se': float(c1_data.sem()) if not c1_data.empty else 0.0}
        c2_stats[state] = {'mean': float(c2_data.mean()) if not c2_data.empty else 0.0, 
                           'se': float(c2_data.sem()) if not c2_data.empty else 0.0}
        
    gee_results = {}
    if gee_df is not None and not gee_df.empty:
        # Filter by model name if provided
        work_df = gee_df.copy()
        if model_name and 'model' in work_df.columns:
            work_df = work_df[work_df['model'] == model_name]
            
        # Filter to requested effect type
        if 'effect_type' in work_df.columns and 'mental_state' in work_df.columns:
            trt_df = work_df[work_df['effect_type'] == effect_type]
            for _, row in trt_df.iterrows():
                state = row['mental_state']
                if pd.notna(state):
                    gee_results[state] = {
                        'estimate': float(row['estimate']),
                        'ci_lower': float(row['ci_lower']),
                        'ci_upper': float(row['ci_upper']),
                        'p': float(row.get('pvalue_corrected', row.get('pvalue', 1.0)))
                    }

    def normalize(stats, order):
        total = sum([s['mean'] for s in stats.values()])
        if total == 0: return {s: 0.0 for s in order}
        return {s: stats[s]['mean'] / total for s in order}
    
    c1_norm = normalize(c1_stats, state_order)
    c2_norm = normalize(c2_stats, state_order)

    def to_or(results):
        or_data = {}
        for s, vals in results.items():
            or_data[s] = {
                'or':     np.exp(vals['estimate']),
                'ci_low': np.exp(vals['ci_lower']),
                'ci_high':np.exp(vals['ci_upper']),
                'p':      vals['p'],
            }
        return or_data

    or_data = to_or(gee_results)

    def sig_label(p):
        if pd.isna(p): return ''
        if p < 0.001: return '***'
        if p < 0.01:  return '**'
        if p < 0.05:  return '*'
        return 'ns'
        
    # --- Aesthetics ---
    sns.set_style("white") # Template white without grids
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'axes.spines.top':   False,
        'axes.spines.right': False,
    })

    # --- Layout ---
    fig = plt.figure(figsize=(13, 6))

    gs = gridspec.GridSpec(
        1, 3,
        width_ratios=[0.9, 1.8, 1.3],
        figure=fig,
        left=0.08, right=0.98,
        bottom=0.12, top=0.88, # Moved plots UP
        wspace=0.35
    )

    ax_comp= fig.add_subplot(gs[0])
    ax_db  = fig.add_subplot(gs[1])
    ax_or  = fig.add_subplot(gs[2], sharey=ax_db)

    # Shift Panel B (ax_or) slightly closer to Panel A (ax_db) manually
    pos_db = ax_db.get_position()
    pos_or = ax_or.get_position()
    ax_or.set_position([pos_db.x1 + 0.04, pos_or.y0, pos_or.width, pos_or.height])

    # --- Panel A: Dumbbell plot ---
    y_positions = {s: i for i, s in enumerate(state_order)}
    alpha_c1 = FOREST_PLOT_TREATMENT_ALPHA[0]
    alpha_c2 = FOREST_PLOT_TREATMENT_ALPHA[1]

    # Map mental states to the NPG color palette according to their order
    npg_colors = list(COLORS.values())
    color_map = {state: npg_colors[i % len(npg_colors)] for i, state in enumerate(state_order)}
    if "about-task" in color_map:
        color_map["about-task"] = ABOUT_TASK_COLOR  # avoid collision with MPH turquoise

    for state in state_order:
        y   = y_positions[state]
        col = color_map.get(state, '#333333')
        pm  = c1_stats[state]['mean']
        pe  = c1_stats[state]['se']
        mm  = c2_stats[state]['mean']
        me  = c2_stats[state]['se']

        # Condition 1 (Placebo-like): Empty with border
        ax_db.errorbar(pm, y, xerr=pe,
                       fmt='o', color=col,
                       markerfacecolor='white', markeredgecolor=col,
                       markeredgewidth=2.0, markersize=10,
                       capsize=4.0, capthick=2.0, elinewidth=2.0,
                       zorder=3)

        # Condition 2 (MPH-like): Solid filled
        ax_db.errorbar(mm, y, xerr=me,
                       fmt='o', color=col,
                       markerfacecolor=col, markeredgecolor='white',
                       markeredgewidth=1.5, markersize=12,
                       capsize=4.0, capthick=2.0, elinewidth=2.0,
                       zorder=4)

    ax_db.set_yticks(list(y_positions.values()))
    ax_db.set_yticklabels([MENTAL_STATE_ABBREV.get(s, s.capitalize()) for s in state_order],
                          fontsize=15, fontweight='bold')
    for _lbl, _state in zip(ax_db.get_yticklabels(), state_order):
        _lbl.set_color(color_map.get(_state, '#333333'))

    ax_db.set_xlabel('Mean proportion (±1 SE)', fontsize=14)
    ax_db.set_xlim(-0.01, 0.5)
    ax_db.xaxis.set_major_locator(plt.MultipleLocator(0.1))

    # No title

    # Legends will be added at the end at the top of the figure

    # --- Panel B: OR Forest plot ---
    OR_XLIM = (0.1, 1.22)

    null_color = FOREST_PLOT_COLORS.get("null_line", "#666666")
    ax_or.axvline(x=1.0, color=null_color, lw=1.5, ls='--', alpha=0.65, zorder=1)
    # OR = 1 label removed as requested

    y_ref = y_positions.get(reference, 0)
    if reference in state_order:
        marker_ref = FOREST_PLOT_MARKERS.get("treatment", "D")
        ax_or.scatter([1.0], [y_ref], marker=marker_ref, s=FOREST_PLOT_POINT_SIZE,
                      color=color_map.get(reference, '#333333'), edgecolors='white',
                      linewidths=1.5, zorder=4)
        ax_or.text(OR_XLIM[0] - 0.04, y_ref, 'ref.',
                   va='center', ha='right', fontsize=15,
                   color=color_map.get(reference, '#333333'), style='italic', clip_on=False)

    non_ref = [s for s in state_order if s != reference]
    for state in non_ref:
        y   = y_positions[state]
        col = color_map.get(state, '#333333')
        if state in or_data:
            d   = or_data[state]
            is_sig = d['p'] < 0.05
            sl  = sig_label(d['p'])
            alpha_val = FOREST_PLOT_ALPHA.get("significant", 1.0) if is_sig else FOREST_PLOT_ALPHA.get("non_significant", 0.4)
            ls  = '-' if is_sig else '--'
            lw  = FOREST_PLOT_LINE_WIDTH

            ax_or.plot([d['ci_low'], d['ci_high']], [y, y],
                       color=col, lw=lw, ls=ls, alpha=alpha_val, zorder=2)
            for x in [d['ci_low'], d['ci_high']]:
                ax_or.plot([x, x], [y - 0.18, y + 0.18],
                           color=col, lw=lw * 0.8, alpha=alpha_val, zorder=3)

            ax_or.scatter([d['or']], [y],
                          color=col,
                          s=FOREST_PLOT_POINT_SIZE, alpha=alpha_val, zorder=4,
                          edgecolors='white', linewidths=2)

            ax_or.text(d['or'], y - 0.35, f"{d['or']:.2f}",
                       ha='center', va='top', fontsize=13,
                       color=col, alpha=alpha_val)

            ax_or.text(OR_XLIM[0] - 0.04, y, sl,
                       va='center', ha='right', fontsize=18 if sl != 'ns' else 15,
                       color=col, alpha=alpha_val, fontweight='bold', clip_on=False)

    ax_or.set_xlabel('Odds Ratio (95% CI)', fontsize=14)
    ax_or.set_xlim(OR_XLIM)
    ax_or.xaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax_or.tick_params(labelleft=False)

    # --- Panel C: Stacked proportion ---
    BAR_X   = {c1_label: 0, c2_label: 1}
    BAR_W   = 0.55
    conditions_map = {c1_label: c1_norm, c2_label: c2_norm}

    for cond_label, norm_data in conditions_map.items():
        x = BAR_X[cond_label]
        bottom = 0.0
        
        # Apply alpha from config: C1=low, C2=high
        alpha_bar = alpha_c1 if cond_label == c1_label else alpha_c2

        for state in state_order:
            v = norm_data.get(state, 0)
            if cond_label == c1_label:
                ax_comp.bar(x, v, bottom=bottom, width=BAR_W,
                            color='white', edgecolor=color_map.get(state, '#333333'),
                            hatch='////', linewidth=1.0)
            else:
                ax_comp.bar(x, v, bottom=bottom, width=BAR_W,
                            color=color_map.get(state, '#333333'), alpha=0.85,
                            edgecolor='white', linewidth=0.6)

            if v > 0.07:
                ax_comp.text(x, bottom + v / 2,
                             f'{v * 100:.0f}%',
                             ha='center', va='center',
                             fontsize=8, color='black', fontweight='bold')
            bottom += v

        trt_color = TREATMENT_PALETTE[0] if cond_label == "Placebo" else TREATMENT_PALETTE[1]
        ax_comp.text(x, -0.04, TREATMENT_ABBREV.get(cond_label, cond_label),
                     ha='center', va='top', fontsize=14, fontweight='bold', color=trt_color)

    ax_comp.set_ylim(0, 1.05)
    ax_comp.set_xlim(-0.45, 1.45)
    ax_comp.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_comp.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=13)
    ax_comp.tick_params(bottom=False, labelbottom=False)

    # --- Global Formatting ---
    for ax in [ax_db, ax_or, ax_comp]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=11)
        ax.grid(False) # Turn off grid completely

    ax_or.spines['left'].set_visible(False)
    ax_or.tick_params(left=False)

    ax_comp.spines['bottom'].set_visible(False)

    # --- Consolidated Legend at Top (two rows centered over middle panel) ---
    from matplotlib.patches import Patch
    ms_legend_handles = [Patch(facecolor=color_map.get(s, '#333333'),
                               label=MENTAL_STATE_ABBREV.get(s, s.capitalize()))
                         for s in state_order]

    c1_color = TREATMENT_PALETTE[0] if c1_label == "Placebo" else TREATMENT_PALETTE[1]
    c2_color = TREATMENT_PALETTE[1] if c2_label == "Methylphenidate" else TREATMENT_PALETTE[0]
    trt_legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
               markeredgecolor=c1_color, markeredgewidth=1.5, markersize=10,
               label=TREATMENT_ABBREV.get(c1_label, c1_label)),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=c2_color,
               markeredgecolor='white', markeredgewidth=1.5, markersize=12,
               label=TREATMENT_ABBREV.get(c2_label, c2_label)),
    ]

    # Compute x-center of ax_db in figure coordinates for centering over the middle panel
    fig.canvas.draw()
    pos_db = ax_db.get_position()
    cx = (pos_db.x0 + pos_db.x1) / 2

    # Row 1 (top): mind states
    ms_legend = fig.legend(
        handles=ms_legend_handles,
        loc='lower center',
        bbox_to_anchor=(cx, 0.935),
        ncol=len(ms_legend_handles),
        frameon=False,
        fontsize=13,
    )
    for _text, _state in zip(ms_legend.get_texts(), state_order):
        _text.set_color(color_map.get(_state, '#333333'))
        _text.set_fontweight('bold')

    # Row 2 (bottom): treatment
    trt_legend = fig.legend(
        handles=trt_legend_handles,
        loc='lower center',
        bbox_to_anchor=(cx, 0.895),
        ncol=len(trt_legend_handles),
        frameon=False,
        fontsize=13,
    )
    for _text, _color in zip(trt_legend.get_texts(), [c1_color, c2_color]):
        _text.set_color(_color)
        _text.set_fontweight('bold')
    
    return fig


def create_combined_winning_gee_plot(
    props: pd.DataFrame,
    gee_df: pd.DataFrame,
    lrt_df: pd.DataFrame,
    treatment_var: str = "treatment",
    state_order: Optional[List[str]] = None,
    reference: str = "on-task",
    condition_labels: Optional[List[str]] = None,
    main_interest_effect: str = "treatment"
) -> Optional[plt.Figure]:
    """
    Select the 'winning' model from LRT results and generate a combined GEE plot.
    
    Logic:
    1. If M2_vs_M1 is significant (p < 0.05), use M2_interaction and show 'interaction' effects.
    2. Else if M1_vs_M0 is significant, use M1_additive and show main_interest_effect.
    3. Else use M0_treatment and show main_interest_effect.
    """
    if lrt_df is None or lrt_df.empty:
        # Fallback to M0 if no LRT
        return create_combined_gee_plot(
            props, gee_df, treatment_var, state_order, reference, condition_labels,
            effect_type=main_interest_effect, model_name="M0_treatment"
        )
        
    # Check interaction first
    m2_vs_m1 = lrt_df[lrt_df['comparison'] == 'M2_vs_M1']
    if not m2_vs_m1.empty and m2_vs_m1.iloc[0]['pvalue'] < 0.05:
        print(f"  → Winning model: M2_interaction (Interaction is significant)")
        return create_combined_gee_plot(
            props, gee_df, treatment_var, state_order, reference, condition_labels,
            effect_type="interaction", model_name="M2_interaction"
        )
        
    # Check main effect
    m1_vs_m0 = lrt_df[lrt_df['comparison'] == 'M1_vs_M0']
    if not m1_vs_m0.empty and m1_vs_m0.iloc[0]['pvalue'] < 0.05:
        print(f"  → Winning model: M1_additive (Main effect is significant)")
        return create_combined_gee_plot(
            props, gee_df, treatment_var, state_order, reference, condition_labels,
            effect_type=main_interest_effect, model_name="M1_additive"
        )
        
    # Default to M0
    print(f"  → Winning model: M0_treatment (Default)")
    return create_combined_gee_plot(
        props, gee_df, treatment_var, state_order, reference, condition_labels,
        effect_type=main_interest_effect, model_name="M0_treatment"
    )


# ============================================================
# Time-on-task temporal-GEE combined panels
# ============================================================
#
# Both functions below draw into a GridSpec slot rather than always creating
# their own top-level figure: pass `fig` + `subplot_spec` to embed the panel
# inside a larger composite (e.g. 07b's per-model overview), or omit both to
# get a standalone figure as before. This keeps the composite fully vector
# (no imshow of a pre-rendered PNG), so the exported SVG stays editable.

def _gridspec_in_subplot_spec(
    fig: plt.Figure,
    subplot_spec,
    nrows: int,
    ncols: int,
    left: float,
    right: float,
    top: float,
    bottom: float,
    **kwargs,
):
    """
    Build a top-level GridSpec confined to a sub-rectangle of `subplot_spec`.

    ``GridSpecFromSubplotSpec`` (unlike ``GridSpec``) does not accept
    left/right/top/bottom margins, so embedding a panel that needs internal
    breathing room (title/legend space above, axis-label space below) inside
    a caller's GridSpec slot requires resolving that slot's figure-fraction
    bounding box first, then placing a normal GridSpec inside it.
    """
    import matplotlib.gridspec as gridspec

    bbox = subplot_spec.get_position(fig)
    return gridspec.GridSpec(
        nrows, ncols, figure=fig,
        left=bbox.x0 + left * bbox.width,
        right=bbox.x0 + right * bbox.width,
        top=bbox.y0 + top * bbox.height,
        bottom=bbox.y0 + bottom * bbox.height,
        **kwargs,
    )


def compute_time_on_task_bins(df: pd.DataFrame, n_bins: int = 8) -> pd.DataFrame:
    """Bin time_on_task into quantiles for visualization."""
    df_bins = df[df["time_on_task"].notna()].copy()
    df_bins["time_bin"] = pd.qcut(
        df_bins["time_on_task"],
        q=n_bins,
        labels=[f"Q{i+1}" for i in range(n_bins)],
        duplicates="drop"
    )
    return df_bins


def create_combined_time_on_task_plot(
    df: pd.DataFrame,
    gee_df: pd.DataFrame,
    lrt_df: pd.DataFrame,
    probe_state_palette: Dict[str, str],
    treatment_var: str = "treatment",
    state_order: Optional[List[str]] = None,
    mode: str = "time_on_task",  # "time_on_task" or "time_on_sart"
    fig: Optional[plt.Figure] = None,
    subplot_spec=None,
) -> Optional[plt.Figure]:
    """
    Combined plot with line facets on the left and two Forest plots on the right.

    Layout (5 columns):
    - Cols 0-2: per-state temporal line facets (2 rows × 3 cols = 6 panels).
    - Col 3:    Additive time effect forest (M1_additive; OR per state).
    - Col 4:    MPH × Time interaction forest (M2_interaction; OR per state).

    Parameters
    ----------
    probe_state_palette : dict of str -> str
        Mapping from mental-state label to hex color (caller-owned palette,
        e.g. built from PROBE_RESPONSE_ORDER + ABOUT_TASK_COLOR override).
    fig, subplot_spec : optional
        When both are given, the panel is drawn into a nested GridSpec inside
        `subplot_spec` of the caller's `fig` instead of creating a new
        standalone figure. When either is omitted, behaves as a standalone
        `plt.figure(...)`-based plot (returns the new Figure).

    Returns
    -------
    plt.Figure or None
        The new standalone figure, or None when drawing into a caller-owned
        `fig`/`subplot_spec` (the caller already holds the figure).
    """
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    if state_order is None:
        state_order = KEY_MENTAL_STATES

    standalone = fig is None or subplot_spec is None
    if standalone:
        fig = plt.figure(figsize=(17, 6.2))
        gs = gridspec.GridSpec(
            2, 5, width_ratios=[1.3, 1.3, 1.3, 0.65, 0.65], figure=fig,
            hspace=0.06, wspace=0.16,
            left=0.045, right=0.985, top=0.86, bottom=0.16,
        )
    else:
        # mirror the standalone figure's own left/right/top/bottom breathing
        # room (state titles above, "SART 1 / rest / SART 2" bracket labels
        # below) inside the caller's subplot_spec, so the panel doesn't
        # collide with whatever the caller draws around it (e.g. a suptitle).
        gs = _gridspec_in_subplot_spec(
            fig, subplot_spec, 2, 5,
            left=0.045, right=0.985, top=0.86, bottom=0.16,
            width_ratios=[1.3, 1.3, 1.3, 0.65, 0.65],
            hspace=0.06, wspace=0.16,
        )

    # --- Prepare line plot data ---
    if mode == "time_on_task":
        plot_df = compute_time_on_task_bins(df, n_bins=8)
        time_col = "time_bin"
        model_name = "M1_additive"
        effect_type = "time_on_task"
        # visual gap between Q4 (idx 3) and Q5 (idx 4): centre of the gap
        washout_x = 4.0
    else:
        # Bin time_on_sart into Q1-Q4 for visualization (mirrors the GEE predictor)
        plot_df = df[df["probe_response"].notna() & df["time_on_sart"].notna()].copy()
        plot_df["time_bin_sart"] = pd.qcut(
            plot_df["time_on_sart"],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
            duplicates="drop",
        )
        time_col = "time_bin_sart"
        model_name = "M1_additive"
        effect_type = "time_on_sart"
        washout_x = None

    # Compute proportions
    agg = (
        plot_df.groupby(["ID", treatment_var, time_col, "probe_response"])
        .size()
        .reset_index(name="count")
    )
    totals = agg.groupby(["ID", treatment_var, time_col])["count"].sum().reset_index(name="total")
    agg = agg.merge(totals, on=["ID", treatment_var, time_col])
    agg["proportion"] = agg["count"] / agg["total"]

    summary = (
        agg.groupby([treatment_var, time_col, "probe_response"])["proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )

    # --- Draw Line Facets ---
    for i, state in enumerate(state_order):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(gs[row, col])

        # Add panel letter in top-left corner
        panel_letter = chr(65 + i)  # A, B, C, D, E, F
        ax.text(-0.15, 1.08, f"({panel_letter})", transform=ax.transAxes,
                fontsize=13, fontweight='bold', va='top', ha='right')

        state_color = probe_state_palette.get(state, "#888888")

        for treat in ["Placebo", "Methylphenidate"]:
            data = summary[(summary["probe_response"] == state) & (summary[treatment_var] == treat)]
            if data.empty:
                continue

            y = data["mean"].values
            se = data["sem"].values
            ls = "-" if treat == "Methylphenidate" else "--"
            alpha = 1.0 if treat == "Methylphenidate" else 0.65

            if mode == "time_on_task" and len(y) == 8:
                # Q1-Q4 at 0-3, Q5-Q8 at 5-8 — visual break at the rest period
                x_plot = np.array([0, 1, 2, 3, 5, 6, 7, 8])
                ax.plot(x_plot[:4], y[:4], color=state_color, alpha=alpha, linestyle=ls,
                        lw=2, marker='o', ms=4, label=treat)
                ax.plot(x_plot[4:], y[4:], color=state_color, alpha=alpha, linestyle=ls,
                        lw=2, marker='o', ms=4)
                ax.fill_between(x_plot[:4], y[:4] - se[:4], y[:4] + se[:4],
                                color=state_color, alpha=alpha * 0.2)
                ax.fill_between(x_plot[4:], y[4:] - se[4:], y[4:] + se[4:],
                                color=state_color, alpha=alpha * 0.2)
            else:
                x_plot = np.arange(len(y))
                ax.plot(x_plot, y, color=state_color, alpha=alpha, linestyle=ls,
                        lw=2, marker='o', ms=4, label=treat)
                ax.fill_between(x_plot, y - se, y + se, color=state_color, alpha=alpha * 0.2)

        ax.set_title(state.upper(), fontweight='bold', fontsize=16, color=state_color)
        if col == 0:
            ax.set_ylabel("Proportion", fontsize=13, fontweight='bold')
        if mode == "time_on_task":
            ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
            ax.set_xticklabels(['Q1','Q2','Q3','Q4','Q5','Q6','Q7','Q8'],
                               fontsize=8, rotation=45)
            ax.set_xlim(-0.5, 8.5)

            from matplotlib.lines import Line2D as _Line2D
            trans_br = blended_transform_factory(ax.transData, ax.transAxes)

            # Horizontal bracket lines — below Q labels, not overlapping
            ax.add_line(_Line2D([0,   3.3], [-0.16, -0.16], transform=trans_br,
                                color='#888888', lw=0.9, clip_on=False))
            ax.add_line(_Line2D([4.7, 8.0], [-0.16, -0.16], transform=trans_br,
                                color='#888888', lw=0.9, clip_on=False))

            # SART 1 | rest | SART 2 labels — just below brackets
            ax.text(1.5,       -0.19, "SART 1", transform=trans_br,
                    ha='center', va='top', fontsize=9, color='#555555',
                    fontweight='bold', clip_on=False)
            ax.text(washout_x, -0.19, "rest",   transform=trans_br,
                    ha='center', va='top', fontsize=9, color='#666666',
                    style='italic', clip_on=False)
            ax.text(6.5,       -0.19, "SART 2", transform=trans_br,
                    ha='center', va='top', fontsize=9, color='#555555',
                    fontweight='bold', clip_on=False)

            # Vertical dotted line — from top of panel to just above "rest" text
            ax.add_line(_Line2D([washout_x, washout_x], [0.97, -0.19],
                                transform=trans_br, color='#888888',
                                linestyle=':', linewidth=1.2, alpha=0.75,
                                clip_on=False, zorder=2))
        elif mode == "time_on_sart":
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'], fontsize=9)
            ax.set_xlim(-0.5, 3.5)
        ax.spines[['top', 'right']].set_visible(False)

    # --- Draw Forest Plot (Panel D - Additive time effect, M1_additive) ---
    ax_or = fig.add_subplot(gs[:, 3])

    # Filter GEE results for the time effect (continuous).
    # normalize_gee_results renames domain-specific effect types (e.g. "time_on_task",
    # "time_on_sart") to "moderator", so we match on the coefficient name instead.
    work_df = gee_df.copy()
    if 'model' in work_df.columns:
        work_df_add = work_df[work_df['model'] == model_name]
    else:
        work_df_add = work_df

    coef_prefix = f"{effect_type}_z"

    # Extract additive time effect per state
    forest_data = []
    for state in state_order:
        row = work_df_add[
            work_df_add['coefficient'].str.startswith(coef_prefix, na=False)
            & (work_df_add['mental_state'] == state)
        ]
        if not row.empty:
            forest_data.append({
                'state': state,
                'or': np.exp(row.iloc[0]['estimate']),
                'low': np.exp(row.iloc[0]['ci_lower']),
                'high': np.exp(row.iloc[0]['ci_upper']),
                'p': row.iloc[0].get('pvalue_corrected', row.iloc[0]['pvalue'])
            })

    y_pos = np.arange(len(forest_data))

    for i, d in enumerate(forest_data):
        color = probe_state_palette.get(d['state'], "#333333")
        is_sig = d['p'] < 0.05
        ls = "-" if is_sig else "--"
        alpha = 1.0 if is_sig else 0.4

        ax_or.plot([d['low'], d['high']], [i, i], color=color, linestyle=ls,
                   linewidth=2.5, alpha=alpha, solid_capstyle='round')
        ax_or.scatter(d['or'], i, color=color, s=80, marker='o', zorder=10,
                      alpha=alpha, edgecolors='black', linewidths=0.8)

        star = "***" if d['p'] < 0.001 else "**" if d['p'] < 0.01 else "*" if d['p'] < 0.05 else "ns"
        trans_sig = blended_transform_factory(ax_or.transAxes, ax_or.transData)
        ax_or.text(1.05, i, star, transform=trans_sig,
                   va='center', ha='left',
                   fontsize=18 if is_sig else 13,
                   fontweight='bold' if is_sig else 'normal',
                   color=color, alpha=alpha, clip_on=False)

    ax_or.axvline(1, color='gray', linestyle='--', alpha=0.5)
    ax_or.set_ylim(-0.8, len(forest_data) - 0.2)
    ax_or.set_yticks(y_pos)
    ax_or.set_yticklabels(
        [MENTAL_STATE_ABBREV.get(d['state'], d['state'].upper()) for d in forest_data],
        fontweight='bold', fontsize=13,
    )
    for _lbl, _d in zip(ax_or.get_yticklabels(), forest_data):
        _lbl.set_color(probe_state_palette.get(_d['state'], '#333333'))
    ax_or.set_xlabel(
        f"OR — time effect\n(M1; >1 = ↑ w/ time)",
        fontweight='bold', fontsize=10.5
    )
    ax_or.set_title("(G) M1: Time\nEffect", fontweight='bold', fontsize=14)
    ax_or.spines[['top', 'right']].set_visible(False)

    # --- Draw Interaction Forest Plot (Panel E - MPH × Time, M2_interaction) ---
    ax_int = fig.add_subplot(gs[:, 4], sharey=ax_or)

    # Extract LRT M2 vs M1 p-value for the subtitle
    lrt_m2_p: Optional[float] = None
    if lrt_df is not None and not lrt_df.empty:
        lrt_row = lrt_df[lrt_df['alt_model'].str.contains("M2", na=False)]
        if not lrt_row.empty:
            lrt_m2_p = float(lrt_row.iloc[0]['pvalue'])

    # Filter to M2 interaction terms: "treatmentMethylphenidate:<coef_prefix>:N"
    interaction_prefix = f"treatmentMethylphenidate:{coef_prefix}"
    if 'model' in work_df.columns:
        work_df_int = work_df[work_df['model'] == 'M2_interaction']
    else:
        work_df_int = work_df

    int_data = []
    for state in state_order:
        row = work_df_int[
            work_df_int['coefficient'].str.startswith(interaction_prefix, na=False)
            & (work_df_int['mental_state'] == state)
        ]
        if not row.empty:
            int_data.append({
                'state': state,
                'or': np.exp(row.iloc[0]['estimate']),
                'low': np.exp(row.iloc[0]['ci_lower']),
                'high': np.exp(row.iloc[0]['ci_upper']),
                'p': row.iloc[0].get('pvalue_corrected', row.iloc[0]['pvalue'])
            })

    for i, d in enumerate(int_data):
        color = probe_state_palette.get(d['state'], "#333333")
        is_sig = d['p'] < 0.05
        ls = "-" if is_sig else "--"
        alpha = 1.0 if is_sig else 0.4

        ax_int.plot([d['low'], d['high']], [i, i], color=color, linestyle=ls,
                    linewidth=2.5, alpha=alpha, solid_capstyle='round')
        ax_int.scatter(d['or'], i, color=color, s=80, marker='o', zorder=10,
                       alpha=alpha, edgecolors='black', linewidths=0.8)

        star = "***" if d['p'] < 0.001 else "**" if d['p'] < 0.01 else "*" if d['p'] < 0.05 else "ns"
        trans_sig_int = blended_transform_factory(ax_int.transAxes, ax_int.transData)
        ax_int.text(1.05, i, star, transform=trans_sig_int,
                    va='center', ha='left',
                    fontsize=18 if is_sig else 13,
                    fontweight='bold' if is_sig else 'normal',
                    color=color, alpha=alpha, clip_on=False)

    ax_int.axvline(1, color='gray', linestyle='--', alpha=0.5)
    # Hide ytick labels — shared y with ax_or already shows them
    ax_int.tick_params(axis='y', which='both', length=0)
    plt.setp(ax_int.get_yticklabels(), visible=False)

    ax_int.set_xlabel(
        f"OR — MPH × time\n(M2; >1 = steeper w/ MPH)",
        fontweight='bold', fontsize=10.5
    )

    # Interaction panel title with LRT result
    if lrt_m2_p is not None:
        lrt_label = f"LRT: p = {lrt_m2_p:.3f}"
        lrt_color = "#E64B35" if lrt_m2_p < 0.05 else "#666666"
        interaction_title = f"(H) M2: MPH×Time"
        ax_int.set_title(interaction_title, fontweight='bold', fontsize=14)
        ax_int.text(0.5, 1.02, lrt_label, transform=ax_int.transAxes,
                    ha='center', va='bottom', fontsize=9,
                    color=lrt_color, fontstyle='italic')
    else:
        ax_int.set_title("(H) M2: MPH×Time", fontweight='bold', fontsize=14)

    ax_int.spines[['top', 'right']].set_visible(False)

    # Global Legend — top center above the line facets (standalone only —
    # an embedded panel shares the caller's own legend/figure chrome).
    if standalone:
        tr_elements = [
            Line2D([0], [0], color="black", lw=2, linestyle="-", label="MPH"),
            Line2D([0], [0], color="black", lw=2, linestyle="--", alpha=0.65, label="Placebo"),
        ]
        fig.legend(handles=tr_elements, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.35, 0.995), fontsize=13, frameon=False)

    return fig if standalone else None


def _draw_time_on_task_forest(
    ax: plt.Axes,
    data_list: List[dict],
    probe_state_palette: Dict[str, str],
    ref_label: str = "on-task",
) -> None:
    """Draw OR points, CI bars and ● significance dots; add on-task reference row."""
    from matplotlib.transforms import blended_transform_factory

    n_states = len(data_list)
    # reference row at bottom (y = -1)
    ref_y = -1
    ax.axvline(1, color="gray", linestyle="--", alpha=0.5, lw=1)
    ax.scatter([1], [ref_y], color="#888888", s=60, marker="D", zorder=5,
               edgecolors="none")
    trans_ref = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(-0.04, ref_y, f"  {ref_label.upper()} (ref.)",
            transform=trans_ref, va="center", ha="right",
            fontsize=8.5, color="#888888", style="italic", clip_on=False)

    for j, d in enumerate(data_list):
        color  = probe_state_palette.get(d["state"], "#333333")
        is_sig = d["p"] < 0.05
        ls     = "-"  if is_sig else "--"
        al     = 1.0  if is_sig else 0.40
        ax.plot([d["low"], d["high"]], [j, j], color=color, linestyle=ls,
                linewidth=2.5, alpha=al, solid_capstyle="round")
        ax.scatter(d["or"], j, color=color, s=80, marker="o", zorder=10,
                   alpha=al, edgecolors="black" if is_sig else "none", linewidths=0.8)
        star = ("***" if d["p"] < 0.001 else "**" if d["p"] < 0.01
                else "*" if d["p"] < 0.05 else "ns")
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(1.05, j, star, transform=trans, va="center", ha="left",
                fontsize=16 if is_sig else 11,
                fontweight="bold" if is_sig else "normal",
                color=color, alpha=al, clip_on=False)

    # y-tick labels with ● rule
    ax.set_yticks(list(range(n_states)))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    for j, d in enumerate(data_list):
        color  = probe_state_palette.get(d["state"], "#333333")
        is_sig = d["p"] < 0.05
        dot_c  = color if is_sig else "#dddddd"
        label  = f"● {d['state'].upper()}"
        trans  = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(-0.04, j, label, transform=trans, va="center", ha="right",
                fontsize=9, color=dot_c if is_sig else "#888888",
                fontweight="bold" if is_sig else "normal", clip_on=False)

    ax.set_ylim(-1.6, n_states - 0.2)
    ax.spines[["top", "right"]].set_visible(False)


def create_combined_block_x_time_gee_plot(
    df: pd.DataFrame,
    gee_df: pd.DataFrame,
    lrt_df: Optional[pd.DataFrame],
    probe_state_palette: Dict[str, str],
    sart_order_gee_df: pd.DataFrame,
    treatment_var: str = "treatment",
    state_order: Optional[List[str]] = None,
    fig: Optional[plt.Figure] = None,
    subplot_spec=None,
) -> Optional[plt.Figure]:
    """
    Combined plot for Analysis D (block × SART time compound predictor).

    Layout (GridSpec 2×7 — 3 facet columns + 4 forest columns):
    - Cols 0-2: per-state temporal line facets — 2 lines each (MPH solid /
      Placebo dashed); block is encoded on the x-axis (SART1 Q1-Q4 at x=0-3,
      SART2 Q1-Q4 at x=5-8, split by a "rest" gap), mirroring the split-axis
      presentation of create_combined_time_on_task_plot.
    - Col 3:   Additive SART-order effect (sart_order2, M1_additive) — from the
               PREREGISTERED H1a model (mental_state ~ treatment * sart_order).
    - Col 4:   SART-order × treatment interaction (M2_interaction) — this IS the
               preregistered H1a test, from the same sart_order model as col 3.
    - Col 5:   Additive probe-position effect (time_on_sart_z, M1_additive) —
               exploratory extension of H1a with a continuous within-block
               probe-position predictor, from the compound model (``gee_df``).
    - Col 6:   MPH × probe-position interaction (treatment:time_on_sart_z,
               M2_interaction) — same exploratory extension, interaction term.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with columns treatment, sart_order, time_on_sart, probe_response.
    gee_df : pd.DataFrame
        Normalised GEE coefficient table for the compound sart_order × time_on_sart
        model (output of normalize_gee_results). Feeds cols 5-6 only.
    lrt_df : pd.DataFrame or None
        Model comparison table (Wald tests). Currently unused here (kept for
        call-signature symmetry with create_combined_time_on_task_plot).
    probe_state_palette : dict of str -> str
        Mapping from mental-state label to hex color.
    sart_order_gee_df : pd.DataFrame
        Normalised GEE coefficient table for the PREREGISTERED, categorical
        ``sart_order`` model (mental_state ~ treatment * sart_order — H1a).
        Feeds cols 3-4, so the additive/interaction SART-order effects reported
        here match the confirmatory H1a analysis exactly rather than being
        re-derived from the compound model.
    treatment_var : str
        Column name for treatment condition.
    state_order : list of str, optional
        Ordered list of mental states to display. Defaults to KEY_MENTAL_STATES.
    fig, subplot_spec : optional
        When both are given, draws into a nested GridSpec inside `subplot_spec`
        of the caller's `fig` instead of creating a standalone figure.

    Returns
    -------
    plt.Figure or None
        The new standalone figure, or None when embedded into a caller-owned
        `fig`/`subplot_spec`.
    """
    import matplotlib.gridspec as gridspec
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    if state_order is None:
        state_order = KEY_MENTAL_STATES

    standalone = fig is None or subplot_spec is None
    if standalone:
        fig = plt.figure(figsize=(21.5, 6.6))
        gs = gridspec.GridSpec(
            2, 7, width_ratios=[1.25, 1.25, 1.25, 0.62, 0.62, 0.62, 0.62],
            figure=fig, hspace=0.06, wspace=0.18,
            left=0.035, right=0.985, top=0.85, bottom=0.14,
        )
    else:
        # mirror the standalone figure's own margins inside the caller's
        # subplot_spec (see _gridspec_in_subplot_spec docstring for why).
        gs = _gridspec_in_subplot_spec(
            fig, subplot_spec, 2, 7,
            left=0.035, right=0.985, top=0.85, bottom=0.14,
            width_ratios=[1.25, 1.25, 1.25, 0.62, 0.62, 0.62, 0.62],
            hspace=0.06, wspace=0.18,
        )

    # ── Line facet data ────────────────────────────────────────────────────────
    # Bin probe positions into 4 quartiles within each SART block (16 probes/block
    # → 4 probes per bin per subject, giving valid within-subject proportions).
    plot_df = df[df["probe_response"].notna() & df["sart_order"].notna()].copy()
    plot_df = plot_df.sort_values(["ID", "session", "task", "sart_order", "time_on_sart"])
    plot_df["sart_block"] = plot_df["task"].astype(str) + "_" + plot_df["sart_order"].astype(str)
    plot_df["probe_idx"] = plot_df.groupby(["ID", "session", "sart_block"]).cumcount() + 1
    plot_df["probe_bin"] = pd.cut(plot_df["probe_idx"], bins=4, labels=False) + 1

    agg = (
        plot_df.groupby(["ID", treatment_var, "sart_order", "probe_bin", "probe_response"])
        .size()
        .reset_index(name="count")
    )
    totals = (
        agg.groupby(["ID", treatment_var, "sart_order", "probe_bin"])["count"]
        .sum()
        .reset_index(name="total")
    )
    agg = agg.merge(totals, on=["ID", treatment_var, "sart_order", "probe_bin"])
    agg["proportion"] = agg["count"] / agg["total"]

    summary = (
        agg.groupby([treatment_var, "sart_order", "probe_bin", "probe_response"])["proportion"]
        .agg(["mean", "sem"])
        .reset_index()
    )

    # Two lines per facet (MPH solid / Placebo dashed). Block is encoded on the
    # x-axis — SART1 quartiles at x=0-3, SART2 quartiles at x=5-8, split by a
    # "rest" gap — mirroring create_combined_time_on_task_plot rather than
    # overlaying four alpha-coded lines on a shared Q1-Q4 axis.
    washout_x = 4.0
    x_by_block = {1: np.array([0, 1, 2, 3]), 2: np.array([5, 6, 7, 8])}

    for i, state in enumerate(state_order):
        row_idx, col_idx = divmod(i, 3)
        ax = fig.add_subplot(gs[row_idx, col_idx])
        state_color = probe_state_palette.get(state, "#888888")

        # Add panel letter
        panel_letter = chr(65 + i)  # A, B, C, D, E, F
        ax.text(-0.16, 1.08, f"({panel_letter})", transform=ax.transAxes,
                fontsize=13, fontweight='bold', va='top', ha='right')

        for treat in ["Placebo", "Methylphenidate"]:
            ls = "-" if treat == "Methylphenidate" else "--"
            alpha = 1.0 if treat == "Methylphenidate" else 0.65
            for s_order, x_pos in x_by_block.items():
                data = summary[
                    (summary["probe_response"] == state)
                    & (summary[treatment_var] == treat)
                    & (summary["sart_order"] == s_order)
                ].sort_values("probe_bin")
                if data.empty:
                    continue
                xb = x_pos[data["probe_bin"].values.astype(int) - 1]
                y = data["mean"].values
                se = data["sem"].values
                ax.plot(xb, y, color=state_color, alpha=alpha, linestyle=ls,
                        lw=2, marker="o", ms=4,
                        label=treat if s_order == 1 else None)
                ax.fill_between(xb, y - se, y + se, color=state_color, alpha=alpha * 0.2)

        ax.set_title(state.upper(), fontweight="bold", fontsize=16, color=state_color)
        ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 8])
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q1", "Q2", "Q3", "Q4"],
                           fontsize=8, rotation=45)
        ax.set_xlim(-0.5, 8.5)
        if col_idx == 0:
            ax.set_ylabel("Proportion", fontsize=13, fontweight='bold')

        # SART 1 | rest | SART 2 brackets — identical to create_combined_time_on_task_plot
        trans_br = blended_transform_factory(ax.transData, ax.transAxes)
        ax.add_line(Line2D([0, 3.3], [-0.16, -0.16], transform=trans_br,
                           color='#888888', lw=0.9, clip_on=False))
        ax.add_line(Line2D([4.7, 8.0], [-0.16, -0.16], transform=trans_br,
                           color='#888888', lw=0.9, clip_on=False))
        ax.text(1.5, -0.19, "SART 1", transform=trans_br, ha='center', va='top',
                fontsize=9, color='#555555', fontweight='bold', clip_on=False)
        ax.text(washout_x, -0.19, "rest", transform=trans_br, ha='center', va='top',
                fontsize=9, color='#666666', style='italic', clip_on=False)
        ax.text(6.5, -0.19, "SART 2", transform=trans_br, ha='center', va='top',
                fontsize=9, color='#555555', fontweight='bold', clip_on=False)
        ax.add_line(Line2D([washout_x, washout_x], [0.97, -0.19], transform=trans_br,
                           color='#888888', linestyle=':', linewidth=1.2, alpha=0.75,
                           clip_on=False, zorder=2))
        ax.spines[["top", "right"]].set_visible(False)

    # ── Forest cols 3-4: PREREGISTERED H1a model (mental_state ~ treatment *
    # sart_order) — read from sart_order_gee_df, NOT the compound gee_df, so
    # the additive/interaction SART-order effects match the confirmatory
    # analysis exactly.
    h1a_add = (
        sart_order_gee_df[sart_order_gee_df["model"] == "M1_additive"]
        if "model" in sart_order_gee_df.columns else sart_order_gee_df
    )
    h1a_int = (
        sart_order_gee_df[sart_order_gee_df["model"] == "M2_interaction"]
        if "model" in sart_order_gee_df.columns else sart_order_gee_df
    )
    # Cols 5-6 extend H1a with the continuous within-block probe-position
    # predictor — both come from the compound model (gee_df), not sart_order.
    work_df_add = (
        gee_df[gee_df["model"] == "M1_additive"] if "model" in gee_df.columns else gee_df
    )
    work_df_int = (
        gee_df[gee_df["model"] == "M2_interaction"] if "model" in gee_df.columns else gee_df
    )

    # ── Forest col 3: additive SART-order effect (H1a, M1_additive) ───────
    ax_slope = fig.add_subplot(gs[:, 3])
    slope_data = []
    for state in state_order:
        row = h1a_add[
            h1a_add["coefficient"].str.startswith("sart_order2", na=False)
            & (h1a_add["mental_state"] == state)
        ]
        if not row.empty:
            r = row.iloc[0]
            slope_data.append({
                "state": state,
                "or": np.exp(r["estimate"]),
                "low": np.exp(r["ci_lower"]),
                "high": np.exp(r["ci_upper"]),
                "p": r.get("pvalue_corrected", r["pvalue"]),
            })

    _draw_time_on_task_forest(ax_slope, slope_data, probe_state_palette)
    ax_slope.set_xlabel(
        "OR (>1 = ↑ in SART2)",
        fontweight="bold", fontsize=10,
    )
    ax_slope.set_title(
        "(G) Additive\nSART Order (M1)",
        fontweight="bold", fontsize=12,
    )

    # ── Forest col 4: SART-order × treatment interaction (H1a, M2_interaction) ──
    ax_diff = fig.add_subplot(gs[:, 4], sharey=ax_slope)
    diff_data = []
    for state in state_order:
        row = h1a_int[
            h1a_int["coefficient"].str.startswith(
                "treatmentMethylphenidate:sart_order2", na=False
            )
            & (h1a_int["mental_state"] == state)
        ]
        if not row.empty:
            r = row.iloc[0]
            diff_data.append({
                "state": state,
                "or": np.exp(r["estimate"]),
                "low": np.exp(r["ci_lower"]),
                "high": np.exp(r["ci_upper"]),
                "p": r.get("pvalue_corrected", r["pvalue"]),
            })

    _draw_time_on_task_forest(ax_diff, diff_data, probe_state_palette)
    ax_diff.tick_params(axis="y", which="both", length=0)
    # hide repeated y-labels on col 4 (already shown on col 3)
    for txt in ax_diff.texts:
        if "●" in txt.get_text() or "(ref.)" in txt.get_text():
            txt.set_visible(False)
    ax_diff.set_xlabel(
        "OR (>1 = MPH↑ in SART2)",
        fontweight="bold", fontsize=10,
    )
    ax_diff.set_title(
        "(H) Interaction\nSART Order (H1a — M2)",
        fontweight="bold", fontsize=12,
    )

    # ── Forest col 5: additive probe-position effect (exploratory H1a extension) ──
    # From the compound model's M1 (additive). Tests whether the within-block
    # probe-position slope itself is non-zero, on top of the preregistered H1a
    # SART-order effects in cols 3-4.
    ax_probe_add = fig.add_subplot(gs[:, 5], sharey=ax_slope)
    probe_add_data = []
    for state in state_order:
        row = work_df_add[
            work_df_add["coefficient"].str.startswith("time_on_sart_z", na=False)
            & (work_df_add["mental_state"] == state)
        ]
        if not row.empty:
            r = row.iloc[0]
            probe_add_data.append({
                "state": state,
                "or": np.exp(r["estimate"]),
                "low": np.exp(r["ci_lower"]),
                "high": np.exp(r["ci_upper"]),
                "p": r.get("pvalue_corrected", r["pvalue"]),
            })

    _draw_time_on_task_forest(ax_probe_add, probe_add_data, probe_state_palette)
    ax_probe_add.tick_params(axis="y", which="both", length=0)
    # hide repeated y-labels on col 5 (already shown on col 3)
    for txt in ax_probe_add.texts:
        if "●" in txt.get_text() or "(ref.)" in txt.get_text():
            txt.set_visible(False)
    ax_probe_add.set_xlabel(
        "OR (>1 = ↑ w/ probe)",
        fontweight="bold", fontsize=10,
    )
    ax_probe_add.set_title(
        "(I) Additive\nProbe (M1)",
        fontweight="bold", fontsize=12,
    )

    # ── Forest col 6: MPH × probe interaction (exploratory H1a extension) ─────
    # From the compound model's M2 (all 2-way). Tests whether MPH changes the
    # within-block probe-position slope, on top of the preregistered H1a
    # SART-order effects in cols 3-4. The full 3-way (MPH × block × probe) is
    # non-identifiable and not estimated.
    ax_mph = fig.add_subplot(gs[:, 6], sharey=ax_slope)
    mph_data = []
    for state in state_order:
        row = work_df_int[
            work_df_int["coefficient"].str.startswith(
                "treatmentMethylphenidate:time_on_sart_z", na=False
            )
            & (work_df_int["mental_state"] == state)
        ]
        if not row.empty:
            r = row.iloc[0]
            mph_data.append({
                "state": state,
                "or": np.exp(r["estimate"]),
                "low": np.exp(r["ci_lower"]),
                "high": np.exp(r["ci_upper"]),
                "p": r.get("pvalue_corrected", r["pvalue"]),
            })

    _draw_time_on_task_forest(ax_mph, mph_data, probe_state_palette)
    ax_mph.tick_params(axis="y", which="both", length=0)
    # hide repeated y-labels on col 6 (already shown on col 3)
    for txt in ax_mph.texts:
        if "●" in txt.get_text() or "(ref.)" in txt.get_text():
            txt.set_visible(False)
    ax_mph.set_xlabel(
        "OR (<1 = MPH flattens)",
        fontweight="bold", fontsize=10,
    )
    ax_mph.set_title(
        "(J) Interaction\nSART × Probe (M2)",
        fontweight="bold", fontsize=12,
    )

    # Global Legend + Wald/caption annotations — figure-level chrome, only
    # drawn for the standalone figure (an embedded panel shares the caller's
    # own legend/annotations rather than duplicating this figure's chrome).
    if standalone:
        legend_elems = [
            Line2D([0], [0], color="black", lw=2, linestyle="-",  alpha=1.0,  label="MPH"),
            Line2D([0], [0], color="black", lw=2, linestyle="--", alpha=0.65, label="Placebo"),
        ]
        fig.legend(handles=legend_elems, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.35, 0.99), fontsize=11, frameon=False)

        # ── Wald model-comparison annotations (M1 vs M0, M2 vs M1) ─────────
        if lrt_df is not None and not lrt_df.empty:
            wald_bits = []
            for comp, lbl in [("M1_vs_M0", "M1 vs M0"), ("M2_vs_M1", "M2 vs M1")]:
                lrt_row = lrt_df[lrt_df["comparison"] == comp]
                if not lrt_row.empty:
                    chi2_val = lrt_row.iloc[0].get("chi2", float("nan"))
                    df_val   = lrt_row.iloc[0].get("df", "")
                    pval     = lrt_row.iloc[0].get("pvalue", float("nan"))
                    sig_str  = "*" if pval < 0.05 else ""
                    wald_bits.append(
                        f"Wald {lbl}: χ²({df_val})={chi2_val:.2f}, p={pval:.3f}{sig_str}"
                    )
            if wald_bits:
                fig.text(
                    0.98, 0.005, "   |   ".join(wald_bits),
                    ha="right", va="bottom", fontsize=8, color="#555555", style="italic",
                )

        # Note: G/H are the preregistered H1a model; I/J are its exploratory
        # probe-position extension; explicit caption on the excluded 3-way.
        fig.text(
            0.02, 0.005,
            "(G)(H) = preregistered H1a (mental_state ~ treatment × sart_order); "
            "(I)(J) extend H1a with continuous within-block probe position (time_on_sart), compound model. "
            "M2 = all 2-way interactions; full 3-way (MPH × block × probe) excluded "
            "— non-identifiable (robust covariance non-positive-definite).",
            ha="left", va="bottom", fontsize=7.5, color="#888888", style="italic",
        )

        fig.suptitle(
            "Mental State  ×  Block × SART Time  (GEE multinomial — ref: on-task)",
            fontsize=15, fontweight="bold", y=0.99,
        )

    return fig if standalone else None


# ============================================================
# Horizontal combined LMM plot helpers
# ============================================================

def _draw_horizontal_half_violin(
    ax: plt.Axes,
    values: np.ndarray,
    y_pos: float,
    width: float = 0.40,
    color: str = "#4DBBD5",
    alpha: float = 0.55,
    bw: float = 0.5,
    hatch: Optional[str] = None,
    direction: str = "up",
) -> None:
    """
    Draw a horizontal half-violin (KDE fill) extending from y_pos.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    values : np.ndarray
        1-D data array (NaNs removed internally).
    y_pos : float
        Y coordinate of the violin spine (base).
    width : float
        Maximum extent of the KDE fill.
    color : str
        Fill and outline colour.
    alpha : float
        Fill transparency.
    bw : float
        Bandwidth passed to scipy.stats.gaussian_kde.
    hatch : str, optional
        Hatch pattern (e.g. ``"//"``). None → solid fill (MPH convention).
    direction : {"up", "down"}
        Which side of y_pos the violin opens toward.
        ``"up"``   → Placebo convention (fill above the spine).
        ``"down"`` → MPH convention (fill below the spine), mirrored.
    """
    from scipy.stats import gaussian_kde

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 3:
        return
    span = values.max() - values.min()
    if span == 0:
        return

    kde = gaussian_kde(values, bw_method=bw)
    x_pad = span * 0.08
    x_range = np.linspace(values.min() - x_pad, values.max() + x_pad, 300)
    density = kde(x_range)
    density = density / density.max() * width

    sign = -1.0 if direction == "down" else 1.0
    ax.fill_between(
        x_range, y_pos, y_pos + sign * density,
        facecolor=color, alpha=alpha, linewidth=0, zorder=2,
        hatch=hatch, edgecolor=color if hatch else "none",
    )
    ax.plot(x_range, y_pos + sign * density, color=color, linewidth=1.0, alpha=0.9, zorder=2)
    ax.hlines(y_pos, x_range[0], x_range[-1],
              colors=color, linewidth=0.5, alpha=0.4, zorder=2)


def _draw_horizontal_box(
    ax: plt.Axes,
    values: np.ndarray,
    y_pos: float,
    color: str,
    alpha: float,
    hatch: Optional[str] = None,
    box_h: float = 0.10,
) -> None:
    """
    Draw a horizontal box-and-whisker summary at y_pos.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    values : np.ndarray
        Data values.
    y_pos : float
        Y centre of the box.
    color : str
        Box colour.
    alpha : float
        Box fill transparency (used only when hatch is None).
    hatch : str, optional
        Hatch pattern for Placebo (facecolor becomes "none").
    box_h : float
        Half-height of the box rectangle.
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 3:
        return

    q1     = float(np.percentile(vals, 25))
    q3     = float(np.percentile(vals, 75))
    median = float(np.median(vals))
    iqr    = q3 - q1
    lo_wh  = float(vals[vals >= q1 - 1.5 * iqr].min()) if np.any(vals >= q1 - 1.5 * iqr) else q1
    hi_wh  = float(vals[vals <= q3 + 1.5 * iqr].max()) if np.any(vals <= q3 + 1.5 * iqr) else q3

    rect = mpatches.Rectangle(
        (q1, y_pos - box_h), q3 - q1, 2 * box_h,
        facecolor="none" if hatch else color,
        edgecolor=color, linewidth=1.2,
        alpha=1.0 if hatch else alpha,
        hatch=hatch, zorder=3,
    )
    ax.add_patch(rect)
    ax.vlines(median, y_pos - box_h, y_pos + box_h, colors=color, linewidth=2.0, zorder=4)
    ax.hlines(y_pos, lo_wh, q1, colors=color, linewidth=1.2, alpha=0.8, zorder=2)
    ax.hlines(y_pos, q3, hi_wh, colors=color, linewidth=1.2, alpha=0.8, zorder=2)
    cap = box_h * 0.5
    ax.vlines(lo_wh, y_pos - cap, y_pos + cap, colors=color, linewidth=1.2, alpha=0.8, zorder=2)
    ax.vlines(hi_wh, y_pos - cap, y_pos + cap, colors=color, linewidth=1.2, alpha=0.8, zorder=2)


def _embed_gs_bounds(
    standalone_bounds: Dict[str, float],
    rect: Tuple[float, float, float, float],
) -> Dict[str, float]:
    """
    Remap a GridSpec's standalone left/right/top/bottom fractions (0-1 over a
    full standalone figure) into a sub-rectangle of a shared figure.

    Parameters
    ----------
    standalone_bounds : dict with keys "left", "right", "top", "bottom"
        The fractions used when this panel renders as its own full figure.
    rect : (x, y, width, height)
        Target sub-rectangle in the shared figure's [0, 1] fraction space.

    Returns
    -------
    dict with the same four keys, remapped into `rect`.
    """
    x, y, w, h = rect
    return {
        "left":   x + standalone_bounds["left"]   * w,
        "right":  x + standalone_bounds["right"]  * w,
        "bottom": y + standalone_bounds["bottom"] * h,
        "top":    y + standalone_bounds["top"]    * h,
    }


def _reanchor_row_title(
    fig: plt.Figure,
    ax: plt.Axes,
    text_obj,
    offset_in: float = 0.55,
) -> None:
    """
    Re-anchor a row-title Text object (e.g. "Treatment"/"Mental state") at a
    FIXED distance (inches) to the left of `ax`, instead of the axes-fraction
    offset it was created with.

    An axes-fraction offset scales with axes width — correct at the panel's
    own natural (standalone) width, but once this panel is embedded narrower
    than that (paired plots, signal-combined strips) the same fraction maps
    to a smaller absolute distance and the title can collide with the y-tick
    category labels. A fixed inch offset stays clear regardless of how
    narrow the embedded panel is. Only called in embedded mode — the
    standalone path never needs this (its output must stay unchanged).

    The offset used is whichever is larger of `offset_in` or the actual
    rendered width of `ax`'s longest y-tick label plus a small buffer — a
    flat guess can undershoot for long labels like "Methylphenidate".
    """
    from matplotlib.transforms import offset_copy, blended_transform_factory
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y_data = text_obj.get_position()[1]
    label_widths_in = [
        lbl.get_window_extent(renderer).width / fig.dpi
        for lbl in ax.get_yticklabels() if lbl.get_text()
    ]
    this_offset_in = offset_in
    if label_widths_in:
        this_offset_in = max(offset_in, max(label_widths_in) + 0.20)
    x_transform = offset_copy(ax.transAxes, fig=fig, x=-this_offset_in, y=0, units="inches")
    text_obj.set_transform(blended_transform_factory(x_transform, ax.transData))
    text_obj.set_position((0, y_data))


# Slide variant: every standalone combined_horizontal figure is ALSO written as
# <name>_wide.{png,svg} with its default canvas width multiplied by this factor
# (same layout code, same height) so it fills a 16:9 slide instead of sitting
# centred. The default figure is never replaced.
WIDE_VARIANT_WIDTH_SCALE: float = 1.75


def combined_lmm_panel_size(
    n_states: int,
    winning_model: str = "M1_additive",
) -> Tuple[float, float]:
    """
    Predict the (width_in, height_in) `create_combined_horizontal_lmm_plot`
    would use as its standalone figsize for `n_states` mental states,
    WITHOUT rendering anything.

    Composite builders (paired behavioral plots, EEG signal-combined plots)
    call this before constructing their shared canvas, so the embedded
    panel's rect can be sized to the panel's own natural proportions instead
    of an arbitrary guess.

    Mirrors the inline figsize computation in `create_combined_horizontal_lmm_plot`
    (Path A: trt_h/ms_h from SPACING/VIOL_W/SCAT_OFF/SCAT_JIT; Path B: fig_h
    from n_states) — keep both in sync if either changes.

    Parameters
    ----------
    n_states : int
        Number of mental-state rows (len(state_order) after filtering to
        states present in the data).
    winning_model : str
        ``"M2_interaction"`` selects the Path B (slope-plot) size formula;
        anything else selects Path A (additive raincloud) sizing.

    Returns
    -------
    (width_in, height_in) : tuple of float
    """
    if winning_model == "M2_interaction":
        fig_h = max(5, (n_states + 1) * 0.56 + 1.5)
        return (14.0, fig_h)

    SPACING, VIOL_W, SCAT_OFF, SCAT_JIT = 0.45, 0.14, -0.06, 0.02
    trt_h = (SPACING + VIOL_W + 0.06) - (SCAT_OFF - SCAT_JIT - 0.06)
    ms_h  = ((n_states - 1) * SPACING + VIOL_W + 0.06) - (SCAT_OFF - SCAT_JIT - 0.06)
    return (10.0, trt_h + ms_h + 0.5)


def _normalize_r_coefficient_name_for_forest(name: str, states: Sequence[str]) -> str:
    """Rewrite an R ``lme4::glmer`` coefficient name to statsmodels/patsy form.

    The 3 binomial-GLMM sources (``omission_rate``, ``commission_rate``,
    ``fixation_location_rate``) are fit in R (``06d_error_markers_binomial_glmm.R`` /
    ``02b_gaze_state_binomial_glmm.R``), whose stepped-results CSVs store
    coefficient names in R's bare concatenation style
    (``treatmentMethylphenidate``, ``mental_stateabout-task``,
    ``treatmentMethylphenidate:mental_stateabout-task``). Every other
    source this plot draws is fit with statsmodels, whose patsy-style names
    (``treatment[T.Methylphenidate]``, ``mental_state[T.about-task]``,
    ``treatment[T.Methylphenidate]:mental_state[T.about-task]``) are what
    every ``str.contains(f"[T.{state}]", ...)`` lookup in this function is
    written against. Without this rewrite the R-style rows never match, so
    every mental-state and interaction point silently fails to find its
    row — an empty forest panel or, when a fallback span kicks in, a
    near-zero axis range that collapses everything else in the figure
    (2026-08-28, user report: forest panels were empty and axes were
    ``[-0.002, 0.002]`` for the GLMM-primary markers). This is a companion
    to ``Analysis/08_cross_marker_reversal/01_signature_reversal.py``'s
    ``_normalize_r_coefficient_name`` (same underlying naming mismatch, a
    separate pipeline that only needed the main-effect case — this version
    also covers the interaction case Panel C needs).

    Parameters
    ----------
    name : str
        Raw coefficient name — R-style or already statsmodels-style (the
        rewrite no-ops on anything that isn't a recognised R-style name, so
        it is safe to apply unconditionally to a mixed-source table).
    states : sequence of str
        Off-state names (e.g. ``["about-task", "distracted", ...]``) used to
        build both the R-style source name and the statsmodels-style target
        name for each state.

    Returns
    -------
    str
        The statsmodels-style name if ``name`` matched a known R-style
        pattern (main effect or interaction); otherwise ``name`` unchanged.
    """
    if name == "treatmentMethylphenidate":
        return "treatment[T.Methylphenidate]"
    for state in states:
        if name == f"mental_state{state}":
            return f"mental_state[T.{state}]"
        if name == f"treatmentMethylphenidate:mental_state{state}":
            return f"treatment[T.Methylphenidate]:mental_state[T.{state}]"
    return name


def _combined_horizontal_lmm_plot_impl(
    data: pd.DataFrame,
    lmm_results: pd.DataFrame,
    measure: str,
    measure_label: str,
    model: str = "M1_additive",
    winning_model: Optional[str] = None,
    state_order: Optional[List[str]] = None,
    reference_state: str = "on-task",
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[str] = None,
    formula_str: Optional[str] = None,
    forest_xlabel: str = "LMM coefficient (β)",
    fig: Optional[plt.Figure] = None,
    rect: Optional[Tuple[float, float, float, float]] = None,
    show_row_labels: bool = True,
    show_legend: bool = False,
    font_scale: float = 1.0,
    _hide_left_spine: bool = False,
    _paired_position: Optional[str] = None,
    _forest_point_size: Optional[float] = None,
    _forest_line_width: Optional[float] = None,
    _raincloud_width_ratio: Optional[float] = None,
    width_scale: float = 1.0,
) -> plt.Figure:
    """
    Combined distribution + LMM forest for one dependent variable.

    Two rendering paths depending on ``winning_model``:

    **Additive (default)** — 2-column layout, 2 rows:
    - Row 0: Treatment raincloud (Placebo vs MPH) | treatment β forest.
    - Row 1: Per-state rainclouds (collapsed over treatment) | mental-state β forest.

    **Interaction (winning_model == "M2_interaction")** — 3-column layout, 1 row:
    - Panel A (wide): paired slope plot per state (PCB violin↑ | scatter+slopes | MPH violin↓).
    - Panel B: main-effect forest (treatment at top, mental-state βs below).
    - Panel C: interaction-effect forest (MPH × State βs).

    Visual conventions
    ------------------
    MPH = solid fill / filled markers. Placebo = hatch ``"//"`` / hollow markers.
    NPG palette: treatment ``#4DBBD5``, states from COLORS.

    Parameters
    ----------
    data : pd.DataFrame
        Probe-level data: ID, treatment, probe_response, <measure>.
    lmm_results : pd.DataFrame
        LMM results: model, measure, coefficient, estimate,
        ci_lower, ci_upper, pvalue_corrected, significant_corrected, effect_type.
    measure : str
        Column name in data.
    measure_label : str
        X-axis label for distribution panels.
    model : str
        Stepped model to use for main-effect rows. Default ``"M1_additive"``.
    winning_model : str, optional
        ``"M2_interaction"`` activates the slope-plot path + Panel C.
    state_order : list, optional
        Ordered mental-state labels. Defaults to KEY_MENTAL_STATES.
    reference_state : str
        Reference state shown as "ref." Default ``"on-task"``.
    figsize : tuple, optional
        Figure size. Auto-computed when None.
    save_path : str, optional
        Base path; ``.png`` / ``.svg`` saved.
    formula_str : str, optional
        Model formula shown as a small italic annotation at the bottom of the figure.
    fig : plt.Figure, optional
        Draw into this existing figure instead of creating a new standalone
        one. Must be given together with `rect` (embedded mode); both `None`
        (default) means standalone mode — output identical to today.
    rect : (left, bottom, width, height), optional
        Sub-rectangle of `fig`, in figure-fraction [0, 1] coordinates, this
        panel's GridSpec is drawn into. Required together with `fig`.
    show_row_labels : bool
        When False, skip the y-tick category labels and the rotated
        "Treatment" / "Mental state" row-title text — used for the
        right-hand panel of a row-aligned pair, where the left panel
        already carries those labels.
    show_legend : bool
        When True, draw this function's own `fig.legend(...)` calls.
        Default False — the fill/hatch (MPH/Placebo) and state-color coding
        is already explained once in the paper methods/caption, so the
        in-figure legend is redundant here and is off by default to keep
        the panel compact. Set True to restore it (e.g. a standalone figure
        used outside the paper).
    font_scale : float
        Uniform multiplier applied to every text element this call draws,
        after drawing. 1.0 (default) leaves standalone output untouched.
    _forest_point_size, _forest_line_width : float, optional
        Private overrides for _FPT_SIZE / _FPT_LW,
        scoped to this call only. Used by the paired-plot compositor to draw
        near-invisible forest markers (CI lines only) without touching the
        shared config.yaml default that every standalone forest plot reads.
    _raincloud_width_ratio : float, optional
        Private override for the raincloud column's share of the GridSpec
        width_ratios, scoped to this call only. Path A default is 2.5 (of
        [2.5, 1.2]); Path B default is 2.6 (of [2.6, 1.0, 1.0]). Lower to
        narrow an over-wide embedded raincloud without touching the
        standalone default. Values are relative, not absolute — a change
        here only affects the ratio between raincloud and forest column(s),
        not the overall panel width (set via `rect` in embedded mode).

    Returns
    -------
    plt.Figure
    """
    assert (fig is None) == (rect is None), (
        "`fig` and `rect` must be given together (embedded mode) or both "
        "omitted (standalone mode)."
    )
    assert fig is None or save_path is None, (
        "save_path is ignored in embedded mode — the caller owns and saves "
        "the shared figure."
    )
    _is_embedded = fig is not None
    # Default to the same small marker/line size used by the paired-plot
    # compositor (Analysis/05_behavioral/config.yaml: paired_plot.forest_*) —
    # the generic FOREST_PLOT_POINT_SIZE/LINE_WIDTH (80pt / 2.5pt) is sized
    # for standalone forest plots with room to spare; in this combined
    # raincloud+forest layout it dominates the narrow forest panel.
    _FPT_SIZE = _forest_point_size if _forest_point_size is not None else PAIRED_PLOT_FOREST_POINT_SIZE
    _FPT_LW = _forest_line_width if _forest_line_width is not None else PAIRED_PLOT_FOREST_LINE_WIDTH
    # Marker edge width must shrink with point_size — a fixed ~1.5pt edge on
    # an near-invisible marker (paired-plot override) reads as a filled dot
    # regardless of hollow/filled state, since the ring is wider than the
    # marker's own radius. Scaled relative to the standalone default (80pt2
    # marker, ~1.5pt edge looks right there) so standalone forest plots keep
    # their existing edge width unchanged.
    _FOREST_EDGE_SCALE = min((_FPT_SIZE / 80.0) ** 0.5, 1.0)
    # fig.legend(bbox_to_anchor=...) is always in *whole-figure* fraction
    # coordinates — in embedded mode that figure is the caller's shared
    # canvas, not this panel's own rect, so anchoring at a bare x=0.5 centers
    # on the shared canvas instead of on this panel (visible when the panel
    # is embedded off-center, e.g. to the right of a signal strip: the
    # legend row drifts toward the canvas center and its first item can spill
    # into a neighboring panel). Center on the rect instead; standalone mode
    # (rect is None) keeps the original 0.5.
    _legend_cx = (rect[0] + rect[2] / 2.0) if rect is not None else 0.5

    import matplotlib.gridspec as gridspec
    from matplotlib.transforms import blended_transform_factory

    if state_order is None:
        state_order = KEY_MENTAL_STATES
    state_order = [s for s in state_order if s in data["probe_response"].unique()]

    use_interaction = (winning_model == "M2_interaction")

    # === Shared data & LMM prep ==================================================
    plot_data = (
        data[data["probe_response"].isin(state_order)]
        .dropna(subset=[measure])
        .copy()
    )
    lmm_results = lmm_results.copy()
    lmm_results["coefficient"] = lmm_results["coefficient"].apply(
        lambda c: _normalize_r_coefficient_name_for_forest(c, state_order)
    )
    lmm      = lmm_results[(lmm_results["model"] == model) & (lmm_results["measure"] == measure)].copy()
    trt_rows = lmm[lmm["effect_type"] == "treatment"]
    if use_interaction:
        ms_rows = lmm_results[
            (lmm_results["model"] == "M2_interaction") &
            (lmm_results["measure"] == measure) &
            (lmm_results["effect_type"] == "mental_state")
        ].copy()
        ms_int_rows = lmm_results[
            (lmm_results["model"] == "M2_interaction") &
            (lmm_results["measure"] == measure) &
            (lmm_results["effect_type"] == "interaction")
        ].copy()
    else:
        ms_rows     = lmm[lmm["effect_type"] == "mental_state"]
        ms_int_rows = pd.DataFrame()

    TRT_COLOR    = "#4DBBD5"
    npg_colors   = list(COLORS.values())
    state_colors = {s: npg_colors[i % len(npg_colors)] for i, s in enumerate(state_order)}
    if "about-task" in state_colors:
        state_colors["about-task"] = ABOUT_TASK_COLOR  # avoid collision with TRT_COLOR (MPH)
    rng = np.random.default_rng(42)

    def _get_sig(row) -> bool:
        # Use significant_corrected flag if available (most reliable)
        _sc = row.get("significant_corrected")
        if _sc is not None and not pd.isna(_sc):
            return bool(_sc)
        # Fallback: use pvalue_corrected if available
        if "pvalue_corrected" in row.index:
            p = float(row.get("pvalue_corrected"))
            if not pd.isna(p):
                return p < 0.05
        # Last resort: use uncorrected pvalue
        p = float(row.get("pvalue", 1.0))
        return p < 0.05

    # =========================================================================
    # PATH A: ADDITIVE — original raincloud layout (2 × 2 GridSpec)
    # =========================================================================
    if not use_interaction:
        trt_agg = plot_data.groupby(["ID", "treatment"], observed=True)[measure].mean().reset_index()
        ms_agg  = plot_data.groupby(["ID", "probe_response"], observed=True)[measure].mean().reset_index()

        SPACING  = 0.40    # row spacing, tightened further for a more compact panel
        VIOL_W   = 0.14
        BOX_H    = 0.04
        SCAT_OFF = -0.06
        SCAT_JIT = 0.02
        MEAN_S   = 35
        # In forest-panel transAxes, ha="right": a small POSITIVE value pulls
        # the text rightward so it straddles the seam — part over the
        # raincloud's edge, part over the forest's own left margin — instead
        # of sitting flush against x=0 where it still read as overlapping
        # the raincloud. Kept deliberately small; wspace/gap is unchanged.
        SIG_X    = 0.10
        # Significant vs. non-significant marker size multipliers (applied
        # to _FPT_SIZE) — pushed apart so the sig/ns contrast reads at a
        # glance instead of relying on the reader to notice hollow vs. filled.
        SIG_MARKER_SCALE = 1.5
        NS_MARKER_SCALE  = 0.55

        trt_order = ["Placebo", "Methylphenidate"]
        trt_y = {c: i * SPACING for i, c in enumerate(trt_order)}
        ms_y  = {s: i * SPACING for i, s in enumerate(state_order)}

        y_lo_trt = min(trt_y.values()) + SCAT_OFF - SCAT_JIT - 0.06
        y_hi_trt = max(trt_y.values()) + VIOL_W + 0.06
        y_lo_ms  = min(ms_y.values())  + SCAT_OFF - SCAT_JIT - 0.06
        y_hi_ms  = max(ms_y.values())  + VIOL_W + 0.06
        trt_h = y_hi_trt - y_lo_trt
        ms_h  = y_hi_ms  - y_lo_ms

        if figsize is None:
            figsize = (6.2 * width_scale, trt_h + ms_h + 0.4)

        # Paired plots: equal width panels with zero gap
        # Calculate content width for Panel A: 1.0 - 0.25 = 0.75
        # Panel B needs same content width: 0.75, so gs_right = 0.75
        if _paired_position == "left":
            _gs_left = 0.25 if show_row_labels else 0.02
            _gs_right = 1.0   # Flush right, width = 0.75 of rect
        elif _paired_position == "right":
            _gs_left = 0.0    # Flush left (no labels), but reduce gs_right to match Panel A width
            _gs_right = 0.75  # Same content width as Panel A
        else:
            _gs_left = (0.25 if _is_embedded else 0.31) if (show_row_labels or _is_embedded) else 0.02
            _gs_right = 0.98 if _is_embedded else 0.97

        # Embedded + no-legend (paired plots) still needs headroom above the
        # top row so its significance symbol (drawn at the row's own y,
        # va="center") doesn't crowd the panel's top edge / title band above.
        _gs_top = 0.82 if (show_legend or not _is_embedded) else 0.95
        # Márgenes reducidos para embedded mode (paired plots)
        _gs_bottom = 0.08 if _is_embedded else 0.09
        _gs_bounds = {"left": _gs_left, "right": _gs_right, "top": _gs_top, "bottom": _gs_bottom}
        if fig is None:
            fig = plt.figure(figsize=figsize)
        else:
            _gs_bounds = _embed_gs_bounds(_gs_bounds, rect)
        # No dead gap between raincloud and forest — the significance
        # symbols sit directly on the panel seam (SIG_X ~ 0, clip_on=False)
        # rather than needing reserved whitespace.
        _wspace = 0.05
        _raincloud_w = _raincloud_width_ratio if _raincloud_width_ratio is not None else 2.5
        gs  = gridspec.GridSpec(2, 2, figure=fig,
                                width_ratios=[_raincloud_w, 1.2],  # Mucho más espacio en raincloud
                                height_ratios=[trt_h, ms_h],
                                hspace=0.02, wspace=_wspace,
                                **_gs_bounds)
        ax_trt  = fig.add_subplot(gs[0, 0])
        ax_trtf = fig.add_subplot(gs[0, 1])
        ax_ms   = fig.add_subplot(gs[1, 0], sharex=ax_trt)
        ax_msf  = fig.add_subplot(gs[1, 1], sharex=ax_trtf)

        # ── Treatment distributions ──────────────────────────────────────────
        trt_means: dict = {}
        for cond in trt_order:
            vals   = trt_agg[trt_agg["treatment"] == cond][measure].dropna().values
            if len(vals) < 3:
                continue
            y_pos  = trt_y[cond]
            is_pcb = cond == "Placebo"
            hatch  = "//" if is_pcb else None
            alpha  = 0.28 if is_pcb else 0.62
            _draw_horizontal_half_violin(ax_trt, vals, y_pos, width=VIOL_W,
                                         color=TRT_COLOR, alpha=alpha, hatch=hatch)
            _draw_horizontal_box(ax_trt, vals, y_pos, color=TRT_COLOR,
                                 alpha=alpha, hatch=hatch, box_h=BOX_H)
            y_jit = rng.uniform(-SCAT_JIT, SCAT_JIT, len(vals))
            if is_pcb:
                ax_trt.scatter(vals, y_pos + SCAT_OFF + y_jit,
                               facecolors="none", edgecolors=TRT_COLOR,
                               s=18, alpha=0.65, zorder=3, linewidths=0.9)
            else:
                ax_trt.scatter(vals, y_pos + SCAT_OFF + y_jit,
                               color=TRT_COLOR, s=18, alpha=0.72,
                               zorder=3, edgecolor="none")
            mn = float(np.nanmean(vals))
            trt_means[cond] = mn
            if is_pcb:
                ax_trt.scatter(mn, y_pos, facecolors="none", edgecolors=TRT_COLOR,
                               s=MEAN_S, zorder=5, linewidths=1.8)
            else:
                ax_trt.scatter(mn, y_pos, color=TRT_COLOR, s=MEAN_S,
                               zorder=5, edgecolor="white", linewidths=1.5)

        if len(trt_means) == 2:
            ax_trt.plot([trt_means[c] for c in trt_order if c in trt_means],
                        [trt_y[c]     for c in trt_order if c in trt_means],
                        color=TRT_COLOR, lw=1.2, alpha=0.55, zorder=2,
                        ls="--", solid_capstyle="round")

        ax_trt.set_ylim(y_lo_trt, y_hi_trt)
        ax_trt.set_yticks(list(trt_y.values()))
        if show_row_labels:
            ax_trt.set_yticklabels([TREATMENT_ABBREV[c] for c in trt_order],
                                    fontsize=13, fontweight="bold")
            for _lbl, _cond in zip(ax_trt.get_yticklabels(), trt_order):
                if _cond == "Placebo":
                    # Hollow treatment: outline-only glyph (no fill pass),
                    # mirroring the hollow-marker encoding used for Placebo
                    # elsewhere in this panel (filled MPH vs. outlined Placebo).
                    _lbl.set_color("none")
                    _lbl.set_path_effects([
                        mpatheffects.Stroke(linewidth=1.4, foreground=TRT_COLOR),
                    ])
                else:
                    _lbl.set_color(TRT_COLOR)
            # Position ylabel using blended transform: x in axes space (left), y in data space (midpoint)
            trans_trt_blend = blended_transform_factory(ax_trt.transAxes, ax_trt.transData)
            trt_mid = np.mean(list(trt_y.values()))
            _trt_title = ax_trt.text(-0.55, trt_mid, "Treatment", fontsize=14, fontweight="bold",
                        rotation=90, va="center", ha="right", transform=trans_trt_blend)
            # Re-anchor at a fixed inch offset (past the longest yticklabel)
            # rather than the axes-fraction placeholder above — a fraction
            # shrinks in absolute terms once the panel isn't at its original
            # standalone width, and would collide with long labels like
            # "Methylphenidate".
            _reanchor_row_title(fig, ax_trt, _trt_title)
        else:
            # Hide labels but keep spine visible (marks panel boundary in paired plots)
            ax_trt.tick_params(axis="y", left=False, labelleft=False)
        ax_trt.tick_params(labelbottom=False)
        ax_trt.spines["top"].set_visible(False)
        ax_trt.spines["right"].set_visible(False)
        ax_trt.spines["bottom"].set_visible(False)

        # ── Treatment forest ─────────────────────────────────────────────────
        trans_trtf = blended_transform_factory(ax_trtf.transAxes, ax_trtf.transData)
        ax_trtf.axvline(0, color="#666666", lw=1.2, ls="--", alpha=0.6, zorder=1)

        y_pcb_f = trt_y["Placebo"]
        ax_trtf.scatter(0, y_pcb_f, marker="D", s=_FPT_SIZE,
                        facecolors="none", edgecolors=TRT_COLOR,
                        linewidths=1.5 * _FOREST_EDGE_SCALE, zorder=4)
        ax_trtf.text(SIG_X, y_pcb_f, "ref.", transform=trans_trtf,
                    va="center", ha="right", fontsize=13, style="italic",
                    color=TRT_COLOR, clip_on=False)

        _fxs_trt = [0.0]
        if not trt_rows.empty:
            row    = trt_rows.iloc[0]
            est    = float(row["estimate"])
            ci_lo  = float(row["ci_lower"])
            ci_hi  = float(row["ci_upper"])
            # Prefer pvalue_corrected (FDR-corrected) for symbol calculation
            if "pvalue_corrected" in row.index and not pd.isna(row["pvalue_corrected"]):
                p = float(row["pvalue_corrected"])
            else:
                p = float(row.get("pvalue", 1.0))
            p_raw  = float(row.get("pvalue", 1.0))
            is_sig = _get_sig(row)
            a_f    = 1.0 if is_sig else 0.45
            ls_f   = "-" if is_sig else "--"
            y_mph_f = trt_y["Methylphenidate"]
            ax_trtf.plot([ci_lo, ci_hi], [y_mph_f, y_mph_f],
                         color=TRT_COLOR, lw=_FPT_LW,
                         ls=ls_f, alpha=a_f, zorder=2)
            # Cap sized in points off this row's own marker size (see Path B
            # _forest_ci for why vlines' data-unit height is the wrong tool).
            _cap_pt_trt = ((_FPT_SIZE * (SIG_MARKER_SCALE if is_sig else NS_MARKER_SCALE)) ** 0.5) * 0.6
            for xc in (ci_lo, ci_hi):
                ax_trtf.plot([xc], [y_mph_f], marker="|", markersize=_cap_pt_trt,
                             markeredgewidth=_FPT_LW * 0.8, color=TRT_COLOR,
                             alpha=a_f, zorder=3, linestyle="none")
            if is_sig:
                ax_trtf.scatter(est, y_mph_f, color=TRT_COLOR,
                                s=_FPT_SIZE * SIG_MARKER_SCALE, alpha=a_f, zorder=4,
                                edgecolors="white", linewidths=1.5 * _FOREST_EDGE_SCALE)
            else:
                ax_trtf.scatter(est, y_mph_f, facecolors="none",
                                edgecolors=TRT_COLOR,
                                s=_FPT_SIZE * NS_MARKER_SCALE,
                                alpha=max(a_f, 0.55), zorder=4, linewidths=1.6 * _FOREST_EDGE_SCALE)
            sl = get_significance_symbol(p)
            if sl == "ns" and p_raw < 0.05:
                sl = "·"
            ax_trtf.text(SIG_X, y_mph_f, sl, transform=trans_trtf,
                        va="center", ha="right",
                        fontsize=18 if sl != "ns" else 14,
                        color=TRT_COLOR, alpha=a_f,
                        fontweight="bold", clip_on=False)
            _fxs_trt += [ci_lo, ci_hi]

        ax_trtf.set_ylim(y_lo_trt, y_hi_trt)
        ax_trtf.tick_params(axis="y", left=False, right=False,
                            labelleft=False, labelright=False)
        ax_trtf.tick_params(axis="x", labelbottom=False)
        ax_trtf.spines["top"].set_visible(False)
        ax_trtf.spines["right"].set_visible(False)
        ax_trtf.spines["left"].set_visible(False)
        ax_trtf.spines["bottom"].set_visible(False)
        ax_trtf.grid(axis="x", alpha=0.25)

        # ── Mental-state distributions ────────────────────────────────────────
        ms_means: dict = {}
        for state in state_order:
            vals  = ms_agg[ms_agg["probe_response"] == state][measure].dropna().values
            if len(vals) < 3:
                continue
            y_pos = ms_y[state]
            color = state_colors[state]
            _draw_horizontal_half_violin(ax_ms, vals, y_pos, width=VIOL_W,
                                         color=color, alpha=0.60)
            _draw_horizontal_box(ax_ms, vals, y_pos, color=color,
                                 alpha=0.60, box_h=BOX_H)
            y_jit = rng.uniform(-SCAT_JIT, SCAT_JIT, len(vals))
            ax_ms.scatter(vals, y_pos + SCAT_OFF + y_jit,
                          color=color, s=18, alpha=0.65, zorder=3,
                          edgecolor="none")
            mn = float(np.nanmean(vals))
            ms_means[state] = mn
            ax_ms.scatter(mn, y_pos, color=color, s=MEAN_S, zorder=5,
                          edgecolor="white", linewidths=1.5)

        ordered = [s for s in state_order if s in ms_means
                   and not np.isnan(ms_means[s])]
        if len(ordered) >= 2:
            ax_ms.plot([ms_means[s] for s in ordered],
                       [ms_y[s]     for s in ordered],
                       color="#444444", lw=1.2, alpha=0.45, zorder=2,
                       ls="--", solid_capstyle="round")

        ax_ms.set_ylim(y_lo_ms, y_hi_ms)

        # Clip the shared x-axis (ax_trt / ax_ms) to the IQR-whisker range of
        # the plotted per-subject means so a handful of extreme outliers
        # (e.g. a single high-RTCV subject) don't compress the bulk of the
        # distributions — same 1.5*IQR convention as the drawn boxes.
        _panel_vals = np.concatenate([
            trt_agg[measure].dropna().values,
            ms_agg[measure].dropna().values,
        ])
        if _panel_vals.size > 0:
            _q1, _q3 = np.percentile(_panel_vals, [25, 75])
            _iqr = _q3 - _q1
            _whisk_lo = _q1 - 1.5 * _iqr
            _whisk_hi = _q3 + 1.5 * _iqr
            _data_lo = _panel_vals[_panel_vals >= _whisk_lo].min()
            _data_hi = _panel_vals[_panel_vals <= _whisk_hi].max()
            _pad = 0.06 * (_data_hi - _data_lo) if _data_hi > _data_lo else 0.1
            ax_ms.set_xlim(_data_lo - _pad, _data_hi + _pad)

        ax_ms.set_yticks(list(ms_y.values()))
        if show_row_labels:
            ax_ms.set_yticklabels([MENTAL_STATE_ABBREV[s] for s in state_order],
                                   fontsize=13, fontweight="bold")
            for _lbl, _state in zip(ax_ms.get_yticklabels(), state_order):
                _lbl.set_color(state_colors[_state])
            trans_ms_blend = blended_transform_factory(ax_ms.transAxes, ax_ms.transData)
            ms_mid = np.mean(list(ms_y.values()))
            _ms_title = ax_ms.text(-0.55, ms_mid, "Mental state", fontsize=14, fontweight="bold",
                       rotation=90, va="center", ha="right", transform=trans_ms_blend)
            _reanchor_row_title(fig, ax_ms, _ms_title)
            ax_ms.tick_params(labelleft=True)
        else:
            ax_ms.tick_params(axis="y", left=False, labelleft=False)
        ax_ms.set_xlabel(measure_label, fontsize=13, fontweight="bold")
        ax_ms.spines["right"].set_visible(False)
        ax_ms.spines["top"].set_linestyle("--")
        ax_ms.spines["top"].set_color("#999999")
        ax_ms.spines["top"].set_linewidth(0.8)

        # ── Mental-state forest ───────────────────────────────────────────────
        trans_msf = blended_transform_factory(ax_msf.transAxes, ax_msf.transData)
        ax_msf.axvline(0, color="#666666", lw=1.2, ls="--", alpha=0.6, zorder=1)

        if reference_state in ms_y:
            ref_col = state_colors.get(reference_state, "#333333")
            ax_msf.scatter(0, ms_y[reference_state], marker="D",
                           color=ref_col, s=_FPT_SIZE,
                           zorder=4, edgecolors="white", linewidths=1.5 * _FOREST_EDGE_SCALE)
            ax_msf.text(SIG_X, ms_y[reference_state], "ref.",
                       transform=trans_msf, va="center", ha="right",
                       fontsize=13, style="italic", color=ref_col, clip_on=False)

        _fxs_ms = [0.0]
        for state in [s for s in state_order if s != reference_state]:
            rows = ms_rows[ms_rows["coefficient"].str.contains(
                f"[T.{state}]", regex=False)]
            if rows.empty:
                continue
            row    = rows.iloc[0]
            y_pos  = ms_y[state]
            color  = state_colors[state]
            est    = float(row["estimate"])
            ci_lo  = float(row["ci_lower"])
            ci_hi  = float(row["ci_upper"])
            # Prefer pvalue_corrected (FDR-corrected) for symbol calculation
            if "pvalue_corrected" in row.index and not pd.isna(row["pvalue_corrected"]):
                p = float(row["pvalue_corrected"])
            else:
                p = float(row.get("pvalue", 1.0))
            p_raw  = float(row.get("pvalue", 1.0))
            is_sig = _get_sig(row)
            a_f    = 1.0 if is_sig else 0.30
            ls_f   = "-" if is_sig else "--"
            ax_msf.plot([ci_lo, ci_hi], [y_pos, y_pos],
                        color=color, lw=_FPT_LW,
                        ls=ls_f, alpha=a_f, zorder=2)
            _cap_pt_ms = ((_FPT_SIZE * (SIG_MARKER_SCALE if is_sig else NS_MARKER_SCALE)) ** 0.5) * 0.6
            for xc in (ci_lo, ci_hi):
                ax_msf.plot([xc], [y_pos], marker="|", markersize=_cap_pt_ms,
                            markeredgewidth=_FPT_LW * 0.8, color=color,
                            alpha=a_f, zorder=3, linestyle="none")
            if is_sig:
                ax_msf.scatter(est, y_pos, color=color,
                               s=_FPT_SIZE * SIG_MARKER_SCALE, alpha=a_f, zorder=4,
                               edgecolors="white", linewidths=1.4 * _FOREST_EDGE_SCALE)
            else:
                ax_msf.scatter(est, y_pos, facecolors="none", edgecolors=color,
                               s=_FPT_SIZE * NS_MARKER_SCALE,
                               alpha=max(a_f, 0.55), zorder=4, linewidths=1.6 * _FOREST_EDGE_SCALE)
            sl = get_significance_symbol(p)
            if sl == "ns" and p_raw < 0.05:
                sl = "·"
            ax_msf.text(SIG_X, y_pos, sl, transform=trans_msf,
                       va="center", ha="right",
                       fontsize=18 if sl != "ns" else 14,
                       color=color, alpha=1.0 if is_sig else 0.45,
                       fontweight="bold" if is_sig else "normal",
                       clip_on=False)
            _fxs_ms += [ci_lo, ci_hi]

        # Shared forest x-limits (ax_trtf/ax_msf are sharex — this layout's
        # two panels are pinned 2% apart (hspace) and were built to show
        # only ONE visible x-axis, on the bottom (mental-state) panel;
        # giving the top (treatment) panel its own separately-scaled,
        # separately-labelled axis collided visually with the panel below
        # it rather than requiring a real layout rework, so that approach
        # was tried and reverted (2026-08-28).
        #
        # What actually needed fixing: a binomial GLMM's mental-state
        # coefficients (logit scale, e.g. up to +4.3) can be several times
        # larger than its treatment coefficient (e.g. [-1.21, -0.14]).
        # Computing the shared span from the raw min/max of both groups
        # let the wide mental-state group dictate nearly the whole range,
        # compressing the treatment point into an unreadable sliver at one
        # edge (2026-08-28, user report: forest plots looked broken for the
        # GLMM-primary markers). Fix: guarantee the treatment group at
        # least a fixed minimum fraction of the shared span
        # (TRT_MIN_SPAN_FRAC) by widening the overall range around
        # whichever group needs more room — an SD-unit marker (treatment
        # and mental-state already similar magnitude) is unaffected since
        # neither group needs the guarantee; a GLMM marker's treatment
        # group gets real, visible width instead of being swallowed by
        # mental-state's larger range.
        TRT_MIN_SPAN_FRAC = 0.30
        _trt_lo, _trt_hi = min(_fxs_trt), max(_fxs_trt)
        _ms_lo, _ms_hi = min(_fxs_ms), max(_fxs_ms)
        _combined_lo, _combined_hi = min(_trt_lo, _ms_lo), max(_trt_hi, _ms_hi)
        _combined_span = max(_combined_hi - _combined_lo, 0.01)
        _trt_span = max(_trt_hi - _trt_lo, 0.01)
        if _trt_span < TRT_MIN_SPAN_FRAC * _combined_span:
            # Grow the overall span so the treatment group's own span is
            # exactly TRT_MIN_SPAN_FRAC of it, centred on the treatment
            # group's own midpoint — this widens the shared axis (never
            # shrinks the mental-state side below what it needs) so the
            # treatment point gets a guaranteed minimum share of the width.
            _needed_span = _trt_span / TRT_MIN_SPAN_FRAC
            _trt_mid = (_trt_lo + _trt_hi) / 2.0
            _combined_lo = min(_combined_lo, _trt_mid - _needed_span / 2.0)
            _combined_hi = max(_combined_hi, _trt_mid + _needed_span / 2.0)
            _combined_span = _combined_hi - _combined_lo
        FOREST_XLIM = (_combined_lo - _combined_span * 0.10,
                       _combined_hi + _combined_span * 0.08)
        ax_trtf.set_xlim(*FOREST_XLIM)

        ax_msf.set_ylim(y_lo_ms, y_hi_ms)
        ax_msf.tick_params(axis="y", left=False, right=False,
                           labelleft=False, labelright=False)
        ax_msf.tick_params(axis="x", labelbottom=True)
        ax_msf.set_xlabel(forest_xlabel, fontsize=9)
        ax_msf.spines["right"].set_visible(False)
        ax_msf.spines["left"].set_visible(False)
        ax_msf.spines["top"].set_linestyle("--")
        ax_msf.spines["top"].set_color("#999999")
        ax_msf.spines["top"].set_linewidth(0.8)
        ax_msf.tick_params(left=False, labelleft=False)
        ax_msf.grid(axis="x", alpha=0.25)

        # En paired plots, solo ocultar spine izquierdo si no es panel derecho
        # Panel derecho (right) mantiene eje Y visible como marca de corte
        if _hide_left_spine and _paired_position != "right":
            ax_trt.spines["left"].set_visible(False)
            ax_ms.spines["left"].set_visible(False)

        # ── Legend ────────────────────────────────────────────────────────────
        _legends_added_a = []  # Track legends created by this call
        if show_legend:
            from matplotlib.patches import Patch as _Patch
            trt_handles = [
                _Patch(facecolor=TRT_COLOR, alpha=0.62, label="Methylphenidate"),
                _Patch(facecolor="none", edgecolor=TRT_COLOR, hatch="//",
                       label="Placebo"),
            ]
            ms_handles = [
                _Patch(facecolor=state_colors[s], alpha=0.75, label=s.capitalize())
                for s in state_order
            ]
            fig.legend(handles=trt_handles, loc="upper center",
                       bbox_to_anchor=(_legend_cx, 0.94), ncol=2,
                       frameon=False, fontsize=13)
            fig.legend(handles=ms_handles, loc="upper center",
                       bbox_to_anchor=(_legend_cx, 0.89), ncol=len(ms_handles),
                       frameon=False, fontsize=13)
            # Capture the two legends just added (they're the last two in fig.legends)
            _legends_added_a = fig.legends[-2:]

        _formula_text_a = None
        if formula_str:
            _formula_text_a = fig.text(0.01, 0.005, formula_str, ha="left", va="bottom",
                     fontsize=8, style="italic", color="#777777", fontfamily="monospace")

        # Embedded panels are typically narrower than their standalone
        # figsize (e.g. two panels sharing one canvas) — rescale only the
        # text objects THIS call created (these four axes), never text an
        # earlier embedded panel already drew on the same shared `fig`.
        if font_scale != 1.0:
            for _ax in (ax_trt, ax_trtf, ax_ms, ax_msf):
                for _t in _ax.findobj(mtext.Text):
                    _fs = _t.get_fontsize()
                    if _fs:
                        _t.set_fontsize(_fs * font_scale)
            # Rescale legend text
            for _legend in _legends_added_a:
                for _t in _legend.get_texts():
                    _fs = _t.get_fontsize()
                    if _fs:
                        _t.set_fontsize(_fs * font_scale)
            # Rescale formula_str text
            if _formula_text_a:
                _fs = _formula_text_a.get_fontsize()
                if _fs:
                    _formula_text_a.set_fontsize(_fs * font_scale)

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            base = (save_path.rsplit(".", 1)[0]
                    if "." in os.path.basename(save_path) else save_path)
            fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
            fig.savefig(f"{base}.svg", bbox_inches="tight")
        return fig

    # =========================================================================
    # PATH B: INTERACTION — slope-plot layout (3 panels)
    # =========================================================================
    trt_agg    = plot_data.groupby(["ID", "treatment"], observed=True)[measure].mean().reset_index()
    ms_agg_trt = (
        plot_data
        .groupby(["ID", "probe_response", "treatment"], observed=True)[measure]
        .mean()
        .reset_index()
    )

    SPACING  = 0.44    # row spacing, tightened further for a more compact panel
    COND_OFF = 0.10    # half-separation between Placebo and MPH spines
    # Treatment row shows both "MPH"/"PCB" yticklabels (mental-state rows
    # only label the row itself, not each spine) — COND_OFF is too tight for
    # two fontsize-13 labels to clear each other, so the treatment row alone
    # uses a wider half-separation.
    TRT_COND_OFF = 0.22
    VIOL_W   = 0.10    # violin width (opens outward)
    SCAT_OFF = 0.03    # circle offset inward from spine (toward gap)
    MEAN_S   = 60
    GAP_TRT  = 0.26

    n_states = len(state_order)
    ms_y     = {s: i * SPACING for i, s in enumerate(state_order)}
    y_trt    = max(ms_y.values()) + SPACING + GAP_TRT

    _outer = COND_OFF + VIOL_W + 0.05
    y_lo   = min(ms_y.values()) - _outer
    y_hi   = y_trt + TRT_COND_OFF + VIOL_W + 0.05
    sep_y  = max(ms_y.values()) + SPACING * 0.48

    if figsize is None:
        fig_h = max(4.6, (n_states + 1) * 0.52 + 1.3)
        figsize = (7.2 * width_scale, fig_h)

    # Paired plots: mirror Path A's flush-center layout so the two panels
    # meet with no dead gap — left panel's forest reaches the shared seam
    # (right=1.0), right panel starts at the seam (left=0.02, no row-label
    # margin) instead of both panels independently centering with the same
    # right=0.94 margin (which left a wide empty strip at the seam).
    if _paired_position == "left":
        _gs_left = 0.16 if show_row_labels else 0.02
        _gs_right = 1.0
    elif _paired_position == "right":
        _gs_left = 0.02
        _gs_right = 0.86
    else:
        _gs_left = 0.16 if (show_row_labels or _is_embedded) else 0.02
        _gs_right = 0.94
    _gs_top = 0.80 if (show_legend or not _is_embedded) else 0.94
    _gs_bounds = {"left": _gs_left, "right": _gs_right, "top": _gs_top, "bottom": 0.10}
    if fig is None:
        fig = plt.figure(figsize=figsize)
    else:
        _gs_bounds = _embed_gs_bounds(_gs_bounds, rect)
    _raincloud_w = _raincloud_width_ratio if _raincloud_width_ratio is not None else 2.6
    gs  = gridspec.GridSpec(1, 3, figure=fig,
                            width_ratios=[_raincloud_w, 1.0, 1.0],
                            hspace=0.0, wspace=0.10,
                            **_gs_bounds)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 2], sharey=ax_a)

    # ── Slope-plot helper ────────────────────────────────────────────────────
    def _slope_row(ax, pcb_s: pd.Series, mph_s: pd.Series,
                   y_pos: float, color: str, invert: bool = False,
                   cond_off: float = COND_OFF) -> None:
        # invert=True puts MPH on the upper spine / PCB on the lower spine —
        # used only for the treatment row, to match Path A's MPH-above-PCB
        # ordering. Mental-state rows keep the default (PCB above, MPH below).
        if invert:
            y_mph = y_pos + cond_off
            y_pcb = y_pos - cond_off
        else:
            y_pcb = y_pos + cond_off   # Placebo spine (above)
            y_mph = y_pos - cond_off   # MPH spine (below)

        pcb_vals = pcb_s.dropna().values
        mph_vals = mph_s.dropna().values

        # Violins always open OUTWARD (away from y_pos, toward the panel
        # edge) regardless of which condition sits on which spine.
        _pcb_dir = "down" if invert else "up"
        _mph_dir = "up" if invert else "down"
        _pcb_scat_off = SCAT_OFF if invert else -SCAT_OFF
        _mph_scat_off = -SCAT_OFF if invert else SCAT_OFF
        if len(pcb_vals) >= 3:
            _draw_horizontal_half_violin(ax, pcb_vals, y_pcb, width=VIOL_W,
                                         color=color, alpha=0.28, hatch="//",
                                         direction=_pcb_dir)
        if len(mph_vals) >= 3:
            _draw_horizontal_half_violin(ax, mph_vals, y_mph, width=VIOL_W,
                                         color=color, alpha=0.62,
                                         direction=_mph_dir)

        # Circles on the spine, no y-jitter — clean pairing for slope lines
        common_ids = pcb_s.dropna().index.intersection(mph_s.dropna().index)
        if len(pcb_vals) >= 1:
            ax.scatter(pcb_vals, np.full(len(pcb_vals), y_pcb + _pcb_scat_off),
                       facecolors="none", edgecolors=color,
                       marker="o", s=20, alpha=0.55, zorder=3, linewidths=0.9)
        if len(mph_vals) >= 1:
            ax.scatter(mph_vals, np.full(len(mph_vals), y_mph + _mph_scat_off),
                       color=color, marker="o", s=20, alpha=0.60,
                       zorder=3, edgecolors="none")

        # Individual slope lines in the inner gap (no y-jitter → clean lines)
        for sid in common_ids:
            ax.plot([pcb_s[sid], mph_s[sid]],
                    [y_pcb + _pcb_scat_off, y_mph + _mph_scat_off],
                    color=color, lw=0.6, alpha=0.28, zorder=2,
                    solid_capstyle="round")

        # Mean diamonds on spines + bold mean slope
        if len(common_ids) >= 2:
            mn_pcb = float(pcb_s[common_ids].mean())
            mn_mph = float(mph_s[common_ids].mean())
            ax.plot([mn_pcb, mn_mph], [y_pcb, y_mph],
                    color=color, lw=2.2, alpha=0.88, zorder=5,
                    solid_capstyle="round")
            ax.scatter(mn_pcb, y_pcb, facecolors="none", edgecolors=color,
                       marker="D", s=MEAN_S, zorder=6, linewidths=1.8)
            ax.scatter(mn_mph, y_mph, color=color, marker="D",
                       s=MEAN_S, zorder=6, edgecolors="white", linewidths=1.4)

    # ── Panel A: slope distributions ─────────────────────────────────────────
    pcb_trt = trt_agg[trt_agg["treatment"] == "Placebo"].set_index("ID")[measure]
    mph_trt = trt_agg[trt_agg["treatment"] == "Methylphenidate"].set_index("ID")[measure]
    # invert=True: MPH on the upper spine, PCB on the lower spine — matches
    # Path A's MPH-above-PCB row order, so both panels read the same way.
    _slope_row(ax_a, pcb_trt, mph_trt, y_trt, TRT_COLOR, invert=True,
               cond_off=TRT_COND_OFF)
    ax_a.axhline(sep_y, color="#aaaaaa", lw=0.9, ls="--", alpha=0.7, zorder=1)

    for state in state_order:
        state_df = ms_agg_trt[ms_agg_trt["probe_response"] == state]
        pcb_s = state_df[state_df["treatment"] == "Placebo"].set_index("ID")[measure]
        mph_s = state_df[state_df["treatment"] == "Methylphenidate"].set_index("ID")[measure]
        _slope_row(ax_a, pcb_s, mph_s, ms_y[state], state_colors[state])

    # Treatment row gets its own two spine-level yticks (MPH above, PCB
    # below) instead of one shared tick — so both condition labels are
    # visible, matching Path A where Treatment always shows both rows.
    y_trt_mph = y_trt + TRT_COND_OFF
    y_trt_pcb = y_trt - TRT_COND_OFF
    all_y = list(ms_y.values()) + [y_trt_mph, y_trt_pcb]
    ax_a.set_yticks(all_y)
    if show_row_labels:
        # Same abbreviation convention as Path A's ax_trt/ax_ms yticklabels
        # (TREATMENT_ABBREV / MENTAL_STATE_ABBREV) — keeps Path A and Path B
        # panels visually consistent when both appear in the same composite.
        all_lbl = ([MENTAL_STATE_ABBREV[s] for s in state_order]
                   + [TREATMENT_ABBREV["Methylphenidate"], TREATMENT_ABBREV["Placebo"]])
        ax_a.set_yticklabels(all_lbl, fontsize=13, fontweight="bold")
        all_colors = [state_colors[s] for s in state_order] + [TRT_COLOR, TRT_COLOR]
        for _lbl, _color, _abbrev in zip(ax_a.get_yticklabels(), all_colors, all_lbl):
            if _abbrev == TREATMENT_ABBREV["Placebo"]:
                # Hollow treatment: outline-only glyph, mirroring Path A's
                # solid-MPH / hollow-Placebo text encoding.
                _lbl.set_color("none")
                _lbl.set_path_effects([
                    mpatheffects.Stroke(linewidth=1.4, foreground=_color),
                ])
            else:
                _lbl.set_color(_color)
        # Row titles ("Mental state" / "Treatment"), same convention as
        # Path A — rotated, anchored past the longest yticklabel so they
        # never collide with it regardless of panel width.
        trans_a_blend = blended_transform_factory(ax_a.transAxes, ax_a.transData)
        ms_mid = np.mean(list(ms_y.values()))
        _ms_title_b = ax_a.text(-0.55, ms_mid, "Mental state", fontsize=14,
                    fontweight="bold", rotation=90, va="center", ha="right",
                    transform=trans_a_blend)
        _reanchor_row_title(fig, ax_a, _ms_title_b)
        trt_mid = np.mean([y_trt_mph, y_trt_pcb])
        _trt_title_b = ax_a.text(-0.55, trt_mid, "Treatment", fontsize=14,
                    fontweight="bold", rotation=90, va="center", ha="right",
                    transform=trans_a_blend)
        _reanchor_row_title(fig, ax_a, _trt_title_b)
    else:
        ax_a.tick_params(axis="y", left=False, labelleft=False)
    ax_a.set_ylim(y_lo, y_hi)

    # Clip x-axis to the IQR-whisker range of the plotted per-subject means so
    # that a handful of extreme outliers don't compress the bulk of the
    # distributions (boxplot-style 1.5*IQR whiskers, same convention as the
    # underlying half-violins/boxes).
    _panel_a_vals = np.concatenate([
        trt_agg[measure].dropna().values,
        ms_agg_trt[measure].dropna().values,
    ])
    if _panel_a_vals.size > 0:
        _q1, _q3 = np.percentile(_panel_a_vals, [25, 75])
        _iqr = _q3 - _q1
        _whisk_lo = _q1 - 1.5 * _iqr
        _whisk_hi = _q3 + 1.5 * _iqr
        _data_lo = _panel_a_vals[_panel_a_vals >= _whisk_lo].min()
        _data_hi = _panel_a_vals[_panel_a_vals <= _whisk_hi].max()
        _pad = 0.06 * (_data_hi - _data_lo) if _data_hi > _data_lo else 0.1
        ax_a.set_xlim(_data_lo - _pad, _data_hi + _pad)

    ax_a.set_xlabel(measure_label, fontsize=14, fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # ── Forest helpers ────────────────────────────────────────────────────────
    def _forest_ci(ax, y, est, lo, hi, col, sig, marker="D") -> None:
        alpha = 1.0 if sig else 0.30
        ls    = "-" if sig else "--"
        # Sig/ns marker sizes pushed apart (same SIG/NS_MARKER_SCALE ratio
        # as Path A) so the contrast reads at a glance.
        ms_   = _FPT_SIZE * 1.5
        ms_ns = _FPT_SIZE * 0.55
        ax.plot([lo, hi], [y, y], color=col,
                lw=_FPT_LW, ls=ls, alpha=alpha, zorder=2)
        # CI end-caps drawn as a "|" marker sized in POINTS (matplotlib
        # markersize), not vlines (which sizes in data units) — a data-unit
        # height stays fixed regardless of the panel's y-range, so on a
        # panel with many rows (large range) it reads as a giant cross next
        # to the marker; a points-based cap always scales with the marker.
        _cap_pt = (ms_ ** 0.5) * 0.6
        for xc in (lo, hi):
            ax.plot([xc], [y], marker="|", markersize=_cap_pt,
                    markeredgewidth=_FPT_LW * 0.8, color=col,
                    alpha=alpha, zorder=3, linestyle="none")
        if sig:
            ax.scatter(est, y, color=col, s=ms_, alpha=alpha, zorder=4,
                       edgecolors="white", linewidths=1.4, marker=marker)
        else:
            ax.scatter(est, y, facecolors="none", edgecolors=col,
                       s=ms_ns, alpha=max(alpha, 0.55), zorder=4,
                       linewidths=1.6, marker=marker)

    # Sig-annotation offset in a FIXED inch distance from each forest
    # panel's own axis (not an axes-fraction — a fraction of ax_b's width,
    # one of three narrow columns, is only a few points wide). A small
    # negative offset_in pulls the text past x=0 into the forest panel's own
    # left margin, so it straddles the seam (part over the raincloud edge,
    # part over the forest) rather than reading as pasted onto the
    # raincloud — the raincloud/forest gap itself (wspace) is unchanged.
    def _sig_x_transform(ax, offset_in: float = -0.08):
        from matplotlib.transforms import offset_copy, blended_transform_factory as _btf
        x_transform = offset_copy(ax.transAxes, fig=fig, x=-offset_in, y=0, units="inches")
        return _btf(x_transform, ax.transData)

    def _sig_annot(ax, y, p, is_sig, col, p_raw: float = 1.0) -> None:
        # Labels placed to the LEFT of the forest panel (before the data, never cut off)
        sl = get_significance_symbol(p)
        if sl == "ns" and p_raw < 0.05:
            sl = "·"
        ax.text(0, y, sl,
                transform=_sig_x_transform(ax),
                va="center", ha="right",
                fontsize=18 if sl != "ns" else 14,
                color=col, alpha=1.0 if is_sig else 0.45,
                fontweight="bold" if is_sig else "normal", clip_on=False)

    def _ref_dot(ax, y, col) -> None:
        ax.scatter(0, y, color=col, marker="D",
                   s=_FPT_SIZE * 0.65, zorder=4,
                   alpha=0.55, edgecolors="none")
        ax.text(0, y, "ref.",
                transform=_sig_x_transform(ax),
                va="center", ha="right", fontsize=13, style="italic",
                color=col, clip_on=False, alpha=0.65)

    def _na_dash(ax, y) -> None:
        """Three short grey dashes across the panel for N/A rows."""
        from matplotlib.transforms import blended_transform_factory as _btf
        trans = _btf(ax.transAxes, ax.transData)
        for cx in (0.28, 0.50, 0.72):   # axes-fraction x positions
            ax.plot([cx - 0.07, cx + 0.07], [y, y],
                    color="#c0c0c0", lw=0.7, alpha=0.75, zorder=1,
                    transform=trans, clip_on=True)

    def _style_forest(ax, xlim, title) -> None:
        ax.axvline(0, color="#666666", lw=1.2, ls="--", alpha=0.6, zorder=1)
        ax.axhline(sep_y, color="#aaaaaa", lw=0.9, ls="--", alpha=0.7, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=5)
        ax.set_xlabel("β", fontsize=14)
        ax.tick_params(axis="y", left=False, right=False,
                       labelleft=False, labelright=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.22)

    # ── Panel B: main effects ─────────────────────────────────────────────────
    # Treatment gets both rows shown (PCB ref. dot below, MPH CI above),
    # matching Panel A's two treatment spines and Path A's treatment forest.
    _ref_dot(ax_b, y_trt_pcb, TRT_COLOR)
    _b_xs = [0.0]
    if not trt_rows.empty:
        row    = trt_rows.iloc[0]
        est    = float(row["estimate"])
        ci_lo  = float(row["ci_lower"])
        ci_hi  = float(row["ci_upper"])
        p      = float(row.get("pvalue_corrected", row.get("pvalue", 1.0)))
        p_raw  = float(row.get("pvalue", 1.0))
        is_sig = _get_sig(row)
        _forest_ci(ax_b, y_trt_mph, est, ci_lo, ci_hi, TRT_COLOR, is_sig)
        _sig_annot(ax_b, y_trt_mph, p, is_sig, TRT_COLOR, p_raw=p_raw)
        _b_xs += [ci_lo, ci_hi]

    if reference_state in ms_y:
        _ref_dot(ax_b, ms_y[reference_state],
                 state_colors.get(reference_state, "#555555"))

    for state in [s for s in state_order if s != reference_state]:
        rows = ms_rows[ms_rows["coefficient"].str.contains(
            f"[T.{state}]", regex=False)]
        if rows.empty:
            continue
        row    = rows.iloc[0]
        y_pos  = ms_y[state]
        color  = state_colors[state]
        est    = float(row["estimate"])
        ci_lo  = float(row["ci_lower"])
        ci_hi  = float(row["ci_upper"])
        p      = float(row.get("pvalue_corrected", row.get("pvalue", 1.0)))
        p_raw  = float(row.get("pvalue", 1.0))
        is_sig = _get_sig(row)
        _forest_ci(ax_b, y_pos, est, ci_lo, ci_hi, color, is_sig)
        _sig_annot(ax_b, y_pos, p, is_sig, color, p_raw=p_raw)
        _b_xs += [ci_lo, ci_hi]

    _b_span = max(max(_b_xs) - min(_b_xs), 0.01)
    _style_forest(ax_b, (min(_b_xs) - _b_span * 0.22,
                         max(_b_xs) + _b_span * 0.20), "Main effects")

    # ── Panel C: interaction effects ──────────────────────────────────────────
    # Treatment row: MPH × treatment is the reference level — show N/A dashes
    # on both treatment spines, since Panel A/B now show both explicitly.
    _na_dash(ax_c, y_trt_mph)
    _na_dash(ax_c, y_trt_pcb)
    if reference_state in ms_y:
        # Reference state: no interaction estimate (baseline) — ref dot + dashes
        _na_dash(ax_c, ms_y[reference_state])
        _ref_dot(ax_c, ms_y[reference_state],
                 state_colors.get(reference_state, "#555555"))

    _c_xs = [0.0]
    for state in [s for s in state_order if s != reference_state]:
        int_r = ms_int_rows[ms_int_rows["coefficient"].str.contains(
            f"[T.{state}]", regex=False)]
        if int_r.empty:
            _na_dash(ax_c, ms_y[state])  # no coefficient → grey dashes
            continue
        ir    = int_r.iloc[0]
        y_pos = ms_y[state]
        color = state_colors[state]
        i_est = float(ir["estimate"])
        i_lo  = float(ir["ci_lower"])
        i_hi  = float(ir["ci_upper"])
        i_p     = float(ir.get("pvalue_corrected", ir.get("pvalue", 1.0)))
        i_p_raw = float(ir.get("pvalue", 1.0))
        i_sig = _get_sig(ir)
        _forest_ci(ax_c, y_pos, i_est, i_lo, i_hi, color, i_sig, marker="s")
        _sig_annot(ax_c, y_pos, i_p, i_sig, color, p_raw=i_p_raw)
        _c_xs += [i_lo, i_hi]

    _c_span = max(max(_c_xs) - min(_c_xs), 0.01)
    _style_forest(ax_c, (min(_c_xs) - _c_span * 0.22,
                         max(_c_xs) + _c_span * 0.20), "MPH × State")

    # ── Legend ────────────────────────────────────────────────────────────────
    _legends_added_b = []  # Track legends created by this call
    if show_legend:
        from matplotlib.patches import Patch as _Patch
        from matplotlib.lines import Line2D as _Line2D
        trt_handles = [
            _Patch(facecolor=TRT_COLOR, alpha=0.62, label="Methylphenidate"),
            _Patch(facecolor="none", edgecolor=TRT_COLOR, hatch="//", label="Placebo"),
            _Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
                    markersize=6, label="MPH (mean slope ◆)"),
            _Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                    markeredgecolor="#555555", markersize=6, label="Placebo (mean slope ◇)"),
        ]
        ms_handles = [
            _Patch(facecolor=state_colors[s], alpha=0.75, label=s.capitalize())
            for s in state_order
        ]
        # Anchored well above `top=` (set on the GridSpec above) so the two legend
        # rows never collide with the panel-B/C titles ("Main effects" / "MPH ×
        # State"), which are drawn just above the axes top at a fixed point size
        # independent of these figure-fraction anchors.
        fig.legend(handles=trt_handles, loc="upper center",
                   bbox_to_anchor=(_legend_cx, 0.97), ncol=len(trt_handles),
                   frameon=False, fontsize=13)
        fig.legend(handles=ms_handles, loc="upper center",
                   bbox_to_anchor=(_legend_cx, 0.88), ncol=len(ms_handles),
                   frameon=False, fontsize=13)
        # Capture the two legends just added (they're the last two in fig.legends)
        _legends_added_b = fig.legends[-2:]

    _formula_text_b = None
    if formula_str:
        _formula_text_b = fig.text(0.01, 0.005, formula_str, ha="left", va="bottom",
                 fontsize=8, style="italic", color="#777777", fontfamily="monospace")

    if font_scale != 1.0:
        for _ax in (ax_a, ax_b, ax_c):
            for _t in _ax.findobj(mtext.Text):
                _fs = _t.get_fontsize()
                if _fs:
                    _t.set_fontsize(_fs * font_scale)
        # Rescale legend text
        for _legend in _legends_added_b:
            for _t in _legend.get_texts():
                _fs = _t.get_fontsize()
                if _fs:
                    _t.set_fontsize(_fs * font_scale)
        # Rescale formula_str text
        if _formula_text_b:
            _fs = _formula_text_b.get_fontsize()
            if _fs:
                _formula_text_b.set_fontsize(_fs * font_scale)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        base = (save_path.rsplit(".", 1)[0]
                if "." in os.path.basename(save_path) else save_path)
        fig.savefig(f"{base}.png", dpi=DPI, bbox_inches="tight")
        fig.savefig(f"{base}.svg", bbox_inches="tight")
    return fig


def draw_condensed_legend_row(
    fig: plt.Figure,
    ax: plt.Axes,
    items: List[Tuple[str, str, bool]],
    y: float,
    swatch_w: float = 0.022,
    text_gap: float = 0.008,
    item_gap: float = 0.018,
    fontsize: float = 12,
) -> None:
    """
    Draw one legend row (swatch + label per item) inside `ax` (an axes-off
    canvas with xlim/ylim set to (0, 1)), then measure the actual rendered
    width of each label and repack the row condensed and centered — even
    spacing across the full axes width leaves large gaps whenever the axes
    is much wider than its legend's content.

    Parameters
    ----------
    fig : plt.Figure
    ax : plt.Axes
        Axes-off canvas, xlim/ylim = (0, 1).
    items : list of (label, color, hatched)
        `hatched=True` draws a hollow, hatched "//" swatch (Placebo
        convention); `hatched=False` draws a solid filled swatch.
    y : float
        Row's y position in `ax` fraction coordinates.
    swatch_w, text_gap, item_gap : float
        Layout geometry, in `ax` fraction units.
    fontsize : float
    """
    swatches, texts = [], []
    x_cursor = 0.0
    for label, color, hatched in items:
        sw = plt.Rectangle((x_cursor, y - 0.10), swatch_w, 0.20,
                            facecolor=("none" if hatched else color), edgecolor=color,
                            hatch=("//" if hatched else None), linewidth=1.1,
                            transform=ax.transAxes, clip_on=False)
        ax.add_patch(sw)
        txt = ax.text(x_cursor + swatch_w + text_gap, y, label, ha="left", va="center",
                       fontsize=fontsize, color="#333333", transform=ax.transAxes)
        swatches.append(sw)
        texts.append(txt)
        x_cursor += 1.0  # arbitrary separation so items don't overlap before measuring

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    widths = []
    for txt in texts:
        bbox = txt.get_window_extent(renderer)
        x0, _ = inv.transform((bbox.x0, 0))
        x1, _ = inv.transform((bbox.x1, 0))
        widths.append(swatch_w + text_gap + (x1 - x0))

    total = sum(widths) + item_gap * (len(items) - 1)
    x_cursor = 0.5 - total / 2.0
    for sw, txt, w in zip(swatches, texts, widths):
        sw.set_x(x_cursor)
        txt.set_x(x_cursor + swatch_w + text_gap)
        x_cursor += w + item_gap


def draw_shared_pair_legend(
    fig: plt.Figure,
    x_left: float,
    x_right: float,
    y_bottom: float,
    height: float,
    treatment_colors: Dict[str, str],
    state_order_present: List[str],
    state_colors: Dict[str, str],
    state_labels: Optional[Dict[str, str]] = None,
) -> None:
    """
    One shared Treatment + Mental-state legend for a paired/combined figure —
    drawn ONCE below (or beside) the panels it covers, replacing per-panel
    duplicates.

    Row 1 (top): Methylphenidate / Placebo swatches.
    Row 2 (bottom): one swatch per mental state.

    Parameters
    ----------
    fig : plt.Figure
    x_left, x_right, y_bottom, height : float
        Figure-fraction rectangle the legend occupies.
    treatment_colors : dict
        {"Methylphenidate": color, "Placebo": color}.
    state_order_present : list of str
    state_colors : dict
        {state: color}.
    state_labels : dict, optional
        {state: display_label}. Any state not present defaults to
        `state.capitalize()`.
    """
    state_labels = state_labels or {}
    ax = fig.add_axes([x_left, y_bottom, x_right - x_left, height])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    draw_condensed_legend_row(fig, ax, [
        ("Methylphenidate", treatment_colors["Methylphenidate"], False),
        ("Placebo", treatment_colors["Placebo"], True),
    ], y=0.74)

    draw_condensed_legend_row(fig, ax, [
        (state_labels.get(s, s.capitalize()), state_colors.get(s, "#888888"), False)
        for s in state_order_present
    ], y=0.24)


# =============================================================================
# Scale-by-mind-state plots (perceived_drug, KSS, etc.)
# Shared by scripts 10 (KSS) and 14 (perceived drug effect).
# All use per-subject proportions averaged across subjects (mean-of-means)
# so each subject contributes equally regardless of n_probes per scale value.
# =============================================================================

# Stable NPG color map for the 6 key mental states (matches project-wide ordering)
_MS_COLOR_ORDER = [
    "on-task", "about-task", "distracted", "deliberate", "spontaneous", "blank",
]


def _ms_palette(mental_states: List[str]) -> Dict[str, str]:
    """Return NPG color dict keyed by mental state name."""
    npg = list(COLORS.values())
    palette = {s: npg[_MS_COLOR_ORDER.index(s) % len(npg)]
               if s in _MS_COLOR_ORDER
               else npg[len(_MS_COLOR_ORDER) % len(npg)]
               for s in mental_states}
    if "about-task" in palette:
        palette["about-task"] = ABOUT_TASK_COLOR
    return palette


def compute_subject_proportions_by_scale(
    df: pd.DataFrame,
    scale_col: str,
) -> pd.DataFrame:
    """
    Compute per-subject proportions of each mind state at each raw scale value,
    then average across subjects (mean of per-subject proportions).

    Each subject contributes one proportion per (scale_value, mind_state) cell
    regardless of how many probes they have at that scale value.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with ``distance_to_segment_end``, ``scale_col``,
        and ``probe_response`` columns.
    scale_col : str
        Name of the scale column (e.g. ``"perceived_drug"``, ``"kss"``).

    Returns
    -------
    pd.DataFrame
        Columns: ``scale_val``, ``probe_response``, ``mean_prop``,
        ``sem_prop``, ``n_subjects``.
    """
    probe_df = df[
        (df["distance_to_segment_end"] == 0) &
        (df[scale_col].notna()) &
        (df["probe_response"].notna())
    ].copy()

    probe_df["scale_val"] = (
        pd.to_numeric(probe_df[scale_col], errors="coerce")
        .round()
        .astype("Int64")
    )
    probe_df = probe_df.dropna(subset=["scale_val"])

    counts = (
        probe_df.groupby(["ID", "scale_val", "probe_response"], observed=True)
        .size()
        .reset_index(name="count")
    )
    totals = (
        counts.groupby(["ID", "scale_val"], observed=True)["count"]
        .sum()
        .reset_index(name="total")
    )
    per_subj = counts.merge(totals, on=["ID", "scale_val"])
    per_subj["proportion"] = per_subj["count"] / per_subj["total"]

    # Zero-fill: subjects who had probes at a scale_val but zero of a particular
    # state must contribute 0, not be excluded from the mean. Without this,
    # the mean over subjects who DID report a state would overestimate its proportion.
    subj_at_scale = probe_df[["ID", "scale_val"]].drop_duplicates()
    all_states = pd.DataFrame({"probe_response": probe_df["probe_response"].unique()})
    full_index = subj_at_scale.merge(all_states, how="cross")
    per_subj = full_index.merge(
        per_subj[["ID", "scale_val", "probe_response", "proportion"]],
        on=["ID", "scale_val", "probe_response"],
        how="left",
    )
    per_subj["proportion"] = per_subj["proportion"].fillna(0.0)

    agg = (
        per_subj.groupby(["scale_val", "probe_response"], observed=True)["proportion"]
        .agg(mean_prop="mean", sem_prop="sem", n_subjects="count")
        .reset_index()
    )
    agg["scale_val"] = agg["scale_val"].astype(int)
    return agg


def _compute_subject_proportions_by_bin(
    df: pd.DataFrame,
    scale_col: str,
    bin_col: str,
    bin_labels: List[str],
) -> pd.DataFrame:
    """
    Per-subject proportions of each mind state within each scale bin,
    then mean ± SEM across subjects.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with ``bin_col`` already added.
    scale_col : str
        Raw scale column (for filtering non-null rows).
    bin_col : str
        Binned column (e.g. ``"drug_bin"``, ``"kss_bin"``).
    bin_labels : List[str]
        Ordered bin labels to include.

    Returns
    -------
    pd.DataFrame
        Columns: ``bin_label``, ``probe_response``, ``mean_prop``,
        ``sem_prop``, ``n_subjects``.
    """
    probe_df = df[
        (df["distance_to_segment_end"] == 0) &
        (df[scale_col].notna()) &
        (df[bin_col].notna()) &
        (df["probe_response"].notna())
    ].copy()
    probe_df = probe_df[probe_df[bin_col].isin(bin_labels)]

    counts = (
        probe_df.groupby(["ID", bin_col, "probe_response"], observed=True)
        .size()
        .reset_index(name="count")
    )
    totals = (
        counts.groupby(["ID", bin_col], observed=True)["count"]
        .sum()
        .reset_index(name="total")
    )
    per_subj = counts.merge(totals, on=["ID", bin_col])
    per_subj["proportion"] = per_subj["count"] / per_subj["total"]

    # Zero-fill: same fix as compute_subject_proportions_by_scale — subjects
    # present at a bin but with 0 of a state must contribute 0.
    subj_at_bin = probe_df[["ID", bin_col]].drop_duplicates()
    all_states = pd.DataFrame({"probe_response": probe_df["probe_response"].unique()})
    full_index = subj_at_bin.merge(all_states, how="cross")
    per_subj = full_index.merge(
        per_subj[["ID", bin_col, "probe_response", "proportion"]],
        on=["ID", bin_col, "probe_response"],
        how="left",
    )
    per_subj["proportion"] = per_subj["proportion"].fillna(0.0)

    agg = (
        per_subj.groupby([bin_col, "probe_response"], observed=True)["proportion"]
        .agg(mean_prop="mean", sem_prop="sem", n_subjects="count")
        .reset_index()
        .rename(columns={bin_col: "bin_label"})
    )
    # Preserve bin order
    agg["bin_label"] = pd.Categorical(agg["bin_label"], categories=bin_labels, ordered=True)
    agg = agg.sort_values("bin_label")
    return agg


def create_mindstate_by_scale_lineplot(
    df: pd.DataFrame,
    scale_col: str,
    scale_label: str,
    mental_states: List[str],
) -> plt.Figure:
    """
    Single-panel line plot: mean proportion of each mind state across raw scale
    values, all mental states shown as colored lines (NPG palette).

    Proportions are per-subject averaged (mean-of-means), so each subject
    contributes equally regardless of n_probes at each scale value.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data.
    scale_col : str
        Scale column name (e.g. ``"perceived_drug"``, ``"kss"``).
    scale_label : str
        Human-readable x-axis label.
    mental_states : List[str]
        Mind states to include.

    Returns
    -------
    plt.Figure
    """
    props = compute_subject_proportions_by_scale(df, scale_col)
    props = props[props["probe_response"].isin(mental_states)]
    colors = _ms_palette(mental_states)
    x_ticks = sorted(props["scale_val"].unique())

    fig, ax = plt.subplots(figsize=(7, 4))

    for state in mental_states:
        state_data = props[props["probe_response"] == state].sort_values("scale_val")
        if state_data.empty:
            continue
        color = colors[state]
        x = state_data["scale_val"].values
        y = state_data["mean_prop"].values
        sem = state_data["sem_prop"].fillna(0).values
        n = state_data["n_subjects"].values
        mask = n >= 3

        ax.plot(x[mask], y[mask], "o-", color=color, lw=2, ms=5,
                label=state, zorder=4)
        ax.fill_between(x[mask], y[mask] - sem[mask], y[mask] + sem[mask],
                        alpha=0.12, color=color)
        if (~mask).any():
            ax.scatter(x[~mask], y[~mask], color=color, s=18, alpha=0.35,
                       marker="x", zorder=3)

    ax.set_xticks(x_ticks)
    ax.set_xlabel(scale_label, fontsize=13)
    ax.set_ylabel("Mean proportion (± SEM)", fontsize=13)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.7)
    ax.legend(title="Mind state", fontsize=9, title_fontsize=9,
              loc="upper right", framealpha=0.85)
    ax.set_title(
        f"Mind State Proportions across {scale_label}\n"
        "(per-subject proportions averaged — each subject weighted equally)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(pad=0.5)
    return fig


def create_mindstate_by_scale_bins_lineplot(
    df: pd.DataFrame,
    scale_col: str,
    bin_col: str,
    bin_labels: List[str],
    scale_label: str,
    mental_states: List[str],
) -> plt.Figure:
    """
    Single-panel line plot with scale bins on the x-axis, colored by mental state.

    Shows the same trend as the raw-value lineplot but using Low/Medium/High
    bins, which reduces noise and makes the overall pattern more legible.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with ``bin_col`` already added.
    scale_col : str
        Raw scale column (for filtering).
    bin_col : str
        Binned column (e.g. ``"drug_bin"``, ``"kss_bin"``).
    bin_labels : List[str]
        Ordered bin labels.
    scale_label : str
        Human-readable x-axis label.
    mental_states : List[str]
        Mind states to include.

    Returns
    -------
    plt.Figure
    """
    agg = _compute_subject_proportions_by_bin(df, scale_col, bin_col, bin_labels)
    agg = agg[agg["probe_response"].isin(mental_states)]
    colors = _ms_palette(mental_states)
    bins_present = [b for b in bin_labels if b in agg["bin_label"].values]
    x_ticks = np.arange(len(bins_present))
    x_labels = [b.split(" ")[0] for b in bins_present]  # "Low", "Medium", "High"

    fig, ax = plt.subplots(figsize=(6, 4))

    for state in mental_states:
        state_data = agg[agg["probe_response"] == state].copy()
        # Re-index to bin order
        state_data = (
            pd.DataFrame({"bin_label": bins_present})
            .merge(state_data, on="bin_label", how="left")
        )
        color = colors[state]
        y = state_data["mean_prop"].values
        sem = state_data["sem_prop"].fillna(0).values

        ax.plot(x_ticks, y, "o-", color=color, lw=2, ms=6,
                label=state, zorder=4)
        ax.fill_between(x_ticks, y - sem, y + sem,
                        alpha=0.12, color=color)

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=12)
    ax.set_xlabel(f"{scale_label} level", fontsize=13)
    ax.set_ylabel("Mean proportion (± SEM)", fontsize=13)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.7)
    ax.legend(title="Mind state", fontsize=9, title_fontsize=9,
              loc="upper right", framealpha=0.85)
    ax.set_title(
        f"Mind State Proportions by {scale_label} Level\n"
        "(per-subject proportions averaged — each subject weighted equally)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(pad=0.5)
    return fig


def create_mindstate_by_scale_bins_barplot(
    df: pd.DataFrame,
    scale_col: str,
    bin_col: str,
    bin_labels: List[str],
    scale_label: str,
    mental_states: List[str],
    palette: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Single-panel grouped bar plot: mental states as hue (NPG colors), bins on x-axis.

    Each bar is the mean proportion across subjects (per-subject averaged).
    Error bars show ±1 SEM.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data with ``bin_col`` already added.
    scale_col : str
        Raw scale column (for filtering).
    bin_col : str
        Binned column (e.g. ``"drug_bin"``, ``"kss_bin"``).
    bin_labels : List[str]
        Ordered bin labels.
    scale_label : str
        Human-readable x-axis label.
    mental_states : List[str]
        Mind states to include.
    palette : List[str], optional
        Override colors (defaults to NPG mental-state palette).

    Returns
    -------
    plt.Figure
    """
    agg = _compute_subject_proportions_by_bin(df, scale_col, bin_col, bin_labels)
    agg = agg[agg["probe_response"].isin(mental_states)]
    colors = _ms_palette(mental_states) if palette is None else {
        s: palette[i % len(palette)] for i, s in enumerate(mental_states)
    }
    bins_present = [b for b in bin_labels if b in agg["bin_label"].values]
    n_bins = len(bins_present)
    n_states = len(mental_states)

    bar_w = 0.7 / n_states
    fig, ax = plt.subplots(figsize=(max(6, 2 * n_bins), 4))

    for si, state in enumerate(mental_states):
        state_data = (
            pd.DataFrame({"bin_label": bins_present})
            .merge(agg[agg["probe_response"] == state], on="bin_label", how="left")
        )
        offsets = np.arange(n_bins) + (si - n_states / 2 + 0.5) * bar_w
        y = state_data["mean_prop"].fillna(0).values
        sem = state_data["sem_prop"].fillna(0).values
        color = colors[state]

        ax.bar(offsets, y, width=bar_w * 0.92, color=color, alpha=0.82,
               edgecolor="black", linewidth=0.6, label=state, zorder=3)
        ax.errorbar(offsets, y, yerr=sem,
                    fmt="none", color="black", capsize=3, lw=1.2, zorder=4)

    ax.set_xticks(np.arange(n_bins))
    ax.set_xticklabels([b.split(" ")[0] for b in bins_present], fontsize=12)
    ax.set_xlabel(f"{scale_label} level", fontsize=13)
    ax.set_ylabel("Mean proportion (± SEM)", fontsize=13)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.7)
    ax.legend(title="Mind state", fontsize=9, title_fontsize=9,
              loc="upper right", framealpha=0.85)
    ax.set_title(
        f"Mind State Proportions by {scale_label} Level\n"
        "(per-subject proportions averaged — each subject weighted equally)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(pad=0.5)
    return fig


def create_ontask_vs_offtask_by_scale_lineplot(
    df: pd.DataFrame,
    scale_col: str,
    scale_label: str,
    bin_col: Optional[str] = None,
    bin_labels: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Single-panel line plot: on-task vs off-task (all others combined) proportion
    across scale values, with an optional binned x-axis version in a second panel.

    Proportions are computed per-subject (mean-of-means). Each subject
    contributes one value per scale step regardless of n_probes.

    Parameters
    ----------
    df : pd.DataFrame
        Probe-level data.
    scale_col : str
        Scale column name.
    scale_label : str
        Human-readable x-axis label.
    bin_col : str, optional
        If provided, a second panel with bins on x-axis is added.
    bin_labels : List[str], optional
        Ordered bin labels (required when ``bin_col`` is given).

    Returns
    -------
    plt.Figure
        One panel (raw values only) or two panels (raw + binned).
    """
    probe_df = df[
        (df["distance_to_segment_end"] == 0) &
        (df[scale_col].notna()) &
        (df["probe_response"].notna())
    ].copy()
    probe_df["scale_val"] = (
        pd.to_numeric(probe_df[scale_col], errors="coerce")
        .round()
        .astype("Int64")
    )
    probe_df = probe_df.dropna(subset=["scale_val"])
    probe_df["is_ontask"] = (probe_df["probe_response"] == "on-task").astype(float)

    # Per subject × scale_val: on-task proportion
    per_subj = (
        probe_df.groupby(["ID", "scale_val"], observed=True)["is_ontask"]
        .agg(ontask_sum="sum", total="count")
        .reset_index()
    )
    per_subj["on_task"] = per_subj["ontask_sum"] / per_subj["total"]
    per_subj["off_task"] = 1.0 - per_subj["on_task"]

    raw_agg = per_subj.groupby("scale_val").agg(
        on_mean=("on_task", "mean"), on_sem=("on_task", "sem"),
        off_mean=("off_task", "mean"), off_sem=("off_task", "sem"),
        n_subjects=("ID", "count"),
    ).reset_index()
    raw_agg["scale_val"] = raw_agg["scale_val"].astype(int)

    # Optional: bin-level aggregation
    bin_agg = None
    if bin_col is not None and bin_labels is not None:
        probe_df_bin = probe_df.copy()
        probe_df_bin["bin_label"] = probe_df_bin[bin_col].where(
            probe_df_bin[bin_col].isin(bin_labels)
        )
        per_subj_bin = (
            probe_df_bin.dropna(subset=["bin_label"])
            .groupby(["ID", "bin_label"], observed=True)["is_ontask"]
            .agg(ontask_sum="sum", total="count")
            .reset_index()
        )
        per_subj_bin["on_task"] = per_subj_bin["ontask_sum"] / per_subj_bin["total"]
        per_subj_bin["off_task"] = 1.0 - per_subj_bin["on_task"]
        bin_agg = per_subj_bin.groupby("bin_label", observed=True).agg(
            on_mean=("on_task", "mean"), on_sem=("on_task", "sem"),
            off_mean=("off_task", "mean"), off_sem=("off_task", "sem"),
            n_subjects=("ID", "count"),
        ).reset_index()
        bin_agg["bin_label"] = pd.Categorical(
            bin_agg["bin_label"], categories=bin_labels, ordered=True
        )
        bin_agg = bin_agg.sort_values("bin_label")

    ncols = 2 if bin_agg is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4), squeeze=False)
    ax_raw = axes[0, 0]

    on_color = list(COLORS.values())[0]   # #E64B35 (on-task NPG red)
    off_color = "#555555"

    # --- Raw panel ---
    x = raw_agg["scale_val"].values
    mask = raw_agg["n_subjects"].values >= 3

    for col, mean_col, sem_col, label in [
        (on_color,  "on_mean",  "on_sem",  "On-task"),
        (off_color, "off_mean", "off_sem", "Off-task (combined)"),
    ]:
        y   = raw_agg[mean_col].values
        sem = raw_agg[sem_col].fillna(0).values
        ax_raw.plot(x[mask], y[mask], "o-", color=col, lw=2.2, ms=6,
                    label=label, zorder=4)
        ax_raw.fill_between(x[mask], y[mask] - sem[mask], y[mask] + sem[mask],
                            alpha=0.15, color=col)
        if (~mask).any():
            ax_raw.scatter(x[~mask], y[~mask], color=col, s=18, alpha=0.35,
                           marker="x", zorder=3)

    ax_raw.set_xticks(sorted(raw_agg["scale_val"].unique()))
    ax_raw.set_xlabel(scale_label, fontsize=13)
    ax_raw.set_ylabel("Mean proportion (± SEM)", fontsize=13)
    ax_raw.set_ylim(0, 1)
    ax_raw.spines[["top", "right"]].set_visible(False)
    ax_raw.grid(axis="y", alpha=0.3, linewidth=0.7)
    ax_raw.legend(fontsize=9, framealpha=0.85)
    ax_raw.set_title("Raw scale values", fontsize=13, fontweight="bold")

    # --- Binned panel (optional) ---
    if bin_agg is not None:
        ax_bin = axes[0, 1]
        x_bin = np.arange(len(bin_agg))
        x_labels = [str(b).split(" ")[0] for b in bin_agg["bin_label"]]

        for col, mean_col, sem_col, label in [
            (on_color,  "on_mean",  "on_sem",  "On-task"),
            (off_color, "off_mean", "off_sem", "Off-task (combined)"),
        ]:
            y   = bin_agg[mean_col].values
            sem = bin_agg[sem_col].fillna(0).values
            ax_bin.plot(x_bin, y, "o-", color=col, lw=2.2, ms=6,
                        label=label, zorder=4)
            ax_bin.fill_between(x_bin, y - sem, y + sem,
                                alpha=0.15, color=col)

        ax_bin.set_xticks(x_bin)
        ax_bin.set_xticklabels(x_labels, fontsize=12)
        ax_bin.set_xlabel(f"{scale_label} level", fontsize=13)
        ax_bin.set_ylabel("Mean proportion (± SEM)", fontsize=13)
        ax_bin.set_ylim(0, 1)
        ax_bin.spines[["top", "right"]].set_visible(False)
        ax_bin.grid(axis="y", alpha=0.3, linewidth=0.7)
        ax_bin.legend(fontsize=9, framealpha=0.85)
        ax_bin.set_title("Binned (Low / Medium / High)", fontsize=13,
                         fontweight="bold")

    fig.suptitle(
        f"On-task vs Off-task across {scale_label}\n"
        "(per-subject proportions averaged — each subject weighted equally)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(pad=0.5)
    return fig


@functools.wraps(_combined_horizontal_lmm_plot_impl)
def create_combined_horizontal_lmm_plot(*args, **kwargs) -> plt.Figure:
    """Render the combined figure and, when it is saved standalone with the
    default size, also write the landscape slide variant ``<save_path>_wide``.

    Same signature/behaviour as the underlying implementation (see its
    docstring, copied by ``functools.wraps``); embedded renders
    (``fig=``) and explicit ``figsize`` are passed through untouched.
    """
    fig = _combined_horizontal_lmm_plot_impl(*args, **kwargs)
    save_path = kwargs.get("save_path")
    if save_path and kwargs.get("fig") is None and kwargs.get("figsize") is None:
        base = (save_path.rsplit(".", 1)[0]
                if "." in os.path.basename(save_path) else save_path)
        wide_kwargs = dict(kwargs, save_path=f"{base}_wide",
                           width_scale=WIDE_VARIANT_WIDTH_SCALE)
        plt.close(_combined_horizontal_lmm_plot_impl(*args, **wide_kwargs))
    return fig
