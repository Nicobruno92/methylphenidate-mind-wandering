#!/usr/bin/env python3
"""
Generate the depth x confidence summary figure.

Composites four panels on one shared canvas:
- top-left:    combined_horizontal_immersion (03_depth_interaction), embedded
- bottom-left: combined_horizontal_confidence (13_confidence_analysis), embedded
- top-right:   trial-level depth vs confidence scatter, colored by treatment
- bottom-right: same scatter, colored by mental state

Depth and confidence each keep their own winning-model layout (additive vs
interaction) rather than being forced to match — see
Analysis/05_behavioral/outputs/03_depth_interaction and .../13_confidence_analysis
for the standalone combined plots this figure re-embeds.

Usage:
    python make_depth_confidence_summary.py

Outputs:
    - Analysis/05_behavioral/outputs/summary_figures/depth_confidence_summary.png/.svg
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "Analysis" / "05_behavioral"))

from utils import (
    DEPTH_STATS_DIR, CONFIDENCE_STATS_DIR,
    KEY_MENTAL_STATES, COLORS, DPI,
    load_unified_probe_data,
    save_figure,
    normalize_gee_results,
)
from utils.plotting import (
    create_combined_horizontal_lmm_plot,
    ABOUT_TASK_COLOR,
)

OUTPUT_DIR = str(project_root / "Analysis/05_behavioral/outputs/summary_figures")

_MPH_COLOR = "#4DBBD5"
_PCB_COLOR = "#3C5488"
TRT_STYLE = {
    "Placebo":         {"color": _PCB_COLOR, "facecolors": "none",     "ls": "--"},
    "Methylphenidate": {"color": _MPH_COLOR, "facecolors": _MPH_COLOR, "ls": "-"},
}

# Must match create_combined_horizontal_lmm_plot's own internal derivation
# (positional npg_colors[i] indexed by KEY_MENTAL_STATES order, about-task
# overridden) so the embedded left-column panels and the right-column
# scatter panels use the identical color per mental state.
_npg_colors = list(COLORS.values())
STATE_COLORS = {s: _npg_colors[i % len(_npg_colors)] for i, s in enumerate(KEY_MENTAL_STATES)}
STATE_COLORS["about-task"] = ABOUT_TASK_COLOR


def _normalize_gee_coeff(coeff: str) -> str:
    """Rename R ordLORgee coefficient names to the [T.level] bracket form
    that create_combined_horizontal_lmm_plot expects, including the
    treatment x mental_state interaction terms."""
    import re
    m = re.match(r"^treatmentMethylphenidate:mental_state(.+)$", coeff)
    if m:
        return f"treatment[T.Methylphenidate]:probe_response[T.{m.group(1)}]"
    m = re.match(r"^mental_state(.+)$", coeff)
    if m:
        return f"probe_response[T.{m.group(1)}]"
    return coeff


def load_gee_panel_inputs(stats_dir: str, measure: str) -> tuple:
    """
    Load and normalize GEE coefficients + winning model for one moderator
    (depth or confidence), matching the logic in 03_depth_analysis.py /
    13_confidence_analysis.py's combined-horizontal-plot block.

    Parameters
    ----------
    stats_dir : str
        Directory containing gee_all_coefficients.csv, gee_model_comparison.csv,
        and <measure>_scores.csv (e.g. depth_scores.csv).
    measure : str
        "mean_depth" or "mean_confidence".

    Returns
    -------
    (scores, gee_coefs, winning_model) : tuple
    """
    score_file = {"mean_depth": "depth_scores.csv", "mean_confidence": "confidence_scores.csv"}[measure]
    scores = pd.read_csv(os.path.join(stats_dir, score_file))

    gee_coefs = normalize_gee_results(pd.read_csv(os.path.join(stats_dir, "gee_all_coefficients.csv")))
    gee_coefs["model"] = gee_coefs["model"].str.replace(r"_(gee|clmm)$", "", regex=True)
    gee_coefs["measure"] = measure
    gee_coefs["coefficient"] = gee_coefs["coefficient"].apply(_normalize_gee_coeff)

    is_covariate = ~gee_coefs["coefficient"].str.match(r"^beta\d+$")
    gee_coefs.loc[is_covariate, "estimate"] *= -1
    ci_lo_orig = gee_coefs.loc[is_covariate, "ci_lower"].copy()
    ci_hi_orig = gee_coefs.loc[is_covariate, "ci_upper"].copy()
    gee_coefs.loc[is_covariate, "ci_lower"] = -ci_hi_orig
    gee_coefs.loc[is_covariate, "ci_upper"] = -ci_lo_orig

    comparison_tag = {"mean_depth": "H2a_vs_H2b", "mean_confidence": "H13a_vs_H13b"}[measure]
    winning_model = "M1_additive"
    cmp_path = os.path.join(stats_dir, "gee_model_comparison.csv")
    if os.path.exists(cmp_path):
        gee_cmp = pd.read_csv(cmp_path)
        m2_row = gee_cmp[gee_cmp.get("comparison", pd.Series(dtype=str)).str.contains(comparison_tag, na=False)]
        if not m2_row.empty:
            raw_p = float(m2_row.iloc[0].get("pvalue", m2_row.iloc[0].get("p_value", 1.0)))
            if raw_p < 0.05:
                winning_model = "M2_interaction"

    return scores, gee_coefs, winning_model


def load_trial_level_scatter_data() -> pd.DataFrame:
    """
    Load probe-level depth_key/confidence_key pairs for the correlation
    scatter panels (one point per probe, not per-subject aggregate).

    Returns
    -------
    pd.DataFrame
        Columns: ID, treatment, probe_response, depth_key, confidence_key.
    """
    df = load_unified_probe_data()
    sub = df[
        (df["distance_to_segment_end"] == 0)
        & df["depth_key"].notna()
        & df["confidence_key"].notna()
    ].copy()
    return sub[["ID", "treatment", "probe_response", "depth_key", "confidence_key"]]


def _draw_scatter_by_group(
    ax: plt.Axes,
    data: pd.DataFrame,
    group_col: str,
    group_styles: dict,
    jitter: float = 0.22,
    random_state: int = 0,
) -> None:
    """
    Draw depth_key (x) vs confidence_key (y) scatter with jitter and a
    per-group OLS regression line.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    data : pd.DataFrame
        Columns: depth_key, confidence_key, <group_col>.
    group_col : str
        Column to color/facet by ("treatment" or "probe_response").
    group_styles : dict
        Maps group value -> {"color": ..., "facecolors": ..., "ls": ...}.
    jitter : float
        Uniform jitter amplitude added to integer depth/confidence keys.
    random_state : int
        Seed for the jitter RNG (deterministic across runs).
    """
    rng = np.random.default_rng(random_state)
    for group, style in group_styles.items():
        sub = data[data[group_col] == group]
        if len(sub) < 3:
            continue
        x = sub["depth_key"].to_numpy(dtype=float)
        y = sub["confidence_key"].to_numpy(dtype=float)
        x_j = x + rng.uniform(-jitter, jitter, size=len(x))
        y_j = y + rng.uniform(-jitter, jitter, size=len(y))
        ax.scatter(
            x_j, y_j,
            facecolors=style["facecolors"], edgecolors=style["color"],
            alpha=0.35, s=5, linewidths=0.3, zorder=3,
        )
        slope, intercept, r_val, p_val, _ = scipy_stats.linregress(x, y)
        x_range = np.linspace(x.min(), x.max(), 50)
        ax.plot(
            x_range, slope * x_range + intercept,
            color=style["color"], lw=1.2, linestyle=style["ls"], alpha=0.95, zorder=4,
        )

    ax.set_xlabel("Depth (immersion, 1-4)", fontsize=6, fontweight="bold")
    ax.set_ylabel("Confidence (1-4)", fontsize=6, fontweight="bold")
    ax.tick_params(labelsize=5)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0.5, 4.5)
    ax.spines[["top", "right"]].set_visible(False)


def _add_legend_annotations(
    ax: plt.Axes, data: pd.DataFrame, group_col: str, group_styles: dict, fontsize: float = 8,
) -> None:
    """Draw per-group r/p annotation lines stacked in the bottom-right corner.

    Bottom-right (low depth, low confidence) is the sparsest region of the
    depth-vs-confidence point cloud, so the text sits clear of the dense
    clusters at high depth/confidence without needing a background patch."""
    n = sum(1 for group in group_styles if len(data[data[group_col] == group]) >= 3)
    for i, (group, style) in enumerate(group_styles.items()):
        sub = data[data[group_col] == group]
        if len(sub) < 3:
            continue
        _, _, r_val, p_val, _ = scipy_stats.linregress(
            sub["depth_key"].to_numpy(dtype=float), sub["confidence_key"].to_numpy(dtype=float)
        )
        label = group if isinstance(group, str) else str(group)
        ax.annotate(
            f"{label}: r={r_val:.2f}, p={p_val:.3f}",
            xy=(0.97, 0.03 + (n - 1 - i) * 0.075), xycoords="axes fraction",
            ha="right", fontsize=fontsize, color=style["color"], fontweight="bold",
        )


def create_depth_confidence_summary() -> plt.Figure:
    """
    Build the 2x2 depth x confidence summary figure.

    Returns
    -------
    plt.Figure
    """
    depth_scores, depth_gee, depth_winner = load_gee_panel_inputs(DEPTH_STATS_DIR, "mean_depth")
    conf_scores, conf_gee, conf_winner = load_gee_panel_inputs(CONFIDENCE_STATS_DIR, "mean_confidence")

    # Left column (embedded combined plots) and right column (scatter
    # panels) each use their own square cell size — the scatter panels are
    # deliberately much smaller, since they carry far less visual content
    # (one axes + points + 2 lines) than the combined panels (raincloud +
    # forest + per-state rows).
    left_cell = 5.5
    right_cell = 2.6
    col_gap = 0.4    # horizontal gap between left and right columns
    row_gap = 1.1    # vertical gap between the two stacked LEFT-column rows
                      # — must fit the upper panel's x-tick/x-label band plus
                      # the lower panel's title band
    left_font_scale = 0.72
    left_raincloud_width_ratio = 1.3   # narrower raincloud column (default 2.5/2.6)

    fig_w = left_cell + col_gap + right_cell
    fig_h = 2 * left_cell + row_gap

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    left_cell_frac_w = left_cell / fig_w
    left_cell_frac_h = left_cell / fig_h
    right_cell_frac_w = right_cell / fig_w
    right_cell_frac_h = right_cell / fig_h
    col_gap_frac_w = col_gap / fig_w

    rect_depth = (0.0, 1.0 - left_cell_frac_h, left_cell_frac_w, left_cell_frac_h)
    rect_conf = (0.0, 0.0, left_cell_frac_w, left_cell_frac_h)

    create_combined_horizontal_lmm_plot(
        data=depth_scores, lmm_results=depth_gee, measure="mean_depth",
        measure_label="Mean immersion score (1-4)",
        model="M1_additive", winning_model=depth_winner,
        state_order=KEY_MENTAL_STATES, reference_state="on-task",
        forest_xlabel="Ordinal GEE beta",
        fig=fig, rect=rect_depth, show_legend=False, font_scale=left_font_scale,
        _raincloud_width_ratio=left_raincloud_width_ratio,
    )
    create_combined_horizontal_lmm_plot(
        data=conf_scores, lmm_results=conf_gee, measure="mean_confidence",
        measure_label="Mean confidence score (1-4)",
        model="M1_additive", winning_model=conf_winner,
        state_order=KEY_MENTAL_STATES, reference_state="on-task",
        forest_xlabel="Ordinal GEE beta",
        fig=fig, rect=rect_conf, show_legend=False, font_scale=left_font_scale,
        _raincloud_width_ratio=left_raincloud_width_ratio,
    )

    scatter_data = load_trial_level_scatter_data()

    # Right column is centered on the left column's vertical midline per row
    # (its cell is much smaller than left_cell_frac_h), and the two rows are
    # stacked with a small gap of their own rather than spanning the full
    # left-column row height.
    right_left = left_cell_frac_w + col_gap_frac_w
    row0_center = 1.0 - left_cell_frac_h / 2.0
    row1_center = left_cell_frac_h / 2.0
    # Place each scatter panel's vertical center at its row's center.
    ax_trt = fig.add_axes((right_left, row0_center - right_cell_frac_h / 2.0,
                            right_cell_frac_w, right_cell_frac_h))
    _draw_scatter_by_group(ax_trt, scatter_data, "treatment", TRT_STYLE)
    _add_legend_annotations(ax_trt, scatter_data, "treatment", TRT_STYLE, fontsize=6)
    ax_trt.set_title("Depth vs Confidence, by Treatment", fontsize=8, fontweight="bold", pad=4)

    state_styles = {
        s: {"color": STATE_COLORS[s], "facecolors": STATE_COLORS[s], "ls": "-"}
        for s in KEY_MENTAL_STATES if s in scatter_data["probe_response"].unique()
    }
    ax_state = fig.add_axes((right_left, row1_center - right_cell_frac_h / 2.0,
                              right_cell_frac_w, right_cell_frac_h))
    _draw_scatter_by_group(ax_state, scatter_data, "probe_response", state_styles)
    _add_legend_annotations(ax_state, scatter_data, "probe_response", state_styles, fontsize=6)
    ax_state.set_title("Depth vs Confidence, by Mental State", fontsize=8, fontweight="bold", pad=4)

    return fig


def main():
    """Generate and save the depth x confidence summary figure."""
    print("=" * 80)
    print("DEPTH x CONFIDENCE SUMMARY FIGURE")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig = create_depth_confidence_summary()
    save_figure(fig, os.path.join(OUTPUT_DIR, "depth_confidence_summary"))
    plt.close(fig)

    print(f"  Saved: {OUTPUT_DIR}/depth_confidence_summary.png/.svg")
    print("=" * 80)


if __name__ == "__main__":
    main()
