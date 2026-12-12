#!/usr/bin/env python3
"""
14 - Perceived Drug Effect: MODULATOR Analysis
===============================================

Exploratory analysis: does the subjective sensation of drug effect
(perceived_drug, measured pre-block on a 1–9 scale) MODERATE treatment's
impact on mental states?

Stepped model ladder (complementary to R script 14_perceived_drug_modulator.R):
    M0_drug_only  : y ~ perceived_drug_z
    M0_treatment  : y ~ treatment
    M1_additive   : y ~ treatment + perceived_drug_z
    M2_interaction: y ~ treatment * perceived_drug_z

This script handles:
  1. Exporting trial-level data for R (call export_trial_data).
  2. Generating visualizations for the modulator analysis.
  3. Loading R outputs (stepped_all_coefficients.csv, model_comparison.csv)
     for forest and combined-winning-model plots.

All findings are EXPLORATORY.

Outputs (outputs/14_perceived_drug_modulator/):
    figures/boxplot_treatment_drug.*
    figures/spaghetti_treatment_drug.*
    figures/lineplot_mindstate_by_drug_raw.*
    figures/lineplot_mindstate_by_drug_bins.*
    figures/barplot_mindstate_by_drug_bins.*
    figures/lineplot_ontask_offtask_by_drug.*
    figures/forest_stepped.*                   (when R results available)
    figures/combined_gee_drug_winning.*        (when R results available)
    stats/trial_level_data.csv
    stats/perceived_drug_descriptives.csv
    stats/proportions_by_treatment.csv
"""

import os
import sys
from pathlib import Path
from typing import List, Optional

import git
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    KEY_MENTAL_STATES, TREATMENT_PALETTE, DPI,
    load_unified_probe_data, save_figure,
    compute_proportions_by_treatment,
    create_mindstate_by_scale_lineplot,
    create_mindstate_by_scale_bins_lineplot,
    create_mindstate_by_scale_bins_barplot,
    create_ontask_vs_offtask_by_scale_lineplot,
    create_stepped_forest_plot,
    create_combined_winning_gee_plot,
    normalize_gee_results,
    normalize_gee_model_comparison,
    generate_subjective_probe_report,
)
from utils.plotting import ABOUT_TASK_COLOR, MENTAL_STATE_ABBREV
from utils.moderator_plots import create_simple_boxplot_paired


# =============================================================================
# CONFIGURATION
# =============================================================================

ANALYSIS_NAME = "Perceived Drug Effect — Modulator Analysis"
TREATMENT_VAR = "treatment"
MEDIATOR_VAR = "perceived_drug"

DRUG_BIN_LABELS = ["Low (1-3)", "Medium (4-6)", "High (7-9)"]
DRUG_BIN_EDGES = [0, 3, 6, 9]
DRUG_PALETTE = ["#42B9B2", "#9AC529", "#F38A31"]

REPO_ROOT = git.Repo(".", search_parent_directories=True).working_tree_dir
OUTPUT_DIR = os.path.join(REPO_ROOT, "Analysis/05_behavioral/outputs/14_perceived_drug_modulator")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
STATS_DIR = os.path.join(OUTPUT_DIR, "stats")


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """
    Load unified probe data with perceived_drug column.

    Raises FileNotFoundError if valid_probe_data.csv is missing.
    Raises ValueError if perceived_drug column is absent or fully NaN.

    Returns
    -------
    pd.DataFrame
        Probe-level behavioral data with perceived_drug and treatment columns.
    """
    print("Loading preprocessed unified probe data...")
    df = load_unified_probe_data()

    if MEDIATOR_VAR not in df.columns:
        raise ValueError(
            f"Column '{MEDIATOR_VAR}' not found in valid_probe_data.csv. "
            "Re-run 00_prepare_dataset.py after adding propagate_drug_key to the pipeline."
        )

    n_drug = df[MEDIATOR_VAR].notna().sum()
    if n_drug == 0:
        raise ValueError(
            f"Column '{MEDIATOR_VAR}' is entirely NaN. "
            "Re-run 00_prepare_dataset.py after adding propagate_drug_key to the pipeline."
        )

    print(
        f"  Loaded {len(df)} probe observations, {df['ID'].nunique()} participants\n"
        f"  perceived_drug available: {n_drug}"
    )
    return df


# =============================================================================
# DATA EXPORT FOR R
# =============================================================================

def export_trial_data(df: pd.DataFrame, output_path: str) -> pd.DataFrame:
    """
    Export probe-level data with perceived_drug and treatment for R.

    Columns exported: ID, session, treatment, perceived_drug, probe_response,
    block, segment, task.  kss is intentionally excluded from this modulator
    analysis (no KSS covariate in the stepped GEE models).

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    output_path : str
        Path to save CSV.

    Returns
    -------
    pd.DataFrame
        Exported probe-level data.
    """
    probe_trials = df[
        (df["distance_to_segment_end"] == 0) &
        (df["probe_response"].notna()) &
        (df[TREATMENT_VAR].notna()) &
        (df[MEDIATOR_VAR].notna())
    ].copy()

    cols_to_export = ["ID", "session", TREATMENT_VAR, MEDIATOR_VAR,
                      "probe_response", "block", "segment", "task"]
    cols_available = [c for c in cols_to_export if c in probe_trials.columns]

    trial_data = probe_trials[cols_available].dropna(
        subset=["probe_response", TREATMENT_VAR, MEDIATOR_VAR]
    )
    trial_data.to_csv(output_path, index=False)
    print(f"  Exported {len(trial_data)} probe-level observations to {output_path}")
    return trial_data


# =============================================================================
# VISUALIZATION — TREATMENT EFFECT ON PERCEIVED DRUG
# =============================================================================

def create_drug_by_treatment_boxplot(df: pd.DataFrame) -> plt.Figure:
    """
    Paired boxplot of mean perceived_drug under Placebo vs MPH per subject.

    Parameters
    ----------
    df : pd.DataFrame
        Probe data with perceived_drug and treatment columns.

    Returns
    -------
    plt.Figure
    """
    probe_data = df[
        (df["distance_to_segment_end"] == 0) &
        (df[MEDIATOR_VAR].notna()) &
        (df[TREATMENT_VAR].notna())
    ].copy()

    drug_by_subj = (
        probe_data.groupby(["ID", TREATMENT_VAR])[MEDIATOR_VAR]
        .mean()
        .reset_index()
    )

    fig = create_simple_boxplot_paired(
        data=drug_by_subj,
        x=TREATMENT_VAR,
        y=MEDIATOR_VAR,
        id_col="ID",
        title="Treatment → Perceived Drug Effect  [EXPLORATORY]",
        ylabel="Perceived Drug Effect (1–9)",
        xlabel="Treatment",
        palette=TREATMENT_PALETTE,
    )
    return fig


def create_drug_treatment_spaghetti(df: pd.DataFrame) -> plt.Figure:
    """
    Per-subject spaghetti: mean perceived_drug under Placebo vs MPH.

    Parameters
    ----------
    df : pd.DataFrame
        Probe data with perceived_drug and treatment columns.

    Returns
    -------
    plt.Figure
    """
    probe_data = df[
        (df["distance_to_segment_end"] == 0) &
        (df[MEDIATOR_VAR].notna()) &
        (df[TREATMENT_VAR].notna())
    ].copy()

    drug_subj = (
        probe_data.groupby(["ID", TREATMENT_VAR])[MEDIATOR_VAR]
        .mean()
        .reset_index(name="mean_drug")
    )
    drug_wide = drug_subj.pivot(
        index="ID", columns=TREATMENT_VAR, values="mean_drug"
    ).reset_index()

    fig, ax = plt.subplots(figsize=(4, 4))

    for _, row in drug_wide.iterrows():
        pla = row.get("Placebo")
        mph = row.get("Methylphenidate")
        if pd.notna(pla) and pd.notna(mph):
            ax.plot([0, 1], [pla, mph], color="#aaaaaa", lw=0.8, alpha=0.45, zorder=1)
            ax.scatter([0, 1], [pla, mph], color="#aaaaaa", s=18, alpha=0.45, zorder=2)

    for xi, trt in enumerate(["Placebo", "Methylphenidate"]):
        if trt in drug_wide.columns:
            vals = drug_wide[trt].dropna()
            mean = vals.mean()
            ci = 1.96 * vals.sem()
            ax.errorbar(
                xi, mean, yerr=ci, fmt="o",
                color=TREATMENT_PALETTE[xi], ms=10, lw=2.5, capsize=6, capthick=2,
                zorder=10,
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Placebo", "MPH"], fontsize=15)
    ax.set_ylabel("Mean Perceived Drug Effect", fontsize=14)
    ax.set_title(
        "Treatment effect on Perceived Drug Sensation  [EXPLORATORY]\n(per subject)",
        fontsize=16, fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(left=0.05, right=0.98, top=0.98, bottom=0.05)
    return fig


# =============================================================================
# DESCRIPTIVE STATISTICS
# =============================================================================

def compute_drug_descriptives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Descriptive statistics of perceived_drug by treatment and session.

    Parameters
    ----------
    df : pd.DataFrame
        Probe data.

    Returns
    -------
    pd.DataFrame
        Summary table with mean, std, median, count by treatment × session.
    """
    probe_data = df[
        (df["distance_to_segment_end"] == 0) &
        (df[MEDIATOR_VAR].notna())
    ].copy()

    desc = (
        probe_data.groupby([TREATMENT_VAR, "session"])[MEDIATOR_VAR]
        .agg(["mean", "std", "median", "count"])
        .reset_index()
    )
    return desc


# =============================================================================
# SUMMARY FIGURE — four-panel composite
# =============================================================================
#
# All four panels are real matplotlib subplots sharing one figure and one
# constrained_layout pass. Panel C used to be a separately-generated PNG
# pasted in via imshow — its fonts were baked in at save time and never
# tracked size/spacing changes made to the other three panels, so it behaved
# like a stretched image rather than a panel that responds to layout changes.
# Rebuilt below (_draw_lineplot_panel) as a first-class subplot using the
# same proportions computation the standalone version uses
# (_compute_subject_proportions_by_bin), so it participates in the shared
# layout exactly like A/B/D.
#
# Single CONFIG block: canvas size, panel proportions, and every font role
# are set here only — no per-panel literals below.

# ---- CONFIG ---------------------------------------------------------------
_CANVAS_W_MM   = 140.0   # total page-width budget for the composite — narrower
_CANVAS_H_MM   = 105.0   # total height budget (2 equal rows) — taller, to give
                          # panel C/D's above-axes legends real headroom
                          # without stealing from the plotted data area.
_GUTTER_MM     = 0.8     # physical panel-to-panel gutter — very tight
_WIDTH_RATIOS  = [1.0, 1.08]   # left col (A/C) : right col (B/D) — D's forest
                                # tick labels + legend need marginally more
                                # room than B's plain 2-box plot; C no longer
                                # needs to match a pasted image's own aspect.
_HEIGHT_RATIOS = [1.0, 1.0]

_FS_PANEL_LABEL = 16    # A/B/C/D corner letters
_FS_AXIS_LABEL  = 10    # x/y axis titles
_FS_TICK        = 8.5   # tick labels
_FS_STATE_TICK  = 8     # panel D's state-name y-ticks: drawn into the narrow
                         # left-margin strip outside the axes, not a full
                         # column like panel B's horizontal ticks, so they
                         # need their own (smaller) size for that strip.
_FS_ANNOT       = 9.5   # heatmap cell counts/percentages — each cell holds a
                         # 2-line "N\n(pct%)" annotation that must fit inside
                         # one 2x2 grid cell without its second line spilling
                         # into the neighboring cell.
_FS_LEGEND      = 6.5   # legend text — smaller
_FS_SIG         = 10    # significance stars/"ns"/"ref." in forest panel
_FS_NOTE        = 9     # "data unavailable" placeholder notes

_SUMMARY_W = _CANVAS_W_MM / 25.4
_SUMMARY_H = _CANVAS_H_MM / 25.4
# wspace/hspace as fractions computed from the physical gutter target, not
# hand-picked — matplotlib's wspace/hspace are fractions of mean panel
# width/height, so the same fraction means a different physical gutter at a
# different canvas size (this exact mismatch caused real collisions earlier
# in this file's history: a fraction tuned at one _CANVAS_W_MM broke at
# another).
_WSPACE = _GUTTER_MM / (_CANVAS_W_MM / len(_WIDTH_RATIOS))
_HSPACE = _GUTTER_MM / (_CANVAS_H_MM / len(_HEIGHT_RATIOS))

# Heatmap colormap endpoint (matches 02_belief_analysis.py / config.yaml)
_HEATMAP_COLOR = "#4DBBD5"

# Project NPG palette
_MPH_COLOR = "#4DBBD5"
_PCB_COLOR = "#3C5488"

# Mental-state NPG colors — same positional mapping as _MS_COLOR_ORDER /
# create_combined_gee_plot in plotting.py (COLORS.values() by state order,
# with about-task overridden to ABOUT_TASK_COLOR). Kept identical to the
# canonical combined-plot palette, deliberate included, so this figure's
# state colors always match the combined_gee_treatment.png reference.
_MS_COLOR_ORDERED = [
    "on-task", "about-task", "distracted", "deliberate", "spontaneous", "blank",
]
_NPG_PALETTE = [
    "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4",
]
_MS_COLOR = dict(zip(_MS_COLOR_ORDERED, _NPG_PALETTE))
_MS_COLOR["about-task"] = ABOUT_TASK_COLOR  # canonical project-wide override, imported
                                             # above — not duplicated as a local literal,
                                             # so this can't drift from plotting.py again.


def _draw_belief_matrix_panel(ax: plt.Axes, contingency_path: str) -> None:
    """
    Draw the overall belief-vs-actual-drug confusion matrix as a heatmap.

    Drawn programmatically so it fills any panel AR without distortion.
    Replicates the left panel of belief_matrix_combined.png from 02_belief_analysis.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    contingency_path : str
        Path to contingency_table_overall.csv (index = actual drug, cols = belief).
    """
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap

    if not os.path.exists(contingency_path):
        ax.text(0.5, 0.5, "Belief matrix data unavailable",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=_FS_NOTE, color="#888888")
        ax.axis("off")
        return

    trt_order = ["Placebo", "Methylphenidate"]
    contingency = pd.read_csv(contingency_path, index_col=0)
    contingency = contingency.reindex(index=trt_order, columns=trt_order).fillna(0).astype(int)

    row_pct = contingency.div(contingency.sum(axis=1), axis=0) * 100

    npg_cmap = LinearSegmentedColormap.from_list(
        "belief_cmap", ["#FFFFFF", _HEATMAP_COLOR]
    )
    sns.heatmap(
        row_pct,
        annot=False,
        cmap=npg_cmap,
        ax=ax,
        cbar=False,
        linewidths=0.5,
        linecolor="white",
        vmin=0,
        vmax=100,
    )
    # Cell text drawn explicitly rather than via sns.heatmap(annot=...): the
    # seaborn 0.11.x annotation path zips xpos.flat with QuadMesh.get_array(),
    # which returns a 2-D array in matplotlib >= 3.8 (env `plots`), so the zip
    # stops after the first row and the bottom (Methylphenidate) row of the
    # matrix silently renders with no "N (pct%)" label. The manual loop is
    # also how every other cell/tick label in this file is drawn.
    for i in range(contingency.shape[0]):
        for j in range(contingency.shape[1]):
            pct = row_pct.iat[i, j]
            label = f"{contingency.iat[i, j]}\n({pct:.0f}%)"
            text_color = "white" if pct >= 55.0 else "#222222"
            ax.text(j + 0.5, i + 0.5, label, ha="center", va="center",
                    fontsize=_FS_ANNOT, fontweight="bold", color=text_color)
    ax.set_xlabel("Belief Drug", fontsize=_FS_AXIS_LABEL, fontweight="bold")
    # labelpad=6 (a normal, small pad): the y-tick labels are the short
    # "PCB"/"MPH" pair below, not a rotated full-word tick competing for the
    # same margin, so "Actual Drug" doesn't need to be pushed far away to
    # avoid a collision — a large labelpad here (28pt, tried earlier) instead
    # made the label read as visually detached from its own matrix.
    ax.set_ylabel("Actual Drug", fontsize=_FS_AXIS_LABEL, fontweight="bold", labelpad=6)
    # "PCB"/"MPH" on both axes now (not just y): the rotated full-name x-ticks
    # needed real vertical space below the matrix for the diagonal text to
    # clear "Belief Drug" — abbreviating removes that space requirement
    # entirely instead of managing the rotation angle/gap.
    ax.set_xticklabels(["PCB", "MPH"], fontsize=_FS_TICK, rotation=0)
    # Rotated full-word y-ticks don't fit two-per-row at this panel height —
    # reuse the "PCB"/"MPH" shorthand the figure's own D-panel legend already
    # uses for this pair, rather than shrinking/rotating around the collision.
    ax.set_yticklabels(["PCB", "MPH"], fontsize=_FS_TICK, rotation=0, va="center")
    ax.tick_params(length=0)
    # Prevent constrained_layout from treating the 2×2 data space as square
    ax.set_aspect("auto")


def _draw_boxplot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    mediator_var: str = "perceived_drug",
    treatment_var: str = "treatment",
) -> None:
    """
    Draw paired boxplot (treatment → perceived drug) with project aesthetic.

    MPH  = solid fill (#4DBBD5), filled scatter.
    PCB  = hatch '//', no fill (#3C5488), hollow scatter.
    """
    probe_data = df[
        (df["distance_to_segment_end"] == 0)
        & (df[mediator_var].notna())
        & (df[treatment_var].notna())
    ].copy()

    drug_by_subj = (
        probe_data.groupby(["ID", treatment_var])[mediator_var]
        .mean()
        .reset_index()
    )

    order = ["Methylphenidate", "Placebo"]
    pos   = {trt: i for i, trt in enumerate(order)}
    drug_wide = drug_by_subj.pivot(index="ID", columns=treatment_var, values=mediator_var)

    rng = np.random.default_rng(42)

    # Per-subject jitter shared between spaghetti lines and scatter dots
    subj_jitter: dict = {
        subj: {trt: float(rng.uniform(-0.14, 0.14)) for trt in order}
        for subj in drug_wide.index
    }

    # Paired spaghetti lines — endpoints use same jitter as dots
    for subj, row in drug_wide.iterrows():
        mph_val = row.get("Methylphenidate", np.nan)
        pcb_val = row.get("Placebo", np.nan)
        if pd.notna(mph_val) and pd.notna(pcb_val):
            x0 = pos["Methylphenidate"] + subj_jitter[subj]["Methylphenidate"]
            x1 = pos["Placebo"]         + subj_jitter[subj]["Placebo"]
            ax.plot([x0, x1], [mph_val, pcb_val],
                    color="#888888", lw=0.55, alpha=0.22, zorder=1)

    for i, trt in enumerate(order):
        trt_rows = drug_by_subj[drug_by_subj[treatment_var] == trt].set_index("ID")
        vals     = trt_rows[mediator_var].dropna()
        color    = _MPH_COLOR if trt == "Methylphenidate" else _PCB_COLOR
        is_mph   = trt == "Methylphenidate"

        bp = ax.boxplot(
            vals.values,
            positions=[i],
            widths=0.32,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="white" if is_mph else _PCB_COLOR, lw=2.2),
            whiskerprops=dict(color=color, lw=1.4),
            capprops=dict(color=color, lw=1.4),
            boxprops=dict(lw=1.4),
            zorder=2,
        )
        box = bp["boxes"][0]
        if is_mph:
            box.set_facecolor(_MPH_COLOR)
            box.set_edgecolor(_MPH_COLOR)
        else:
            box.set_facecolor("none")
            box.set_hatch("//")
            box.set_edgecolor(_PCB_COLOR)

        # Scatter dots with matched jitter (same seed/value as the spaghetti lines)
        xs = np.array([pos[trt] + subj_jitter.get(subj, {}).get(trt, 0.0)
                       for subj in vals.index])
        ax.scatter(
            xs, vals.values,
            facecolors=color if is_mph else "none",
            edgecolors=color,
            s=18, alpha=0.55, lw=0.7, zorder=3,
        )

    ax.set_xticks([0, 1])
    # "MPH"/"PCB" shorthand (same abbreviation panel A's y-ticks and panel D's
    # legend already use in this figure): full names at this column width
    # measured 30+ mm wide each and overlapped regardless of font size down to
    # a barely-legible 8-9pt. Shortening the label is the actual fix here, the
    # same lesson as panel A — not a smaller/rotated font fighting the width.
    ax.set_xticklabels(["MPH", "PCB"], fontsize=_FS_TICK)
    # Two-line label: as one line at panel height it's taller than the axes
    # box and overflows the figure's top edge — splitting it (rotated text
    # stacks lines side-by-side, not top-to-bottom) halves the vertical run.
    ax.set_ylabel("Perceived Drug\nEffect", fontsize=_FS_AXIS_LABEL, labelpad=8)
    ax.set_xlabel("Treatment", fontsize=_FS_AXIS_LABEL)
    ax.set_xlim(-0.65, 1.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=_FS_TICK)


def _determine_winning_model(lrt_df: Optional[pd.DataFrame]) -> str:
    """Return the winning GEE model name based on LRT comparison table."""
    if lrt_df is None or lrt_df.empty:
        return "M1_additive"
    m2_rows = lrt_df[lrt_df["comparison"].str.contains("M2", na=False)]
    if not m2_rows.empty:
        p = m2_rows.iloc[0].get("pvalue", 1.0)
        if pd.notna(p) and p < 0.05:
            return "M2_interaction"
    return "M1_additive"


def _sig_label(p: float) -> str:
    """Map corrected p-value to significance string."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def _draw_forest_panel(
    ax: plt.Axes,
    coefs: pd.DataFrame,
    winning_model: str = "M1_additive",
    reference: str = "on-task",
) -> None:
    """
    Draw OR forest for the winning model showing both effects per mental state.

    Each state row has two sub-tracks:
      ● solid line  — Treatment effect (MPH vs PCB)
      ■ dashed line — Perceived Drug Effect (per 1 SD)

    States ordered bottom (reference on-task) to top (blank).
    Significance labels are placed at a fixed x position to avoid overlap.
    """
    from matplotlib.lines import Line2D

    treat_df = coefs[
        (coefs["model"] == winning_model)
        & (coefs["effect_type"] == "treatment")
        & (coefs["mental_state"].notna())
    ].copy()
    drug_df = coefs[
        (coefs["model"] == winning_model)
        & (coefs["effect_type"] == "perceived_drug")
        & (coefs["mental_state"].notna())
    ].copy()

    if treat_df.empty and drug_df.empty:
        ax.text(0.5, 0.5, "No GEE results available",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=_FS_NOTE, color="#888888")
        ax.axis("off")
        return

    for df_eff in [treat_df, drug_df]:
        df_eff["OR"]    = np.exp(df_eff["estimate"])
        df_eff["OR_lo"] = np.exp(df_eff["ci_lower"])
        df_eff["OR_hi"] = np.exp(df_eff["ci_upper"])

    # Y positions: on-task at 0 (bottom), others ascending
    all_states_data = pd.concat(
        [treat_df["mental_state"], drug_df["mental_state"]]
    ).unique()
    non_ref = [s for s in KEY_MENTAL_STATES if s != reference and s in all_states_data]
    y_pos = {reference: 0}
    for j, s in enumerate(non_ref):
        y_pos[s] = j + 1

    OFFSET = 0.19    # vertical offset between the two sub-tracks
    X_SIG  = 1.28   # fixed x position for significance text

    # Dashed reference line at OR = 1.0
    ax.axvline(1.0, color="#aaaaaa", lw=0.9, ls="--", zorder=1)

    # Reference row (on-task): single diamond, no CI
    ref_color = _MS_COLOR.get(reference, "#E64B35")
    ax.scatter([1.0], [0 + OFFSET], s=55, color=ref_color, marker="D", zorder=4)
    ax.scatter([1.0], [0 - OFFSET], s=55, color=ref_color, marker="D", zorder=4)
    ax.text(X_SIG, 0, "ref.", va="center", ha="left",
            fontsize=_FS_SIG, color="#999999", style="italic")

    _DRUG_COLOR = "#8E8E8E"  # neutral grey for perceived-drug sub-track

    for s in non_ref:
        y          = y_pos[s]
        trt_color  = _MS_COLOR.get(s, "#333333")   # NPG state color → treatment

        # ── Treatment effect (● above, state color, thick) ───────────────
        # solid + filled  = significant
        # dashed + hollow = not significant
        t_row = treat_df[treat_df["mental_state"] == s]
        if not t_row.empty:
            r = t_row.iloc[0]
            OR, lo, hi = r["OR"], r["OR_lo"], r["OR_hi"]
            p      = r.get("pvalue_corrected", r.get("pvalue", 1.0))
            is_sig = pd.notna(p) and p < 0.05
            ax.plot([lo, hi], [y + OFFSET] * 2,
                    lw=2.2, color=trt_color,
                    ls="-" if is_sig else "--",
                    solid_capstyle="round", zorder=3)
            ax.scatter([OR], [y + OFFSET], s=62, marker="o",
                       facecolors=trt_color if is_sig else "white",
                       edgecolors=trt_color, lw=1.1, zorder=4)
            ax.text(X_SIG, y + OFFSET, _sig_label(p),
                    va="center", ha="left", fontsize=_FS_SIG,
                    color=trt_color if is_sig else "#c0c0c0",
                    fontweight="bold" if is_sig else "normal")

        # ── Perceived drug effect (■ below, grey, thinner) ───────────────
        # same solid/dashed + filled/hollow significance encoding
        # grey color separates it from the colorful treatment track
        d_row = drug_df[drug_df["mental_state"] == s]
        if not d_row.empty:
            r = d_row.iloc[0]
            OR, lo, hi = r["OR"], r["OR_lo"], r["OR_hi"]
            p      = r.get("pvalue_corrected", r.get("pvalue", 1.0))
            is_sig = pd.notna(p) and p < 0.05
            ax.plot([lo, hi], [y - OFFSET] * 2,
                    lw=1.4, color=_DRUG_COLOR,
                    ls="-" if is_sig else "--",
                    solid_capstyle="round", zorder=3)
            ax.scatter([OR], [y - OFFSET], s=45, marker="s",
                       facecolors=_DRUG_COLOR if is_sig else "white",
                       edgecolors=_DRUG_COLOR, lw=1.0, zorder=4)
            ax.text(X_SIG, y - OFFSET, _sig_label(p),
                    va="center", ha="left", fontsize=_FS_SIG,
                    color=_DRUG_COLOR if is_sig else "#c0c0c0",
                    fontweight="bold" if is_sig else "normal")

    # Y-axis: abbreviated state labels (MENTAL_STATE_ABBREV), color-matched
    # to each state's row, same convention as create_combined_gee_plot.
    all_states = [reference] + non_ref
    ax.set_yticks([y_pos[s] for s in all_states])
    ax.set_yticklabels(
        [MENTAL_STATE_ABBREV.get(s, s.capitalize()) for s in all_states],
        fontsize=_FS_STATE_TICK, fontweight="bold",
    )
    for lbl, state in zip(ax.get_yticklabels(), all_states):
        lbl.set_color(_MS_COLOR.get(state, "#333333"))

    # Legend: color conveys which effect; shape + style convey significance
    legend_handles = [
        Line2D([0], [0], marker="o", color=_MS_COLOR.get("distracted", "#00A087"),
               ls="-", lw=2.2, ms=7, label="Treatment (MPH vs PCB)"),
        Line2D([0], [0], marker="s", color=_DRUG_COLOR,
               ls="-", lw=1.4, ms=6, label="Perceived Drug Effect"),
    ]
    # Above the axes (not inset): an inset legend, at any position, sat on
    # top of a row's CI line. ncol=1 (stacked): these two labels are long
    # ("Treatment (MPH vs PCB)", "Perceived Drug Effect") — side by side they
    # needed more width than panel D's own column, clipping at the figure's
    # right edge (same class of bug as panel C's legend, fixed the same way:
    # match column count to the column's actual width, not to "one row").
    ax.legend(handles=legend_handles, fontsize=_FS_LEGEND, ncol=1,
              handlelength=1.4, handletextpad=0.4,
              loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False)

    ax.set_xlabel("Odds Ratio (95 % CI)", fontsize=_FS_AXIS_LABEL)
    ax.set_xlim(0.15, X_SIG + 0.15)
    ax.set_ylim(-0.65, len(non_ref) + 0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=_FS_TICK)
    ax.yaxis.grid(True, lw=0.3, color="#e8e8e8", zorder=0)
    ax.set_axisbelow(True)


def _draw_lineplot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    scale_col: str,
    bin_col: str,
    bin_labels: List[str],
    scale_label: str,
    mental_states: List[str],
) -> None:
    """
    Draw mind-state proportions across scale bins directly on ``ax``.

    Reuses the same proportions computation as the standalone
    ``create_mindstate_by_scale_bins_lineplot`` (``_compute_subject_proportions_by_bin``)
    but draws into an existing axes instead of building its own figure, so it
    participates in the summary figure's shared layout/sizing like every
    other panel instead of being pasted in as a fixed-size image.

    Parameters
    ----------
    ax : plt.Axes
        Target axes.
    df : pd.DataFrame
        Probe-level data with ``bin_col`` already added.
    scale_col : str
        Raw scale column (for filtering non-null rows).
    bin_col : str
        Binned column (e.g. ``"drug_bin"``).
    bin_labels : List[str]
        Ordered bin labels.
    scale_label : str
        Human-readable x-axis label.
    mental_states : List[str]
        Mind states to include, in legend order.
    """
    from utils.plotting import _compute_subject_proportions_by_bin

    agg = _compute_subject_proportions_by_bin(df, scale_col, bin_col, bin_labels)
    agg = agg[agg["probe_response"].isin(mental_states)]
    bins_present = [b for b in bin_labels if b in agg["bin_label"].values]
    x_ticks = np.arange(len(bins_present))
    x_labels = [b.split(" ")[0] for b in bins_present]  # "Low", "Medium", "High"

    for state in mental_states:
        state_data = agg[agg["probe_response"] == state].copy()
        state_data = (
            pd.DataFrame({"bin_label": bins_present})
            .merge(state_data, on="bin_label", how="left")
        )
        color = _MS_COLOR.get(state, "#333333")
        y   = state_data["mean_prop"].values
        sem = state_data["sem_prop"].fillna(0).values
        ax.plot(x_ticks, y, "o-", color=color, lw=1.2, ms=3,
                label=MENTAL_STATE_ABBREV.get(state, state.capitalize()), zorder=4)
        ax.fill_between(x_ticks, y - sem, y + sem, alpha=0.15, color=color)

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=_FS_TICK)
    ax.set_xlabel(f"{scale_label} level", fontsize=_FS_AXIS_LABEL)
    ax.set_ylabel("Mean proportion", fontsize=_FS_AXIS_LABEL)
    ax.tick_params(labelsize=_FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)
    # Above the axes (not inset): an inset legend, at any column count, sat
    # on top of the plotted lines. ncol=6 (all 6 states in one row) needed
    # more width than this panel's own column has — wider than the whole
    # figure, in fact, which made constrained_layout's solve infeasible
    # ("axes sizes collapsed to zero") regardless of canvas height. ncol=3
    # (2 rows instead of 1) fits within the column's own width.
    ax.legend(fontsize=_FS_LEGEND, ncol=3, columnspacing=0.7,
              handlelength=1.3, handletextpad=0.35,
              loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False)


def create_summary_figure(
    figures_dir: str,
    df: Optional[pd.DataFrame] = None,
    coefs: Optional[pd.DataFrame] = None,
    lrt_df: Optional[pd.DataFrame] = None,
) -> Optional[plt.Figure]:
    """
    Four-panel summary figure for the perceived-drug modulator analysis.

    Layout (2 rows x 2 cols, equal row heights), all panels drawn directly
    onto the shared figure (none pasted in from a separate PNG):
        A (top-left)     : Belief matrix, from the belief-analysis contingency CSV.
        B (top-right)    : Paired boxplot — Treatment -> Perceived Drug Effect.
        C (bottom-left)  : Mind-state proportions by perceived-drug-effect bin.
        D (bottom-right) : OR forest for the winning GEE model.

    Parameters
    ----------
    figures_dir : str
        Output figures directory (unused for panel C now that it's drawn
        in-figure; kept for call-site compatibility).
    df : pd.DataFrame, optional
        Probe-level data with ``drug_bin`` already added (required for
        panels B and C).
    coefs : pd.DataFrame, optional
        Normalised GEE coefficients (required for panel D).
    lrt_df : pd.DataFrame, optional
        Normalised LRT comparison table (used to select winning model).

    Returns
    -------
    plt.Figure or None
        None if ``df`` is unavailable (panels B/C have nothing to draw).
    """
    belief_stats_dir = os.path.join(
        REPO_ROOT, "Analysis/05_behavioral/outputs/02_belief_analysis/stats"
    )
    contingency_path = os.path.join(belief_stats_dir, "contingency_table_overall.csv")

    if df is None:
        print("  Note: summary figure skipped — no probe-level data")
        return None

    winning_model = _determine_winning_model(lrt_df)

    # constrained_layout (not hand-picked margins): several panels carry
    # rotated/vertical labels whose physical footprint is fixed by font size
    # and text length, not canvas fraction — constrained_layout measures the
    # actual rendered label boxes and reserves exactly the margin they need.
    # No bbox_inches="tight" at save time (see main()): stacking a second,
    # independent tight-crop on top of constrained_layout is redundant, and
    # if anything doesn't fit its allotted space it silently grows the whole
    # saved canvas instead of surfacing the problem.
    fig = plt.figure(figsize=(_SUMMARY_W, _SUMMARY_H), dpi=200, facecolor="white",
                      layout="constrained")
    gs = gridspec.GridSpec(
        2, 2,
        figure=fig,
        width_ratios=_WIDTH_RATIOS,
        height_ratios=_HEIGHT_RATIOS,
        wspace=_WSPACE, hspace=_HSPACE,
    )

    ax_A = fig.add_subplot(gs[0, 0])   # top-left  : belief matrix
    ax_B = fig.add_subplot(gs[0, 1])   # top-right : boxplot
    ax_C = fig.add_subplot(gs[1, 0])   # bot-left  : mind-state-by-bin lineplot
    ax_D = fig.add_subplot(gs[1, 1])   # bot-right : forest plot

    _draw_belief_matrix_panel(ax_A, contingency_path)
    _draw_boxplot_panel(ax_B, df, MEDIATOR_VAR, TREATMENT_VAR)

    df_binned = df
    if "drug_bin" not in df.columns:
        df_binned = df.copy()
        df_binned["drug_bin"] = pd.cut(
            df_binned[MEDIATOR_VAR], bins=DRUG_BIN_EDGES,
            labels=DRUG_BIN_LABELS, include_lowest=True,
        )
    _draw_lineplot_panel(
        ax_C, df_binned, MEDIATOR_VAR, "drug_bin", DRUG_BIN_LABELS,
        "Perceived Drug Effect", KEY_MENTAL_STATES,
    )

    if coefs is not None:
        _draw_forest_panel(ax_D, coefs, winning_model, reference="on-task")
    else:
        ax_D.text(0.5, 0.5, "GEE results unavailable\n(run R script first)",
                  ha="center", va="center", transform=ax_D.transAxes,
                  fontsize=_FS_NOTE, color="#888888")
        ax_D.axis("off")

    # y differs by panel on purpose: C/D each carry an above-axes legend
    # centered on their own axes that overhangs well past both the left and
    # right edges (measured: x from -0.33 to 1.33 in axes fraction, y up to
    # 1.32) — no horizontal offset clears that, only sitting above the
    # legend's own top edge does. Pinning A/B to that same high y would
    # leave their letters floating with a large disconnected gap above a
    # panel that has nothing there to clear (the "Actual Drug" labelpad
    # mistake from earlier, applied to a different property).
    for ax, label, y in [(ax_A, "A", 1.02), (ax_B, "B", 1.02),
                          (ax_C, "C", 1.36), (ax_D, "D", 1.36)]:
        ax.text(-0.10, y, label, transform=ax.transAxes,
                fontsize=_FS_PANEL_LABEL, fontweight="bold",
                va="bottom", ha="right", color="black")

    return fig


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Run perceived drug effect modulator analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}  [EXPLORATORY]")
    print("Does perceived drug effect MODERATE treatment's impact on mental states?")
    print("=" * 80)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    # =========================================================================
    # DATA LOADING
    # =========================================================================
    df = load_data()

    # Bin perceived_drug for visualization
    df["drug_bin"] = pd.cut(
        df[MEDIATOR_VAR],
        bins=DRUG_BIN_EDGES,
        labels=DRUG_BIN_LABELS,
        include_lowest=True,
    )

    # =========================================================================
    # DATA EXPORT FOR R
    # =========================================================================
    print("\nExporting probe-level data for R modulator analysis...")
    export_trial_data(df, os.path.join(STATS_DIR, "trial_level_data.csv"))

    # =========================================================================
    # DESCRIPTIVE STATISTICS
    # =========================================================================
    print("\nComputing descriptive statistics...")

    desc = compute_drug_descriptives(df)
    desc.to_csv(
        os.path.join(STATS_DIR, "perceived_drug_descriptives.csv"),
        index=False,
    )

    props_treatment = compute_proportions_by_treatment(df, treatment_var=TREATMENT_VAR)
    props_treatment.to_csv(
        os.path.join(STATS_DIR, "proportions_by_treatment.csv"), index=False
    )

    # =========================================================================
    # VISUALIZATIONS
    # =========================================================================
    print("\nGenerating visualizations...")

    # 1. Treatment → perceived_drug boxplot
    fig = create_drug_by_treatment_boxplot(df)
    save_figure(fig, os.path.join(FIGURES_DIR, "boxplot_treatment_drug"))
    plt.close(fig)
    print("  -> boxplot_treatment_drug (Treatment → Perceived Drug)")

    # 2. Treatment → perceived_drug spaghetti
    fig = create_drug_treatment_spaghetti(df)
    save_figure(fig, os.path.join(FIGURES_DIR, "spaghetti_treatment_drug"))
    plt.close(fig)
    print("  -> spaghetti_treatment_drug (per-subject Perceived Drug)")

    # 3. Line plot: mind states across raw perceived_drug values (1–9)
    fig = create_mindstate_by_scale_lineplot(
        df, MEDIATOR_VAR, "Perceived Drug Effect (1–9)", KEY_MENTAL_STATES,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "lineplot_mindstate_by_drug_raw"))
    plt.close(fig)
    print("  -> lineplot_mindstate_by_drug_raw")

    # 4. Line plot: binned x-axis (Low / Medium / High)
    fig = create_mindstate_by_scale_bins_lineplot(
        df, MEDIATOR_VAR, "drug_bin", DRUG_BIN_LABELS,
        "Perceived Drug Effect", KEY_MENTAL_STATES,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "lineplot_mindstate_by_drug_bins"))
    plt.close(fig)
    print("  -> lineplot_mindstate_by_drug_bins")

    # 5. Bar plot: mental states (hue) × perceived_drug bins
    fig = create_mindstate_by_scale_bins_barplot(
        df, MEDIATOR_VAR, "drug_bin", DRUG_BIN_LABELS,
        "Perceived Drug Effect", KEY_MENTAL_STATES,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "barplot_mindstate_by_drug_bins"))
    plt.close(fig)
    print("  -> barplot_mindstate_by_drug_bins")

    # 6. On-task vs off-task: raw + binned
    fig = create_ontask_vs_offtask_by_scale_lineplot(
        df, MEDIATOR_VAR, "Perceived Drug Effect (1–9)",
        bin_col="drug_bin", bin_labels=DRUG_BIN_LABELS,
    )
    save_figure(fig, os.path.join(FIGURES_DIR, "lineplot_ontask_offtask_by_drug"))
    plt.close(fig)
    print("  -> lineplot_ontask_offtask_by_drug")

    # 7. Stepped forest plot from R (when available)
    stepped_csv = os.path.join(STATS_DIR, "stepped_all_coefficients.csv")
    comparison_csv = os.path.join(STATS_DIR, "model_comparison.csv")
    if os.path.exists(stepped_csv):
        coefs = normalize_gee_results(
            pd.read_csv(stepped_csv),
            keep_moderator_baseline=True,
            moderator_baseline_rename={
                "M0_drug_only": "M0_perceived_drug",
                "M0_treatment_only": "M0_treatment",
            },
        )
        # normalize_gee_results may collapse perceived_drug label → restore it.
        coefs.loc[
            coefs["coefficient"].str.contains("perceived_drug", na=False),
            "effect_type",
        ] = "perceived_drug"

        lrt = (
            normalize_gee_model_comparison(
                pd.read_csv(comparison_csv),
                model_rename={
                    "M0_drug_only": "M0_perceived_drug",
                    "M0_treatment_only": "M0_treatment",
                },
            )
            if os.path.exists(comparison_csv) else None
        )
        fig = create_stepped_forest_plot(
            coefs,
            "Perceived Drug Effect — Modulator: Stepped Model Comparison  [EXPLORATORY]",
            lrt_results=lrt,
            model_order=[
                "M0_perceived_drug", "M0_treatment", "M1_additive", "M2_interaction"
            ],
            formula_strings={
                "M0_perceived_drug": "y ~ perceived_drug_z",
                "M0_treatment":      "y ~ treatment",
                "M1_additive":       "y ~ treatment + perceived_drug_z",
                "M2_interaction":    "y ~ treatment × perceived_drug_z",
            },
        )
        if fig:
            save_figure(fig, os.path.join(FIGURES_DIR, "forest_stepped"))
            plt.close(fig)
            print("  -> forest_stepped (M0_drug / M0_treat / M1 / M2)")

        # 8. Combined winning model plot
        fig_comb = create_combined_winning_gee_plot(
            props=props_treatment,
            gee_df=coefs,
            lrt_df=lrt,
            treatment_var=TREATMENT_VAR,
            state_order=KEY_MENTAL_STATES,
            reference="on-task",
            main_interest_effect="perceived_drug",
        )
        if fig_comb:
            save_figure(
                fig_comb,
                os.path.join(FIGURES_DIR, "combined_gee_drug_winning"),
            )
            plt.close(fig_comb)
            print("  -> combined_gee_drug_winning (perceived_drug modulator)")
    else:
        coefs = None
        lrt   = None
        print(
            "\n  Note: No R results yet — run 14_perceived_drug_modulator.R "
            "for forest_stepped and combined_gee_drug_winning."
        )

    # 9. Four-panel summary figure
    fig_summary = create_summary_figure(FIGURES_DIR, df=df, coefs=coefs, lrt_df=lrt)
    if fig_summary is not None:
        _base = os.path.join(FIGURES_DIR, "summary_perceived_drug")
        # No bbox_inches="tight": this figure already uses layout="constrained",
        # which reserves margin for every panel's labels within the nominal
        # _SUMMARY_W_MM/_SUMMARY_H canvas. Stacking a post-hoc tight-bbox crop
        # on top is redundant, and when anything (e.g. a legend) doesn't fit
        # its allotted space, "tight" silently grows the whole saved canvas to
        # include it rather than surfacing the overflow — which desyncs every
        # panel's actual printed size from the intended 180 mm page width.
        fig_summary.savefig(f"{_base}.png", dpi=600)
        fig_summary.savefig(f"{_base}.svg")
        plt.close(fig_summary)
        print("  -> summary_perceived_drug (4-panel composite)")

    # =========================================================================
    # REPORT
    # =========================================================================
    print("\nGenerating report...")
    report_path = os.path.join(OUTPUT_DIR, "modulator_report.txt")
    generate_subjective_probe_report(
        report_path=report_path,
        n_initial=None,
        n_removed=None,
        n_final=None,
        removal_reasons=None,
        analyses_run=[
            "Perceived Drug Effect Modulator: stepped GEE "
            "(M0_drug / M0_treat / M1_additive / M2_interaction)",
        ],
        output_dir=OUTPUT_DIR,
        figures_dir=FIGURES_DIR,
        stats_dir=STATS_DIR,
        parameters={
            "treatment_variable": TREATMENT_VAR,
            "moderator": "perceived_drug (pre-block drug sensation scale, 1–9)",
            "key_mental_states": ", ".join(KEY_MENTAL_STATES),
            "models": (
                "M0_drug: y ~ perceived_drug_z, "
                "M0_treat: y ~ treatment, "
                "M1: y ~ treatment + perceived_drug_z, "
                "M2: y ~ treatment * perceived_drug_z"
            ),
            "status": "EXPLORATORY — all findings must be clearly labelled as exploratory",
        },
    )

    print("\n" + "=" * 80)
    print("PERCEIVED DRUG MODULATOR ANALYSIS COMPLETE  [EXPLORATORY]")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
