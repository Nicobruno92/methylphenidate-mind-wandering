#!/usr/bin/env python
"""Winning-model additive-effects heatmap across all confirmatory objective markers.

For every pre-registered H3 marker, shows the treatment (MPH vs Placebo) and
mental-state (vs on-task) fixed effects from the ADDITIVE part of whichever
model actually WON that marker's stepped-model LRT comparison (M1_additive,
or M2_interaction if the M2-vs-M1 step was significant — the project-wide
rule, CLAUDE.md §0.1), with one explicit override: ``commission_rate`` always
uses M1_additive (``config.yaml``'s ``coefficients.force_additive`` — M1 and
M2 give it nearly the same point estimate, M2 just splits the same N across
more parameters and dilutes power). This script does not refit or re-select
anything: it reads the betas that ``01_signature_reversal.py`` already
harvested (``betas_long.csv``, ``model_used`` column — see that script's
docstring for the full harvesting/standardisation procedure). Reusing that
table (instead of re-deriving it) guarantees this heatmap's numbers are
identical to the paper's own H3 tables and to the reversal analysis's, by
construction.

Row labels for markers whose winning model is M2_interaction carry a dagger
(†): for those rows, the Treatment column is MPH's effect AT the on-task
reference state (not treatment-averaged), and each mental-state column is
that state's effect UNDER Placebo (not averaged) — conditional quantities,
not the same thing as the plain additive effect the other rows show. This
mirrors the paper's own H3 summary table footnote for the same markers.

Error markers (omission/commission/total error rate) here use the 5-trial
(~12s) pre-probe window (``06_error_markers/window_sensitivity/n05/``), NOT
the full inter-probe segment used elsewhere in the project for the paper's
own primary error-marker result (CLAUDE.md §0.1) — a deliberate, separate
choice for this cross-marker comparison (config.yaml documents why at the
``coefficient_sources`` entry).

Two markers are absent from the heatmap: tonic and phasic EDA (SCL/SCR) are
excluded upstream, in ``config.yaml``'s ``exclude_prefixes`` (electrodermal
markers excluded by request — see that file's comment). This script does not
recompute a one-off standardisation for them, to stay faithful to the
existing, documented exclusion rather than inventing a new procedure.

EVERY cell with a modelled coefficient is filled with its beta and BOTH
p-values — uncorrected and FDR-corrected, e.g. ``+0.16 (p=.046, fdr=.552)``.
Colour and text weight together encode two significance tiers:

  - Uncorrected-significant (raw p<.05) → coloured (full-saturation diverging
    colour). NOTE: 3 measures (see glmm_measures in config.yaml) have a
    binomial GLMM as their PRIMARY model rather than the Gaussian LMM every
    other row uses — their plotted/printed value is a t-value (β/SE), NOT a
    SD-unit beta, because it's the only version of their GLMM coefficient
    that (a) is mathematically tied to the real GLMM fit — a scale-invariant
    reparametrisation of the SAME model, so sign/significance can never flip
    relative to the primary result — and (b) is not on a wildly different
    magnitude scale than a Gaussian LMM's raw log-odds beta. An earlier
    version instead refit these 3 measures as a SEPARATE linear model on
    native units (config.yaml's now-retired raw_marker_groups /
    standardize_raw_markers) to get a true SD-unit beta on the plotted
    scale — reverted 2026-09-09 after it silently flipped fixation_location_
    rate's sign relative to its own primary GLMM (see the full incident in
    config.yaml's glmm_measures comment). Because a t-value's magnitude can
    still exceed every other row's SD-unit range, the COLOUR scale (not the
    printed number, not the value correlated in 01_signature_reversal.py) is
    capped to the max |beta| among the non-GLMM rows — see the vmax_glmm_cap
    logic in plot_heatmap. A row whose |t| exceeds that cap is drawn at the
    colour scale's most saturated colour with its true, uncapped value still
    printed in the cell.
    total_error_rate's binomial GLMM is exploratory-only and never appears
    in this heatmap at all (see betas_long.csv's exclude_measures filter).
  - FDR-corrected-significant (a STRICT subset of the above, since every
    FDR-significant coefficient is also uncorrected-significant) → additionally
    BOLD text with a trailing ``*`` on the beta.
  - Not significant even uncorrected → flat neutral grey, plain text, no ``*``.

This is a deliberate change from an earlier version of this figure that
coloured ONLY FDR-significant cells: that hid every uncorrected trend behind
flat grey with no way to tell "clearly null" from "trend that didn't survive
correction" without opening the underlying CSV. Printing both p-values in
every cell, and using colour for the more lenient (uncorrected) threshold
with bold+``*`` layered on top for the stricter (FDR) one, keeps both
thresholds visible directly in the figure.

A cell is left entirely blank (no colour, no text) only when the source
pipeline never modelled that coefficient at all (state absent for that
marker's pipeline) — that is a missing MEASUREMENT, not a null RESULT, and
the two must not look the same.

No chart title is drawn (project-wide preference, [[feedback-no-figure-titles]]
memory) — the small bottom legend covers the colour/bold/†/annotation meaning
instead.

This is a confirmatory-marker summary, not a new test — no correction beyond
what each source model already applied is performed here.

Run
---
    python Analysis/08_cross_marker_reversal/02_main_effects_heatmap.py
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import git
import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import seaborn as sns  # noqa: E402

# Project-canonical matplotlib look (matches 01_signature_reversal.py and
# every forest/raincloud figure in this project) — NOT the matplotlib default.
sns.set_style("white")
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# =============================================================================
# FIGURE SIZING & TYPOGRAPHY
# =============================================================================
CELL_WIDTH_IN = 1.15           # heatmap column width, inches (x n_columns) —
                               # narrowed back down now that only the single
                               # "fdr=.." line needs to fit (not both p-values).
CELL_HEIGHT_IN = 0.60          # heatmap row height, inches (x n_markers) — the
                               # two p-values now share ONE line (see
                               # _format_pvalue_line) instead of one each, so
                               # each cell is back to two stacked text lines
                               # despite the larger fonts below — keeps the
                               # whole figure's vertical extent compact for a
                               # 23-row table.
FIG_LEFT_MARGIN_IN = 3.3      # room for the larger marker-name row labels + brackets
                               # — grown from 3.0 because MARKER_LABEL_FONTSIZE
                               # and GROUP_LABEL_FONTSIZE both increased
                               # ("texto mas grande en general"); a narrower
                               # margin at the old value collided the group
                               # bracket text with the row labels.
FIG_TOP_MARGIN_IN = 0.85      # room for the (bold/larger) column headers only
                               # — no chart title in this figure.
FIG_BOTTOM_MARGIN_IN = 1.05   # room for the now-larger legend, kept close under the grid.
FIG_DPI = 200
ANNOT_BETA_FONTSIZE = 17       # beta line (bold when FDR-significant) — enlarged
                               # per feedback ("texto mas grande en general").
ANNOT_P_FONTSIZE = 12          # the single combined "p=.. fdr=.." line.
COLUMN_LABEL_FONTSIZE = 22     # bold, coloured column headers (Treatment/state
                               # abbreviations) — single short tokens now (MPH,
                               # AbT, DIS, dMW, sMW, MB) instead of wrapped
                               # two-line full words, so there is room to grow.
GROUP_LABEL_FONTSIZE = 19      # left-margin modality-family labels (Behavioral/
                               # EEG/...).
MARKER_LABEL_FONTSIZE = 17     # y-axis marker-name labels.
COLORBAR_LABEL_FONTSIZE = 15   # enlarged per feedback — was unreadably small.
LEGEND_FONTSIZE = 14           # enlarged per feedback — was unreadably small.
CMAP = "vlag"                  # diverging (seaborn, pastel): blue=negative, red=positive —
                               # softer/less saturated than RdBu_r to match the project's
                               # pastel palette elsewhere (about-task violet, NPG hues).
NONSIG_FACECOLOR = "#EDEDED"   # not significant even at the uncorrected threshold.
MISSING_FACECOLOR = "#FFFFFF"  # coefficient never modelled for this marker.
GLMM_COLOR_FRAC = 0.55         # fraction of vmax used for a significant
                                # GLMM row cell's colour (sign only, not
                                # magnitude) — see plot_heatmap's comment.
GRID_LINE_COLOR = "white"
GRID_LINE_WIDTH = 1.5
GROUP_BRACKET_LW = 1.4
GROUP_BRACKET_X = -0.34        # axes-fraction x position of the vertical bracket
                               # — pushed further left than before (was -0.30)
                               # to clear the now-larger MARKER_LABEL_FONTSIZE
                               # row labels; the group label itself is still a
                               # single short word so this stays comfortably
                               # inside FIG_LEFT_MARGIN_IN.
GROUP_BRACKET_TICK_FRAC = 0.35 # length (axes-fraction) of the small horizontal
                               # tick capping each end of a group's bracket.
TREATMENT_COLOR = "#4DBBD5"    # project NPG MPH colour (CLAUDE.md §7), used
                               # for the "MPH" column header.

# Row-group labels/brackets are coloured by modality family (same hues as
# panel_all_states.svg's modality legend dots), replacing the previous flat
# grey (#444444) — user feedback: "colores en los marker family". This row
# group (HR/HRV/respiration markers) is labelled "Peripheral" — not "ECG /
# Resp." — to match the modality name used everywhere else in the project
# (config.yaml's modality_palette, panel_all_states.svg's legend).
GROUP_LABEL_COLORS: Dict[str, str] = {
    "Behavioral": "#D0AB39",
    "EEG": "#68983E",
    "Peripheral": "#439D5E",
    "Pupil": "#BC5C8F",
    "Gaze": "#8772C0",
}

# Explicit row order, grouped by modality (matches the project's H3 marker
# table ordering: behavioral, EEG, peripheral, pupil, gaze). Kept as an
# explicit list rather than the source CSV's incidental row order so the
# figure is stable if upstream harvesting order ever changes.
MARKER_ORDER: List[str] = [
    # Behavioral. total_error_rate is deliberately absent: its binomial GLMM
    # is exploratory-only and Task 10 drops it before it ever reaches
    # betas_long.csv (harvest_m1_betas's exclude_measures filter) — keeping
    # it here made load_betas's completeness assert fail hard (verified
    # 2026-08-28: betas_long.csv genuinely has no total_error_rate row).
    "RTCV", "omission_rate", "commission_rate",
    # EEG
    "P1_auditory", "P1_visual", "P3b",
    "frontal_alpha", "posterior_alpha",
    "frontal_theta", "posterior_theta",
    "frontal_theta_beta_ratio", "posterior_theta_beta_ratio",
    # Peripheral (ECG / respiration)
    "hr_mean", "hrv_rmssd", "rsp_rate_mean", "rrv_RRV_RMSSD",
    # Pupillometry
    "bpd_trial_mean", "epd_mean", "blink_rate_trial_mean", "blink_duration_trial_mean",
    # Gaze
    "fixation_n", "fixation_duration_mean", "fixation_location_rate",
]

# Group boundaries for the left-margin bracket labels: (label, n_rows_in_group).
MARKER_GROUPS: List[tuple] = [
    ("Behavioral", 3),
    ("EEG", 9),
    ("Peripheral", 4),
    ("Pupil", 4),
    ("Gaze", 3),
]

# Column order: treatment first, then mental states in project-canonical order.
STATE_COLUMNS: List[str] = ["about-task", "distracted", "deliberate", "spontaneous", "blank"]
COLUMN_ORDER: List[str] = ["mph"] + STATE_COLUMNS
# Project-canonical abbreviations (TREATMENT_ABBREV / MENTAL_STATE_ABBREV in
# Analysis/05_behavioral/utils/plotting.py) — short single tokens instead of the
# previous two-line wrapped full words, so COLUMN_LABEL_FONTSIZE can grow
# without the header text itself dominating the figure width.
COLUMN_HEADERS: Dict[str, str] = {
    "mph": "MPH",
    "about-task": "AbT",
    "distracted": "DIS",
    "deliberate": "dMW",
    "spontaneous": "sMW",
    "blank": "MB",
}


# =============================================================================
# PROJECT ROOT
# =============================================================================
PROJECT_ROOT: str = git.Repo(".", search_parent_directories=True).working_tree_dir


def load_config(config_path: str) -> Dict:
    """Load the cross-marker-reversal analysis YAML configuration.

    Parameters
    ----------
    config_path : str
        Absolute path to ``config.yaml``.

    Returns
    -------
    dict
        Parsed configuration.
    """
    with open(config_path, "r") as fh:
        return yaml.safe_load(fh)


# =============================================================================
# STEP 1 — LOAD THE ALREADY-STANDARDISED BETAS
# =============================================================================
def load_betas(betas_csv: str, marker_order: List[str]) -> pd.DataFrame:
    """Load ``betas_long.csv`` and restrict/order rows to ``marker_order``.

    Parameters
    ----------
    betas_csv : str
        Path to the ``confirmatory`` variant's ``betas_long.csv``, written by
        ``01_signature_reversal.py``'s ``harvest_m1_betas``.
    marker_order : list of str
        Explicit row order (measure names); markers not in this list (e.g.
        ``RT_mean``, which is not one of the pre-registered H3 markers) are
        dropped.

    Returns
    -------
    pandas.DataFrame
        Rows ordered to match ``marker_order``, indexed by ``measure``.
    """
    betas = pd.read_csv(betas_csv)
    missing = sorted(set(marker_order) - set(betas["measure"]))
    assert not missing, (
        f"Marker(s) expected in the heatmap are absent from {betas_csv}: {missing}. "
        f"Re-run 01_signature_reversal.py first, or check MARKER_ORDER."
    )
    betas = betas.set_index("measure").loc[marker_order]
    return betas


# =============================================================================
# STEP 2 — BUILD THE BETA / P-VALUE / SIGNIFICANCE-TIER MATRICES
# =============================================================================
def build_matrices(betas: pd.DataFrame, column_order: List[str]) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Pivot the long betas table into beta, p-value, corrected-p, and tier matrices.

    Parameters
    ----------
    betas : pandas.DataFrame
        Output of :func:`load_betas`, indexed by measure.
    column_order : list of str
        Column keys in display order (``"mph"`` then each off-state).

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.DataFrame, pandas.DataFrame, pandas.DataFrame)
        ``(beta_matrix, pvalue_matrix, pvalue_corrected_matrix, tier_matrix)``,
        all indexed/columned identically. ``tier_matrix`` holds ``2``
        (FDR-significant), ``1`` (uncorrected-significant), or ``0`` (not
        significant even uncorrected); a NaN beta (coefficient never
        modelled) yields tier ``-1``.
    """
    beta_cols = {c: ("beta_mph" if c == "mph" else f"beta_{c}") for c in column_order}
    p_cols = {c: ("pvalue_mph" if c == "mph" else f"pvalue_{c}") for c in column_order}
    p_corr_cols = {c: ("pvalue_corrected_mph" if c == "mph" else f"pvalue_corrected_{c}")
                   for c in column_order}
    sig_cols = {c: ("sig_mph" if c == "mph" else f"sig_{c}") for c in column_order}
    sig_unc_cols = {c: ("sig_uncorrected_mph" if c == "mph" else f"sig_uncorrected_{c}")
                    for c in column_order}

    beta_matrix = pd.DataFrame(
        {c: betas[beta_cols[c]] for c in column_order}, index=betas.index
    )
    pvalue_matrix = pd.DataFrame(
        {c: betas[p_cols[c]] for c in column_order}, index=betas.index
    )
    pvalue_corrected_matrix = pd.DataFrame(
        {c: betas[p_corr_cols[c]] for c in column_order}, index=betas.index
    )
    sig_matrix = pd.DataFrame(
        {c: betas[sig_cols[c]].astype(bool) for c in column_order}, index=betas.index
    )
    sig_unc_matrix = pd.DataFrame(
        {c: betas[sig_unc_cols[c]].astype(bool) for c in column_order}, index=betas.index
    )

    tier_matrix = pd.DataFrame(0, index=betas.index, columns=column_order)
    tier_matrix[sig_unc_matrix] = 1
    tier_matrix[sig_matrix] = 2
    tier_matrix[beta_matrix.isna()] = -1

    return beta_matrix, pvalue_matrix, pvalue_corrected_matrix, tier_matrix


# =============================================================================
# STEP 3 — FIGURE
# =============================================================================
def _savefig(fig, png_path: str, dpi: int) -> None:
    """Save a figure to both PNG and SVG (same basename)."""
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.splitext(png_path)[0] + ".svg", bbox_inches="tight")


def _format_p(p: float) -> str:
    """Project-canonical compact p-value string: ``<.001`` or ``.034``."""
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}".replace("0.", ".")


def plot_heatmap(
    beta_matrix: pd.DataFrame,
    pvalue_matrix: pd.DataFrame,
    pvalue_corrected_matrix: pd.DataFrame,
    tier_matrix: pd.DataFrame,
    model_used: pd.Series,
    marker_labels: Dict[str, str],
    marker_groups: List[tuple],
    column_headers: Dict[str, str],
    state_palette: Dict[str, str],
    glmm_measures: List[str],
    out_path: str,
) -> None:
    """Draw the marker x (treatment, mental state) beta heatmap.

    Every cell with a modelled coefficient is filled with its beta and both
    p-values (uncorrected, FDR-corrected), regardless of significance.
    Colour marks uncorrected significance (tier >= 1); bold text + a
    trailing ``*`` on the beta additionally marks FDR significance (tier 2).
    Rows whose winning model is M2_interaction get a dagger (†) appended to
    their label.

    Parameters
    ----------
    beta_matrix : pandas.DataFrame
        Markers (rows) x columns, standardised betas (SD units).
    pvalue_matrix : pandas.DataFrame
        Same shape, uncorrected p-values.
    pvalue_corrected_matrix : pandas.DataFrame
        Same shape, FDR-corrected p-values.
    tier_matrix : pandas.DataFrame
        Same shape, int significance tier (2/1/0, or -1 if not modelled).
    model_used : pandas.Series
        Indexed by measure, ``"M1_additive"`` or ``"M2_interaction"`` — which
        model each row's betas came from.
    marker_labels : dict
        ``measure -> paper-ready display name`` (``config.yaml``'s
        ``marker_labels``).
    marker_groups : list of (str, int)
        ``(group_label, n_rows)`` bracket annotation for the row groups.
    column_headers : dict
        ``column_key -> display header`` (may contain ``\\n``).
    state_palette : dict
        ``mental-state key -> hex colour`` (``config.yaml``'s
        ``visualization.state_palette``), used for the coloured column headers.
    glmm_measures : list of str
        Measures (``config.yaml``'s ``glmm_measures``) whose PRIMARY model is
        a binomial-family GLMM rather than the Gaussian LMM every other row
        uses. Their beta/colour value plotted here is a t-value (β/SE) from
        that GLMM, not a SD-unit beta — see the module docstring for why.
        Excluded from the colour scale's cap (``vmax``) computation, so a
        large |t| cannot compress the shared colour range the other ~20
        SD-unit rows need; a significant GLMM-row cell is additionally
        coloured with a FIXED, moderate intensity (``GLMM_COLOR_FRAC`` of
        ``vmax``, by sign only) rather than clipped-then-cmap'd, since |t|
        always exceeds ``vmax`` and clipping alone still paints every such
        cell at the colormap's most saturated extreme — two rows read as
        solid blocks that visually dominate the real SD-unit rows. The
        printed number in each cell (and the value
        ``01_signature_reversal.py`` correlates) is always the true,
        uncapped value regardless of colour.
    out_path : str
        Base path (no extension) for the saved PNG/SVG.
    """
    n_rows, n_cols = beta_matrix.shape

    # Colour-scale cap: the 3 glmm_measures rows plot a t-value (β/SE), not a
    # SD-unit beta (module docstring), so their magnitude is not comparable
    # to the other ~20 rows' real SD-unit range and must not set vmax — that
    # was the exact "los log odds/t-values rompen todos los plots" bug
    # (config.yaml's glmm_measures comment, attempts 1 and 2). vmax is
    # therefore the max |beta| among the non-GLMM (true SD-unit) rows only.
    # A GLMM row's PRINTED number (below) and the value
    # 01_signature_reversal.py correlates always stay the true, uncapped
    # t-value — only the colour differs, and (2026-09-10) not merely by
    # clipping: see the fixed-fraction rule a few lines down.
    is_glmm_row = beta_matrix.index.isin(glmm_measures)
    sd_unit_values = beta_matrix.to_numpy()[~is_glmm_row]
    vmax = float(np.nanmax(np.abs(sd_unit_values)))
    norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap(CMAP)

    # Build the cell colours explicitly (RGBA per cell): tier >=1 gets the
    # diverging colour at full saturation (uncorrected-significant threshold
    # decides colour, not FDR — see module docstring), tier 0 a flat grey,
    # tier -1 (not modelled) plain white.
    #
    # A significant GLMM-row cell is a special case: its |t-value| is always
    # >> vmax (up to ~9 vs. a ~0.6 SD-unit range), so clipping it to ±vmax
    # still lands on the colormap's most saturated extreme every time —
    # both GLMM rows painted as solid, maximally-dark blocks that visually
    # dominate the ~20 real SD-unit rows (2026-09-10, flagged as "feo").
    # Use a fixed, moderate fraction of vmax instead (GLMM_COLOR_FRAC), by
    # sign only: legible as "coloured, significant, this direction" without
    # pretending the intensity is a magnitude comparable to the other rows'.
    # The printed number (below) is unaffected — always the true value.
    rgba = np.empty((n_rows, n_cols, 4))
    for i in range(n_rows):
        for j in range(n_cols):
            tier = tier_matrix.iat[i, j]
            if tier == -1:
                rgba[i, j] = mcolors.to_rgba(MISSING_FACECOLOR)
            elif tier == 0:
                rgba[i, j] = mcolors.to_rgba(NONSIG_FACECOLOR)
            elif is_glmm_row[i]:
                sign = np.sign(beta_matrix.iat[i, j]) or 1.0
                colour_value = GLMM_COLOR_FRAC * vmax * sign
                rgba[i, j] = cmap(norm(colour_value))
            else:
                colour_value = np.clip(beta_matrix.iat[i, j], -vmax, vmax)
                rgba[i, j] = cmap(norm(colour_value))

    fig_w = FIG_LEFT_MARGIN_IN + CELL_WIDTH_IN * n_cols + 2.1  # +colorbar gutter
                                  # (wide enough for the bold ↑/↓ end-labels,
                                  # which previously bled left into the grid)
    fig_h = FIG_TOP_MARGIN_IN + CELL_HEIGHT_IN * n_rows + FIG_BOTTOM_MARGIN_IN
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.imshow(rgba, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            tier = tier_matrix.iat[i, j]
            if tier == -1:
                continue
            val = beta_matrix.iat[i, j]
            p_corr = pvalue_corrected_matrix.iat[i, j]
            # Text colour flips for readability on dark, fully-saturated cells.
            lum = rgba[i, j, :3].mean()
            text_color = "white" if (tier >= 1 and lum < 0.5) else "#1a1a1a"
            # "‡" flags a GLMM-row cell coloured by the fixed-fraction rule
            # above (tier >= 1, i.e. actually coloured, not flat grey) — its
            # colour intensity is sign-only, not proportional to magnitude;
            # this printed number is always the true, uncapped t-value.
            is_capped = is_glmm_row[i] and tier >= 1
            beta_text = f"{val:+.2f}" + ("*" if tier == 2 else "") + ("‡" if is_capped else "")
            ax.text(j, i - 0.16, beta_text, ha="center", va="center",
                     fontsize=ANNOT_BETA_FONTSIZE,
                     fontweight="bold" if tier == 2 else "normal",
                     color=text_color)
            # Only the FDR-corrected p-value is printed (not the uncorrected
            # one too): colour already encodes uncorrected significance, and
            # bold+"*" already encodes FDR significance, so printing both
            # numbers was redundant with what's already visible and forced
            # cells wide enough to look ugly. One compact number instead.
            ax.text(j, i + 0.20, f"fdr={_format_p(p_corr)}",
                     ha="center", va="center",
                     fontsize=ANNOT_P_FONTSIZE, color=text_color)

    # tick_top()/set_label_position() MUST run before set_xticklabels +
    # set_color: tick_top() moves the tick labels from the bottom axis to the
    # top, which recreates the underlying Text artists — any colour set on
    # the pre-move label objects is silently discarded, so calling it after
    # (the previous order) always rendered the "coloured" headers in
    # matplotlib's default black/near-black regardless of what set_color did.
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(range(n_cols))
    header_colors = [TREATMENT_COLOR if c == "mph" else state_palette[c]
                      for c in beta_matrix.columns]
    ax.set_xticklabels([column_headers[c] for c in beta_matrix.columns],
                        fontsize=COLUMN_LABEL_FONTSIZE, fontweight="bold")
    for tick_label, color in zip(ax.get_xticklabels(), header_colors):
        tick_label.set_color(color)

    ax.set_yticks(range(n_rows))
    y_labels = []
    for m in beta_matrix.index:
        label = marker_labels.get(m, m.replace("_", " "))
        label += " †" if model_used.loc[m] == "M2_interaction" else ""
        y_labels.append(label)
    ax.set_yticklabels(y_labels, fontsize=MARKER_LABEL_FONTSIZE)

    # Gridlines between cells.
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color=GRID_LINE_COLOR, linewidth=GRID_LINE_WIDTH)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", top=False, bottom=False, left=False)

    # Separator line between the treatment column and the mental-state columns.
    ax.axvline(0.5, color="#666666", lw=1.2, zorder=5)

    # Row-group labels + enclosing vertical brackets in the left margin. x is
    # in AXES-FRACTION (not data) coordinates so the bracket sits a fixed
    # distance left of the axes regardless of how wide the y-tick marker
    # names render.
    from matplotlib.transforms import blended_transform_factory
    group_trans = blended_transform_factory(ax.transAxes, ax.transData)
    row0 = 0
    for label, n in marker_groups:
        y_top, y_bot = row0 - 0.5, row0 + n - 0.5
        y_center = (y_top + y_bot) / 2.0
        group_color = GROUP_LABEL_COLORS.get(label, "#444444")
        # Vertical bracket spanning the group's rows, plus short end-ticks —
        # reads as an enclosing "[" around that family's markers. Coloured by
        # modality family (matches panel_all_states.svg's legend dots) instead
        # of flat grey, per feedback.
        ax.plot([GROUP_BRACKET_X, GROUP_BRACKET_X], [y_top, y_bot],
                 color=group_color, lw=GROUP_BRACKET_LW,
                 transform=group_trans, clip_on=False, zorder=5)
        ax.plot([GROUP_BRACKET_X, GROUP_BRACKET_X + GROUP_BRACKET_TICK_FRAC],
                 [y_top, y_top], color=group_color, lw=GROUP_BRACKET_LW,
                 transform=group_trans, clip_on=False, zorder=5)
        ax.plot([GROUP_BRACKET_X, GROUP_BRACKET_X + GROUP_BRACKET_TICK_FRAC],
                 [y_bot, y_bot], color=group_color, lw=GROUP_BRACKET_LW,
                 transform=group_trans, clip_on=False, zorder=5)
        ax.text(GROUP_BRACKET_X - 0.06, y_center, label, ha="center", va="center",
                 fontsize=GROUP_LABEL_FONTSIZE, fontweight="bold", color=group_color,
                 rotation=90, transform=group_trans, clip_on=False)
        if row0 > 0:
            ax.axhline(row0 - 0.5, color="#999999", lw=0.8, ls=":", zorder=5)
        row0 += n

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.09)
    cbar.set_label("Standardised β (SD units)",
                    fontsize=COLORBAR_LABEL_FONTSIZE)
    # Bold, compact end-labels instead of a long sentence: what the two
    # extremes of the shared colour scale mean. Both labels say who is
    # HIGHER (never "lower for X", which reads ambiguously/backwards — a
    # negative beta does NOT mean "Placebo/on-task is lower", it means
    # Placebo/on-task has the HIGHER marker value): red = MPH / that
    # off-task state is higher; blue = Placebo / on-task is higher.
    # Rotated 90° and anchored at each TRUE end of the bar (y=1.0 / y=0.0 in
    # colorbar-axes fraction, not 0.96/0.04 — those sat visibly short of the
    # actual extremes, floating in the gap between the grid and the bar
    # instead of capping it) so they cost horizontal room instead of the
    # vertical room this figure is already tight on (23 marker rows). Placed
    # on the LEFT of the bar (negative x) — the tick numbers and
    # "Standardised β" label live on the right, so the left side is the only
    # side with nothing else to collide with. va="bottom"/"top" (not
    # "center") anchors each label's near edge exactly at the bar's own top/
    # bottom edge instead of centering the text near it, and each label is
    # coloured to match the extreme it sits at (dark red / dark blue from the
    # diverging colormap) instead of plain black, so the label doubles as a
    # colour-key legend for that end.
    cbar.ax.text(-0.45, 1.0, "MPH / state higher", transform=cbar.ax.transAxes,
                  rotation=90, ha="center", va="bottom", fontsize=COLORBAR_LABEL_FONTSIZE,
                  fontweight="bold", color=cmap(0.92))
    cbar.ax.text(-0.45, 0.0, "Placebo / on-task higher", transform=cbar.ax.transAxes,
                  rotation=90, ha="center", va="top", fontsize=COLORBAR_LABEL_FONTSIZE,
                  fontweight="bold", color=cmap(0.08))

    # Legend: significance tiers + what † means (replaces the removed title).
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_handles = [
        Patch(facecolor=cmap(norm(vmax * 0.7)), edgecolor="none",
              label="uncorrected-significant (p<.05, coloured)"),
        Line2D([0], [0], color="none", marker="",
               label="bold + * = also FDR-significant"),
        Patch(facecolor=NONSIG_FACECOLOR, edgecolor="none",
              label="not significant"),
        Line2D([0], [0], color="none", marker="", label="† = M2$_{interaction}$ "
               "winner: Treatment at on-task, states under Placebo (conditional)"),
        Line2D([0], [0], color="none", marker="", label="‡ = GLMM t-value; colour "
               "shows sign/significance only, not magnitude (number is the true value)"),
    ]
    # fig.legend (not ax.legend): ax.legend's bbox_to_anchor=(0.5, ...) centers
    # on the HEATMAP AXES ONLY, which sits left-of-centre in the full canvas
    # (the left margin's group brackets and the right-hand colorbar both add
    # width outside ax) — that's why the block visibly hugged the left side
    # instead of sitting under the middle of the whole figure. A figure-level
    # legend centers on the full canvas width instead.
    fig.legend(handles=legend_handles, loc="upper center",
              bbox_to_anchor=(0.5, 0.045),
              ncol=2, frameon=False, fontsize=LEGEND_FONTSIZE,
              handlelength=1.6, handleheight=1.4, columnspacing=1.8,
              labelspacing=0.8, borderaxespad=0.0)

    fig.tight_layout(rect=(0, 0.075, 1, 1))
    _savefig(fig, out_path, FIG_DPI)
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================
def main() -> None:
    """Build the main-effects heatmap for the confirmatory H3 markers."""
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(here, "config.yaml"))
    marker_labels = cfg["marker_labels"]
    state_palette = cfg["visualization"]["state_palette"]
    glmm_measures = cfg.get("glmm_measures", [])

    variant_dir = os.path.join(PROJECT_ROOT, cfg["output"]["base_dir"], "confirmatory")
    betas_csv = os.path.join(variant_dir, "stats", cfg["output"]["betas_csv"])
    assert os.path.exists(betas_csv), (
        f"{betas_csv} not found — run 01_signature_reversal.py first."
    )

    betas = load_betas(betas_csv, MARKER_ORDER)
    beta_matrix, pvalue_matrix, pvalue_corrected_matrix, tier_matrix = build_matrices(
        betas, COLUMN_ORDER
    )
    model_used = betas["model_used"]

    stats_dir = os.path.join(variant_dir, "stats")
    figures_dir = os.path.join(variant_dir, "figures")

    out_csv = os.path.join(stats_dir, "main_effects_heatmap_matrix.csv")
    combined = (
        beta_matrix.add_suffix("_beta")
        .join(pvalue_matrix.add_suffix("_pvalue"))
        .join(pvalue_corrected_matrix.add_suffix("_pvalue_corrected"))
        .join(tier_matrix.add_suffix("_tier"))
    )
    combined["model_used"] = model_used
    combined.to_csv(out_csv)
    print(f"Wrote {out_csv}")

    out_fig = os.path.join(figures_dir, "main_effects_heatmap")
    plot_heatmap(beta_matrix, pvalue_matrix, pvalue_corrected_matrix, tier_matrix,
                 model_used, marker_labels, MARKER_GROUPS, COLUMN_HEADERS,
                 state_palette, glmm_measures, out_fig)
    print(f"Wrote {out_fig}.png / .svg")

    excluded = ["scl_mean", "scr_mean"]
    print(
        "\nNOTE: tonic/phasic EDA (SCL/SCR) are excluded from this heatmap — "
        f"they are excluded upstream in config.yaml's exclude_prefixes "
        f"(electrodermal markers excluded by request): {excluded}."
    )
    m2_markers = sorted(model_used[model_used == "M2_interaction"].index.tolist())
    if m2_markers:
        print(
            f"NOTE: markers marked † use their winning M2_interaction model "
            f"(CLAUDE.md §0.1) — Treatment is the effect AT on-task, and each "
            f"mental-state column is that state's effect UNDER Placebo (both "
            f"conditional, not treatment-averaged): {m2_markers}."
        )


if __name__ == "__main__":
    main()
