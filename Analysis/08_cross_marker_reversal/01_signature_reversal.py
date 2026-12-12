#!/usr/bin/env python
"""Cross-marker signature-reversal analysis.

Tests whether the methylphenidate (MPH) main effect *opposes* the
mind-wandering (MW) main effect, marker by marker. For every pre-registered
objective marker we take the ADDITIVE part (treatment + mental_state fixed
effects — never the interaction terms) of whichever model actually WON that
marker's stepped-model LRT comparison, per the project-wide rule (CLAUDE.md
§0.1's ``_winner``: M2_interaction if the M2-vs-M1 step is significant, else
M1_additive):

* ``beta_MPH``    — ``treatment[T.Methylphenidate]``  (reference = Placebo)
* ``beta_<state>``— ``mental_state[T.<state>]``       (reference = on-task)

When a marker's winner is M2_interaction, these are no longer "average"
effects: ``beta_MPH`` is MPH's effect specifically AT the on-task reference
state, and ``beta_<state>`` is that state's effect specifically UNDER
Placebo. This is a deliberate choice to keep every number in this analysis
identical to what the paper's own H3 tables report for that marker (a prior
version of this pipeline always used M1_additive regardless of which model
won, which understated real interaction-driven mental-state effects for the
handful of markers where M2 wins — e.g. BPD's mental-state effect looked
absent under a forced M1 fit, but is significant, and treatment-dependent,
under its actual winning M2 model). The mixed nature (some markers' betas are
treatment-averaged, others are on-task/Placebo-conditional) is tracked in the
output's ``model_used`` column and should be kept in mind when interpreting
the correlation — it is noted in every figure/report this script produces.

Across markers we correlate ``beta_MPH`` against ``beta_<state>`` for each
off-state. The hypothesis predicts a NEGATIVE correlation, strongest for
``spontaneous`` (spontaneous mind-wandering, sMW).

The correlation is invariant to each marker's arbitrary sign convention:
flipping a marker flips both betas, preserving the product — so no marker needs
manual orientation (removes an investigator degree of freedom).

This is an EXPLORATORY / POST-HOC analysis and is labelled as such in every
output (project guardrail §9). ``spontaneous`` is the directional a-priori focus
(one-sided permutation p); the other states are descriptive comparisons.

Pipeline
--------
1. Harvest the winning-model additive betas from the confirmatory
   stepped-results CSVs of all modalities (behavioral, EEG, peripheral, gaze,
   pupil), using each measure's ``model_comparison_lrt.csv`` to pick M1 vs M2.
2. 3 measures (``config.yaml``'s ``glmm_measures``: omission_rate,
   commission_rate, fixation_location_rate) have a binomial GLMM, not a
   Gaussian LMM, as their PRIMARY model. Their beta_mph/beta_<state> are
   stamped with the GLMM's own t-value (β/SE) instead — a scale-invariant
   reparametrisation of the SAME fit, so it can never flip sign relative to
   the true primary result (unlike an earlier, reverted approach that
   refit them as a separate linear model — see the glmm_measures comment
   in config.yaml for the full incident). Because a t-value is not on the
   same magnitude scale as every other marker's SD-unit beta, these 3
   measures are EXCLUDED from the Pearson/Spearman/OLS correlation
   (``correlate_state``'s ``glmm_measures`` argument) and from the shared
   axis range of every figure — they are still drawn on each scatter,
   pinned to the axis edge with a distinct marker, purely for qualitative
   reference (see ``plot_scatter``/``plot_state_panel``).
3. For each off-state, correlate ``beta_MPH`` vs ``beta_<state>`` across the
   SD-unit markers only (Pearson + Spearman + OLS slope), with bootstrap
   CIs and a permutation null.
4. Write a tidy betas table (+ JSON sidecar), a results table, and two figures.

Run
---
    python Analysis/08_cross_marker_reversal/01_signature_reversal.py

The functions are importable (I/O separated from computation) for notebook use.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import git
import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# Project-canonical matplotlib look (matches
# Analysis/05_behavioral/utils/plotting.py::create_combined_horizontal_lmm_plot
# and every other forest/raincloud figure in this project) — NOT the
# matplotlib default. Without this the figures render in a visibly different
# library/template than the rest of the paper's plots.
sns.set_style("white")
plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# =============================================================================
# FIGURE SIZING & TYPOGRAPHY
# =============================================================================
# Every size/spacing knob for the exploratory figures lives here, at the top
# of the script — so "make the panel titles bigger" or "give panels more
# breathing room" is a one-constant edit instead of a hunt through plotting
# code. Grouped by figure (panel_all_states.png is the one iterated on most,
# hence the most granular); each constant says what it controls and, where
# the value is a real compromise, what breaks if it's pushed too far.

# --- Small multiples: plot_state_panel() -> panel_all_states.png -----------
# Grid geometry
PANEL_NCOLS = 2                     # panels per row (5 state scatters + 1
                                     # mini-forest summary cell -> 3 rows);
                                     # change states/forest layout together if
                                     # this changes.
PANEL_WIDTH_IN = 3.9                 # single-panel width, inches.
PANEL_HEIGHT_IN = 4.6                # single-panel height, inches. Kept > width
                                     # so panels read as portrait (house style
                                     # request); also feeds
                                     # _label_points_with_leaders' font-size ->
                                     # axes-fraction conversion for its label
                                     # vertical-declutter pass.

# Whole-figure outer margin and inter-panel spacing
PANEL_FIG_RECT = (0.01, 0.01, 1, 0.84)  # tight_layout's outer bound (left,
                                     # bottom, right, top) as a fraction of the
                                     # full figure. Top is pulled well below 1
                                     # to reserve a horizontal legend band
                                     # above the panel grid (see
                                     # PANEL_LEGEND_ANCHOR_Y1/Y2) — the two
                                     # legends used to live inside the 6th grid
                                     # cell; that cell now holds the
                                     # mini-forest summary instead, so the
                                     # legends moved up into this reserved
                                     # margin. Left can stay tiny because the
                                     # shared y-axis label is a
                                     # fig.supylabel() (below), which
                                     # tight_layout already reserves room for
                                     # automatically — hand-reserving a second,
                                     # separate margin here is what caused the
                                     # ylabel to float away from the axes with
                                     # a large blank gap; supylabel replaced
                                     # that manual reservation, so don't
                                     # reintroduce a big PANEL_FIG_RECT[0] here.
PANEL_WSPACE = 0.025                 # inter-panel horizontal gap (tight_layout
                                     # fraction of average axes width) —
                                     # near-zero but NOT exactly 0: at 0,
                                     # adjacent spines coincide exactly and a
                                     # label leaning on the shared edge reads
                                     # as clipped by the neighbouring panel.
PANEL_HSPACE = 0.025                 # inter-panel vertical gap, same
                                     # rationale as PANEL_WSPACE.

# View-range padding (room for in-axes title/annotation/labels to clear data)
PANEL_MARGIN_X = 0.08                 # extra x view-range padding beyond the
PANEL_MARGIN_Y = 0.20                 # data extremes, as an ax.margins()
                                     # fraction. Without this, points sitting
                                     # at the data max/min render flush against
                                     # the in-axes title/r-p annotation and the
                                     # panel border, with no room for their own
                                     # label to clear the edge.

# Text sizes
PANEL_TITLE_FONTSIZE = 22            # state abbreviation (e.g. "DIS"),
                                     # in-axes top-left. Raised from 14pt now
                                     # that (a) the title text is a short
                                     # abbreviation (_state_abbrev) instead of
                                     # a full word like "Spontaneous", and
                                     # (b) PANEL_SHOW_MARKER_LABELS_DEFAULT is
                                     # off — the keepout collision this
                                     # constant used to be balanced against
                                     # (a marker label landing on the title)
                                     # cannot happen when no marker labels are
                                     # drawn at all.
PANEL_CORR_FONTSIZE = 15             # "r=.., p=.." annotation, in-axes
                                     # top-right (opposite corner from title).
                                     # Enlarged per feedback ("agranda el texto
                                     # de la correlacion") — was too small
                                     # relative to the rest of the panel text.
PANEL_AXIS_LABEL_FONTSIZE = 12       # per-panel x-axis label + the shared
                                     # (rotated) y-axis label.
PANEL_TICK_LABELSIZE = 9             # numeric tick labels on both axes.
PANEL_LABEL_FONTSIZE = 15.5          # marker-name annotations (e.g. "HR",
                                     # "Fixation N") attached to extreme points.
PANEL_LEGEND_FONTSIZE = 9.5          # modality / significance legend entries.
PANEL_LEGEND_TITLE_FONTSIZE = 10     # "modality" / "significance (corrected)"
                                     # legend titles.
PANEL_LEGEND_ANCHOR_Y1 = 0.995       # figure-fraction y-anchor (top) of the
PANEL_LEGEND_ANCHOR_Y2 = 0.905       # modality row / significance row, each a
                                     # single ncol=len(handles) row spanning
                                     # the figure width, sitting in the margin
                                     # PANEL_FIG_RECT's top reserves above the
                                     # axes grid.
PANEL_GROUP_LABEL_FONTSIZE = 18      # bold "A"/"B" labels distinguishing the
                                     # 5-state scatter block from the
                                     # mini-forest summary cell.
PANEL_FOREST_POINT_SCALE = 0.6       # mini-forest marker/line size relative to
PANEL_FOREST_LINE_SCALE = 0.75       # viz_cfg's forest_point_size/line_width
                                     # (the standalone r_by_state_forest.png
                                     # figure) — scaled down to fit one grid
                                     # cell instead of a full-width figure.
PANEL_FOREST_XPAD_LEFT_FRAC = 0.12   # extra headroom left of the most
                                     # negative CI bound, as a fraction of its
                                     # magnitude.
PANEL_FOREST_XPAD_RIGHT_FRAC = 0.55  # width of the positive-side label
                                     # gutter (fraction of |x_min|) reserved
                                     # for state names — all off-state CIs are
                                     # negative, so this space is never data.
PANEL_FOREST_LABEL_X_FRAC = 0.06     # state-name text start, inside the
                                     # gutter (fraction of |x_min|) just right
                                     # of the x=0 reference line.
PANEL_FOREST_STAR_YOFF = 0.24        # vertical offset (data units, row
                                     # spacing = 1) placing each significance
                                     # star just above its own row's line.
PANEL_FOREST_STATE_LABEL_FONTSIZE = 14  # mini-forest (Panel B) state-name row
                                     # labels — was sharing PANEL_TICK_LABELSIZE
                                     # (9pt, sized for numeric axis ticks); given
                                     # its own larger constant per feedback
                                     # ("agrandalos para que se vean bastante
                                     # mas"). Abbreviated (_state_abbrev) now
                                     # instead of the full state name, so this
                                     # can grow without the label gutter widening.

# Toggle: draw the per-marker name annotations (leader-line labels) on the
# 5 state scatters in panel_all_states.png. Off by default is NOT the
# project default (kept True) — this exists so a reader who wants the bare
# scatter shape (or a denser marker set where labels would collide) can
# suppress them via config instead of commenting out plotting code.
PANEL_SHOW_MARKER_LABELS_DEFAULT = True

# Marker-name label placement (see _label_points_with_leaders docstring for
# the full rationale — short local offsets were chosen over a
# centroid-radial offset specifically to stop leader lines crossing the panel)
PANEL_LABEL_LEADER_LW = 0.6           # leader-line width connecting a label
                                     # to its point.
PANEL_LABEL_OFFSET_FRAC = (0.11, 0.10)  # (x, y) label offset from its point,
                                     # as a fraction of the panel. Kept small
                                     # so leader lines stay short and visually
                                     # unambiguous about which point they
                                     # belong to — balanced between avoiding
                                     # label-point overlap (was a problem at
                                     # 0.10, 0.09 on narrow portrait panels)
                                     # and staying within plot bounds (0.16,
                                     # 0.14 was pushing candidates too far
                                     # out, clamping them to the edges).
PANEL_LABEL_PAD = 0.07                # clamp margin: no label anchor within
                                     # this fraction of any panel edge.
PANEL_LABEL_KEEPOUT = (0.50, 0.40)    # (width, height) top-left rectangle
                                     # labels are pushed out of — must stay
                                     # large enough to cover the in-axes title
                                     # text block above, or a label can land
                                     # on top of the title. Width bumped from
                                     # 0.40: "Spontaneous", the longest state
                                     # name, renders at ~0.40 of the panel
                                     # width itself at PANEL_TITLE_FONTSIZE
                                     # bold — a candidate landing right at
                                     # that boundary (e.g. HR, whose
                                     # beta_state happens to sit near x=0 in
                                     # that panel) doesn't trigger the push
                                     # and lands on top of the title text.
                                     # NOTE: widening this further (tried 0.62
                                     # for the 2-col/3-row grid) backfires —
                                     # it clears the title but pushes "HR"'s
                                     # candidate onto the "Resp. rate" point/
                                     # leader instead, since there's less open
                                     # room left in the top band for the
                                     # declutter pass to work with. The title/
                                     # label near-miss at 0.50 is handled by
                                     # PANEL_TITLE_FONTSIZE instead (below).

# Scatter markers / trend line
PANEL_POINT_SIZE_FACTOR = 1.0        # multiplies config.yaml's
                                     # visualization.point_size for this
                                     # figure's scatter markers.
PANEL_OLS_LINEWIDTH = 1.5
PANEL_OLS_COLOR = "#222222"

# --- Standalone per-state scatter: plot_scatter() -> scatter_<state>.png ---
SCATTER_FIGSIZE_IN = (7.0, 6.1)      # (width, height) inches — one state per
                                     # figure, so no portrait constraint.
SCATTER_TITLE_FONTSIZE = 11
SCATTER_CORR_FONTSIZE = 8            # top-left "r=.., perm p=.., ρ=.." block.
SCATTER_LABEL_FONTSIZE = 6.3         # marker-name annotations — every marker
                                     # is labelled here (unlike the panel,
                                     # which only labels extreme ones), so the
                                     # font must stay small enough for all of
                                     # them to fit without crowding.
SCATTER_LABEL_KEEPOUT = (0.46, 0.22)  # (width, height) top-left rectangle
                                     # reserved for the 3-line r/perm-p/ρ
                                     # stats block.
SCATTER_LEGEND_FONTSIZE = 7

# --- GLMM-primary markers on scatter/panel figures (shared) ----------------
# omission_rate/commission_rate/fixation_location_rate (config.yaml's
# glmm_measures) plot a t-value, not a SD-unit beta (module docstring) —
# excluded from every correlation/OLS fit and from the shared axis range,
# but still drawn for qualitative reference, pinned to the axis edge if
# their true value falls outside the SD-unit markers' range (2026-09-09,
# user decision: exclude from r, keep visible marked separately).
GLMM_MARKER_SHAPE = "^"              # triangle — visually distinct from every
                                     # SD-unit marker's circle ("o").
GLMM_MARKER_SIZE_SCALE = 1.15        # relative to the normal point_size.
GLMM_ANNOT_FONTSIZE = 6.5            # small name label next to a pinned point.
GLMM_AXIS_MARGIN_FRAC = 0.10         # padding added each side of the SD-unit
                                     # data range when computing the shared
                                     # axis cap (fraction of that range's span).

# --- Forest plot: plot_r_forest() -> r_by_state_forest.png -----------------
FOREST_ROW_HEIGHT_IN = 0.82           # figure height per state row, inches
                                     # (+ FOREST_FIG_BASE_HEIGHT_IN fixed).
FOREST_FIG_BASE_HEIGHT_IN = 1.8
FOREST_FIG_WIDTH_IN = 6.9
FOREST_TITLE_FONTSIZE = 12
FOREST_AXIS_LABEL_FONTSIZE = 12
FOREST_STATE_LABEL_FONTSIZE = 12      # state name to the left of each row.
FOREST_SIG_DOT_FONTSIZE = 11          # "●" significance marker before the
                                     # state label.
FOREST_SIG_STAR_FONTSIZE_SIG = 15     # "*"/"**"/"***"/"ns" at the right
FOREST_SIG_STAR_FONTSIZE_NS = 12      # margin — larger+bold when significant.
FOREST_N_LABEL_FONTSIZE = 9           # "n=.." after the significance symbol.

# --- Shared across every figure --------------------------------------------
EXPLORATORY_TAG_FONTSIZE = 7.5        # small top-left corner "exploratory" tag
                                     # (see _exploratory_tag) marking every
                                     # figure post-hoc per project guardrail §9.


# =============================================================================
# PROJECT ROOT & IMPORTS FROM THE SHARED BEHAVIORAL UTILS
# =============================================================================
PROJECT_ROOT: str = git.Repo(".", search_parent_directories=True).working_tree_dir
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Analysis", "05_behavioral"))

# The exact same engine + outlier functions the source pipelines use, so the
# reconstructed sample for the raw-marker refit is identical (verified below).
# Project-canonical abbreviations (TREATMENT_ABBREV: "MPH"/"PCB",
# MENTAL_STATE_ABBREV: "AbT"/"DIS"/"dMW"/"sMW"/"MB"/"OT") — reused here so
# panel_all_states.png's mindstate labels match every other LMM/forest figure
# in the project (create_combined_horizontal_lmm_plot's y-ticks) instead of
# inventing a second abbreviation scheme.
from utils.plotting import MENTAL_STATE_ABBREV, TREATMENT_ABBREV  # noqa: E402


# =============================================================================
# CONFIG I/O
# =============================================================================
def load_config(config_path: str) -> Dict:
    """Load the analysis YAML configuration.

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


def _dig(d: Dict, keys: Sequence[str]):
    """Return ``d[keys[0]][keys[1]]...`` following a dotted key path."""
    node = d
    for k in keys:
        node = node[k]
    return node


def _as_bool(value) -> bool:
    """Robustly coerce a stored significance flag to bool.

    Handles native bools, numpy bools, and the string forms ``"True"``/``"False"``
    that a CSV round-trip can produce (``bool("False")`` would wrongly be True).
    """
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


# =============================================================================
# STEP 1 — HARVEST WINNING-MODEL ADDITIVE BETAS FROM STORED STEPPED-RESULTS CSVs
# =============================================================================
def _winner(lrt_df: pd.DataFrame, measure: str) -> str:
    """Project-canonical winning-model rule (CLAUDE.md §0.1), replicated here.

    Not imported — every pipeline in this project replicates this same
    four-line rule locally rather than sharing one implementation (documented
    convention; see CLAUDE.md §0.1's list of the other places it lives:
    ``05_rt_markers_analysis.py``, ``06_error_markers_analysis.py``,
    ``01_pupil_lmm.py``, ``01_gaze_lmm.py``/``02_gaze_state_lmm.py``,
    ``make_signal_combined_plot.py``).

    Parameters
    ----------
    lrt_df : pandas.DataFrame
        Concatenated ``model_comparison_lrt.csv`` rows for this measure's
        source pipeline (needs ``measure``, ``comparison``, ``significant``).
    measure : str
        Dependent-variable name to look up.

    Returns
    -------
    str
        ``"M2_interaction"`` if the M2-vs-M1 LRT step is significant for this
        measure, else ``"M1_additive"`` (never ``"M0_treatment"`` — mental_state
        is always modelled, M1 is the floor).
    """
    m2 = lrt_df[(lrt_df["measure"] == measure) & (lrt_df["comparison"] == "M2_vs_M1")]
    if not m2.empty and _as_bool(m2.iloc[0].get("significant", False)):
        return "M2_interaction"
    return "M1_additive"


def _load_lrt(pattern: str) -> pd.DataFrame:
    """Load and concatenate every ``model_comparison_lrt.csv`` matching ``pattern``."""
    files = sorted(glob.glob(pattern))
    assert files, f"No LRT files matched: {pattern}"
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _normalize_r_coefficient_name(
    name: str,
    mph_name: str,
    state_template: str,
    states: Sequence[str],
) -> str:
    """Rewrite an R ``lme4::glmer`` coefficient name to statsmodels/patsy form.

    The 3 binomial-GLMM sources (``glmm_measures``: ``omission_rate``,
    ``commission_rate``, ``fixation_location_rate``) are fit in R
    (``06d_error_markers_binomial_glmm.R`` / ``02b_gaze_state_binomial_glmm.R``,
    both already approved separately — not touched here), whose
    ``lmm_stepped_results.csv`` stores coefficient names in R's bare
    concatenation style (``treatmentMethylphenidate``,
    ``mental_stateabout-task``). Every other source in this pipeline is fit
    with statsmodels, whose patsy-style names
    (``treatment[T.Methylphenidate]``, ``mental_state[T.about-task]``) are
    what ``coef_cfg["mph"]``/``coef_cfg["state_template"]``
    (``config.yaml``) and every downstream lookup in
    :func:`harvest_m1_betas` are written against. Without this rewrite the
    R-style rows never match ``mph_name``/``state_names`` and the
    ``assert mph_name in lookup.index`` below fails outright for the GLMM
    measures.

    Only the treatment and mental_state coefficients are rewritten — the
    intercept (``(Intercept)`` vs statsmodels' ``Intercept``) and the
    ``task`` coefficient are never looked up by name anywhere in this
    module, so leaving them as-is is safe and deliberate (task coefficient
    per the caller's own note: not used by any coefficient lookup here).

    Parameters
    ----------
    name : str
        Raw coefficient name as stored in a source CSV — R-style or
        already statsmodels-style.
    mph_name : str
        Target statsmodels-style treatment coefficient name
        (``coef_cfg["mph"]``, e.g. ``"treatment[T.Methylphenidate]"``).
    state_template : str
        Target statsmodels-style mental-state template
        (``coef_cfg["state_template"]``, e.g.
        ``"mental_state[T.{state}]"``).
    states : sequence of str
        Off-state names (e.g. ``["about-task", "distracted", ...]``) used
        to build both the R-style source name and the statsmodels-style
        target name for each state.

    Returns
    -------
    str
        The statsmodels-style name if ``name`` matched a known R-style
        pattern; otherwise ``name`` unchanged (safe to apply to rows that
        are already statsmodels-style, e.g. by calling this
        unconditionally on every row of an already-statsmodels source).
    """
    if name == "treatmentMethylphenidate":
        return mph_name
    for state in states:
        if name == f"mental_state{state}":
            return state_template.format(state=state)
    return name


def harvest_m1_betas(
    coefficient_sources: List[Dict],
    coef_cfg: Dict,
    states: List[str],
    project_root: str,
    sig_col: str = "significant_corrected",
    exclude_prefixes: Optional[Sequence[str]] = None,
    glmm_measures: Sequence[str] = (),
    exclude_measures: Sequence[str] = (),
) -> pd.DataFrame:
    """Collect winning-model ADDITIVE betas for every confirmatory marker.

    For each measure, the winning model (M1_additive, or M2_interaction if its
    LRT step was significant — :func:`_winner`) is looked up from that
    source's ``lrt_path``, and the treatment/mental_state coefficients are
    read from THAT model's rows only (never the interaction terms, even when
    M2 wins). This matches what the paper's own H3 tables report per marker
    (CLAUDE.md §0.1) — a fixed ``"M1_additive"`` filter here would instead
    silently understate mental-state effects for markers whose interaction is
    real (see module docstring).

    Parameters
    ----------
    coefficient_sources : list of dict
        Each has ``modality``, ``path`` (file or glob) of a stepped-results
        CSV, and ``lrt_path`` (file or glob) of the matching
        ``model_comparison_lrt.csv``.
    coef_cfg : dict
        ``mph`` coefficient name and ``state_template`` (coefficient names are
        identical across M1_additive and M2_interaction, only the winning
        model differs per marker).
    states : list of str
        Off-state names to extract (each vs on-task reference).
    project_root : str
        Repo root for resolving relative paths.
    glmm_measures : sequence of str, optional
        Measure names whose primary model is a binomial GLMM (logit link) —
        their harvested betas are natural-log odds-ratio coefficients, not
        SD-unit betas. Stamped into the output's ``scale`` column.
    exclude_measures : sequence of str, optional
        Measure names dropped entirely — e.g. ``total_error_rate``'s
        exploratory-only binomial GLMM, which shares a source file with
        confirmatory measures but must never reach ``betas_long.csv``.

    Returns
    -------
    pandas.DataFrame
        One row per (modality, measure) with columns ``modality``, ``measure``,
        ``model_used``, ``beta_mph``, ``se_mph``, ``pvalue_mph`` (uncorrected),
        ``sig_mph`` (FDR-corrected), ``sig_uncorrected_mph``, ``scale``
        (``"sd"`` or ``"log-odds"``, per ``glmm_measures``), and the same
        ``_<state>``-suffixed set per state. Missing coefficients (state
        absent for that pipeline) are NaN.

        For ``scale == "log-odds"`` rows, ``beta_mph``/``beta_<state>`` are
        NOT the raw logit-scale coefficients — they are t-values (β/SE,
        with ``se_mph``/``se_<state>`` correspondingly forced to 1.0). Raw
        log-odds magnitudes (up to |β|≈3) are not comparable to the other
        rows' SD-unit betas (typically |β|<1) and saturated every
        heatmap/scatter/panel color/axis scale around just these 3 markers;
        t-values are dimensionless and SE-normalised, putting all rows on a
        comparable magnitude while preserving sign and relative
        significance (2026-08-28, user-reported figure breakage). Even so,
        a t-value's magnitude is not the SAME scale as a true SD-unit beta —
        :func:`correlate_state` still EXCLUDES ``scale == "log-odds"`` rows
        from every Pearson/Spearman/OLS statistic (2026-09-09 decision).
    """
    mph_name = coef_cfg["mph"]
    state_names = {s: coef_cfg["state_template"].format(state=s) for s in states}
    force_additive = set(coef_cfg.get("force_additive", []))

    records: List[Dict] = []
    for source in coefficient_sources:
        modality = source["modality"]
        pattern = os.path.join(project_root, source["path"])
        files = sorted(glob.glob(pattern))
        assert files, f"No coefficient files matched: {pattern}"

        frames = [pd.read_csv(f) for f in files]
        coef = pd.concat(frames, ignore_index=True)

        lrt = _load_lrt(os.path.join(project_root, source["lrt_path"]))

        # Some modalities (behavioral, gaze) list TWO confirmatory sources
        # for the same measures: a Gaussian-LMM source (all measures of that
        # modality) and a dedicated binomial-GLMM source (config.yaml's
        # "fixation_location_rate only — binomial GLMM primary" /
        # "n5 CONFIRMATORY window's binomial GLMM" entries, each flagged
        # `is_glmm: true`). Both sources legitimately contain rows for a
        # glmm_measures name (e.g. the Gaussian LMM source also fits
        # fixation_location_rate as a documented sensitivity comparison,
        # CLAUDE.md §0.1). Harvesting both would create a same-measure
        # duplicate resolved only by coefficient_sources list order —
        # fragile and, before this check, silently wrong (the Gaussian row
        # sorted first and won). Instead, split responsibility by source at
        # read time: a GLMM source (`is_glmm: true`) is the SOLE input for
        # its glmm_measures rows; every other source skips those same
        # measures entirely, so only one row per glmm_measures name is ever
        # produced. This used to be inferred from the literal substring
        # "binomial_glmm" in the path — broken by the 2026-08-31 restructure
        # (GLMM dirs moved up to live directly under n{window}/ /
        # 03_state_confirmatory/, Gaussian LMM dirs moved down into
        # lmm_gaussian/), so it's now an explicit config flag instead of a
        # path-shape assumption.
        source_is_glmm = bool(source.get("is_glmm", False))

        for measure, m_df in coef.groupby("measure"):
            if measure in exclude_measures:
                # e.g. total_error_rate: its binomial GLMM is exploratory-only
                # (no single valid denominator) and must never reach
                # betas_long.csv or any figure here (config.yaml's
                # `exclude_measures` comment / user correction, 2026-08-28).
                continue
            if (measure in glmm_measures) != source_is_glmm:
                # Either (a) this is a glmm_measures name but this source is
                # NOT its dedicated GLMM source (e.g. fixation_location_rate
                # sitting in the Gaussian-LMM gaze source too), or (b) this
                # source IS a GLMM source but this particular measure isn't
                # one this pipeline treats as log-odds-primary (e.g.
                # total_error_rate, already caught by exclude_measures above,
                # or any other row incidentally sharing the same CSV). Either
                # way, this row must not be harvested from this source.
                continue
            # force_additive (config.yaml `coefficients.force_additive`) is an
            # explicit, user-requested per-marker override of the winning-model
            # rule — see that config comment for why (commission_rate: M1 and
            # M2 give nearly the same point estimate, M2 just loses power).
            model_name = "M1_additive" if measure in force_additive else _winner(lrt, measure)
            model_df = m_df[m_df["model"] == model_name].copy()
            if measure in glmm_measures:
                # R (lme4::glmer) coefficient names (e.g.
                # "treatmentMethylphenidate", "mental_stateabout-task") ->
                # statsmodels/patsy names (e.g.
                # "treatment[T.Methylphenidate]", "mental_state[T.about-task]")
                # so the lookups below (written against coef_cfg's
                # statsmodels-style mph_name/state_names) match. Scoped to
                # glmm_measures only — every other source is already
                # statsmodels-style and must not be touched.
                model_df["coefficient"] = model_df["coefficient"].apply(
                    lambda c: _normalize_r_coefficient_name(
                        c, mph_name, coef_cfg["state_template"], states
                    )
                )
            lookup = model_df.set_index("coefficient")
            assert mph_name in lookup.index, (
                f"{modality}/{measure}: missing MPH coefficient '{mph_name}' "
                f"in winning model '{model_name}'."
            )
            assert sig_col in lookup.columns, (
                f"{modality}/{measure}: missing significance column '{sig_col}'."
            )
            row: Dict = {
                "modality": modality,
                "measure": measure,
                "model_used": model_name,
                "beta_mph": float(lookup.loc[mph_name, "estimate"]),
                "se_mph": float(lookup.loc[mph_name, "se"]),
                "pvalue_mph": float(lookup.loc[mph_name, "pvalue"]),
                "pvalue_corrected_mph": float(lookup.loc[mph_name, "pvalue_corrected"]),
                # z-scoring is a linear transform → t/p (hence significance) are
                # identical to the stored native-unit fit; harvest as-is.
                "sig_mph": _as_bool(lookup.loc[mph_name, sig_col]),
                "sig_uncorrected_mph": _as_bool(lookup.loc[mph_name, "significant"]),
            }
            for state, cname in state_names.items():
                if cname in lookup.index:
                    row[f"beta_{state}"] = float(lookup.loc[cname, "estimate"])
                    row[f"se_{state}"] = float(lookup.loc[cname, "se"])
                    row[f"pvalue_{state}"] = float(lookup.loc[cname, "pvalue"])
                    row[f"pvalue_corrected_{state}"] = float(lookup.loc[cname, "pvalue_corrected"])
                    row[f"sig_{state}"] = _as_bool(lookup.loc[cname, sig_col])
                    row[f"sig_uncorrected_{state}"] = _as_bool(lookup.loc[cname, "significant"])
                else:
                    row[f"beta_{state}"] = np.nan
                    row[f"se_{state}"] = np.nan
                    row[f"pvalue_{state}"] = np.nan
                    row[f"pvalue_corrected_{state}"] = np.nan
                    row[f"sig_{state}"] = False
                    row[f"sig_uncorrected_{state}"] = False
            row["scale"] = "log-odds" if measure in glmm_measures else "sd"
            if row["scale"] == "log-odds":
                # Replace beta/se with the t-value (β/SE, se forced to 1.0)
                # for every coefficient this row carries. t is a
                # scale-invariant reparametrisation of the SAME GLMM fit
                # (t = β/SE), so it can never flip sign or change which
                # coefficients are significant relative to the real,
                # primary GLMM result — unlike a separate linear-model
                # refit, which is a DIFFERENT model and, for
                # fixation_location_rate, silently flipped the reported
                # sign (GLMM: -1.09 log-odds, highly significant; a linear
                # refit on the same data: +0.12, not significant — the
                # 90%-ceiling nature of this marker makes a Gaussian model
                # a poor fit, user-caught 2026-09-09). pvalue_mph/
                # pvalue_corrected_mph are already the GLMM's own
                # (uncorrected/FDR-corrected) p-values from harvest above —
                # correct as-is, no recomputation needed, since t and p
                # come from the same underlying fit.
                _mph_se = row["se_mph"]
                if _mph_se not in (0, None) and not (
                    isinstance(_mph_se, float) and np.isnan(_mph_se)
                ):
                    row["beta_mph"] = row["beta_mph"] / _mph_se
                    row["se_mph"] = 1.0
                for state in state_names:
                    _se = row.get(f"se_{state}")
                    _b = row.get(f"beta_{state}")
                    if (
                        _se not in (0, None) and _b is not None
                        and not (isinstance(_se, float) and np.isnan(_se))
                        and not (isinstance(_b, float) and np.isnan(_b))
                    ):
                        row[f"beta_{state}"] = _b / _se
                        row[f"se_{state}"] = 1.0
            records.append(row)

    betas = pd.DataFrame.from_records(records)

    # Drop excluded markers (e.g. electrodermal SCL/SCR) by measure prefix.
    if exclude_prefixes:
        prefixes = tuple(p.lower() for p in exclude_prefixes)
        drop = betas["measure"].str.lower().str.startswith(prefixes)
        if drop.any():
            print(f"  excluded {int(drop.sum())} marker(s) by prefix "
                  f"{list(exclude_prefixes)}: {sorted(betas.loc[drop, 'measure'])}")
            betas = betas[~drop]

    # A measure should appear once. If a marker is present in more than one
    # source (e.g. confirmatory + exploratory pooling, or — for the 3
    # glmm_measures — a Gaussian-LMM confirmatory source AND a binomial-GLMM
    # confirmatory source both fitting the same measure, config.yaml's dual
    # `gaze`/`behavioral` entries), the row with scale == "log-odds" must win
    # for a glmm_measures name (that IS the intended repoint — the whole
    # point of the second source's addition — never the Gaussian-LMM row
    # that happens to be listed first in coefficient_sources). For every
    # other duplicate, keep the first listed (confirmatory precedes
    # exploratory), same as before. Report every drop — never silently.
    dup = betas["measure"].duplicated(keep="first")
    if dup.any():
        print(f"  dropped {int(dup.sum())} duplicate measure(s): "
              f"{sorted(betas.loc[dup, 'measure'].tolist())}")
        betas = betas[~dup]
    return betas.sort_values(["modality", "measure"]).reset_index(drop=True)


# =============================================================================
# STEP 2 — GLMM-primary measures (retired refit mechanism, see comment below)
# =============================================================================
# standardize_raw_markers (and the _refit_additive helper it called) —
# RETIRED 2026-09-09. Used to refit a SEPARATE
# linear (Gaussian) model on native units for omission_rate/commission_rate/
# fixation_location_rate and rescale by marginal SD, to put their beta on
# the same SD-unit scale as every other marker in this analysis. That
# refit is a DIFFERENT statistical model from each measure's real primary
# model (binomial GLMM) — for fixation_location_rate (a proportion that
# sits at the ceiling, rate=1.0, for ~90% of probes, where a Gaussian
# linear model fits poorly) it silently flipped the reported sign: GLMM
# treatment (M2_interaction) = -1.09 log-odds, highly significant vs. the
# linear refit's +0.12, not significant. That inconsistency between the
# primary paper result and what fed this cross-marker correlation was
# user-caught by comparing against an external pipeline audit. Fixed by
# reverting to the t-value approach (harvest_m1_betas, above) — t = β/SE
# is a scale-invariant reparametrisation of the SAME GLMM fit, so it
# cannot flip sign or change significance relative to the primary model,
# unlike a refit with a different link function. See config.yaml's
# glmm_measures comment for the full three-attempt history. A t-value's
# magnitude still isn't the SD-unit scale every other marker uses, though —
# correlate_state (STEP 3, below) therefore EXCLUDES these 3 measures from
# the actual r/rho/OLS statistics (2026-09-09), rather than feeding a
# fourth, still-imperfect "fix" into the correlation math.


# =============================================================================
# STEP 3 — CORRELATION WITH BOOTSTRAP CI + PERMUTATION NULL
# =============================================================================
def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation; NaN if either vector has zero variance."""
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted Pearson correlation with weights ``w``."""
    w = w / np.sum(w)
    mx = np.sum(w * x)
    my = np.sum(w * y)
    cov = np.sum(w * (x - mx) * (y - my))
    vx = np.sum(w * (x - mx) ** 2)
    vy = np.sum(w * (y - my) ** 2)
    if vx == 0 or vy == 0:
        return np.nan
    return float(cov / np.sqrt(vx * vy))


def correlate_state(
    betas: pd.DataFrame,
    state: str,
    is_primary: bool,
    inf_cfg: Dict,
    glmm_measures: Sequence[str] = (),
) -> Dict:
    """Correlate ``beta_MPH`` vs ``beta_<state>`` across SD-unit markers.

    Parameters
    ----------
    betas : pandas.DataFrame
        Standardised betas table.
    state : str
        Off-state name.
    is_primary : bool
        If True, the permutation p is one-sided (directional negative
        hypothesis); otherwise two-sided (exploratory).
    inf_cfg : dict
        Inference parameters (``n_boot``, ``n_perm``, ``ci_level``,
        ``random_state``).
    glmm_measures : sequence of str, optional
        Measures (``config.yaml``'s ``glmm_measures``) whose beta_mph/
        beta_<state> is a GLMM t-value, not a SD-unit beta — EXCLUDED from
        every statistic this function computes (r, rho, OLS slope,
        bootstrap CI, permutation null). A t-value's magnitude is not on
        the same scale as the ~20 other markers' true SD-unit betas: mixing
        it into a small-n (~20 marker) Pearson correlation gives it
        outsized leverage, capable of flipping the correlation's sign or
        blowing up its bootstrap CI from a single point — confirmed for
        this exact dataset (``deliberate``/``blank`` states, 2026-09-09).
        They are still plotted (pinned to the axis edge) in
        :func:`plot_scatter`/:func:`plot_state_panel` for qualitative
        reference, just never fed into the statistics returned here.

    Returns
    -------
    dict
        Correlation statistics, CIs, p-values, slope, and marker count —
        ``n_markers``/``markers`` cover only the SD-unit subset;
        ``n_markers_excluded_glmm``/``markers_excluded_glmm`` record what
        was left out and why (see ``glmm_measures`` above).
    """
    from scipy.stats import pearsonr, spearmanr

    full_sub = betas.dropna(subset=["beta_mph", f"beta_{state}"]).copy()
    excluded = full_sub[full_sub["measure"].isin(glmm_measures)]
    sub = full_sub[~full_sub["measure"].isin(glmm_measures)].copy()
    x = sub[f"beta_{state}"].to_numpy(dtype=float)   # MW direction
    y = sub["beta_mph"].to_numpy(dtype=float)        # MPH direction
    n = int(len(sub))
    assert n >= 3, f"State '{state}': only {n} SD-unit markers with betas — too few."

    r_obs, p_pearson = pearsonr(x, y)
    rho_obs, p_spearman = spearmanr(x, y)
    slope_obs, intercept_obs = np.polyfit(x, y, 1)

    w = 1.0 / (sub["se_mph"].to_numpy(float) ** 2
               + sub[f"se_{state}"].to_numpy(float) ** 2)
    weighted_r = _weighted_pearson(x, y, w)

    rng = np.random.default_rng(inf_cfg["random_state"])
    n_boot = int(inf_cfg["n_boot"])
    n_perm = int(inf_cfg["n_perm"])
    lo_q = (1.0 - inf_cfg["ci_level"]) / 2.0
    hi_q = 1.0 - lo_q

    # Bootstrap over markers for r and slope.
    boot_r = np.empty(n_boot)
    boot_slope = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        boot_r[b] = _pearson_r(xb, yb)
        if np.std(xb) == 0:
            boot_slope[b] = np.nan
        else:
            boot_slope[b] = np.polyfit(xb, yb, 1)[0]
    r_ci = (float(np.nanpercentile(boot_r, 100 * lo_q)),
            float(np.nanpercentile(boot_r, 100 * hi_q)))
    slope_ci = (float(np.nanpercentile(boot_slope, 100 * lo_q)),
                float(np.nanpercentile(boot_slope, 100 * hi_q)))

    # Permutation null: shuffle MPH betas against the MW betas.
    perm_r = np.empty(n_perm)
    for p in range(n_perm):
        perm_r[p] = _pearson_r(x, rng.permutation(y))
    if is_primary:
        # Directional: hypothesis is a NEGATIVE correlation.
        p_perm = float((np.sum(perm_r <= r_obs) + 1) / (n_perm + 1))
        perm_tail = "one-sided (negative)"
    else:
        p_perm = float((np.sum(np.abs(perm_r) >= abs(r_obs)) + 1) / (n_perm + 1))
        perm_tail = "two-sided"

    return {
        "state": state,
        "is_primary": is_primary,
        "n_markers": n,
        "markers": ",".join(sub["measure"].tolist()),
        "n_markers_excluded_glmm": int(len(excluded)),
        "markers_excluded_glmm": ",".join(excluded["measure"].tolist()),
        "pearson_r": float(r_obs),
        "pearson_p_param": float(p_pearson),
        "pearson_r_ci_low": r_ci[0],
        "pearson_r_ci_high": r_ci[1],
        "pearson_p_perm": p_perm,
        "perm_tail": perm_tail,
        "spearman_rho": float(rho_obs),
        "spearman_p_param": float(p_spearman),
        "ols_slope": float(slope_obs),
        "ols_intercept": float(intercept_obs),
        "ols_slope_ci_low": slope_ci[0],
        "ols_slope_ci_high": slope_ci[1],
        "weighted_pearson_r": weighted_r,
    }


def _steiger_z(r_ya: float, r_yb: float, r_ab: float, n: int) -> Tuple[float, float]:
    """Steiger (1980) Z for two dependent, overlapping correlations.

    Compares ``r(y, a)`` with ``r(y, b)`` computed on the same ``n`` units,
    using Fisher z and the pooled-r asymptotic covariance (Steiger, 1980,
    Eq. 15; Dunn & Clark, 1969).

    Parameters
    ----------
    r_ya, r_yb : float
        The two correlations sharing variable ``y``.
    r_ab : float
        Correlation between the two non-shared variables.
    n : int
        Number of units (here: markers).

    Returns
    -------
    tuple of float
        ``(z, p_two_sided)``.
    """
    from scipy.stats import norm

    r_bar = (r_ya + r_yb) / 2.0
    psi = (r_ab * (1.0 - 2.0 * r_bar ** 2)
           - 0.5 * r_bar ** 2 * (1.0 - 2.0 * r_bar ** 2 - r_ab ** 2))
    c = psi / (1.0 - r_bar ** 2) ** 2
    z = (np.arctanh(r_ya) - np.arctanh(r_yb)) * np.sqrt(n - 3) / np.sqrt(2.0 - 2.0 * c)
    return float(z), float(2.0 * norm.sf(abs(z)))


def _meng_z(r_ya: float, r_yb: float, r_ab: float, n: int) -> Tuple[float, float]:
    """Meng, Rosenthal & Rubin (1992) Z for two dependent, overlapping correlations.

    Parameters
    ----------
    r_ya, r_yb : float
        The two correlations sharing variable ``y``.
    r_ab : float
        Correlation between the two non-shared variables.
    n : int
        Number of units (here: markers).

    Returns
    -------
    tuple of float
        ``(z, p_two_sided)``.
    """
    from scipy.stats import norm

    r2_bar = (r_ya ** 2 + r_yb ** 2) / 2.0
    f = min((1.0 - r_ab) / (2.0 * (1.0 - r2_bar)), 1.0)
    h = (1.0 - f * r2_bar) / (1.0 - r2_bar)
    z = ((np.arctanh(r_ya) - np.arctanh(r_yb))
         * np.sqrt((n - 3) / (2.0 * (1.0 - r_ab) * h)))
    return float(z), float(2.0 * norm.sf(abs(z)))


def compare_state_correlations(
    betas: pd.DataFrame,
    state_a: str,
    state_b: str,
    inf_cfg: Dict,
    glmm_measures: Sequence[str] = (),
) -> Dict:
    """Test ``r(beta_MPH, beta_A) - r(beta_MPH, beta_B)`` across markers.

    The two correlations are dependent and overlapping (same markers, shared
    ``beta_MPH``), so the independent-samples Fisher z test does not apply.
    Reports Steiger (1980) Z, Meng, Rosenthal & Rubin (1992) Z, and a paired
    bootstrap of the difference that resamples markers (one index draw per
    replicate, shared by both correlations so their dependence is kept).

    Parameters
    ----------
    betas : pandas.DataFrame
        Betas table (``betas_long.csv``).
    state_a, state_b : str
        Off-states whose correlations with ``beta_MPH`` are compared.
    inf_cfg : dict
        Inference parameters (``n_boot``, ``ci_level``, ``random_state``).
    glmm_measures : sequence of str, optional
        Excluded exactly as in :func:`correlate_state`, so ``r_a``/``r_b``
        here are the same values reported in ``correlation_results.csv``.

    Returns
    -------
    dict
        Both correlations, their difference, ``r(beta_A, beta_B)``, the two
        analytic Z tests and the bootstrap CI / two-sided p of the difference.
    """
    col_a, col_b = f"beta_{state_a}", f"beta_{state_b}"
    sub = betas[~betas["measure"].isin(glmm_measures)]
    # Each state's own correlation drops only its own missing rows; demand the
    # SAME marker set for both so the compared r's equal the reported ones.
    set_a = set(sub.dropna(subset=["beta_mph", col_a])["measure"])
    set_b = set(sub.dropna(subset=["beta_mph", col_b])["measure"])
    assert set_a == set_b, (
        f"{state_a} vs {state_b}: marker sets differ "
        f"({sorted(set_a ^ set_b)}) — the paired comparison would not match "
        "the reported per-state correlations.")
    sub = sub.dropna(subset=["beta_mph", col_a, col_b])
    y = sub["beta_mph"].to_numpy(dtype=float)
    a = sub[col_a].to_numpy(dtype=float)
    b = sub[col_b].to_numpy(dtype=float)
    n = int(len(sub))

    r_a = _pearson_r(a, y)
    r_b = _pearson_r(b, y)
    r_ab = _pearson_r(a, b)
    steiger_z, steiger_p = _steiger_z(r_a, r_b, r_ab, n)
    meng_z, meng_p = _meng_z(r_a, r_b, r_ab, n)

    rng = np.random.default_rng(inf_cfg["random_state"])
    n_boot = int(inf_cfg["n_boot"])
    boot_diff = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_diff[i] = _pearson_r(a[idx], y[idx]) - _pearson_r(b[idx], y[idx])
    boot_diff = boot_diff[~np.isnan(boot_diff)]
    lo_q = (1.0 - inf_cfg["ci_level"]) / 2.0
    # Two-sided percentile-bootstrap p: how often the resampled difference
    # lands on the other side of zero, doubled (+1 correction, as perm p).
    tail = min(np.sum(boot_diff <= 0), np.sum(boot_diff >= 0))
    boot_p = float(min(1.0, 2.0 * (tail + 1) / (len(boot_diff) + 1)))

    return {
        "state_a": state_a,
        "state_b": state_b,
        "n_markers": n,
        "markers": ",".join(sub["measure"].tolist()),
        "r_a": float(r_a),
        "r_b": float(r_b),
        "r_diff": float(r_a - r_b),
        "r_ab": float(r_ab),
        "steiger_z": steiger_z,
        "steiger_p": steiger_p,
        "meng_z": meng_z,
        "meng_p": meng_p,
        "boot_diff_ci_low": float(np.percentile(boot_diff, 100 * lo_q)),
        "boot_diff_ci_high": float(np.percentile(boot_diff, 100 * (1.0 - lo_q))),
        "boot_p_two_sided": boot_p,
        "n_boot_valid": int(len(boot_diff)),
    }


# =============================================================================
# STEP 4 — FIGURES
# =============================================================================
def _savefig(fig, png_path: str, dpi: int) -> None:
    """Save a figure to both PNG and SVG (same basename)."""
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.splitext(png_path)[0] + ".svg", bbox_inches="tight")


def _exploratory_tag(fig, loc: str = "top-left") -> None:
    """Small corner tag marking the figure exploratory/post-hoc (§9).

    Kept out of the title so the title stays a short label, not a sentence;
    the tag is structural metadata, not prose commentary. ``loc="bottom-left"``
    is used by panel_all_states.png, whose top-left corner is now occupied by
    the modality/significance legend band.
    """
    x, y, va = (0.005, 0.995, "top") if loc == "top-left" else (0.005, 0.005, "bottom")
    fig.text(x, y, "exploratory", fontsize=EXPLORATORY_TAG_FONTSIZE, style="italic",
              color="#888888", ha="left", va=va)



def _marker_label(labels: Dict, meas: str) -> str:
    """Paper-ready display name for a marker — never a raw underscored string.

    Looks up ``config.yaml``'s ``marker_labels``; falls back to
    ``measure.replace("_", " ")`` (not the raw string) so an unmapped future
    marker still renders without an underscore.
    """
    return labels.get(meas, meas.replace("_", " "))


def _state_label(viz_cfg: Dict, state: str) -> str:
    """Paper-ready display name for a mental-state key (title case)."""
    return viz_cfg.get("state_labels", {}).get(state, state.replace("-", " ").title())


def _state_abbrev(state: str) -> str:
    """Project-canonical short mental-state abbreviation (``MENTAL_STATE_ABBREV``).

    Used by ``panel_all_states.png`` (Panel A scatter titles, Panel B mini-forest
    row labels) so the abbreviations match every other LMM/forest figure in the
    project instead of the full state name used elsewhere in this script (e.g.
    the standalone ``scatter_<state>.png`` / ``r_by_state_forest.png``, which
    keep full names since they are single-state, not a dense small-multiples grid).
    """
    return MENTAL_STATE_ABBREV.get(state, state.replace("-", " ").title())


def _segments_cross(p1: Tuple[float, float], p2: Tuple[float, float],
                    p3: Tuple[float, float], p4: Tuple[float, float]) -> bool:
    """True if open segment ``p1-p2`` properly intersects segment ``p3-p4``."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def _uncross_leaders(pxf: np.ndarray, pyf: np.ndarray,
                     lxf: np.ndarray, lyf: np.ndarray) -> None:
    """Swap label targets pairwise until no two leader lines cross (in place).

    ``dx``/``dy`` in :func:`_label_points_with_leaders` are chosen from each
    point's OWN quadrant, with no knowledge of neighbouring points — so two
    points that sit close together but straddle the panel midline (or get
    reordered by the deterministic index spread) can end up with leader
    lines aimed at each other's territory, i.e. visibly crossing. This is
    the standard fix for that class of layout (same idea as un-crossing
    connector lines in a slope chart): test every pair of point->label
    segments for a proper geometric intersection, and if they cross, swap
    which label target belongs to which point. Swapping strictly shortens
    the sum of the two segment lengths whenever they cross (triangle
    inequality), so repeated sweeps converge; ``n`` sweeps is a safe bound
    for the handful of labelled points these panels ever carry.
    """
    n = len(pxf)
    for _ in range(n):
        swapped = False
        for i in range(n):
            for j in range(i + 1, n):
                p1, p2 = (pxf[i], pyf[i]), (lxf[i], lyf[i])
                p3, p4 = (pxf[j], pyf[j]), (lxf[j], lyf[j])
                if _segments_cross(p1, p2, p3, p4):
                    lxf[i], lxf[j] = lxf[j], lxf[i]
                    lyf[i], lyf[j] = lyf[j], lyf[i]
                    swapped = True
        if not swapped:
            break


# 8 compass offsets around a point, as angles in degrees (0=east/right,
# counterclockwise). Order matters only for tie-breaking (first-encountered
# minimum wins): NE/N/E first because a label above-and-to-a-side of its
# point is the most natural reading position when several directions are
# equally open, before falling back to the sideways/downward candidates.
_LABEL_CANDIDATE_ANGLES_DEG: Tuple[float, ...] = (45, 90, 0, 135, 315, 180, 225, 270)


def _label_points_with_leaders(ax, px: np.ndarray, py: np.ndarray,
                               texts: Sequence[str], fontsize: float,
                               leader_lw: float = 0.4,
                               offset_frac: Tuple[float, float] = (0.09, 0.08),
                               pad: float = 0.07,
                               keepout_top_left: Tuple[float, float] = (0.0, 0.0),
                               obstacle_px: Optional[np.ndarray] = None,
                               obstacle_py: Optional[np.ndarray] = None) -> None:
    """Label each point with a short, interior-biased text + thin leader line.

    ``obstacle_px``/``obstacle_py`` (default: same as ``px``/``py``) are the
    FULL set of drawn points a label must steer clear of — pass this when
    only a subset of the drawn points get labelled (the small-multiples
    panel labels just the extreme markers, but every marker's dot is still
    on the axes). Without it, the crowding score below only knows about the
    handful of points being labelled and has no idea a dense unlabelled
    cluster sits nearby, so labels drift toward it instead of the panel's
    actually-empty edges — the labelled subset alone isn't the full picture
    of what a candidate position needs to avoid.

    For each point, 8 candidate label positions are tried — one per compass
    direction (:data:`_LABEL_CANDIDATE_ANGLES_DEG`) at a fixed small offset
    from the point — and the candidate that ends up FARTHEST from every
    other point and every already-placed label wins. This is the standard
    point-feature label-placement technique (discrete candidates + a
    crowding score), and it exists because two earlier, cheaper approaches
    both failed for the same underlying reason: neither one asks "which
    direction is actually open around THIS point," so neither could tell a
    genuinely empty quadrant from a merely unoccupied one.

    - Offsetting by which half of the WHOLE PANEL the point sat in (push
      right if in the left half, etc.) always points toward the panel
      centre regardless of what's nearby, so an off-centre cluster had every
      label dragged the same way and piled on top of each other.
    - Offsetting by inverse-square repulsion summed over every other point
      fixes that, but degenerates when a point has two dominant neighbours
      roughly on opposite sides of it (e.g. the bulk of the cloud on one
      side, a single close outlier on the other): the two repulsion terms
      partially cancel, and the weak resultant lands in a compromise
      direction — typically perpendicular to the true open side — rather
      than the empty quadrant a person would pick by eye.

    Points are placed in order of decreasing distance from the data
    centroid: an outlier has an unambiguous open side and should claim it
    before a point buried in a dense cluster has to fit into whatever
    directions remain. The crowding score is an inverse-square sum over
    OTHER points (weight 1) and over labels already placed earlier in this
    same pass (weight 1.5, since two labels overlapping reads worse than a
    label merely sitting near a bare point) — so later, more-constrained
    points route their labels around the space earlier ones already
    claimed. Placement is computed in AXES-FRACTION space
    (``ax.transLimits``), not data space, and each candidate is clamped to
    ``[pad, 1-pad]``: this guarantees every label anchor stays inside the
    panel regardless of axis range, instead of drifting past the spines the
    way a fixed data-space offset can.

    ``keepout_top_left`` reserves a ``(width, height)`` rectangle in the
    top-left corner (used for an in-axes title / stats block that isn't
    itself an annotated artist matplotlib's layout can route around): any
    candidate landing inside it is pushed below it instead.

    The crowding score only ever compares a candidate to FINAL point/label
    positions, so two labels can still occasionally end up aimed at each
    other's territory (e.g. after the top-left keepout nudge moves one of
    them). :func:`_uncross_leaders` runs right after, before the
    vertical-declutter pass below, and swaps any pair of crossing targets;
    it operates on straight point->label segments, so it must run before
    declutter nudges y (declutter is order-preserving, so it can't
    reintroduce a crossing the swap already removed).

    A second pass declutters the vertical stacking: candidate y-positions
    are sorted and pushed apart by a minimum gap derived from the font size
    and the axes' actual on-figure height, so labels stop overlapping when
    several points cluster at similar y — the failure mode the discrete
    placement alone cannot fully resolve. Shared by the standalone scatter
    and the small-multiples panel (same technique, different font/panel
    size/offset).
    """
    n = len(px)
    if n == 0:
        return
    if obstacle_px is None or obstacle_py is None:
        obstacle_px, obstacle_py = px, py
    fx, fy = offset_frac
    pxf_arr = np.empty(n)
    pyf_arr = np.empty(n)
    for i, (mx, my) in enumerate(zip(px, py)):
        pxf_arr[i], pyf_arr[i] = ax.transLimits.transform((mx, my))

    m = len(obstacle_px)
    oxf_arr = np.empty(m)
    oyf_arr = np.empty(m)
    for i, (mx, my) in enumerate(zip(obstacle_px, obstacle_py)):
        oxf_arr[i], oyf_arr[i] = ax.transLimits.transform((mx, my))

    ko_w, ko_h = keepout_top_left
    angles_rad = np.deg2rad(_LABEL_CANDIDATE_ANGLES_DEG)
    cand_dx = fx * np.cos(angles_rad)
    cand_dy = fy * np.sin(angles_rad)

    # Distance-from-crowd ordering uses the OBSTACLE cloud's centroid, not
    # just the labelled subset's: a labelled point's true "how much of an
    # outlier am I" is relative to everything on the axes, the same thing
    # the crowding score below measures it against.
    centroid_x, centroid_y = float(np.mean(oxf_arr)), float(np.mean(oyf_arr))
    dist_from_centroid = np.hypot(pxf_arr - centroid_x, pyf_arr - centroid_y)
    order = np.argsort(-dist_from_centroid)

    lxf_arr = np.empty(n)
    lyf_arr = np.empty(n)
    placed_x: List[float] = []
    placed_y: List[float] = []
    for i in order:
        # Exclude the point's own entry from its obstacle set (by coordinate
        # match, since the obstacle array isn't index-aligned with px/py):
        # otherwise every candidate carries a baseline "distance back to my
        # own point" cost that varies slightly by angle purely from the
        # offset ellipse's geometry (fx != fy), which would bias the choice
        # toward whichever axis is longer — a fake signal, not real crowding.
        is_self = (np.abs(oxf_arr - pxf_arr[i]) < 1e-9) & (np.abs(oyf_arr - pyf_arr[i]) < 1e-9)
        ox_others = oxf_arr[~is_self]
        oy_others = oyf_arr[~is_self]

        best_cost = np.inf
        best_lx, best_ly = pxf_arr[i], pyf_arr[i]
        for cdx, cdy in zip(cand_dx, cand_dy):
            lx = float(np.clip(pxf_arr[i] + cdx, pad, 1 - pad))
            ly = float(np.clip(pyf_arr[i] + cdy, pad, 1 - pad))
            if ko_w and lx < ko_w and ly > 1 - ko_h:
                ly = 1 - ko_h - 0.02
            cost = 0.0
            for ox, oy in zip(ox_others, oy_others):
                cost += 1.0 / ((lx - ox) ** 2 + (ly - oy) ** 2 + 1e-6)
            for plx, ply in zip(placed_x, placed_y):
                cost += 1.5 / ((lx - plx) ** 2 + (ly - ply) ** 2 + 1e-6)
            if cost < best_cost:
                best_cost, best_lx, best_ly = cost, lx, ly
        lxf_arr[i] = best_lx
        lyf_arr[i] = best_ly
        placed_x.append(best_lx)
        placed_y.append(best_ly)

    if n > 1:
        _uncross_leaders(pxf_arr, pyf_arr, lxf_arr, lyf_arr)

    # ha follows the final (post-uncross) x position, not the raw radial
    # direction: a point near the edge whose outward radial direction gets
    # clamped back to the pad boundary must still grow the text inward from
    # there, or it overflows past the spine despite the anchor itself being
    # in-bounds.
    ha_list = ["left" if lx < 0.5 else "right" for lx in lxf_arr]

    if n > 1:
        fig_h_in = ax.figure.get_size_inches()[1]
        panel_h_in = max(fig_h_in * ax.get_position().height, 0.5)
        dy_min = (fontsize * 1.7 / 72.0) / panel_h_in
        order = np.argsort(lyf_arr)
        ys = lyf_arr[order].copy()
        for k in range(1, n):
            if ys[k] - ys[k - 1] < dy_min:
                ys[k] = ys[k - 1] + dy_min
        excess = ys[-1] - (1 - pad)
        if excess > 0:
            ys -= excess
        if ys[0] < pad:
            ys[0] = pad
            for k in range(1, n):
                ys[k] = max(ys[k], ys[k - 1] + dy_min)
        lyf_arr[order] = ys

    for i, text in enumerate(texts):
        ax.annotate(
            text, xy=(px[i], py[i]), xycoords="data",
            xytext=(lxf_arr[i], lyf_arr[i]), textcoords="axes fraction",
            fontsize=fontsize, color="#333333", ha=ha_list[i], va="center",
            zorder=4,
            arrowprops=dict(arrowstyle="-", lw=leader_lw, color="#B0B0B0",
                            shrinkA=0, shrinkB=2),
        )


def _shade_reversal_quadrants(ax, color: str, alpha: float) -> None:
    """Shade the two opposite-sign (reversal) quadrants: top-left & bottom-right.

    These are the quadrants where β_MPH and β_state have opposite signs — i.e.
    where methylphenidate pushes a marker opposite to how mind-wandering does.
    Drawn behind the data (``zorder=0``); axis limits are preserved.
    """
    from matplotlib.patches import Rectangle
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xz = min(max(0.0, x0), x1)          # 0 clamped into [x0, x1]
    yz = min(max(0.0, y0), y1)
    # top-left: x in [x0, xz], y in [yz, y1]
    ax.add_patch(Rectangle((x0, yz), xz - x0, y1 - yz, facecolor=color,
                           alpha=alpha, edgecolor="none", zorder=0))
    # bottom-right: x in [xz, x1], y in [y0, yz]
    ax.add_patch(Rectangle((xz, y0), x1 - xz, yz - y0, facecolor=color,
                           alpha=alpha, edgecolor="none", zorder=0))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def plot_scatter(
    betas: pd.DataFrame,
    state: str,
    result: Dict,
    viz_cfg: Dict,
    labels: Dict,
    out_path: str,
    glmm_measures: Sequence[str] = (),
) -> None:
    """Scatter of ``beta_MPH`` vs ``beta_<state>`` with the OLS reversal line.

    Points are coloured by modality (the MPH=solid/Placebo=hatch convention does
    not apply — both axes are betas, not treatment conditions).

    Parameters
    ----------
    glmm_measures : sequence of str, optional
        Measures (``config.yaml``'s ``glmm_measures``) whose beta_mph/
        beta_<state> is a GLMM t-value, not a SD-unit beta (module
        docstring). Excluded from the axis range, the OLS line, and the
        r/ρ/n annotation (all already computed that way in ``result`` by
        :func:`correlate_state`) — drawn separately with a distinct marker
        (:func:`_draw_sig_scatter`), pinned to the axis edge if off-scale,
        for qualitative reference only.
    """
    sub = betas.dropna(subset=["beta_mph", f"beta_{state}"]).copy()
    core = sub[~sub["measure"].isin(glmm_measures)]
    palette = viz_cfg["modality_palette"]
    size = viz_cfg["point_size"]

    fig, ax = plt.subplots(figsize=SCATTER_FIGSIZE_IN)
    ax.axhline(0, color="#999999", lw=0.8, zorder=0)
    ax.axvline(0, color="#999999", lw=0.8, zorder=0)

    axis_cap = _sd_unit_axis_cap(betas, [state], glmm_measures)
    _draw_sig_scatter(ax, sub, state, palette, size,
                      glmm_measures=glmm_measures, axis_cap=axis_cap, labels=labels)
    ax.set_xlim(*axis_cap[0])
    ax.set_ylim(*axis_cap[1])

    # Only the SD-unit markers get a name-leader label: glmm_measures rows
    # are labelled inline (next to their pinned marker) by
    # _draw_sig_scatter above instead — their true position may sit outside
    # this axis, so the leader-line placer must never see it.
    px = core[f"beta_{state}"].to_numpy(dtype=float)
    py = core["beta_mph"].to_numpy(dtype=float)
    texts = [_marker_label(labels, m) for m in core["measure"].tolist()]
    _label_points_with_leaders(ax, px, py, texts, fontsize=SCATTER_LABEL_FONTSIZE,
                               keepout_top_left=SCATTER_LABEL_KEEPOUT)

    xs = np.linspace(*axis_cap[0], 100)
    ax.plot(xs, result["ols_slope"] * xs + result["ols_intercept"],
            color="#222222", lw=1.6, ls="--", zorder=2,
            label=f"OLS slope={result['ols_slope']:.2f}")

    # Two legends: modality (colour) and significance (fill style).
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    mod_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=8,
               markerfacecolor=palette.get(m, "#444444"),
               markeredgecolor="white", label=m)
        for m in sorted(sub["modality"].unique())
    ]
    mod_handles.append(Line2D([0], [0], color="#222222", lw=1.6, ls="--",
                              label=f"OLS slope={result['ols_slope']:.2f}"))
    sig_handles = [
        Patch(facecolor="#555555", edgecolor="white", label="both effects sig."),
        Patch(facecolor="none", edgecolor="#555555", hatch="////",
              label="one effect sig."),
        Patch(facecolor="none", edgecolor="#555555", label="neither sig."),
    ]
    if result.get("n_markers_excluded_glmm", 0):
        sig_handles.append(Line2D(
            [0], [0], marker=GLMM_MARKER_SHAPE, linestyle="none", markersize=8,
            markerfacecolor="none", markeredgecolor="#555555",
            label="GLMM t-value (excl. from r; pinned if off-scale)",
        ))
    leg1 = ax.legend(handles=mod_handles, fontsize=SCATTER_LEGEND_FONTSIZE,
                     loc="upper right", frameon=False, title="modality")
    leg1.get_title().set_fontsize(SCATTER_LEGEND_FONTSIZE)
    ax.add_artist(leg1)
    ax.legend(handles=sig_handles, fontsize=SCATTER_LEGEND_FONTSIZE, loc="lower left",
              frameon=False, title="significance (corrected)")

    tail = result["perm_tail"]
    state_disp = _state_label(viz_cfg, state)
    ax.set_xlabel(f"MW effect  βstate ({state_disp} vs On-task)  [SD units]")
    ax.set_ylabel("MPH effect  βMPH (vs Placebo)  [SD units]")
    ax.set_title(state_disp, fontsize=SCATTER_TITLE_FONTSIZE, fontweight="bold")
    n_excl = result.get("n_markers_excluded_glmm", 0)
    n_note = f"n={result['n_markers']}" + (f" (+{n_excl} GLMM excl.)" if n_excl else "")
    ax.text(
        0.03, 0.97,
        f"r={result['pearson_r']:.2f} "
        f"[{result['pearson_r_ci_low']:.2f}, {result['pearson_r_ci_high']:.2f}]\n"
        f"perm p={result['pearson_p_perm']:.3f} ({tail})\n"
        f"ρ={result['spearman_rho']:.2f}   {n_note}",
        transform=ax.transAxes, fontsize=SCATTER_CORR_FONTSIZE, color="#333333",
        ha="left", va="top", zorder=5,
    )
    _shade_reversal_quadrants(ax, viz_cfg["quadrant_highlight"],
                              viz_cfg["quadrant_alpha"])
    _exploratory_tag(fig)
    fig.tight_layout()
    _savefig(fig, out_path, viz_cfg["figure_dpi"])
    plt.close(fig)


def _sig_symbol(p: float) -> str:
    """Project-canonical significance symbol (matches get_significance_symbol)."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def plot_r_forest(
    results: List[Dict],
    primary: str,
    viz_cfg: Dict,
    alpha: float,
    out_path: str,
) -> None:
    """Forest of per-off-state Pearson r (bootstrap CI), project forest style.

    Rows follow the project-canonical mental-state order (``forest_state_order``,
    y-axis inverted so the first state is on top), coloured with the project's
    per-state palette. CI/marker styling mirrors the canonical LMM forests:
    significant rows (permutation p < alpha) get a solid line + filled diamond
    with CI end-caps; non-significant rows get a dashed, faded line + hollow
    diamond. A coloured ● significance dot sits to the left of each state label
    (grey ``#dddddd`` when non-significant) per the project-wide rule.

    Each row's Pearson r is computed across the SD-unit markers only for
    that state (:func:`correlate_state`'s ``glmm_measures`` exclusion — no
    marker-level points are drawn here, see :func:`plot_scatter` for those),
    so there is no scale caveat to encode in this figure.
    """
    palette = viz_cfg["state_palette"]
    ps = viz_cfg["forest_point_size"]
    lw = viz_cfg["forest_line_width"]
    res_by_state = {r["state"]: r for r in results}
    order = [s for s in viz_cfg["forest_state_order"] if s in res_by_state]
    y_pos = list(range(len(order)))

    from matplotlib.transforms import blended_transform_factory
    fig, ax = plt.subplots(figsize=(FOREST_FIG_WIDTH_IN,
                                    FOREST_ROW_HEIGHT_IN * len(order)
                                    + FOREST_FIG_BASE_HEIGHT_IN))
    trans = blended_transform_factory(ax.transAxes, ax.transData)

    # Null-effect reference line (project style: dashed grey).
    ax.axvline(0, color="#666666", lw=1.2, ls="--", alpha=0.6, zorder=1)

    for y, state in zip(y_pos, order):
        res = res_by_state[state]
        color = palette.get(state, "#555555")
        lo, hi, r = (res["pearson_r_ci_low"], res["pearson_r_ci_high"],
                     res["pearson_r"])
        p = res["pearson_p_perm"]
        is_sig = p < alpha
        a = 1.0 if is_sig else 0.30
        ls = "-" if is_sig else "--"

        ax.plot([lo, hi], [y, y], color=color, lw=lw, ls=ls, alpha=a, zorder=2)
        for xc in (lo, hi):                       # CI end-caps
            ax.vlines(xc, y - 0.11, y + 0.11, colors=color, lw=lw * 0.8,
                      alpha=a, zorder=3)
        if is_sig:
            ax.scatter(r, y, color=color, s=ps, marker="D", zorder=4,
                       edgecolors="white", linewidths=1.4)
        else:
            ax.scatter(r, y, facecolors="none", edgecolors=color, s=ps * 0.78,
                       marker="D", linewidths=1.6, alpha=max(a, 0.55), zorder=4)

        # ● significance dot + state label to the LEFT (project-wide rule).
        ax.text(-0.28, y, "●", transform=trans, ha="right", va="center",
                fontsize=FOREST_SIG_DOT_FONTSIZE,
                color=color if is_sig else "#dddddd", clip_on=False)
        ax.text(-0.25, y, _state_label(viz_cfg, state), transform=trans, ha="left",
                va="center", fontsize=FOREST_STATE_LABEL_FONTSIZE, color="#222222",
                clip_on=False)
        # Significance stars (from permutation p) at the right margin.
        ax.text(1.02, y, _sig_symbol(p), transform=trans, ha="left",
                va="center",
                fontsize=FOREST_SIG_STAR_FONTSIZE_SIG if is_sig
                else FOREST_SIG_STAR_FONTSIZE_NS,
                fontweight="bold" if is_sig else "normal",
                color=color if is_sig else "#999999", clip_on=False)
        ax.text(1.13, y, f"n={res['n_markers']}", transform=trans, ha="left",
                va="center", fontsize=FOREST_N_LABEL_FONTSIZE, color="#777777",
                clip_on=False)

    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.invert_yaxis()
    ax.tick_params(axis="y", left=False, labelleft=False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_xlabel("Pearson r   (βMPH vs βstate across markers)",
                 fontsize=FOREST_AXIS_LABEL_FONTSIZE)
    ax.set_title("MPH ↔ MW reversal by off-state", fontsize=FOREST_TITLE_FONTSIZE,
                 fontweight="bold", pad=6)
    _exploratory_tag(fig)
    fig.subplots_adjust(left=0.30, right=0.88)
    _savefig(fig, out_path, viz_cfg["figure_dpi"])
    plt.close(fig)


def _draw_mini_forest(
    ax,
    results: List[Dict],
    viz_cfg: Dict,
    alpha: float,
) -> None:
    """Compact per-state Pearson-r forest, embedded as panel_all_states.png's
    6th grid cell (Panel B) instead of the empty legend cell it used to be.

    Same significance encoding as :func:`plot_r_forest` (solid line + filled
    diamond when permutation p < alpha, dashed + hollow otherwise) so the two
    figures read as one visual language; sizing is scaled down
    (``PANEL_FOREST_POINT_SCALE``/``PANEL_FOREST_LINE_SCALE``) to fit one
    panel cell rather than a dedicated full-width figure. Every element
    (lines, state names, significance stars) is placed inside this axes'
    OWN data range — nothing relies on the figure's outer bbox to absorb
    overflow, so the cell stays self-contained like every other panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes (the 6th cell of the panel_all_states grid) — must NOT
        share x/y with the beta scatter panels, since r lives on its own scale.
    results : list of dict
        Per-state correlation results (from :func:`correlate_state`).
    viz_cfg : dict
        Visualization parameters (``state_palette``, ``forest_state_order``,
        ``forest_point_size``, ``forest_line_width``).
    alpha : float
        Corrected-significance threshold on the permutation p-value.
    """
    palette = viz_cfg["state_palette"]
    ps = viz_cfg["forest_point_size"] * PANEL_FOREST_POINT_SCALE
    lw = viz_cfg["forest_line_width"] * PANEL_FOREST_LINE_SCALE
    res_by_state = {r["state"]: r for r in results}
    order = [s for s in viz_cfg["forest_state_order"] if s in res_by_state]
    y_pos = list(range(len(order)))

    # Every off-state's CI sits entirely left of 0 (that's the hypothesis
    # being tested), so the positive side of the axis is always empty of
    # data — widen the view into it on purpose and use it as an in-bounds
    # label gutter for the state name, instead of drawing text outside the
    # axes (which spilled into the neighbouring panel with this figure's
    # near-zero inter-panel spacing).
    x_min = min(res_by_state[s]["pearson_r_ci_low"] for s in order)
    x_left = x_min * (1 + PANEL_FOREST_XPAD_LEFT_FRAC)
    x_right = abs(x_min) * PANEL_FOREST_XPAD_RIGHT_FRAC
    label_x = abs(x_min) * PANEL_FOREST_LABEL_X_FRAC

    ax.axvline(0, color="#999999", lw=1.0, ls="--", alpha=0.6, zorder=1)
    for y, state in zip(y_pos, order):
        res = res_by_state[state]
        color = palette.get(state, "#555555")
        lo, hi, r = (res["pearson_r_ci_low"], res["pearson_r_ci_high"],
                     res["pearson_r"])
        p = res["pearson_p_perm"]
        is_sig = p < alpha
        a = 1.0 if is_sig else 0.30
        ls = "-" if is_sig else "--"

        ax.plot([lo, hi], [y, y], color=color, lw=lw, ls=ls, alpha=a, zorder=2)
        for xc in (lo, hi):
            ax.vlines(xc, y - 0.14, y + 0.14, colors=color, lw=lw * 0.8,
                      alpha=a, zorder=3)
        if is_sig:
            ax.scatter(r, y, color=color, s=ps, marker="D", zorder=4,
                       edgecolors="white", linewidths=1.2)
        else:
            ax.scatter(r, y, facecolors="none", edgecolors=color, s=ps * 0.78,
                       marker="D", linewidths=1.4, alpha=max(a, 0.55), zorder=4)

        # Significance star directly above its own line/point (data coords),
        # not in a side column — reads as "attached to this row" at a glance.
        ax.text(r, y - PANEL_FOREST_STAR_YOFF, _sig_symbol(p), ha="center",
                va="bottom", fontsize=PANEL_TICK_LABELSIZE,
                fontweight="bold" if is_sig else "normal",
                color=color if is_sig else "#999999", zorder=5)

        # State name in the reserved positive-side gutter (data coords, so it
        # is bounded by x_right same as everything else in this axes).
        # Abbreviated + its own larger font (PANEL_FOREST_STATE_LABEL_FONTSIZE)
        # per feedback, instead of sharing the numeric-tick font size.
        ax.text(label_x, y, _state_abbrev(state), ha="left",
                va="center", fontsize=PANEL_FOREST_STATE_LABEL_FONTSIZE,
                fontweight="bold", color=color, zorder=5)

    ax.set_yticks([])
    ax.set_xlim(x_left, x_right)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.invert_yaxis()
    # Explicit ticks stop at 0: the positive side is the label gutter, not
    # part of the plotted scale, so it gets no gridlines/ticks of its own.
    ax.set_xticks(np.arange(np.floor(x_left / 0.2) * 0.2, 1e-9, 0.2))
    ax.tick_params(axis="x", labelsize=PANEL_TICK_LABELSIZE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.2, zorder=0)
    ax.set_xlabel("Pearson r  (βMPH vs βstate)", fontsize=PANEL_AXIS_LABEL_FONTSIZE)
    ax.text(0.04, 0.975, "MPH ↔ MW reversal", transform=ax.transAxes,
            fontsize=PANEL_TITLE_FONTSIZE * 0.62, fontweight="bold",
            color="#222222", ha="left", va="top", zorder=5)


def _sd_unit_axis_cap(
    betas: pd.DataFrame,
    states: Sequence[str],
    glmm_measures: Sequence[str],
    margin_x_frac: float = GLMM_AXIS_MARGIN_FRAC,
    margin_y_frac: float = GLMM_AXIS_MARGIN_FRAC,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Shared x/y axis range spanning ONLY the SD-unit (non-GLMM) markers.

    Unioned across every state in ``states`` so a figure sharing axes across
    states (``plot_state_panel``) gets one consistent range; called with a
    single-element ``states`` for a standalone per-state scatter
    (``plot_scatter``). The origin (0, 0) is always included, since every
    caller draws reference lines there.

    Parameters
    ----------
    betas : pandas.DataFrame
        Standardised betas table.
    states : sequence of str
        Off-state(s) to union over.
    glmm_measures : sequence of str
        Measures to EXCLUDE from the range (their t-value magnitude is not
        on the SD-unit scale — see module docstring).
    margin_x_frac, margin_y_frac : float, default GLMM_AXIS_MARGIN_FRAC
        Padding added each side, as a fraction of the SD-unit data's span.
        ``plot_state_panel`` passes its own already-tuned ``PANEL_MARGIN_X``/
        ``PANEL_MARGIN_Y`` here instead of the default, so this cap replaces
        (not just supplements) that figure's previous ``ax.margins()`` call.

    Returns
    -------
    (xlim, ylim) : tuple of (float, float)
        Axis limits to pass to ``ax.set_xlim``/``ax.set_ylim``.
    """
    all_x, all_y = [0.0], [0.0]
    for state in states:
        sub = betas.dropna(subset=["beta_mph", f"beta_{state}"])
        core = sub[~sub["measure"].isin(glmm_measures)]
        all_x.extend(core[f"beta_{state}"].to_numpy(dtype=float).tolist())
        all_y.extend(core["beta_mph"].to_numpy(dtype=float).tolist())
    x, y = np.array(all_x), np.array(all_y)
    x_span = (x.max() - x.min()) or 1.0
    y_span = (y.max() - y.min()) or 1.0
    xlim = (float(x.min() - margin_x_frac * x_span), float(x.max() + margin_x_frac * x_span))
    ylim = (float(y.min() - margin_y_frac * y_span), float(y.max() + margin_y_frac * y_span))
    return xlim, ylim


def _draw_sig_scatter(ax, sub: pd.DataFrame, state: str, palette: Dict,
                      size: float, glmm_measures: Sequence[str] = (),
                      axis_cap: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
                      labels: Optional[Dict] = None) -> None:
    """Draw the significance-encoded scatter into ``ax`` (shared by both figures).

    Fill encodes how many of the marker's two winning-model additive effects
    (β_MPH, β_state) are significant after correction: 2 → filled, 1 →
    hatched, 0 → hollow.

    Parameters
    ----------
    glmm_measures : sequence of str, optional
        Measures whose beta_mph/beta_<state> here is a GLMM t-value, not a
        SD-unit beta (module docstring; ``config.yaml``'s ``glmm_measures``).
        Drawn with a distinct marker (``GLMM_MARKER_SHAPE``) and, if
        ``axis_cap`` is given, pinned to the nearest edge of that range
        instead of their true (off-scale) position — their true value is
        never altered anywhere else (betas_long.csv, the correlation
        statistics), only this plotted position.
    axis_cap : ((float, float), (float, float)), optional
        ``(xlim, ylim)`` from :func:`_sd_unit_axis_cap` — where to pin a
        ``glmm_measures`` point that falls outside this range. Required if
        ``glmm_measures`` is non-empty and any such row is present.
    labels : dict, optional
        ``measure -> display name`` for a small name label next to each
        pinned ``glmm_measures`` point (``config.yaml``'s ``marker_labels``).
    """
    sub = sub.copy()
    sub["sig_level"] = sub["sig_mph"].astype(int) + sub[f"sig_{state}"].astype(int)
    is_glmm = sub["measure"].isin(glmm_measures)
    core, excluded = sub[~is_glmm], sub[is_glmm]

    for modality, g in core.groupby("modality"):
        color = palette.get(modality, "#444444")
        both = g[g["sig_level"] == 2]
        one = g[g["sig_level"] == 1]
        none = g[g["sig_level"] == 0]
        ax.scatter(both[f"beta_{state}"], both["beta_mph"], s=size,
                   facecolors=color, edgecolors="white", linewidths=0.6, zorder=3)
        ax.scatter(one[f"beta_{state}"], one["beta_mph"], s=size,
                   facecolors="none", edgecolors=color, linewidths=1.2,
                   hatch="////", zorder=3)
        ax.scatter(none[f"beta_{state}"], none["beta_mph"], s=size,
                   facecolors="none", edgecolors=color, linewidths=1.2, zorder=3)

    if len(excluded) and axis_cap is not None:
        (x_lo, x_hi), (y_lo, y_hi) = axis_cap
        glmm_size = size * GLMM_MARKER_SIZE_SCALE
        for _, row in excluded.iterrows():
            color = palette.get(row["modality"], "#444444")
            x_true = float(row[f"beta_{state}"])
            y_true = float(row["beta_mph"])
            x_plot = float(np.clip(x_true, x_lo, x_hi))
            y_plot = float(np.clip(y_true, y_lo, y_hi))
            style = dict(marker=GLMM_MARKER_SHAPE, s=glmm_size, linewidths=1.3, zorder=4)
            sig = row["sig_level"]
            if sig == 2:
                ax.scatter([x_plot], [y_plot], facecolors=color, edgecolors="black", **style)
            elif sig == 1:
                ax.scatter([x_plot], [y_plot], facecolors="none", edgecolors=color,
                           hatch="////", **style)
            else:
                ax.scatter([x_plot], [y_plot], facecolors="none", edgecolors=color, **style)
            if labels is not None:
                ax.annotate(
                    _marker_label(labels, row["measure"]), (x_plot, y_plot),
                    fontsize=GLMM_ANNOT_FONTSIZE, color="#333333", ha="center",
                    va="bottom" if y_plot >= 0 else "top",
                    xytext=(0, 5 if y_plot >= 0 else -5), textcoords="offset points",
                    zorder=5, clip_on=False,
                )


def plot_state_panel(
    betas: pd.DataFrame,
    results: List[Dict],
    states: List[str],
    primary: str,
    viz_cfg: Dict,
    labels: Dict,
    alpha: float,
    out_path: str,
    show_marker_labels: bool = PANEL_SHOW_MARKER_LABELS_DEFAULT,
    glmm_measures: Sequence[str] = (),
    ncols: int = PANEL_NCOLS,
    cell_size_in: Tuple[float, float] = (PANEL_WIDTH_IN, PANEL_HEIGHT_IN),
    fig_rect: Tuple[float, float, float, float] = PANEL_FIG_RECT,
    legend_anchors_y: Tuple[float, float] = (PANEL_LEGEND_ANCHOR_Y1, PANEL_LEGEND_ANCHOR_Y2),
    skip_xlabel_above_forest: bool = False,
) -> None:
    """Small-multiples panel: one β_MPH-vs-β_state scatter per off-state.

    All state panels share x and y axes so the OLS reversal slopes are
    directly comparable by eye (Panel A). The two opposite-sign (reversal)
    quadrants are shaded. Every extreme marker is labelled (same
    radial-leader-line technique as the standalone scatter, at a smaller font
    to fit the panel). The 6th grid cell holds a compact per-state Pearson-r
    forest (Panel B, same data/encoding as ``r_by_state_forest.png``) instead
    of standing empty; the modality/significance legends that used to live in
    that cell now sit in a horizontal band above the whole grid.

    Parameters
    ----------
    betas : pandas.DataFrame
        Standardised betas table.
    results : list of dict
        Per-state correlation results (from :func:`correlate_state`).
    states : list of str
        Off-states, in display order.
    primary : str
        Primary directional off-state (kept for API symmetry; not emphasised).
    viz_cfg : dict
        Visualization parameters.
    labels : dict
        Optional ``{measure: display_label}`` for the per-marker annotations.
    alpha : float
        Corrected-significance threshold, passed through to the Panel B
        mini-forest (same value used for ``r_by_state_forest.png``).
    out_path : str
        PNG output path (an SVG twin is written alongside).
    show_marker_labels : bool, default True
        Whether to draw the per-marker name annotations (leader-line labels)
        on the 5 state scatters. ``config.yaml``'s
        ``visualization.panel_show_marker_labels`` controls this — set it to
        ``false`` for a bare-points variant of the figure without editing
        code. The points themselves (and their significance encoding) are
        always drawn regardless of this flag; only the name text + leader
        lines are suppressed.
    glmm_measures : sequence of str, optional
        Measures (config.yaml's ``glmm_measures``) whose beta_mph/
        beta_<state> is a GLMM t-value, not a SD-unit beta (module
        docstring). Excluded from the shared axis range and the per-marker
        name-leader labelling; drawn separately with a distinct marker,
        pinned to the axis edge if off-scale (:func:`_draw_sig_scatter`).
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # ncols / cell_size_in / fig_rect / legend_anchors_y default to the
    # portrait 2-column layout; the slide variant (panel_all_states_wide)
    # passes a 3-column, landscape-cell layout through the same code path so
    # it is a real figure, not a hand-rearranged one.
    palette = viz_cfg["modality_palette"]
    state_palette = viz_cfg["state_palette"]
    res_by_state = {r["state"]: r for r in results}
    size = PANEL_POINT_SIZE_FACTOR * viz_cfg["point_size"]
    axis_cap = _sd_unit_axis_cap(betas, states, glmm_measures,
                                 margin_x_frac=PANEL_MARGIN_X,
                                 margin_y_frac=PANEL_MARGIN_Y)

    n_panels = len(states)
    nrows = int(np.ceil((n_panels + 1) / ncols))   # +1 cell for the mini-forest
    # Portrait cells (taller than wide) via equal width/height per cell —
    # NOT via ax.set_box_aspect, which fights tight_layout's spacing
    # computation and produces overlapping labels. sharex/sharey is applied
    # manually below, only across the state-scatter axes: the 6th cell holds
    # the mini-forest (Panel B), whose x/y scale is Pearson r, not beta — it
    # must NOT be forced onto the scatters' shared beta range.
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(cell_size_in[0] * ncols, cell_size_in[1] * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[1:n_panels]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])

    # Per-panel axis labels on the edge panels (bottom of each column for x, left
    # column for y) — placed on the axes themselves so they always render.
    # Default (paper figure): the last scatter of each column carries the x
    # label. Slide variant (skip_xlabel_above_forest): a scatter with the
    # mini-forest cell directly below it carries none.
    if skip_xlabel_above_forest:
        xlabel_idx = {i for i in range(n_panels) if i + ncols > n_panels}
    else:
        xlabel_idx = {i % ncols: i for i in range(n_panels)}.values()
    ylabel_idx = {i for i in range(n_panels) if i % ncols == 0}

    # Point labels go in a SECOND pass, after every panel's data is drawn
    # and axes[0]'s limits are set from axis_cap (below): clamping labels
    # inside the panel during the first pass would clamp against a not-yet-
    # final range. Stash the per-panel inputs here.
    label_inputs = []

    for i, (ax, state) in enumerate(zip(axes, states)):
        res = res_by_state[state]
        sub = betas.dropna(subset=["beta_mph", f"beta_{state}"]).copy()
        ax.axhline(0, color="#BBBBBB", lw=0.7, zorder=0)
        ax.axvline(0, color="#BBBBBB", lw=0.7, zorder=0)
        _draw_sig_scatter(ax, sub, state, palette, size, glmm_measures=glmm_measures,
                          axis_cap=axis_cap, labels=labels if show_marker_labels else None)

        xs = np.linspace(*axis_cap[0], 50)
        ax.plot(xs, res["ols_slope"] * xs + res["ols_intercept"],
               color=PANEL_OLS_COLOR, lw=PANEL_OLS_LINEWIDTH, ls="--", zorder=2)

        # SD-unit rows only: glmm_measures rows are labelled inline (next to
        # their pinned marker) by _draw_sig_scatter above instead, and their
        # true position may sit outside this shared axis, so the leader-line
        # placer below must never see it.
        core = sub[~sub["measure"].isin(glmm_measures)]
        # Label only markers extreme on at least one axis (OR) — the ones
        # packed near the origin on both axes are what collided; the
        # standalone scatter_<state>.png still labels every marker.
        thr = viz_cfg["panel_label_threshold"]
        ext = core[(core[f"beta_{state}"].abs() > thr) | (core["beta_mph"].abs() > thr)]
        px = ext[f"beta_{state}"].to_numpy(dtype=float)
        py = ext["beta_mph"].to_numpy(dtype=float)
        texts = [_marker_label(labels, m) for m in ext["measure"].tolist()]
        # Obstacles for label placement = every drawn SD-unit point (incl.
        # the unlabelled ones near the origin), not just the labelled subset
        # — otherwise labels don't know that dense cluster is there and
        # drift toward it instead of the panel's genuinely empty edges.
        obs_px = core[f"beta_{state}"].to_numpy(dtype=float)
        obs_py = core["beta_mph"].to_numpy(dtype=float)
        label_inputs.append((ax, px, py, texts, obs_px, obs_py))

        if i in xlabel_idx:
            ax.set_xlabel("MW effect: β (vs On-task)", fontsize=PANEL_AXIS_LABEL_FONTSIZE)
        # No per-panel y-axis title: rotated 90°, this string is ~3.5in tall
        # at 10pt — taller than a single panel row, so it always overflowed
        # into the row below regardless of padding. One shared label for the
        # whole left column (below) fixes this the same way the
        # shared-tick-label rule above does, just for the axis title.

        # Title drawn INSIDE the axes (not via ax.set_title, which reserves
        # space above the axes box): with hspace=0 the panels touch, so an
        # above-the-box title would render over the panel sitting above it.
        # Abbreviated (_state_abbrev) + larger font per feedback: matches the
        # abbreviation now used in the Panel B mini-forest, and a short token
        # can run bigger than a full word ("Spontaneous") without needing a
        # wider PANEL_LABEL_KEEPOUT.
        ax.text(0.04, 0.975, _state_abbrev(state), transform=ax.transAxes,
                fontsize=PANEL_TITLE_FONTSIZE, fontweight="bold",
                color=state_palette.get(state, "#222222"),
                ha="left", va="top", zorder=5)
        # Correlation annotation, opposite corner from the title.
        ax.text(
            0.96, 0.975, f"r={res['pearson_r']:+.2f}\np={res['pearson_p_perm']:.3f}",
            transform=ax.transAxes, fontsize=PANEL_CORR_FONTSIZE, fontweight="bold",
            color="#333333", ha="right", va="top", zorder=5,
        )

    # Shared view range (once — sharex/sharey propagates it to every panel):
    # axis_cap (computed above from the SD-unit rows only, with the same
    # PANEL_MARGIN_X/Y padding this used to get from ax.margins()) replaces
    # autoscale entirely, so a glmm_measures row's true off-scale value can
    # never stretch this range — the exact "log-odds/t-values rompen todos
    # los plots" bug (config.yaml's glmm_measures comment) this fixes.
    axes[0].set_xlim(*axis_cap[0])
    axes[0].set_ylim(*axis_cap[1])
    # No separate OLS-line-stretch pass needed: each panel's line (above)
    # was already drawn spanning axis_cap[0] directly, the same final range
    # just re-applied here — unlike the old ax.margins()/autoscale_view()
    # approach, axis_cap is known before the loop runs, so there is nothing
    # left to stretch afterward.

    # Second pass (axes now settled from sharex/sharey): shade the reversal
    # quadrants and fix tick-label sharing.
    for i, ax in enumerate(axes[:n_panels]):
        ax.tick_params(axis="both", labelsize=PANEL_TICK_LABELSIZE)
        # sharex/sharey hides tick labels based on raw grid position, which
        # wrongly hides the panel sitting above the (blank) legend cell —
        # re-enable only the panels that are the true bottom/left edge of
        # their column/row (xlabel_idx/ylabel_idx below), not every panel.
        if i in xlabel_idx:
            ax.xaxis.set_tick_params(labelbottom=True)
        if i in ylabel_idx:
            ax.yaxis.set_tick_params(labelleft=True)
        _shade_reversal_quadrants(ax, viz_cfg["quadrant_highlight"],
                                  viz_cfg["quadrant_alpha"])

    # Third pass: place point labels now that sharex/sharey limits are final
    # — much larger than before, and clamped inside each panel's own bounds
    # via the interior-biased placement in _label_points_with_leaders. Gated
    # by show_marker_labels: the points/significance encoding are drawn
    # regardless (first pass, above), only the name text + leader lines are
    # optional, so a "bare points" variant is a config flag, not a code edit.
    if show_marker_labels:
        for ax, px, py, texts, obs_px, obs_py in label_inputs:
            _label_points_with_leaders(ax, px, py, texts, fontsize=PANEL_LABEL_FONTSIZE,
                                       leader_lw=PANEL_LABEL_LEADER_LW,
                                       offset_frac=PANEL_LABEL_OFFSET_FRAC,
                                       pad=PANEL_LABEL_PAD,
                                       keepout_top_left=PANEL_LABEL_KEEPOUT,
                                       obstacle_px=obs_px, obstacle_py=obs_py)

    # 6th grid cell (Panel B): mini-forest summary of Pearson r per state,
    # same data/encoding as r_by_state_forest.png, in place of the old blank
    # legend cell.
    forest_ax = axes[n_panels]
    _draw_mini_forest(forest_ax, results, viz_cfg, alpha)

    mod_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=10,
               markerfacecolor=palette.get(m, "#444444"),
               markeredgecolor="white", label=m)
        for m in sorted(betas["modality"].unique())
    ]
    sig_handles = [
        Patch(facecolor="#555555", edgecolor="white", label="both effects sig."),
        Patch(facecolor="none", edgecolor="#555555", hatch="////",
              label="one effect sig."),
        Patch(facecolor="none", edgecolor="#555555", label="neither sig."),
        Line2D([0], [0], color=PANEL_OLS_COLOR, lw=PANEL_OLS_LINEWIDTH, ls="--",
               label="OLS slope"),
    ]
    if any(betas["measure"].isin(glmm_measures)):
        sig_handles.append(Line2D(
            [0], [0], marker=GLMM_MARKER_SHAPE, linestyle="none", markersize=8,
            markerfacecolor="none", markeredgecolor="#555555",
            label="GLMM t-value (excl. from r; pinned if off-scale)",
        ))
    # Legends moved out of the grid entirely (they used to live inside the
    # 6th cell, now occupied by Panel B): each is a single ncol=len(handles)
    # row spanning the figure width, stacked in the top margin PANEL_FIG_RECT
    # reserves. tight_layout's collision-avoidance doesn't know about
    # fig-level legends, so the reservation is manual — PANEL_FIG_RECT's
    # lowered top plus these fixed y-anchors — same reasoning as the old
    # in-cell bbox_to_anchor placement.
    fig.legend(handles=mod_handles, fontsize=PANEL_LEGEND_FONTSIZE,
              loc="upper center", bbox_to_anchor=(0.5, legend_anchors_y[0]),
              frameon=False, ncol=len(mod_handles), columnspacing=1.4,
              title="modality", title_fontsize=PANEL_LEGEND_TITLE_FONTSIZE)
    fig.legend(handles=sig_handles, fontsize=PANEL_LEGEND_FONTSIZE,
              loc="upper center", bbox_to_anchor=(0.5, legend_anchors_y[1]),
              frameon=False, ncol=len(sig_handles), columnspacing=1.4,
              title="significance (corrected)",
              title_fontsize=PANEL_LEGEND_TITLE_FONTSIZE)

    # Bottom-left (not top-left): the top-left corner now sits under the
    # legend band.
    _exploratory_tag(fig, loc="bottom-left")
    # One shared y-axis title for the whole left column (not one per row):
    # rotated 90°, this string is taller than a single rectangular row, so a
    # per-row copy always overflowed into the row below it regardless of
    # padding — a single label spanning both rows has the room. Using
    # fig.supylabel() (not a manually x-positioned fig.text) is what makes
    # this robust to font-size changes: tight_layout below reserves exactly
    # the margin supylabel needs, automatically — a hand-picked fig.text x
    # position previously drifted out of sync with the tight_layout rect
    # margin, leaving a large stray gap between the label and the axes.
    fig.supylabel("MPH effect: β (vs Placebo)", fontsize=PANEL_AXIS_LABEL_FONTSIZE)
    # tight_layout first, to fit the outer decorations (supylabel, legend
    # band, exploratory tag) — its own w_pad/h_pad only matters for the
    # initial layout solve, since subplots_adjust below overrides the
    # inter-panel spacing explicitly.
    fig.tight_layout(rect=fig_rect)
    # Collapse tight_layout's inter-panel gaps down to a hairline — not fully
    # zero: at zero, adjacent panels' spines coincide exactly and a label
    # leaning on the shared edge reads as clipped by the neighbouring panel.
    # In-axes titles (rather than ax.set_title) already avoid the worse
    # collision that motivated going to zero in the first place, so a small
    # gap is enough.
    fig.subplots_adjust(wspace=PANEL_WSPACE, hspace=PANEL_HSPACE)

    # Panel-group labels, added after layout is final: "A" marks the 5-state
    # scatter block (top-left of its first panel), "B" the mini-forest cell.
    # "A" sits OUTSIDE its axes (top-left margin) because axes[0] is at the
    # figure's own corner — that margin is genuinely empty. forest_ax is NOT
    # at a corner (Blank sits immediately to its left, Deliberate immediately
    # above, with near-zero PANEL_WSPACE/PANEL_HSPACE between touching
    # panels), so the same outside-the-box offset used for "A" lands "B"
    # inside those neighbours instead of its own panel. "B" is placed INSIDE
    # forest_ax's own box instead — top-right, the one corner its in-axes
    # "MPH ↔ MW reversal" title (top-left) doesn't already occupy.
    axes[0].text(-0.05, 1.02, "A", transform=axes[0].transAxes,
                fontsize=PANEL_GROUP_LABEL_FONTSIZE, fontweight="bold",
                color="#111111", ha="right", va="bottom", clip_on=False, zorder=10)
    forest_ax.text(0.97, 0.975, "B", transform=forest_ax.transAxes,
                   fontsize=PANEL_GROUP_LABEL_FONTSIZE, fontweight="bold",
                   color="#111111", ha="right", va="top", clip_on=False, zorder=10)

    _savefig(fig, out_path, viz_cfg["figure_dpi"])
    plt.close(fig)


# =============================================================================
# JSON DATA DICTIONARY (BIDS-like sidecar)
# =============================================================================
def write_betas_sidecar(states: List[str], out_path: str) -> None:
    """Write a Data Dictionary describing every column of ``betas_long.csv``."""
    d: Dict = {
        "modality": "Marker modality (behavioral, eeg, peripheral, gaze, pupil).",
        "measure": "Marker / dependent-variable identifier.",
        "model_used": "Which model this row's betas came from: 'M1_additive' "
                      "or 'M2_interaction' (per-marker winning model, CLAUDE.md "
                      "§0.1's _winner rule). When M2_interaction, beta_mph is "
                      "MPH's effect AT the on-task reference state (not an "
                      "average), and each beta_<state> is that state's effect "
                      "UNDER Placebo (not an average) — always the additive "
                      "part of the winning model, never its interaction terms.",
        "beta_mph": "Winning-model additive fixed effect "
                    "treatment[T.Methylphenidate] (reference Placebo), in SD "
                    "units (standardised DV). See model_used for which model.",
        "se_mph": "Standard error of beta_mph.",
        "pvalue_mph": "Uncorrected p-value of beta_mph (invariant to the linear "
                      "z-score, so identical for native-unit and standardised betas).",
        "pvalue_corrected_mph": "FDR-corrected p-value of beta_mph, as stored by "
                                "the source pipeline (also invariant to the "
                                "linear z-score).",
        "sig_mph": "Whether beta_mph is significant AFTER multiple-comparison "
                   "(FDR) correction in the source pipeline.",
        "sig_uncorrected_mph": "Whether beta_mph is significant at the uncorrected "
                               "p<.05 threshold, i.e. pvalue_mph<.05 — a superset "
                               "of sig_mph (every FDR-significant cell is also "
                               "uncorrected-significant; the reverse need not hold).",
        "scale": "'sd' for every row except the 3 measures (see glmm_measures "
                 "in config.yaml) whose PRIMARY model is a binomial GLMM "
                 "(logit link), which get 'log-odds'. For those 3 rows, "
                 "despite the label, beta_mph/beta_<state> are NOT SD units "
                 "and NOT the raw log-odds coefficient either: they are the "
                 "GLMM's own t-value (β/SE, se_* forced to 1.0) — a "
                 "scale-invariant reparametrisation of the SAME primary fit, "
                 "so sign/significance can never differ from the paper's own "
                 "GLMM result (an earlier approach instead refit these 3 as "
                 "a separate linear model to get true SD units, which "
                 "silently flipped fixation_location_rate's sign — reverted "
                 "2026-09-09). Because a t-value is not on the SD-unit scale, "
                 "these 3 rows are EXCLUDED from every correlation/OLS this "
                 "pipeline computes (see 01_signature_reversal.py's "
                 "glmm_measures parameter) and from every figure's shared "
                 "axis range — they are still plotted, pinned to the axis "
                 "edge with a distinct marker, for qualitative reference.",
    }
    for s in states:
        d[f"beta_{s}"] = (f"Winning-model additive fixed effect "
                          f"mental_state[T.{s}] (reference on-task), SD units. "
                          f"See model_used for which model. NaN if the source "
                          f"pipeline did not include this state.")
        d[f"se_{s}"] = f"Standard error of beta_{s}."
        d[f"pvalue_{s}"] = f"Uncorrected p-value of beta_{s}."
        d[f"pvalue_corrected_{s}"] = f"FDR-corrected p-value of beta_{s}."
        d[f"sig_{s}"] = (f"FDR-corrected significance of beta_{s} in the source "
                         f"pipeline (False if the state was absent).")
        d[f"sig_uncorrected_{s}"] = (f"Uncorrected (p<.05) significance of "
                                     f"beta_{s} — see sig_uncorrected_mph.")
    with open(out_path, "w") as fh:
        json.dump(d, fh, indent=2)


# =============================================================================
# MAIN
# =============================================================================
def run_variant(
    variant: Dict,
    cfg: Dict,
    states: List[str],
    primary: str,
    project_root: str,
) -> None:
    """Run one analysis variant (confirmatory or all_markers) end to end.

    Parameters
    ----------
    variant : dict
        ``name`` and ``include_exploratory`` flag.
    cfg : dict
        Full configuration.
    states : list of str
        Off-states to correlate.
    primary : str
        Primary directional off-state.
    project_root : str
        Repo root.
    """
    name = variant["name"]
    sig_col = cfg.get("significance_column", "significant_corrected")
    sources = list(cfg["coefficient_sources"])
    if variant["include_exploratory"]:
        sources = sources + list(cfg["exploratory_sources"])

    base = os.path.join(project_root, cfg["output"]["base_dir"], name)
    stats_dir = os.path.join(base, "stats")
    fig_dir = os.path.join(base, "figures")
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"VARIANT: {name}  "
          f"({'confirmatory + exploratory' if variant['include_exploratory'] else 'confirmatory only'})")
    print("=" * 78)

    print("[1/4] Harvesting winning-model additive betas ...")
    betas = harvest_m1_betas(sources, cfg["coefficients"], states,
                             project_root, sig_col=sig_col,
                             exclude_prefixes=cfg.get("exclude_prefixes"),
                             glmm_measures=cfg.get("glmm_measures", []),
                             exclude_measures=cfg.get("exclude_measures", []))
    print(f"  harvested {len(betas)} markers across "
          f"{betas['modality'].nunique()} modalities:")
    for modality, g in betas.groupby("modality"):
        print(f"    {modality:18s}: {', '.join(g['measure'].tolist())}")
    m2_markers = sorted(betas.loc[betas["model_used"] == "M2_interaction", "measure"])
    if m2_markers:
        print(f"  M2_interaction winners (betas are on-task/Placebo-conditional, "
              f"not averaged): {m2_markers}")

    # standardize_raw_markers step retired (2026-09-09) — GLMM-primary
    # measures already carry a t-value in beta_mph/beta_<state>, stamped
    # by harvest_m1_betas above; no separate standardisation refit needed.
    betas_csv = os.path.join(stats_dir, cfg["output"]["betas_csv"])
    betas.to_csv(betas_csv, index=False)
    write_betas_sidecar(states, os.path.join(stats_dir, cfg["output"]["betas_json"]))
    print(f"  wrote {betas_csv}")

    glmm_measures = cfg.get("glmm_measures", [])
    print("[3/4] Correlating beta_MPH vs beta_state per off-state "
          f"(excluding {len(glmm_measures)} GLMM t-value markers: "
          f"{glmm_measures}) ...")
    results: List[Dict] = []
    for state in states:
        res = correlate_state(betas, state, state == primary, cfg["inference"],
                              glmm_measures=glmm_measures)
        results.append(res)
        tag = " [PRIMARY]" if res["is_primary"] else ""
        print(f"  {state:12s}{tag:10s} n={res['n_markers']:2d}  "
              f"r={res['pearson_r']:+.3f} "
              f"[{res['pearson_r_ci_low']:+.2f},{res['pearson_r_ci_high']:+.2f}]  "
              f"perm_p={res['pearson_p_perm']:.4f}  "
              f"rho={res['spearman_rho']:+.3f}  slope={res['ols_slope']:+.2f}")
    pd.DataFrame(results).to_csv(
        os.path.join(stats_dir, cfg["output"]["results_csv"]), index=False)

    diff_rows: List[Dict] = []
    for state_a, state_b in cfg["inference"]["correlation_differences"]:
        d = compare_state_correlations(betas, state_a, state_b, cfg["inference"],
                                       glmm_measures=glmm_measures)
        diff_rows.append(d)
        print(f"  r({state_a}) - r({state_b}) = {d['r_a']:+.3f} - {d['r_b']:+.3f} "
              f"= {d['r_diff']:+.3f}  (r_ab={d['r_ab']:+.2f}, n={d['n_markers']})  "
              f"Steiger Z={d['steiger_z']:+.2f} p={d['steiger_p']:.4f}  "
              f"MRR Z={d['meng_z']:+.2f} p={d['meng_p']:.4f}  "
              f"boot CI [{d['boot_diff_ci_low']:+.2f},{d['boot_diff_ci_high']:+.2f}] "
              f"p={d['boot_p_two_sided']:.4f}")
    pd.DataFrame(diff_rows).to_csv(
        os.path.join(stats_dir, cfg["output"]["difference_csv"]), index=False)

    print("[4/4] Figures (scatter per off-state + forest) ...")
    labels = cfg.get("marker_labels") or {}
    for res in results:
        plot_scatter(betas, res["state"], res, cfg["visualization"], labels,
                     os.path.join(fig_dir, f"scatter_{res['state']}.png"),
                     glmm_measures=glmm_measures)
    plot_state_panel(betas, results, states, primary, cfg["visualization"],
                     labels, cfg["inference"]["alpha"],
                     os.path.join(fig_dir, "panel_all_states.png"),
                     show_marker_labels=cfg["visualization"].get(
                         "panel_show_marker_labels", PANEL_SHOW_MARKER_LABELS_DEFAULT),
                     glmm_measures=glmm_measures)
    wide = cfg["visualization"]["panel_wide"]
    plot_state_panel(betas, results, states, primary, cfg["visualization"],
                     labels, cfg["inference"]["alpha"],
                     os.path.join(fig_dir, "panel_all_states_wide.png"),
                     show_marker_labels=cfg["visualization"].get(
                         "panel_show_marker_labels", PANEL_SHOW_MARKER_LABELS_DEFAULT),
                     glmm_measures=glmm_measures, ncols=wide["ncols"],
                     cell_size_in=tuple(wide["cell_size_in"]),
                     fig_rect=tuple(wide["fig_rect"]),
                     legend_anchors_y=tuple(wide["legend_anchors_y"]),
                     skip_xlabel_above_forest=True)
    plot_r_forest(results, primary, cfg["visualization"],
                  cfg["inference"]["alpha"],
                  os.path.join(fig_dir, "r_by_state_forest.png"))
    print(f"  wrote {len(results)} scatters + panel + forest to {fig_dir}")


def main() -> None:
    """Run every configured variant of the signature-reversal analysis."""
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(os.path.join(here, "config.yaml"))
    states = cfg["states"]["all"]
    primary = cfg["states"]["primary"]

    print("=" * 78)
    print("CROSS-MARKER SIGNATURE-REVERSAL ANALYSIS (EXPLORATORY / POST-HOC)")
    print("=" * 78)

    for variant in cfg["variants"]:
        run_variant(variant, cfg, states, primary, PROJECT_ROOT)

    print("\nNOTE (report transparency):")
    print("  • EXPLORATORY / POST-HOC — not confirmatory. 'confirmatory' variant "
          "= pre-registered markers only (primary); 'all_markers' pools in "
          "post-hoc markers (sensitivity).")
    print("  • All source pipelines now include the 5 off-states, so n is "
          "balanced across states (a marker is dropped only for a state whose "
          "beta is genuinely missing — reported per run above).")
    print("  • Markers are not independent (EEG ROIs/bands, HR/RR) — the "
          "bootstrap/permutation over markers is the honest inference; do not "
          "over-read the parametric p.")
    print("  • Point fill = significance (corrected) of the marker's two "
          "winning-model additive effects: filled=both, hatched=one, hollow=neither.")
    print("  • Betas are the ADDITIVE part of each marker's own winning model "
          "(M1_additive or M2_interaction, CLAUDE.md §0.1) — for M2 winners, "
          "beta_mph/beta_state are conditional (on-task / Placebo), not "
          "treatment-averaged. See model_used in betas_long.csv.")
    print("  • omission_rate/commission_rate/fixation_location_rate ('scale' == "
          "'log-odds' in betas_long.csv) come from a binomial GLMM (primary "
          "model for those 3), not the Gaussian LMM every other marker uses. "
          "beta_mph/beta_state for these 3 rows is the GLMM's own t-value "
          "(β/SE) — tied to the real primary fit, so it can never flip sign "
          "(an earlier refit-based fix silently did, for fixation_location_"
          "rate, 2026-09-09 — see config.yaml's glmm_measures comment). A "
          "t-value's magnitude is not on the same scale as every other "
          "marker's SD-unit beta, so these 3 rows are EXCLUDED from the "
          "Pearson/Spearman/OLS correlation and the shared axis range in "
          "every figure — still plotted, pinned to the axis edge with a "
          "distinct marker, for qualitative reference only (2026-09-09 user "
          "decision). total_error_rate is NOT included here at all (its "
          "binomial GLMM is exploratory-only — no single valid denominator; "
          "see Analysis/05_behavioral/config.yaml's binomial_glmm.markers "
          "comment).")
    print("\nDone.")


if __name__ == "__main__":
    main()
