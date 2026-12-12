#!/usr/bin/env python3
"""
06c - Error Markers: pre-probe window sensitivity (binomial GLMM + Gaussian LMM)
=================================================================================

Re-fits the error-marker models (omission / commission / total error rate ~
treatment, mental_state, task with M0 -> M1 -> M2 model comparison) on fixed
**pre-probe windows** (last N trials before each probe) instead of the full
inter-probe segment, to quantify how sensitive the confirmatory result is to
the windowing choice.

Two families are fit per window, mirroring the confirmatory ``n{N}/`` (GLMM
primary) vs. ``n{N}/lmm_gaussian/`` (Gaussian companion) split used by
``06_error_markers_analysis.py``/``06d_error_markers_binomial_glmm.py``:

- **Binomial GLMM (logit link, primary)** -- reuses ``build_count_table`` and
  ``make_forest_and_combined_plots`` from ``06d_error_markers_binomial_glmm.py``
  and the same R fitter (``06d_error_markers_binomial_glmm.R``), so the n=5
  arm of this sweep is the *exact same model on the exact same data* as the
  confirmatory ``n5/`` result -- not an approximation of it.
- **Gaussian LMM (sensitivity companion)** -- the stepped LMM on the
  z-scored rate, via the shared ``run_stepped_lmm`` utility.

Motivation
----------
Cami/Enzo asked what happens with shorter windows (the 5-trial window used
for the RT markers). Until 2026-09-09 this script only fit the Gaussian LMM,
so its n=5 arm never matched the confirmatory n5 result (which is the
binomial GLMM, the primary model for omission_rate/commission_rate since
2026-08-28) -- both in model family and, because this script had gone stale
relative to the 2026-08-28 probe-filter-removal regeneration, in sample
(N=37 vs. the confirmatory N=40). Both are fixed here: the GLMM arm makes
the sweep directly comparable to the primary result, and re-running this
script now regenerates from the current data.

Marker computation is imported from ``06_error_markers_analysis.py``
(``compute_error_markers``, the counting logic) and
``06d_error_markers_binomial_glmm.py`` (``build_count_table``, the integer
success/trial reconstruction for the GLMM) -- both single sources of truth,
only the input window differs from their confirmatory callers.

Outputs (under ``outputs/06_error_markers/window_sensitivity/``):
    n05/  n10/  n20/  full/
        stats/, figures/            binomial GLMM (primary) for this window
        lmm_gaussian/stats/, lmm_gaussian/figures/   Gaussian companion
    window_treatment_comparison.csv   treatment effect per measure x window x model
    (see 06h_error_markers_beta_trajectory.py for the beta-trajectory plots)

Run:
    python Analysis/05_behavioral/scripts/06c_error_markers_window_lmm.py
"""

import os
import sys
import subprocess
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    ERROR_MARKERS_BASE_DIR,
    KEY_MENTAL_STATES,
    ERROR_PROBE_OUTLIER_METHOD as PROBE_OUTLIER_METHOD,
    ERROR_PROBE_OUTLIER_THRESHOLD as PROBE_OUTLIER_THRESHOLD,
    ERROR_PROBE_OUTLIER_SCOPE as PROBE_OUTLIER_SCOPE,
    ERROR_PARTICIPANT_EXCLUSION_SD as PARTICIPANT_EXCLUSION_SD,
    ERROR_MIN_PROBES_AFTER_REMOVAL as MIN_PROBES_AFTER_REMOVAL,
    LMM_ERROR_MARKERS, STATISTICS_CONFIG,
    load_unified_trial_data,
    remove_probe_outliers, remove_participant_outliers,
    apply_manual_exclusions,
    run_stepped_lmm, create_stepped_forest_plot,
    create_combined_horizontal_lmm_plot, save_figure,
)

# Manual per-cell exclusions (config-driven; shared with 06/06d -- set
# apply: false to re-fit every window without them).
MANUAL_EXCLUSIONS: Dict = LMM_ERROR_MARKERS.get("manual_exclusions", {})

# =============================================================================
# CONFIGURATION
# =============================================================================

ERROR_MARKERS: List[str] = ["omission_rate", "commission_rate", "total_error_rate"]
ERR_LABELS: Dict[str, str] = {
    "omission_rate":    "Omission Rate",
    "commission_rate":  "Commission Rate",
    "total_error_rate": "Total Error Rate",
}

_WS_CFG = STATISTICS_CONFIG["error_markers"]["window_sensitivity"]
WINDOWS: List[int] = list(_WS_CFG["windows"])
INCLUDE_FULL: bool = bool(_WS_CFG["include_full_segment"])

BASE_DIR: str = os.path.join(ERROR_MARKERS_BASE_DIR, "window_sensitivity")

# Canonical marker computation (single source of truth), imported from 06.
_SPEC_06 = importlib.util.spec_from_file_location(
    "error_markers_06",
    os.path.join(Path(__file__).parent, "06_error_markers_analysis.py"),
)
_MOD_06 = importlib.util.module_from_spec(_SPEC_06)
_SPEC_06.loader.exec_module(_MOD_06)
compute_error_markers = _MOD_06.compute_error_markers

# Binomial GLMM helpers + R fitter, imported from 06d (single source of
# truth for the primary model -- the count table and the plotting logic are
# identical to the confirmatory pipeline, only the input window differs).
_SPEC_06D = importlib.util.spec_from_file_location(
    "error_markers_06d",
    os.path.join(Path(__file__).parent, "06d_error_markers_binomial_glmm.py"),
)
_MOD_06D = importlib.util.module_from_spec(_SPEC_06D)
_SPEC_06D.loader.exec_module(_MOD_06D)
build_count_table = _MOD_06D.build_count_table
make_forest_and_combined_plots = _MOD_06D.make_forest_and_combined_plots
R_SCRIPT: str = _MOD_06D.R_SCRIPT


# =============================================================================
# PER-WINDOW TRIAL SELECTION
# =============================================================================

def window_trials(df: pd.DataFrame, window: Optional[int]) -> pd.DataFrame:
    """
    Restrict trials to the last ``window`` before each probe.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data with ``distance_to_segment_end``.
    window : int or None
        Keep trials with ``distance_to_segment_end < window``. ``None`` keeps
        the full inter-probe segment (all valid trials) -- the same filter
        as ``06_error_markers_analysis.py::load_data`` for a finite window.

    Returns
    -------
    pd.DataFrame
        Filtered trial-level data.
    """
    valid = df[df["distance_to_segment_end"].notna()].copy()
    if window is None:
        return valid
    return valid[valid["distance_to_segment_end"] < window].copy()


# =============================================================================
# GAUSSIAN LMM ARM (sensitivity companion)
# =============================================================================

def fit_window_gaussian(markers: pd.DataFrame) -> tuple:
    """
    Run the stepped Gaussian LMM for every error marker on one window.

    Mirrors ``run_all_lmm`` from 06_error_markers_analysis.py: probe-level
    and participant-level outlier removal, then ``run_stepped_lmm`` per
    measure, with FDR/Bonferroni within each model.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level error markers for a single window.

    Returns
    -------
    tuple of pd.DataFrame
        ``(stepped_results, model_comparison_lrt)`` stacked over measures.
    """
    all_results, all_comparisons = [], []
    for measure in ERROR_MARKERS:
        if measure not in markers.columns:
            continue
        df_m, n_probes = remove_probe_outliers(
            markers, measure, PROBE_OUTLIER_METHOD,
            PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE,
        )
        df_m, excl = remove_participant_outliers(
            df_m, measure, PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL,
        )
        print(f"    {measure}: {n_probes} probe outliers removed, "
              f"{len(excl)} participants excluded")
        results, comparison = run_stepped_lmm(df_m, measure, LMM_ERROR_MARKERS)
        if len(results) > 0:
            all_results.append(results)
            comparison["measure"] = measure
            all_comparisons.append(comparison)

    stepped = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    comps = pd.concat(all_comparisons, ignore_index=True) if all_comparisons else pd.DataFrame()
    return stepped, comps


def make_gaussian_plots(markers: pd.DataFrame, stepped: pd.DataFrame,
                         comps: pd.DataFrame, figures_dir: str) -> None:
    """Generate Gaussian-LMM stepped forest plots and combined horizontal plots."""
    for measure in stepped["measure"].unique():
        measure_data = stepped[stepped["measure"] == measure].copy()
        measure_lrt = (comps[comps["measure"] == measure].copy()
                       if not comps.empty and "measure" in comps.columns
                       else pd.DataFrame())
        fig = create_stepped_forest_plot(
            measure_data,
            f"Error Markers ({measure.replace('_', ' ').title()}) - Model Comparison",
            lrt_results=measure_lrt,
        )
        if fig:
            save_figure(fig, os.path.join(figures_dir, f"forest_{measure}_stepped"))
            plt.close(fig)

    for measure in ERROR_MARKERS:
        if measure not in markers.columns:
            continue
        fig = create_combined_horizontal_lmm_plot(
            data=markers, lmm_results=stepped, measure=measure,
            measure_label=ERR_LABELS.get(measure, measure),
            # Always the additive (Path A) layout -- see
            # 06_error_markers_analysis.py for why the plot's model is
            # decoupled from the LRT-selected winner.
            model="M1_additive", winning_model="M1_additive",
            state_order=KEY_MENTAL_STATES, reference_state="on-task",
            save_path=os.path.join(figures_dir, f"combined_horizontal_{measure}"),
        )
        plt.close(fig)


# =============================================================================
# TREATMENT-EFFECT SUMMARY (shared by both arms)
# =============================================================================

def winning_model(lrt: pd.DataFrame, measure: str) -> str:
    """Return M2_interaction if the M2-vs-M1 LRT is significant, else M1_additive."""
    if lrt.empty or "comparison" not in lrt.columns:
        return "M1_additive"
    m2 = lrt[(lrt["measure"] == measure) & (lrt["comparison"] == "M2_vs_M1")]
    if not m2.empty and bool(m2.iloc[0].get("significant", False)):
        return "M2_interaction"
    return "M1_additive"


def summarise_treatment(stepped: pd.DataFrame, comps: pd.DataFrame,
                         tag: str) -> pd.DataFrame:
    """
    Extract the MPH treatment effect (from the LRT-selected model) per measure.

    Works for both arms: the Gaussian coefficients are named
    ``treatment[T.Methylphenidate]`` (statsmodels) and the GLMM coefficients
    ``treatmentMethylphenidate`` (R/lme4) -- both contain the substring
    ``"treatment"`` and neither is caught by the ``mental_state`` / ``:``
    exclusions below, so the same filter logic applies to either schema.

    Parameters
    ----------
    stepped : pd.DataFrame
        Stepped model results for one window (either arm).
    comps : pd.DataFrame
        Model comparison (LRT) table for one window (either arm).
    tag : str
        Window label (e.g. ``"n05"``, ``"full"``).

    Returns
    -------
    pd.DataFrame
        One row per measure with the treatment coefficient from the winning model.
    """
    rows = []
    for measure in ERROR_MARKERS:
        win = winning_model(comps, measure)
        sub = stepped[(stepped["measure"] == measure) & (stepped["model"] == win)]
        trt = sub[sub["coefficient"].str.contains("treatment", case=False)
                  & ~sub["coefficient"].str.contains("mental_state|probe_response", case=False)]
        # Main treatment effect = the bare treatment term (no interaction ":").
        trt_main = trt[~trt["coefficient"].str.contains(":")]
        if trt_main.empty:
            rows.append({"window": tag, "measure": measure, "winning_model": win,
                         "beta": np.nan, "se": np.nan, "pvalue": np.nan,
                         "pvalue_corrected": np.nan, "significant_corrected": np.nan})
            continue
        r = trt_main.iloc[0]
        rows.append({
            "window": tag, "measure": measure, "winning_model": win,
            "beta": r["estimate"], "se": r["se"], "pvalue": r["pvalue"],
            "pvalue_corrected": r.get("pvalue_corrected", np.nan),
            "significant_corrected": r.get("significant_corrected", np.nan),
        })
    return pd.DataFrame(rows)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    """Run the window-sensitivity sweep (GLMM primary + Gaussian companion)."""
    print("=" * 80)
    print("ERROR MARKERS - PRE-PROBE WINDOW SENSITIVITY (GLMM + Gaussian LMM)")
    print("=" * 80)

    df = load_unified_trial_data()
    print(f"Loaded {len(df)} trials, {df['ID'].nunique()} participants")

    # Window specs: finite windows then (optionally) the full segment.
    specs = [(f"n{w:02d}", w) for w in WINDOWS]
    if INCLUDE_FULL:
        specs.append(("full", None))

    comparison_rows = []
    for tag, window in specs:
        label = f"window N={window}" if window is not None else "FULL segment"
        print(f"\n{'-' * 70}\n{label}  [{tag}]\n{'-' * 70}")

        trials = window_trials(df, window)

        # --- GLMM arm (primary; n{window}/{tag}/) -----------------------
        glmm_stats_dir = os.path.join(BASE_DIR, tag, "stats")
        glmm_figures_dir = os.path.join(BASE_DIR, tag, "figures")
        os.makedirs(glmm_stats_dir, exist_ok=True)
        os.makedirs(glmm_figures_dir, exist_ok=True)

        counts = build_count_table(trials)
        counts.to_csv(os.path.join(glmm_stats_dir, "error_counts.csv"), index=False)
        print(f"  [GLMM] {len(counts)} probe-level count rows")
        print("  [GLMM] Fitting binomial GLMMs in R (lme4::glmer)...")
        subprocess.run(["Rscript", R_SCRIPT, glmm_stats_dir], check=True)
        make_forest_and_combined_plots(counts, glmm_stats_dir, glmm_figures_dir)

        glmm_stepped = pd.read_csv(os.path.join(glmm_stats_dir, "lmm_stepped_results.csv"))
        glmm_lrt = pd.read_csv(os.path.join(glmm_stats_dir, "model_comparison_lrt.csv"))
        glmm_summary = summarise_treatment(glmm_stepped, glmm_lrt, tag)
        glmm_summary["model"] = "glmm"
        comparison_rows.append(glmm_summary)

        # --- Gaussian arm (sensitivity companion; n{window}/{tag}/lmm_gaussian/) ---
        gauss_stats_dir = os.path.join(BASE_DIR, tag, "lmm_gaussian", "stats")
        gauss_figures_dir = os.path.join(BASE_DIR, tag, "lmm_gaussian", "figures")
        os.makedirs(gauss_stats_dir, exist_ok=True)
        os.makedirs(gauss_figures_dir, exist_ok=True)

        markers = compute_error_markers(trials)
        markers, excl_log = apply_manual_exclusions(markers, MANUAL_EXCLUSIONS)
        for e in excl_log:
            print(
                f"  [Gaussian] Manual exclusion: blanked {e['n_blanked']} {e['measure']} rows "
                f"for ID={e['ID']} ses-{e['session']} {e['task']}"
            )
        markers.to_csv(os.path.join(gauss_stats_dir, "error_markers.csv"), index=False)
        print(f"  [Gaussian] {len(markers)} probe-level marker rows")

        gauss_stepped, gauss_comps = fit_window_gaussian(markers)
        if not gauss_stepped.empty:
            gauss_stepped.to_csv(os.path.join(gauss_stats_dir, "lmm_stepped_results.csv"), index=False)
        if not gauss_comps.empty:
            gauss_comps.to_csv(os.path.join(gauss_stats_dir, "model_comparison_lrt.csv"), index=False)
        make_gaussian_plots(markers, gauss_stepped, gauss_comps, gauss_figures_dir)

        gauss_summary = summarise_treatment(gauss_stepped, gauss_comps, tag)
        gauss_summary["model"] = "gaussian"
        comparison_rows.append(gauss_summary)

    comparison = pd.concat(comparison_rows, ignore_index=True)
    comp_path = os.path.join(BASE_DIR, "window_treatment_comparison.csv")
    comparison.to_csv(comp_path, index=False)

    print("\n" + "=" * 80)
    print("TREATMENT EFFECT (MPH) BY WINDOW x MODEL  [winning model per measure]")
    print("=" * 80)
    with pd.option_context("display.width", 140, "display.max_columns", None):
        print(comparison.to_string(index=False))
    print(f"\nSaved comparison -> {comp_path}")


if __name__ == "__main__":
    main()
