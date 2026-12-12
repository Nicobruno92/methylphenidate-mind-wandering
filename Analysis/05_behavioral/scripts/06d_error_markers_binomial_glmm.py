#!/usr/bin/env python3
"""
06d - Error Markers: binomial GLMM (logit link)
===============================================

Statistically correct model for the error rates, which are proportions of
Bernoulli trials. Instead of the Gaussian LMM on the rate (06), this fits a
**binomial GLMM with a logit link** on successes / trials:

    commission:  cbind(commissions, nogo_trials - commissions) ~ ...
    omission:    cbind(omissions,   go_trials  - omissions)     ~ ...
    total_error: cbind(total_errors, total_trials - total_errors) ~ ...

so each probe is weighted by its number of relevant trials and the bounded,
heteroscedastic nature of a proportion is respected. ``total_error_rate``
uses the pooled go+nogo denominator (a deliberate choice, not a per-trial-type
binomial — see config.yaml's ``binomial_glmm.markers`` comment) and is
exploratory, not confirmatory: it gets a forest plot from this script but not
a combined-horizontal plot (that stays with the Gaussian LMM in
``06_error_markers_analysis.py``, the sole primary result for that measure).

Division of labour
-------------------
- This Python script computes the per-probe **count** table (reusing the
  canonical ``compute_error_markers`` from 06 as the single source of truth
  for the aggregation), then orchestrates the R fitter and finally draws the
  forest / combined plots with the shared project plotting code.
- ``06d_error_markers_binomial_glmm.R`` fits the stepped binomial GLMMs
  (``lme4::glmer``) and writes the result CSVs.

This runs once per pre-probe window in ``ERROR_MARKERS_WINDOWS`` (5 and 10),
mirroring the dual-window architecture of ``06_error_markers_analysis.py``.

Outputs (under each window's ``n{window}/`` directly — PRIMARY model,
not a "binomial_glmm/" subfolder; the Gaussian LMM's sensitivity outputs
live in ``n{window}/lmm_gaussian/`` instead, 2026-08-31 restructure):
    stats/error_counts.csv              per-probe success/trial counts
    stats/lmm_stepped_results.csv       stepped GLMM coefficients (logit scale)
    stats/model_comparison_lrt.csv      LRT model comparison
    figures/forest_<measure>_stepped.*  forest plots, all three measures
    figures/combined_horizontal_<measure>.*  confirmatory measures only
                                         (omission_rate, commission_rate)

Run:
    python Analysis/05_behavioral/scripts/06d_error_markers_binomial_glmm.py
"""

import os
import sys
import subprocess
import importlib.util
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    ERROR_MARKERS_WINDOWS,
    error_markers_window_dirs,
    STATISTICS_CONFIG,
    KEY_MENTAL_STATES,
    create_stepped_forest_plot, create_combined_horizontal_lmm_plot, save_figure,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

_GLMM_CFG = STATISTICS_CONFIG["error_markers"]["binomial_glmm"]
MARKERS: List[dict] = list(_GLMM_CFG["markers"])
FORCE_ADDITIVE_COMBINED: List[str] = list(_GLMM_CFG.get("force_additive_combined", []))

R_SCRIPT: str = os.path.join(Path(__file__).parent, "06d_error_markers_binomial_glmm.R")

# Canonical marker computation (single source of truth for the aggregation).
_SPEC = importlib.util.spec_from_file_location(
    "error_markers_06",
    os.path.join(Path(__file__).parent, "06_error_markers_analysis.py"),
)
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
compute_error_markers = _MOD.compute_error_markers
load_data = _MOD.load_data  # same per-window pre-probe loader as the LMM (06)


# =============================================================================
# COUNT TABLE
# =============================================================================

def build_count_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the per-probe success/trial count table.

    Reuses the canonical ``compute_error_markers`` and reconstructs the
    integer success counts from the rates and denominators it returns, so
    the data are identical to the LMM analysis. Also builds the pooled
    go+nogo denominator needed for ``total_error_rate``'s binomial GLMM
    (see config.yaml's ``binomial_glmm.markers`` comment for why this is a
    deliberate pooled-denominator choice, not a per-trial-type binomial).

    Parameters
    ----------
    df : pd.DataFrame
        Unified trial-level data, already restricted to one pre-probe window.

    Returns
    -------
    pd.DataFrame
        Probe-level table with integer ``commissions``, ``omissions``,
        ``go_trials``, ``nogo_trials``, ``total_errors``, ``total_trials``
        plus grouping/design columns.
    """
    markers = compute_error_markers(df)
    markers["commissions"] = (
        markers["commission_rate"].fillna(0) * markers["nogo_trials"]
    ).round().astype(int)
    markers["omissions"] = (
        markers["omission_rate"].fillna(0) * markers["go_trials"]
    ).round().astype(int)
    markers["go_trials"] = markers["go_trials"].astype(int)
    markers["nogo_trials"] = markers["nogo_trials"].astype(int)
    markers["total_errors"] = markers["commissions"] + markers["omissions"]
    markers["total_trials"] = markers["go_trials"] + markers["nogo_trials"]
    return markers


# =============================================================================
# PLOTTING
# =============================================================================

_ERR_LABELS = {
    "omission_rate":    "Omission Rate",
    "commission_rate":  "Commission Rate",
    "total_error_rate": "Total Error Rate",
}


def make_forest_and_combined_plots(counts: pd.DataFrame, stats_dir: str, figures_dir: str) -> None:
    """Draw stepped forest plots (all measures) and combined horizontal
    plots (confirmatory measures only) for one window.

    Parameters
    ----------
    counts : pd.DataFrame
        Output of :func:`build_count_table` for this window (has both the
        integer counts and the reconstructed rate columns the combined
        plot's raincloud panel needs).
    stats_dir : str
        Directory containing this window's ``lmm_stepped_results.csv`` /
        ``model_comparison_lrt.csv`` (already written by the R fitter).
    figures_dir : str
        Output directory for figures.
    """
    results = pd.read_csv(os.path.join(stats_dir, "lmm_stepped_results.csv"))
    lrt_path = os.path.join(stats_dir, "model_comparison_lrt.csv")
    lrt = pd.read_csv(lrt_path) if os.path.exists(lrt_path) else pd.DataFrame()

    def _winner(meas: str) -> str:
        if lrt.empty or "comparison" not in lrt.columns:
            return "M1_additive"
        m2 = lrt[(lrt["measure"] == meas) & (lrt["comparison"] == "M2_vs_M1")]
        if not m2.empty and bool(m2.iloc[0].get("significant", False)):
            return "M2_interaction"
        return "M1_additive"

    for marker in MARKERS:
        measure = marker["name"]
        is_confirmatory = bool(marker.get("confirmatory", False))
        measure_data = results[results["measure"] == measure].copy()
        if measure_data.empty:
            continue
        measure_lrt = (lrt[lrt["measure"] == measure].copy()
                       if not lrt.empty and "measure" in lrt.columns
                       else pd.DataFrame())
        title_tag = "" if is_confirmatory else " [EXPLORATORY — not primary]"
        fig = create_stepped_forest_plot(
            measure_data,
            f"Error Markers — Binomial GLMM (logit){title_tag}: "
            f"{measure.replace('_', ' ').title()} — Model Comparison",
            lrt_results=measure_lrt,
        )
        if fig:
            save_figure(fig, os.path.join(figures_dir, f"forest_{measure}_stepped"))
            plt.close(fig)
            print(f"  ✓ Forest plot: {measure}"
                  f"{'' if is_confirmatory else ' (exploratory, not primary)'}")

        if not is_confirmatory:
            # total_error_rate: exploratory-only. No combined-horizontal
            # plot here — the Gaussian LMM's combined plot
            # (06_error_markers_analysis.py) remains the sole, unambiguous
            # primary result for this measure.
            continue

        # force_additive_combined (config.yaml) overrides the winning-model
        # rule for the COMBINED plot only — the forest plot just above still
        # shows M0/M1/M2 side by side regardless, so nothing about the
        # actual LRT/model-selection result is hidden, only which model this
        # one summary figure renders as. See config.yaml's comment for why
        # (mirrors cross_marker_reversal's own force_additive for the same
        # measure).
        combined_winner = (
            "M1_additive" if measure in FORCE_ADDITIVE_COMBINED else _winner(measure)
        )
        combined = create_combined_horizontal_lmm_plot(
            data=counts, lmm_results=results, measure=measure,
            measure_label=_ERR_LABELS.get(measure, measure),
            model="M1_additive", winning_model=combined_winner,
            state_order=KEY_MENTAL_STATES, reference_state="on-task",
            forest_xlabel="GLMM coefficient (log-odds)",
            save_path=os.path.join(figures_dir, f"combined_horizontal_{measure}"),
        )
        plt.close(combined)
        print(f"  ✓ Combined horizontal: {measure} (winner: {_winner(measure)}"
              f"{', forced M1_additive for combined plot' if combined_winner != _winner(measure) else ''})")


# =============================================================================
# MAIN
# =============================================================================

def run_for_window(trials_before_probe: int) -> None:
    """
    Run the binomial GLMM sub-pipeline for one pre-probe window.

    Parameters
    ----------
    trials_before_probe : int
        Pre-probe window size in trials (member of ``ERROR_MARKERS_WINDOWS``).
    """
    # Binomial GLMM is the PRIMARY model — its dirs live directly under
    # n{window}/ (default model="glmm"), not a "binomial_glmm/" subfolder
    # nested under it (2026-08-31 restructure: a primary result shouldn't
    # be nested under a "which model" subfolder). The Gaussian LMM
    # (06_error_markers_analysis.py, sensitivity companion) now lives in
    # n{window}/lmm_gaussian/ instead.
    dirs = error_markers_window_dirs(trials_before_probe)
    base_dir = dirs["output"]
    stats_dir = dirs["stats"]
    figures_dir = dirs["figures"]
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"ERROR MARKERS — BINOMIAL GLMM (logit link) — window N={trials_before_probe}")
    print("=" * 80)

    df = load_data(trials_before_probe)
    counts = build_count_table(df)
    counts_csv = os.path.join(stats_dir, "error_counts.csv")
    counts.to_csv(counts_csv, index=False)
    print(f"  {len(counts)} probe-level count rows -> {counts_csv}")

    print(f"  marginal commission = {counts['commissions'].sum() / counts['nogo_trials'].sum():.4f}, "
          f"omission = {counts['omissions'].sum() / counts['go_trials'].sum():.4f}, "
          f"total_error = {counts['total_errors'].sum() / counts['total_trials'].sum():.4f}")

    print("\nFitting binomial GLMMs in R (lme4::glmer)...")
    subprocess.run(["Rscript", R_SCRIPT, stats_dir], check=True)

    print("\nGenerating forest + combined plots...")
    make_forest_and_combined_plots(counts, stats_dir, figures_dir)

    print(f"\n✓ window N={trials_before_probe} complete — outputs: {base_dir}")


def main() -> None:
    """Run the binomial GLMM error-markers pipeline for every configured window."""
    print("=" * 80)
    print(f"ERROR MARKERS — BINOMIAL GLMM (logit link) — windows: {ERROR_MARKERS_WINDOWS}")
    print("=" * 80)

    for window in ERROR_MARKERS_WINDOWS:
        run_for_window(window)

    print("\n" + "=" * 80)
    print(f"✓ BINOMIAL GLMM COMPLETE — all windows: {ERROR_MARKERS_WINDOWS}")
    print("=" * 80)


if __name__ == "__main__":
    main()
