#!/usr/bin/env python3
"""
06 - Error Markers Analysis
===========================

Analyzes error-based behavioral markers (omission rate, commission rate,
total error rate) and their relationship with treatment and mental states.

Uses Linear Mixed Models (LMM) for statistical analysis.

Outputs:
    - Raincloud plots: Error markers by treatment and mental state
    - Forest plots: LMM coefficient estimates
    - CSV: Model results and descriptive statistics
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    ERROR_MARKERS_WINDOWS, error_markers_window_dirs,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES,
    MIN_PROBE_RESPONSES,
    ERROR_PROBE_OUTLIER_METHOD as PROBE_OUTLIER_METHOD,
    ERROR_PROBE_OUTLIER_THRESHOLD as PROBE_OUTLIER_THRESHOLD,
    ERROR_PROBE_OUTLIER_SCOPE as PROBE_OUTLIER_SCOPE,
    ERROR_PARTICIPANT_EXCLUSION_SD as PARTICIPANT_EXCLUSION_SD,
    ERROR_MIN_PROBES_AFTER_REMOVAL as MIN_PROBES_AFTER_REMOVAL,
    AGGREGATION_ENABLED, AGGREGATION_TRIALS_BEFORE_PROBE,
    LMM_ERROR_MARKERS, LMM_ERROR_MARKERS_CONF_SENS, STATISTICS_CONFIG,
    CORRECTION_METHOD, CORRECTION_ALPHA,
    load_unified_trial_data, load_unified_probe_data,
    merge_confidence_into_markers,
    remove_probe_outliers, remove_participant_outliers,
    apply_manual_exclusions,
    create_violin_scatter_plot, save_figure, create_spaghetti_grid,
    generate_objective_markers_report,
    # Shared LMM / forest-plot functions
    run_stepped_lmm, create_stepped_forest_plot,
    create_combined_horizontal_lmm_plot,
    run_confidence_sensitivity_pipeline,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

ANALYSIS_NAME = "Error Markers Analysis"
TREATMENT_VAR = "treatment"

# Error markers to analyze
ERROR_MARKERS = ["omission_rate", "commission_rate", "total_error_rate"]

# Manual per-cell exclusions (config-driven; set apply: false to run without them)
MANUAL_EXCLUSIONS = LMM_ERROR_MARKERS.get("manual_exclusions", {})


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(trials_before_probe: int) -> pd.DataFrame:
    """
    Load unified trial data, restricted to a pre-probe window.

    Parameters
    ----------
    trials_before_probe : int
        Keep trials with ``distance_to_segment_end < trials_before_probe``.
        One of ``ERROR_MARKERS_WINDOWS`` (config.yaml::statistics.error_markers.windows).

    Returns
    -------
    pd.DataFrame
        Trial-level data restricted to the window.
    """
    print("Loading preprocessed unified trial data...")
    df = load_unified_trial_data()
    df = df[
        df["distance_to_segment_end"].notna()
        & (df["distance_to_segment_end"] < trials_before_probe)
    ].copy()
    print(f"  Restricted to last {trials_before_probe} pre-probe trials")
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df





# =============================================================================
# MARKER COMPUTATION
# =============================================================================

def compute_error_markers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute error-based markers per probe segment.

    Pure counting logic — operates on whatever trial-level rows it is given.
    The caller is responsible for any pre-probe window restriction (see
    ``load_data()`` for the confirmatory window; ``06c``/``06e`` pass their
    own explicitly-windowed subsets for the sensitivity sweep).
    """
    err = df.copy()
    err["probe_response"] = pd.Categorical(
        err["probe_response"], categories=PROBE_RESPONSE_ORDER, ordered=True
    )
    
    group_vars = ["ID", "session", "task", "segment", "block", 
                  "probe_response", "treatment", "belief"]
    group_vars = [v for v in group_vars if v in err.columns]
    
    def _calc(group):
        if len(group) < 3:
            return pd.Series({
                "omission_rate": np.nan, "commission_rate": np.nan,
                "total_error_rate": np.nan, "go_trials": np.nan,
                "nogo_trials": np.nan, "trial_count": len(group)
            })
        om = (group["error_type"] == "omission").sum()
        cm = (group["error_type"] == "commission").sum()
        go = (group["condition"] == "go").sum()
        nogo = (group["condition"] == "nogo").sum()
        return pd.Series({
            "omission_rate": om / go if go > 0 else np.nan,
            "commission_rate": cm / nogo if nogo > 0 else np.nan,
            "total_error_rate": (om + cm) / (go + nogo) if (go + nogo) > 0 else np.nan,
            "go_trials": go, "nogo_trials": nogo, "trial_count": len(group),
        })
    
    markers = err.groupby(group_vars, observed=True).apply(_calc, include_groups=False).reset_index()
    markers = markers[markers["trial_count"] >= 3].copy()

    print(f"  Computed {len(markers)} marker observations")
    return markers


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================


def run_all_lmm(markers: pd.DataFrame, stats_dir: str) -> pd.DataFrame:
    """
    Fit stepped LMM for all error markers.

    Returns combined results from all models (M0, M1, M2) for all measures.
    """
    all_results = []
    all_comparisons = []

    for measure in ERROR_MARKERS:
        if measure not in markers.columns:
            continue
        df_m, n_probes = remove_probe_outliers(
            markers, measure, PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE
        )
        df_m, excl = remove_participant_outliers(
            df_m, measure, PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL
        )
        print(
            f"  Fitting stepped LMM for {measure} "
            f"({n_probes} probe outliers removed, {len(excl)} participants excluded)..."
        )
        results, comparison = run_stepped_lmm(df_m, measure, LMM_ERROR_MARKERS)
        if len(results) > 0:
            all_results.append(results)
            comparison["measure"] = measure
            all_comparisons.append(comparison)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)

    # Save model comparisons
    if all_comparisons:
        comparisons_df = pd.concat(all_comparisons, ignore_index=True)
        comparisons_df.to_csv(os.path.join(stats_dir, "model_comparison_lrt.csv"), index=False)

    return combined


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_error_marker_plots(markers: pd.DataFrame, measure: str, figures_dir: str) -> None:
    """Create all plots for a single error marker."""
    analysis_df = markers[markers["probe_response"].isin(KEY_MENTAL_STATES)].copy()

    # 1. Treatment effect (collapsed across mental states)
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "treatment"])
        .agg({measure: "mean"}).reset_index()
    )

    if len(plot_data) > 0:
        fig, ax = create_violin_scatter_plot(
            data=plot_data, x="treatment", y=measure, hue=None,
            title=f'{measure.replace("_", " ").title()} - Treatment Effect',
            ylabel=measure.replace("_", " ").title(),
            save_path=os.path.join(figures_dir, f"{measure}_treatment"),
        )
        plt.close(fig)

    # 2. Mental states (collapsed across treatments)
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "probe_response"])
        .agg({measure: "mean"}).reset_index()
    )

    if len(plot_data) > 0:
        fig, ax = create_violin_scatter_plot(
            data=plot_data, x="probe_response", y=measure, hue=None,
            title=f'{measure.replace("_", " ").title()} - Mental States',
            ylabel=measure.replace("_", " ").title(),
            save_path=os.path.join(figures_dir, f"{measure}_mental_states"),
        )
        plt.close(fig)

    # 3. Interaction (treatment × mental state)
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "treatment", "probe_response"])
        .agg({measure: "mean"}).reset_index()
    )

    if len(plot_data) > 0:
        fig, ax = create_violin_scatter_plot(
            data=plot_data, x="probe_response", y=measure, hue="treatment",
            title=f'{measure.replace("_", " ").title()} - Treatment × Mental State',
            ylabel=measure.replace("_", " ").title(),
            save_path=os.path.join(figures_dir, f"{measure}_interaction"),
        )
        plt.close(fig)

    # 4. Per-subject paired spaghetti
    if len(plot_data) > 0:
        fig = create_spaghetti_grid(
            plot_data, y_col=measure,
            ylabel=measure.replace("_", " ").title(),
            title=f'{measure.replace("_", " ").title()}: Placebo → MPH (per subject)',
        )
        save_figure(fig, os.path.join(figures_dir, f"{measure}_spaghetti"))
        plt.close(fig)


def create_forest_plots(results: pd.DataFrame, stats_dir: str, figures_dir: str) -> None:
    """Create stepped forest plots per measure showing M0, M1, M2 models."""
    if len(results) == 0:
        return

    # Save results to CSV for forest plot generation
    results.to_csv(os.path.join(stats_dir, "lmm_stepped_results.csv"), index=False)
    comparisons_path = os.path.join(stats_dir, "model_comparison_lrt.csv")
    comparisons_df = pd.read_csv(comparisons_path) if os.path.exists(comparisons_path) else pd.DataFrame()

    # Create one stepped forest plot per measure
    for measure in results["measure"].unique():
        measure_data = results[results["measure"] == measure].copy()
        measure_lrt = (
            comparisons_df[comparisons_df["measure"] == measure].copy()
            if len(comparisons_df) > 0 and "measure" in comparisons_df.columns
            else pd.DataFrame()
        )

        if len(measure_data) == 0:
            continue

        # Clean measure name for title and filename
        measure_title = measure.replace("_", " ").title()
        measure_filename = measure.lower().replace(" ", "_")

        # Create stepped comparison plot (faceted by model)
        fig = create_stepped_forest_plot(
            measure_data,
            f"{ANALYSIS_NAME}: {measure_title} - Model Comparison",
            lrt_results=measure_lrt,
        )
        if fig:
            save_figure(fig, os.path.join(figures_dir, f"forest_{measure_filename}_stepped"))
            plt.close(fig)
            print(f"    ✓ Forest plot (stepped): {measure_title}")



# =============================================================================
# MAIN
# =============================================================================

def run_for_window(trials_before_probe: int) -> None:
    """
    Run the full error-markers pipeline for one pre-probe window.

    Parameters
    ----------
    trials_before_probe : int
        Pre-probe window size in trials (member of ``ERROR_MARKERS_WINDOWS``).
    """
    # This is the Gaussian LMM pipeline — its dirs live under
    # n{window}/lmm_gaussian/ (sensitivity companion), not n{window}/ directly
    # (that's the binomial GLMM's — 06d_error_markers_binomial_glmm.py —
    # PRIMARY-model dirs, 2026-08-31 restructure).
    dirs = error_markers_window_dirs(trials_before_probe, model="gaussian")
    output_dir, figures_dir, stats_dir, report_path = (
        dirs["output"], dirs["figures"], dirs["stats"], dirs["report"]
    )

    print("\n" + "=" * 80)
    print(f"{ANALYSIS_NAME.upper()} — window N={trials_before_probe}")
    print("=" * 80)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)

    df = load_data(trials_before_probe)

    print("\nComputing error markers...")
    markers = compute_error_markers(df)

    # Manual per-cell exclusions (e.g. statistical outliers) — config-driven and
    # reversible via manual_exclusions.apply for with/without reporting.
    markers, excl_log = apply_manual_exclusions(markers, MANUAL_EXCLUSIONS)
    for e in excl_log:
        print(
            f"  Manual exclusion: blanked {e['n_blanked']} {e['measure']} rows for "
            f"ID={e['ID']} ses-{e['session']} {e['task']} ({e['reason']})"
        )

    markers.to_csv(os.path.join(stats_dir, "error_markers.csv"), index=False)

    print("\nFitting Linear Mixed Models...")
    results = run_all_lmm(markers, stats_dir)
    if len(results) > 0:
        results.to_csv(os.path.join(stats_dir, "lmm_results.csv"), index=False)

    print("\nGenerating visualizations...")
    for measure in ERROR_MARKERS:
        if measure in markers.columns:
            create_error_marker_plots(markers, measure, figures_dir)
            print(f"  ✓ {measure} plots")

    if len(results) > 0:
        create_forest_plots(results, stats_dir, figures_dir)
        print("  ✓ Forest plots")

    # ── Combined horizontal LMM plots ──────────────────────────────────────
    _ERR_LABELS = {
        "omission_rate":   "Omission Rate",
        "commission_rate": "Commission Rate",
        "total_error_rate":"Total Error Rate",
    }
    if len(results) > 0:
        _lrt_path = os.path.join(stats_dir, "model_comparison_lrt.csv")
        _lrt = pd.read_csv(_lrt_path) if os.path.exists(_lrt_path) else pd.DataFrame()
        def _winner(meas):
            if _lrt.empty or "comparison" not in _lrt.columns:
                return "M1_additive"
            m2 = _lrt[(_lrt["measure"] == meas) & (_lrt["comparison"] == "M2_vs_M1")]
            if not m2.empty and bool(m2.iloc[0].get("significant", False)):
                return "M2_interaction"
            return "M1_additive"

        print("\nGenerating combined horizontal LMM plots...")
        for measure in ERROR_MARKERS:
            if measure not in markers.columns:
                continue
            fig = create_combined_horizontal_lmm_plot(
                data=markers, lmm_results=results, measure=measure,
                measure_label=_ERR_LABELS.get(measure, measure),
                # Always render the additive (Path A) layout, regardless of which
                # model wins the M2_vs_M1 LRT — the interaction panel layout is
                # reserved for cases where a specific interaction term is being
                # highlighted; the confirmatory report reads M1_additive either way.
                model="M1_additive", winning_model="M1_additive",
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(figures_dir, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  ✓ Combined horizontal: {measure} (LRT winner: {_winner(measure)}, plotted as M1_additive)")

    # === CONFIDENCE SENSITIVITY SUB-PIPELINE (exploratory) ===================
    _conf_sens_cfg = STATISTICS_CONFIG.get("error_markers", {}).get("confidence_sensitivity", {})
    if _conf_sens_cfg.get("enabled", False) and len(markers) > 0:
        probe_df = load_unified_probe_data()
        join_keys = [k for k in ["ID", "session", "task", "segment", "block"]
                     if k in markers.columns]
        markers_conf = merge_confidence_into_markers(
            markers, probe_df, join_keys,
            confidence_col=_conf_sens_cfg.get("confidence_col", "confidence_key"),
            normalize=_conf_sens_cfg.get("normalize_confidence", "global"),
        )
        run_confidence_sensitivity_pipeline(
            markers_conf, ERROR_MARKERS, LMM_ERROR_MARKERS_CONF_SENS,
            stats_dir=stats_dir, figures_dir=figures_dir,
        )

    # Generate report
    print("\nGenerating report...")
    generate_objective_markers_report(
        report_path=report_path,
        n_initial=None,
        n_removed=None,
        n_final=None,
        removal_reasons=None,
        behavioral_markers=pd.DataFrame(),
        error_markers=markers,
        output_dir=output_dir,
        figures_dir=figures_dir,
        stats_dir=stats_dir,
        parameters={
            "error_markers": ", ".join(ERROR_MARKERS),
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "correction_method": CORRECTION_METHOD,
            "correction_alpha": CORRECTION_ALPHA,
            "trials_before_probe": trials_before_probe,
        }
    )

    print(f"\n✓ window N={trials_before_probe} complete — outputs: {output_dir}")


def main():
    """Run error markers analysis pipeline for every configured pre-probe window."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()} — windows: {ERROR_MARKERS_WINDOWS}")
    print("=" * 80)

    for window in ERROR_MARKERS_WINDOWS:
        run_for_window(window)

    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE — all windows: {ERROR_MARKERS_WINDOWS}")
    print("=" * 80)


if __name__ == "__main__":
    main()
