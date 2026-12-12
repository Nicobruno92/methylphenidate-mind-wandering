#!/usr/bin/env python3
"""
05 - RT Markers Analysis
========================

Analyzes reaction time-based behavioral markers (RT mean, RTCV) and their
relationship with treatment and mental states.

Uses Linear Mixed Models (LMM) for statistical analysis.

Outputs:
    - Raincloud plots: RT markers by treatment and mental state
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
    RT_MARKERS_OUTPUT_DIR, RT_MARKERS_FIGURES_DIR,
    RT_MARKERS_STATS_DIR, RT_MARKERS_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES,
    MIN_PROBE_RESPONSES, RT_OUTLIER_METHOD, RT_OUTLIER_THRESHOLD,
    PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE,
    PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL,
    AGGREGATION_ENABLED, AGGREGATION_TRIALS_BEFORE_PROBE, AGGREGATION_RT_MIN,
    AGGREGATION_FILTER_CORRECT_ONLY,
    LMM_RT_MARKERS, LMM_RT_MARKERS_CONF_SENS, STATISTICS_CONFIG,
    CORRECTION_METHOD, CORRECTION_ALPHA,
    load_unified_trial_data, load_unified_probe_data, apply_rt_outlier_removal,
    merge_confidence_into_markers,
    remove_probe_outliers, remove_participant_outliers,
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

OUTPUT_DIR = RT_MARKERS_OUTPUT_DIR
FIGURES_DIR = RT_MARKERS_FIGURES_DIR
STATS_DIR = RT_MARKERS_STATS_DIR
REPORT_PATH = RT_MARKERS_REPORT

ANALYSIS_NAME = "RT Markers Analysis"
TREATMENT_VAR = "treatment"

# RT markers to analyze
RT_MARKERS = ["RT_mean", "RTCV"]


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data() -> pd.DataFrame:
    """Load unified trial data."""
    print("Loading preprocessed unified trial data...")
    df = load_unified_trial_data()
    df = apply_rt_outlier_removal(df, method=RT_OUTLIER_METHOD, threshold=RT_OUTLIER_THRESHOLD)
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df





# =============================================================================
# MARKER COMPUTATION
# =============================================================================

def compute_rt_markers(df: pd.DataFrame) -> pd.DataFrame:
    """Compute RT-based markers per probe segment."""
    # Use aggregation config for trials before probe and RT threshold
    trials_before = AGGREGATION_TRIALS_BEFORE_PROBE if AGGREGATION_ENABLED else 5
    rt_min = AGGREGATION_RT_MIN if AGGREGATION_ENABLED else 0.200
    
    # Filter to valid Go trials near probes
    correct_clause = ' and is_correct == True' if AGGREGATION_FILTER_CORRECT_ONLY else ''
    beh = df.query(
        f'condition == "go"{correct_clause} and distance_to_segment_end < {trials_before} and RT_space > {rt_min}'
    ).copy()
    
    beh["probe_response"] = pd.Categorical(
        beh["probe_response"], categories=PROBE_RESPONSE_ORDER, ordered=True
    )
    
    group_vars = ["ID", "session", "task", "segment", "block", 
                  "probe_response", "treatment", "belief"]
    group_vars = [v for v in group_vars if v in beh.columns]
    
    def _calc(group):
        rt = group["RT_space"].dropna()
        if len(rt) < 3:
            return pd.Series({
                "RT_mean": np.nan, "RT_sd": np.nan, "RTCV": np.nan,
                "RT_median": np.nan, "accuracy": np.nan, "trial_count": len(group)
            })
        m, s = rt.mean(), rt.std()
        return pd.Series({
            "RT_mean": m, "RT_sd": s, "RTCV": s / m if m > 0 else np.nan,
            "RT_median": rt.median(), "accuracy": group["is_correct"].mean(),
            "trial_count": len(group),
        })
    
    markers = beh.groupby(group_vars, observed=True).apply(_calc, include_groups=False).reset_index()
    markers = markers[markers["trial_count"] >= 3].copy()
    
    print(f"  Computed {len(markers)} marker observations")
    return markers


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================


def run_all_lmm(markers: pd.DataFrame) -> pd.DataFrame:
    """
    Fit stepped LMM for all RT markers.
    
    Returns combined results from all models (M0, M1, M2) for all measures.
    """
    all_results = []
    all_comparisons = []
    
    for measure in RT_MARKERS:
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
        results, comparison = run_stepped_lmm(df_m, measure, LMM_RT_MARKERS)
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
        comparisons_df.to_csv(os.path.join(STATS_DIR, "model_comparison_lrt.csv"), index=False)
    
    return combined


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_rt_marker_plots(markers: pd.DataFrame, measure: str) -> None:
    """Create all plots for a single RT marker."""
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
            save_path=os.path.join(FIGURES_DIR, f"{measure}_treatment"),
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
            save_path=os.path.join(FIGURES_DIR, f"{measure}_mental_states"),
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
            save_path=os.path.join(FIGURES_DIR, f"{measure}_interaction"),
        )
        plt.close(fig)

    # 4. Per-subject paired spaghetti
    if len(plot_data) > 0:
        fig = create_spaghetti_grid(
            plot_data, y_col=measure,
            ylabel=measure.replace("_", " ").title(),
            title=f'{measure.replace("_", " ").title()}: Placebo → MPH (per subject)',
        )
        save_figure(fig, os.path.join(FIGURES_DIR, f"{measure}_spaghetti"))
        plt.close(fig)


def create_forest_plots(results: pd.DataFrame) -> None:
    """Create stepped forest plots per measure showing M0, M1, M2 models."""
    if len(results) == 0:
        return
    
    # Save results to CSV for forest plot generation
    results.to_csv(os.path.join(STATS_DIR, "lmm_stepped_results.csv"), index=False)
    comparisons_path = os.path.join(STATS_DIR, "model_comparison_lrt.csv")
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
            save_figure(fig, os.path.join(FIGURES_DIR, f"forest_{measure_filename}_stepped"))
            plt.close(fig)
            print(f"    ✓ Forest plot (stepped): {measure_title}")



# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run RT markers analysis pipeline."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)
    
    # Load data
    df = load_data()
    
    # Compute markers
    print("\nComputing RT markers...")
    markers = compute_rt_markers(df)
    markers.to_csv(os.path.join(STATS_DIR, "rt_markers.csv"), index=False)
    
    # Fit LMM models
    print("\nFitting Linear Mixed Models...")
    results = run_all_lmm(markers)
    if len(results) > 0:
        results.to_csv(os.path.join(STATS_DIR, "lmm_results.csv"), index=False)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    for measure in RT_MARKERS:
        if measure in markers.columns:
            create_rt_marker_plots(markers, measure)
            print(f"  ✓ {measure} plots")
    
    if len(results) > 0:
        create_forest_plots(results)
        print("  ✓ Forest plots")

    # ── Combined horizontal LMM plots ──────────────────────────────────────
    _RT_LABELS = {"RT_mean": "RT Mean (ms)", "RTCV": "RT Coefficient of Variation"}
    if len(results) > 0:
        _lrt_path = os.path.join(STATS_DIR, "model_comparison_lrt.csv")
        _lrt = pd.read_csv(_lrt_path) if os.path.exists(_lrt_path) else pd.DataFrame()
        def _winner(meas):
            if _lrt.empty or "comparison" not in _lrt.columns:
                return "M1_additive"
            m2 = _lrt[(_lrt["measure"] == meas) & (_lrt["comparison"] == "M2_vs_M1")]
            if not m2.empty and bool(m2.iloc[0].get("significant", False)):
                return "M2_interaction"
            return "M1_additive"

        print("\nGenerating combined horizontal LMM plots...")
        for measure in RT_MARKERS:
            if measure not in markers.columns:
                continue
            fig = create_combined_horizontal_lmm_plot(
                data=markers, lmm_results=results, measure=measure,
                measure_label=_RT_LABELS.get(measure, measure),
                model="M1_additive", winning_model=_winner(measure),
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(FIGURES_DIR, f"combined_horizontal_{measure}"),
            )
            plt.close(fig)
            print(f"  ✓ Combined horizontal: {measure} (winner: {_winner(measure)})")

    # === CONFIDENCE SENSITIVITY SUB-PIPELINE (exploratory) ===================
    _conf_sens_cfg = STATISTICS_CONFIG.get("rt_markers", {}).get("confidence_sensitivity", {})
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
            markers_conf, RT_MARKERS, LMM_RT_MARKERS_CONF_SENS,
            stats_dir=STATS_DIR, figures_dir=FIGURES_DIR,
        )

    # Generate report
    print("\nGenerating report...")
    generate_objective_markers_report(
        report_path=REPORT_PATH,
        n_initial=None,
        n_removed=None,
        n_final=None,
        removal_reasons=None,
        behavioral_markers=markers,
        error_markers=pd.DataFrame(),
        output_dir=OUTPUT_DIR,
        figures_dir=FIGURES_DIR,
        stats_dir=STATS_DIR,
        parameters={
            "rt_markers": ", ".join(RT_MARKERS),
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "rt_outlier_method": RT_OUTLIER_METHOD,
            "rt_outlier_threshold": RT_OUTLIER_THRESHOLD,
            "correction_method": CORRECTION_METHOD,
            "correction_alpha": CORRECTION_ALPHA,
        }
    )

    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
