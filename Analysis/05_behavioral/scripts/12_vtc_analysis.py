#!/usr/bin/env python3
"""
12 - Variance Time Course (VTC) Analysis
========================================

Analyzes reaction time Variability over time (VTC zones) and their
relationship with treatment and mental states.

Uses Linear Mixed Models (LMM) for statistical analysis of the proportion
of time spent out-of-the-zone.

Two aggregation strategies are run in parallel:

  full_segment  (PRIMARY)  — prop_out_zone computed over ALL trials in each
                             inter-probe segment.  This is the ecologically
                             valid measure: the zone-state of the whole period
                             that preceded the probe response.

  window        (SECONDARY) — prop_out_zone computed only over the last
                             AGGREGATION_TRIALS_BEFORE_PROBE trials before
                             the probe.  Captures the immediate pre-probe
                             state, analogous to how RT markers are windowed.

Outputs (per strategy, tagged _full_segment / _window):
    - Raincloud plots: VTC markers by treatment and mental state
    - Forest plots: LMM coefficient estimates
    - CSV: Model results and descriptive statistics
    - VTC-specific 4-panel plots
"""

import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ptitprince as pt
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import (
    VTC_OUTPUT_DIR, VTC_FIGURES_DIR, VTC_STATS_DIR, VTC_PROFILES_DIR, VTC_REPORT,
    PROBE_RESPONSE_ORDER, KEY_MENTAL_STATES,
    MIN_PROBE_RESPONSES, RT_OUTLIER_METHOD, RT_OUTLIER_THRESHOLD,
    PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE,
    PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL,
    AGGREGATION_ENABLED, AGGREGATION_TRIALS_BEFORE_PROBE,
    LMM_VTC_MARKERS, LMM_VTC_MARKERS_CONF_SENS, STATISTICS_CONFIG,
    CORRECTION_METHOD, CORRECTION_ALPHA,
    TREATMENT_PALETTE, COLORS,
    load_unified_trial_data, load_unified_probe_data,
    merge_confidence_into_markers,
    remove_probe_outliers, remove_participant_outliers,
    create_raincloud_plot, save_figure, create_spaghetti_grid,
    generate_objective_markers_report,
    # Shared LMM / forest-plot functions
    run_stepped_lmm, create_stepped_forest_plot,
    create_combined_horizontal_lmm_plot,
    run_confidence_sensitivity_pipeline,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = VTC_OUTPUT_DIR
FIGURES_DIR = VTC_FIGURES_DIR
STATS_DIR = VTC_STATS_DIR
PROFILES_DIR = VTC_PROFILES_DIR
REPORT_PATH = VTC_REPORT

ANALYSIS_NAME = "VTC Analysis"
TREATMENT_VAR = "treatment"

# VTC parameters
FWHM_TRIALS = LMM_VTC_MARKERS.get("fwhm_trials", 3)
SIGMA = FWHM_TRIALS / 2.355  # Convert FWHM to standard deviation for gaussian_filter1d

# RT markers to analyze
VTC_MEASURES = ["prop_out_zone", "vtc_raw_mean", "vtc_smoothed_mean"]

# Zone colors — reuse the project's canonical mental-state palette (same
# index-into-COLORS logic as create_combined_horizontal_lmm_plot) so that
# "in the zone" / "out of the zone" always track the on-task / blank colors
# used everywhere else, instead of an independently hardcoded pair.
_NPG_COLORS = list(COLORS.values())
_STATE_COLORS = {s: _NPG_COLORS[i % len(_NPG_COLORS)] for i, s in enumerate(KEY_MENTAL_STATES)}
IN_ZONE_COLOR = _STATE_COLORS["on-task"]
OUT_ZONE_COLOR = _STATE_COLORS["blank"]


# =============================================================================
# DATA LOADING & FILTERING
# =============================================================================

def load_data() -> pd.DataFrame:
    """Load unified preprocessed trial data."""
    print("Loading preprocessed unified trial data...")
    df = load_unified_trial_data()
    print(f"  Loaded {len(df)} observations, {df['ID'].nunique()} participants")
    return df





# =============================================================================
# VTC COMPUTATION
# =============================================================================

def interpolate_missing_vtc(vtc_values: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing VTC values."""
    vtc_interp = vtc_values.copy()
    n = len(vtc_interp)
    if n == 0:
        return vtc_interp
    
    valid_mask = ~np.isnan(vtc_interp)
    valid_indices = np.where(valid_mask)[0]
    
    if len(valid_indices) == 0 or len(valid_indices) == n:
        return vtc_interp
    
    all_indices = np.arange(n)
    valid_values = vtc_interp[valid_mask]
    vtc_interp = np.interp(all_indices, valid_indices, valid_values)
    return vtc_interp


def compute_vtc_markers(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute VTC-based markers per probe segment.

    Smoothing, interpolation, and zone classification are performed over the
    full segment for all strategies.  Two aggregation windows are then applied:

    - **full_segment**: aggregate over every trial in the segment.  This is
      the primary / ecologically valid measure.
    - **window**: aggregate over only the last ``AGGREGATION_TRIALS_BEFORE_PROBE``
      trials before the probe — the immediate pre-probe state.

    Parameters
    ----------
    df : pd.DataFrame
        Unified trial-level data as returned by ``load_unified_trial_data``.

    Returns
    -------
    markers_full : pd.DataFrame
        Probe-level VTC markers aggregated over the full segment.
    markers_window : pd.DataFrame
        Probe-level VTC markers aggregated over the pre-probe window.
    df_with_vtc : pd.DataFrame
        Trial-level data with vtc_raw, vtc_smoothed, zone_state columns added.
    """
    print("  Calculating VTC zones per subject/session...")
    df = df.copy()

    # Center RT_space within each session to remove mean RT shifts between Placebo/MPH
    is_valid_go = (df["condition"] == "go") & df["RT_space"].notna()

    df["rt_centered"] = np.nan
    df.loc[is_valid_go, "rt_centered"] = df[is_valid_go].groupby(
        ["ID", "session", "task"]
    )["RT_space"].transform(lambda x: x - x.mean())

    # Scale by global standard deviation per participant AND TASK to preserve
    # between-session variance differences
    df["rt_z"] = np.nan
    df.loc[is_valid_go, "rt_z"] = df[is_valid_go].groupby(
        ["ID", "task"]
    )["rt_centered"].transform(lambda x: x / x.std())

    # Raw VTC is the absolute of the Z-scored RT
    df["vtc_raw"] = df["rt_z"].abs()

    df["vtc_interpolated"] = np.nan
    df["vtc_smoothed"] = np.nan

    # Interpolation and smoothing within each segment (probe block)
    group_cols = ["ID", "session", "task", "segment"]

    for _, group_indices in df.groupby(group_cols).groups.items():
        if len(group_indices) == 0:
            continue

        block_vtc_raw = df.loc[group_indices, "vtc_raw"].values

        vtc_interp = interpolate_missing_vtc(block_vtc_raw)
        df.loc[group_indices, "vtc_interpolated"] = vtc_interp

        if np.all(np.isnan(vtc_interp)):
            df.loc[group_indices, "vtc_smoothed"] = vtc_interp
        else:
            vtc_smooth = gaussian_filter1d(vtc_interp, sigma=SIGMA, mode="nearest")
            df.loc[group_indices, "vtc_smoothed"] = vtc_smooth

    # Median split for zones per participant AND TASK (across both sessions)
    df["vtc_median"] = df.groupby(["ID", "task"])["vtc_smoothed"].transform("median")

    df["zone_state"] = np.where(
        df["vtc_smoothed"] < df["vtc_median"], "in_zone", "out_zone"
    )
    df.loc[df["vtc_smoothed"].isna(), "zone_state"] = np.nan

    agg_vars = ["ID", "session", "task", "segment", "block",
                "probe_response", "treatment", "belief"]
    agg_vars = [v for v in agg_vars if v in df.columns]

    def _agg(group: pd.DataFrame) -> pd.Series:
        n_total = len(group)
        n_out = (group["zone_state"] == "out_zone").sum()
        return pd.Series({
            "vtc_raw_mean":      group["vtc_raw"].mean(),
            "vtc_smoothed_mean": group["vtc_smoothed"].mean(),
            "prop_out_zone":     n_out / n_total if n_total > 0 else np.nan,
            "vtc_median":        group["vtc_median"].mean(),
            "n_trials_analyzed": n_total,
        })

    def _make_markers(source: pd.DataFrame, label: str) -> pd.DataFrame:
        source = source.copy()
        source["probe_response"] = pd.Categorical(
            source["probe_response"], categories=PROBE_RESPONSE_ORDER, ordered=True
        )
        m = (
            source.groupby(agg_vars, observed=True)
            .apply(_agg, include_groups=False)
            .reset_index()
            .dropna(subset=["prop_out_zone"])
        )
        print(f"  [{label}] {len(m)} probe-level VTC observations")
        return m

    # PRIMARY: full segment — every trial with a valid zone_state
    full_seg_df = df[df["zone_state"].notna()].copy()
    markers_full = _make_markers(full_seg_df, "full_segment")

    # SECONDARY: window — only the N trials immediately before the probe
    trials_before = AGGREGATION_TRIALS_BEFORE_PROBE if AGGREGATION_ENABLED else 20
    window_df = df[df["distance_to_segment_end"] < trials_before].copy()
    markers_window = _make_markers(window_df, f"window (last {trials_before} trials)")

    return markers_full, markers_window, df


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================


def run_all_lmm(markers: pd.DataFrame, tag: str = "") -> pd.DataFrame:
    """
    Fit stepped LMMs for all VTC measures.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level VTC markers (full_segment or window).
    tag : str
        Filename suffix to distinguish full_segment vs window outputs
        (e.g. ``"_full_segment"`` or ``"_window"``).
    """
    all_results = []
    all_comparisons = []

    for measure in VTC_MEASURES:
        if measure not in markers.columns:
            continue
        df_m, n_probes = remove_probe_outliers(
            markers, measure, PROBE_OUTLIER_METHOD, PROBE_OUTLIER_THRESHOLD, PROBE_OUTLIER_SCOPE
        )
        df_m, excl = remove_participant_outliers(
            df_m, measure, PARTICIPANT_EXCLUSION_SD, MIN_PROBES_AFTER_REMOVAL
        )
        print(
            f"  Fitting stepped LMM for {measure} [{tag.strip('_')}] "
            f"({n_probes} probe outliers removed, {len(excl)} participants excluded)..."
        )
        results, comparison = run_stepped_lmm(df_m, measure, LMM_VTC_MARKERS)
        if len(results) > 0:
            all_results.append(results)
            comparison["measure"] = measure
            all_comparisons.append(comparison)

    if not all_results:
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)
    if all_comparisons:
        comparisons_df = pd.concat(all_comparisons, ignore_index=True)
        comparisons_df.to_csv(
            os.path.join(STATS_DIR, f"model_comparison_lrt{tag}.csv"), index=False
        )

    return combined


# =============================================================================
# VISUALIZATION - DRIFT TRAJECTORIES
# =============================================================================

def plot_vtc_trajectories(df: pd.DataFrame, output_dir: str, n_examples: int = 4) -> None:
    """
    Visualize RT drifts and VTC smoothing for example segments.
    
    Shows the raw RT variability vs the smoothed VTC component to explain
    how segments are classified as In/Out of the zone.
    """
    print(f"  Generating {n_examples} drift trajectory examples...")
    
    # Filter for valid trials with VTC
    plot_df = df[df["vtc_smoothed"].notna() & (df["condition"] == "go")].copy()
    if plot_df.empty:
        return

    # Select some varied examples (some high prop_out, some low)
    # We'll pick one participant and some segments
    example_id = plot_df["ID"].iloc[0]
    segments = plot_df[plot_df["ID"] == example_id]["segment"].unique()[:n_examples]
    
    for segment in segments:
        seg_data = plot_df[(plot_df["ID"] == example_id) & (plot_df["segment"] == segment)].copy()
        if len(seg_data) < 10: continue
        
        # We want the trials preceding the probe (distance_to_segment_end 0 to 20)
        seg_data = seg_data[seg_data["distance_to_segment_end"] < 25]
        seg_data = seg_data.sort_values("distance_to_segment_end", ascending=False)
        
        fig, ax1 = plt.subplots(figsize=(6, 3))
        
        # Plot 1: RT Z-scores (Raw variability)
        x = -1 * seg_data["distance_to_segment_end"]
        ax1.scatter(x, seg_data["rt_z"], color="#4DBBD5", alpha=0.6, label="Raw RT (Z-score)", s=50)
        ax1.set_xlabel("Trials Relative to Probe", fontsize=12, fontweight='bold')
        ax1.set_ylabel("RT Z-score (Normalized Jitter)", color="#4DBBD5", fontsize=12, fontweight='bold')
        ax1.tick_params(axis='y', labelcolor="#4DBBD5")
        ax1.grid(True, alpha=0.2)

        # Plot 2: VTC Smoothed (Trend) on second axis
        ax2 = ax1.twinx()
        ax2.plot(x, seg_data["vtc_smoothed"], color="#E64B35", linewidth=3, label="VTC Smoothed (Drift)")

        # Threshold line
        threshold = seg_data["vtc_median"].iloc[0]
        ax2.axhline(threshold, color="#666666", linestyle="--", alpha=0.8, label="Median Threshold")

        ax2.set_ylabel("VTC Value (Macro-Fluctuation)", color="#E64B35", fontsize=12, fontweight='bold')
        ax2.tick_params(axis='y', labelcolor="#E64B35")

        # Fill areas
        ax2.fill_between(x, seg_data["vtc_smoothed"], threshold,
                        where=(seg_data["vtc_smoothed"] > threshold),
                        color="#E64B35", alpha=0.1, label="Out of Zone")
        
        title = f"RT Drift Pattern - ID: {example_id}, Seg: {segment}, Task: {seg_data['task'].iloc[0]}"
        plt.title(title, fontsize=14, fontweight='bold')
        
        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
        
        plt.tight_layout()
        save_figure(fig, os.path.join(output_dir, f"drift_example_seg_{segment}"))
        plt.close(fig)

def _trial_index_to_minutes(
    trial_idx: pd.Series,
    total_duration_s: float,
) -> pd.Series:
    """
    Map a 1-based go-trial index to elapsed time in minutes.

    ``time_on_sart`` is a sequential counter of valid go trials (1…N), not
    actual seconds.  We scale it linearly to the known session duration so
    the x-axis reflects real clock time.

    Parameters
    ----------
    trial_idx : pd.Series
        1-based go-trial index (``time_on_sart`` column).
    total_duration_s : float
        Actual session duration in seconds (``total_experiment_duration``).

    Returns
    -------
    pd.Series
        Elapsed time in minutes, starting at 0.
    """
    t_min = trial_idx.min()
    t_max = trial_idx.max()
    if t_max == t_min:
        return pd.Series(np.zeros(len(trial_idx)), index=trial_idx.index)
    elapsed_s = (trial_idx - t_min) / (t_max - t_min) * total_duration_s
    return elapsed_s / 60.0


def plot_vtc_esterman_style(df: pd.DataFrame, output_dir: str, batch: bool = False) -> None:
    """
    Generate flagship dual-panel VTC plots matching Esterman et al. (2013).

    X-axis shows real elapsed time in minutes, derived by linearly scaling the
    go-trial index (``time_on_sart``) to the actual session duration stored in
    ``total_experiment_duration`` (seconds).

    If batch=True generates one figure per subject × task (both conditions
    side-by-side); otherwise generates examples for the first two groups.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    profiles_dir = os.path.join(os.path.dirname(output_dir), "vtc_profiles")
    os.makedirs(profiles_dir, exist_ok=True)

    print(f"  Generating {'batch' if batch else 'example'} Esterman-style session plots...")

    # total_experiment_duration sits on a single row per ID×session×task (the
    # probe/onset row) while time_on_sart lives on go-trial rows — they never
    # coexist on the same row.  Propagate duration across the whole group first,
    # then filter so go-trial rows inherit the session duration.
    df_work = df.copy()
    if "total_experiment_duration" in df_work.columns:
        df_work["total_experiment_duration"] = (
            df_work.groupby(["ID", "session", "task"])["total_experiment_duration"]
            .transform(lambda x: x.ffill().bfill())
        )

    plot_df = df_work[df_work["vtc_smoothed"].notna() & df_work["time_on_sart"].notna()].copy()
    if plot_df.empty:
        return

    sub_tasks = plot_df.groupby(["ID", "task"]).size().index
    if not batch:
        sub_tasks = sub_tasks[:2]

    for sub, task in sub_tasks:
        sub_task_data = plot_df[(plot_df["ID"] == sub) & (plot_df["task"] == task)].copy()

        conditions = ["Placebo", "Methylphenidate"]
        available_conds = [c for c in conditions if c in sub_task_data["treatment"].values]
        if not available_conds:
            continue

        n_conds = len(available_conds)
        fig, axes = plt.subplots(
            n_conds * 2, 1,
            figsize=(10, 3 * n_conds + 1),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1] * n_conds},
        )
        axes = np.array(axes).reshape(n_conds, 2)

        for i, cond in enumerate(available_conds):
            data = (
                sub_task_data[sub_task_data["treatment"] == cond]
                .sort_values("time_on_sart")
                .copy()
            )
            if len(data) < 20:
                continue

            # Actual elapsed time: scale trial index to real session duration
            total_dur_s = (
                data["total_experiment_duration"].dropna().iloc[0]
                if "total_experiment_duration" in data.columns and data["total_experiment_duration"].notna().any()
                else None
            )
            if total_dur_s is not None:
                time_mins = _trial_index_to_minutes(data["time_on_sart"], float(total_dur_s))
                xlabel = "Time (mins)"
            else:
                # Fallback: trial number
                time_mins = data["time_on_sart"]
                xlabel = "Go Trial Number"

            vtc_raw    = data["vtc_raw"]
            vtc_smooth = data["vtc_smoothed"]
            vtc_median = data["vtc_median"].iloc[0]

            ax_vtc = axes[i, 0]
            ax_ev  = axes[i, 1]

            # TOP: VTC time course
            ax_vtc.plot(time_mins, vtc_raw, color="lightgray", alpha=0.5, linewidth=0.7)

            points   = np.array([time_mins, vtc_smooth]).T.reshape(-1, 1, 2)
            segs     = np.concatenate([points[:-1], points[1:]], axis=1)
            colors   = [IN_ZONE_COLOR if v < vtc_median else OUT_ZONE_COLOR for v in vtc_smooth]
            lc = LineCollection(segs, colors=colors, linewidth=2.5, capstyle="round")
            ax_vtc.add_collection(lc)

            ax_vtc.set_xlim(time_mins.min(), time_mins.max())
            ax_vtc.set_ylabel(f"{cond}\nRT Deviance (z)", fontsize=10, fontweight="bold")
            ax_vtc.set_ylim(0, max(4, vtc_raw.max() * 1.1))
            ax_vtc.spines[["top", "right"]].set_visible(False)

            # BOTTOM: event raster
            correct_mask = data["is_correct"] == True
            lapse_mask   = data["is_correct"] == False
            ax_ev.scatter(time_mins[correct_mask], np.zeros(correct_mask.sum()),
                          marker="|", color="#DC0000", s=40, alpha=0.6)
            ax_ev.scatter(time_mins[lapse_mask], np.ones(lapse_mask.sum()) * 0.5,
                          marker="|", color="#4DBBD5", s=40, alpha=0.8)
            ax_ev.set_yticks([0, 0.5])
            ax_ev.set_yticklabels(["Corr", "Lapse"], fontsize=8)
            ax_ev.set_ylim(-0.3, 0.8)
            ax_ev.spines[["top", "right", "left"]].set_visible(False)
            ax_ev.tick_params(left=False)

            if i == n_conds - 1:
                ax_ev.set_xlabel(xlabel, fontsize=11, fontweight="bold")

        custom_lines = [
            Line2D([0], [0], color="lightgray", lw=1),
            Line2D([0], [0], color=IN_ZONE_COLOR, lw=2.5),
            Line2D([0], [0], color=OUT_ZONE_COLOR, lw=2.5),
            Line2D([0], [0], marker="|", color="w",
                   markerfacecolor="#DC0000", markeredgecolor="#DC0000", markersize=10),
            Line2D([0], [0], marker="|", color="w",
                   markerfacecolor="#4DBBD5", markeredgecolor="#4DBBD5", markersize=10),
        ]
        fig.legend(
            custom_lines,
            ["VTC (Raw)", "In-Zone (Smoothed)", "Out-Zone (Smoothed)",
             "Correct Trial", "Lapse (Error)"],
            loc="upper center", bbox_to_anchor=(0.5, 0.98),
            ncol=5, frameon=False, fontsize=9,
        )
        plt.suptitle(
            f"VTC Profile: sub-{sub}  —  {task}",
            fontsize=13, fontweight="bold", y=1.02,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        save_figure(fig, os.path.join(profiles_dir, f"vtc_profile_sub-{sub}_{task}"))
        plt.close(fig)

# =============================================================================
# VISUALIZATION
# =============================================================================

def create_vtc_marker_plots(markers: pd.DataFrame, measure: str, tag: str = "") -> None:
    """
    Generate raincloud and spaghetti plots for one VTC measure.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level VTC markers.
    measure : str
        Column name to plot (e.g. ``"prop_out_zone"``).
    tag : str
        Filename suffix (e.g. ``"_full_segment"`` or ``"_window"``).
    """
    analysis_df = markers[markers["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    measure_label = measure.replace("_", " ").title()

    # 1. Treatment effect
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "treatment"])
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="treatment", y=measure, hue=None,
            title=f"{measure_label} - Treatment Effect",
            ylabel=measure_label,
            save_path=os.path.join(FIGURES_DIR, f"{measure}_treatment{tag}"),
        )
        plt.close(fig)

    # 2. Mental states
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "probe_response"], observed=True)
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="probe_response", y=measure, hue=None,
            title=f"{measure_label} - Mental States",
            ylabel=measure_label,
            save_path=os.path.join(FIGURES_DIR, f"{measure}_mental_states{tag}"),
        )
        plt.close(fig)

    # 3. Interaction
    plot_data = (
        analysis_df.dropna(subset=[measure])
        .groupby(["ID", "treatment", "probe_response"], observed=True)
        .agg({measure: "mean"})
        .reset_index()
    )
    if len(plot_data) > 0:
        fig, _ = create_raincloud_plot(
            data=plot_data, x="probe_response", y=measure, hue="treatment",
            title=f"{measure_label} - Treatment × Mental State",
            ylabel=measure_label,
            save_path=os.path.join(FIGURES_DIR, f"{measure}_interaction{tag}"),
        )
        plt.close(fig)

    # 4. Per-subject paired spaghetti
    if len(plot_data) > 0:
        fig = create_spaghetti_grid(
            plot_data, y_col=measure,
            ylabel=measure_label,
            title=f"{measure_label}: Placebo → MPH (per subject)",
        )
        save_figure(fig, os.path.join(FIGURES_DIR, f"{measure}_spaghetti{tag}"))
        plt.close(fig)


def create_forest_plots(results: pd.DataFrame, tag: str = "") -> None:
    """
    Generate stepped forest plots for all measures in *results*.

    Parameters
    ----------
    results : pd.DataFrame
        Stacked LMM coefficients from ``run_all_lmm``.
    tag : str
        Filename suffix (e.g. ``"_full_segment"`` or ``"_window"``).
    """
    if len(results) == 0:
        return

    results.to_csv(
        os.path.join(STATS_DIR, f"vtc_lmm_stepped_results{tag}.csv"), index=False
    )
    comparisons_path = os.path.join(STATS_DIR, f"model_comparison_lrt{tag}.csv")
    comparisons_df = (
        pd.read_csv(comparisons_path) if os.path.exists(comparisons_path) else pd.DataFrame()
    )

    for measure in results["measure"].unique():
        measure_data = results[results["measure"] == measure].copy()
        measure_lrt = (
            comparisons_df[comparisons_df["measure"] == measure].copy()
            if len(comparisons_df) > 0 and "measure" in comparisons_df.columns
            else pd.DataFrame()
        )
        if len(measure_data) == 0:
            continue

        measure_title = measure.replace("_", " ").title()
        measure_filename = measure.lower().replace(" ", "_")

        formula_strings = {
            "M0_treatment":   f"{measure}_norm ~ treatment + task",
            "M1_additive":    f"{measure}_norm ~ treatment + mental_state + task",
            "M2_interaction": f"{measure}_norm ~ treatment × mental_state + task",
        }
        fig = create_stepped_forest_plot(
            measure_data,
            f"{ANALYSIS_NAME}: {measure_title} - Model Comparison",
            lrt_results=measure_lrt,
            formula_strings=formula_strings,
        )
        if fig:
            save_figure(
                fig,
                os.path.join(FIGURES_DIR, f"forest_{measure_filename}_stepped{tag}"),
            )
            plt.close(fig)
            print(f"    ✓ Forest plot (stepped): {measure_title} [{tag.strip('_')}]")


def plot_vtc_zone_vs_probe_response(markers: pd.DataFrame, tag: str = "") -> None:
    """Creates a side-by-side plot comparing prop_out_zone across mind-wandering states."""
    df_plot = markers[markers["probe_response"].isin(KEY_MENTAL_STATES)].copy()
    if len(df_plot) == 0: return
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    
    # Subjective State Main Effect
    ax1 = axes[0]
    pt.RainCloud(
        x='probe_response', y='prop_out_zone', data=df_plot,
        palette="viridis", order=KEY_MENTAL_STATES,
        bw=0.2, width_viol=0.6, alpha=0.7,
        dodge=True, pointplot=True, move=-0.1, ax=ax1
    )
    ax1.set_xlabel('Mental State', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Proportion Out-of-Zone', fontsize=12, fontweight='bold')
    ax1.set_title('A. Out-of-Zone Time by Mental State', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Interaction with Treatment
    ax2 = axes[1]
    grouped = df_plot.groupby(['treatment', 'probe_response'], observed=True)['prop_out_zone'].agg(['mean', 'sem']).reset_index()
    for i, treatment in enumerate(['Placebo', 'Methylphenidate']):
        if treatment not in grouped['treatment'].values: continue
        d = grouped[grouped['treatment'] == treatment].set_index('probe_response').reindex(KEY_MENTAL_STATES)
        ax2.errorbar(range(len(KEY_MENTAL_STATES)), d['mean'], yerr=d['sem'], marker='o', 
                     linewidth=2.5, markersize=8, capsize=5, 
                     color=TREATMENT_PALETTE[i], label=treatment)
        
    ax2.set_xticks(range(len(KEY_MENTAL_STATES)))
    ax2.set_xticklabels(KEY_MENTAL_STATES, rotation=45)
    ax2.set_xlabel('Mental State', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Proportion Out-of-Zone', fontsize=12, fontweight='bold')
    ax2.set_title('B. Treatment × Subjective State', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, os.path.join(FIGURES_DIR, f"vtc_zone_vs_mental_state{tag}"))
    plt.close(fig)


def plot_vtc_time_on_task(markers: pd.DataFrame, tag: str = "") -> None:
    """Plot time on task trajectory using sequential probes per session."""
    df_plot = markers.copy()
    
    # Re-create a continuous sequence of time on task per session
    df_plot['sart_number'] = df_plot['task'].map({"sartauditiva": 1, "sartvisual": 2})
    df_plot['time_on_task'] = df_plot['segment'] + (15 * (df_plot['sart_number'] - 1))
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    
    ax1 = axes[0]
    time_agg = df_plot.groupby(['time_on_task', 'treatment'])['prop_out_zone'].agg(['mean', 'sem']).reset_index()
    for i, treatment in enumerate(['Placebo', 'Methylphenidate']):
        if treatment not in time_agg['treatment'].values: continue
        d = time_agg[time_agg['treatment'] == treatment]
        ax1.errorbar(d['time_on_task'], d['mean'], yerr=d['sem'], marker='o', 
                     linewidth=2, markersize=5, capsize=3, alpha=0.8,
                     color=TREATMENT_PALETTE[i], label=treatment)
    
    ax1.set_xlabel('Time on Task (Continuous Segment)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Proportion Out-of-Zone', fontsize=12, fontweight='bold')
    ax1.set_title('A. Out-of-Zone Over Time', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    sart_agg = df_plot.groupby(['task', 'treatment'])['prop_out_zone'].agg(['mean', 'sem']).unstack('treatment')
    sart_tasks = ["sartauditiva", "sartvisual"]
    for i, treatment in enumerate(['Placebo', 'Methylphenidate']):
        if treatment not in sart_agg['mean'].columns: continue
        means = sart_agg.loc[sart_tasks, ('mean', treatment)]
        sems = sart_agg.loc[sart_tasks, ('sem', treatment)]
        ax2.errorbar(range(1, 3), means, yerr=sems, marker='o', 
                     linewidth=2.5, markersize=8, capsize=5,
                     color=TREATMENT_PALETTE[i], label=treatment)

    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(sart_tasks)
    ax2.set_xlabel('SART Modality', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Proportion Out-of-Zone', fontsize=12, fontweight='bold')
    ax2.set_title('B. SART Modality', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, os.path.join(FIGURES_DIR, f"vtc_time_on_task{tag}"))
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

_VTC_LABELS = {
    "prop_out_zone":     "Proportion Out-of-Zone",
    "vtc_raw_mean":      "VTC Raw Mean",
    "vtc_smoothed_mean": "VTC Smoothed Mean",
}


def _run_analysis_branch(
    markers: pd.DataFrame,
    tag: str,
    label: str,
) -> None:
    """
    Run the full stats + visualisation pipeline for one aggregation strategy.

    Parameters
    ----------
    markers : pd.DataFrame
        Probe-level VTC markers for this strategy.
    tag : str
        Filename suffix, e.g. ``"_full_segment"`` or ``"_window"``.
    label : str
        Human-readable label for console output.
    """
    print(f"\n{'─' * 60}")
    print(f"  BRANCH: {label}")
    print(f"{'─' * 60}")

    markers.to_csv(os.path.join(STATS_DIR, f"vtc_markers{tag}.csv"), index=False)

    print(f"\n  Fitting LMMs [{label}]...")
    results = run_all_lmm(markers, tag=tag)
    if len(results) > 0:
        results.to_csv(os.path.join(STATS_DIR, f"vtc_lmm_results{tag}.csv"), index=False)

    print(f"\n  Generating plots [{label}]...")
    for measure in VTC_MEASURES:
        if measure in markers.columns:
            create_vtc_marker_plots(markers, measure, tag=tag)
            print(f"    ✓ {measure} standard plots")

    if len(results) > 0:
        create_forest_plots(results, tag=tag)

    # Combined horizontal LMM plots
    if len(results) > 0:
        _lrt_path = os.path.join(STATS_DIR, f"model_comparison_lrt{tag}.csv")
        _lrt = pd.read_csv(_lrt_path) if os.path.exists(_lrt_path) else pd.DataFrame()

        def _winner(meas: str) -> str:
            if _lrt.empty or "comparison" not in _lrt.columns:
                return "M1_additive"
            m2 = _lrt[(_lrt["measure"] == meas) & (_lrt["comparison"] == "M2_vs_M1")]
            if not m2.empty and bool(m2.iloc[0].get("significant", False)):
                return "M2_interaction"
            return "M1_additive"

        print(f"\n  Generating combined horizontal LMM plots [{label}]...")
        for measure in VTC_MEASURES:
            if measure not in markers.columns:
                continue
            fig = create_combined_horizontal_lmm_plot(
                data=markers, lmm_results=results, measure=measure,
                measure_label=_VTC_LABELS.get(measure, measure),
                model="M1_additive", winning_model=_winner(measure),
                state_order=KEY_MENTAL_STATES, reference_state="on-task",
                save_path=os.path.join(
                    FIGURES_DIR, f"combined_horizontal_{measure}{tag}"
                ),
            )
            plt.close(fig)
            print(f"    ✓ Combined horizontal: {measure} (winner: {_winner(measure)})")

    print(f"    ✓ Custom Zone-Mental State plots [{label}]")
    plot_vtc_zone_vs_probe_response(markers, tag=tag)
    print(f"    ✓ Custom Time-on-task plots [{label}]")
    plot_vtc_time_on_task(markers, tag=tag)

    # === CONFIDENCE SENSITIVITY SUB-PIPELINE (exploratory) ===================
    _conf_sens_cfg = STATISTICS_CONFIG.get("vtc_analysis", {}).get("confidence_sensitivity", {})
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
            markers_conf, VTC_MEASURES, LMM_VTC_MARKERS_CONF_SENS,
            stats_dir=STATS_DIR, figures_dir=FIGURES_DIR,
            tag=tag,
        )


def main():
    """Run VTC Analysis pipeline (full-segment + window branches)."""
    print("=" * 80)
    print(f"{ANALYSIS_NAME.upper()}")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    df = load_data()

    print("\nComputing VTC markers (full segment + window)...")
    markers_full, markers_window, df_with_vtc = compute_vtc_markers(df)

    # ── Visualisations that don't depend on aggregation strategy ──────────
    print("\nGenerating session-level VTC visualisations...")
    plot_vtc_trajectories(df_with_vtc, FIGURES_DIR)
    plot_vtc_esterman_style(df_with_vtc, FIGURES_DIR, batch=True)

    # ── PRIMARY: full-segment ─────────────────────────────────────────────
    _run_analysis_branch(markers_full, tag="_full_segment", label="FULL SEGMENT (primary)")

    # ── SECONDARY: window ─────────────────────────────────────────────────
    trials_before = AGGREGATION_TRIALS_BEFORE_PROBE if AGGREGATION_ENABLED else 20
    _run_analysis_branch(
        markers_window,
        tag=f"_window_{trials_before}trials",
        label=f"WINDOW (last {trials_before} trials, secondary)",
    )

    # ── Report (based on primary / full-segment markers) ──────────────────
    vtc_description = f"""
### VTC Calculation & Drift Analysis

The Variance Time Course (VTC) measures the slow, macroscopic drifting of
reaction time stability.  Unlike the RTCV (micro-jitter over a 5-trial
window), VTC captures sustained episodes of instability across the whole
inter-probe period.

Two aggregation strategies are reported:

* **full_segment** (primary): ``prop_out_zone`` is computed over **all** trials
  in each segment between two consecutive probes.  This is the ecologically
  valid measure linking sustained attentional state to the reported mind state.
* **window_{trials_before}trials** (secondary): ``prop_out_zone`` computed only
  over the last {trials_before} trials immediately before the probe — captures
  the immediate pre-probe state.

#### 1. Standardization (Z-scores)
$$RT_{{z}} = \\frac{{RT_{{trial}} - \\mu_{{subject,task}}}}{{\\sigma_{{subject,task,global}}}}$$
σ is pooled across both sessions to preserve treatment-induced variability differences.

#### 2. VTC Raw
$$VTC_{{raw}} = |RT_{{z}}|$$

#### 3. Linear Interpolation
Missing values (omissions / errors) are linearly interpolated within each segment.

#### 4. Gaussian Smoothing (FWHM = {FWHM_TRIALS} trials)
Extracts the slow-frequency component; removes high-frequency motor noise.

#### 5. Zone Classification (median split per subject × task, pooled across sessions)
- **In-the-Zone:** VTC_smoothed < median  →  stable state
- **Out-of-the-Zone:** VTC_smoothed ≥ median  →  drifting / mind-wandering
"""

    print("\nGenerating report...")
    generate_objective_markers_report(
        report_path=REPORT_PATH,
        n_initial=df["ID"].nunique(),
        n_removed=0,
        n_final=df["ID"].nunique(),
        removal_reasons=None,
        behavioral_markers=markers_full,
        error_markers=pd.DataFrame(),
        output_dir=OUTPUT_DIR,
        figures_dir=FIGURES_DIR,
        stats_dir=STATS_DIR,
        parameters={
            "description": vtc_description,
            "vtc_markers": ", ".join(VTC_MEASURES),
            "vtc_fwhm_trials": FWHM_TRIALS,
            "min_probe_responses": MIN_PROBE_RESPONSES,
            "rt_outlier_method": RT_OUTLIER_METHOD,
            "rt_outlier_threshold": RT_OUTLIER_THRESHOLD,
            "correction_method": CORRECTION_METHOD,
            "correction_alpha": CORRECTION_ALPHA,
            "aggregation_window_trials": trials_before,
            "primary_aggregation": "full_segment",
        },
    )

    print("\n" + "=" * 80)
    print(f"✓ {ANALYSIS_NAME.upper()} COMPLETE")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
